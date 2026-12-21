"""Local / Hugging Face ZeroGPU inference backend compatible with LLMAgent.

Deliberately avoids top-level imports of heavy ML frameworks (torch, peft,
transformers, spaces) so cold-start isolation tests and CPU-only unit test
environments stay lightweight and reliable.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Sequence

from liars_agent.training.tinker_backend import (
    BluffScoreResult,
    ModelResponseError,
    SampleResult,
)

ZERO_RATES: dict[str, float] = {
    "prefill": 0.0,
    "sample": 0.0,
    "train": 0.0,
}

GenerateFn = Callable[..., list[dict[str, Any]]]
ScoreBluffFn = Callable[..., dict[str, float]]


def _collect_int_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple, set)):
        out: list[int] = []
        for item in value:
            if isinstance(item, int) and not isinstance(item, bool):
                out.append(int(item))
        return out
    return []


def collect_stop_token_ids(tokenizer: Any, model: Any = None) -> list[int]:
    """Collect deduplicated EOS stop token IDs across tokenizer and model config.

    Qwen/Qwen3.5-9B has distinct tokenizer EOS (<|im_end|>=248046) and
    text_config EOS (<|endoftext|>=248044); merging both guarantees reliable
    stopping without falling through to max_new_tokens truncation.
    """
    seen: set[int] = set()
    ordered: list[int] = []

    def _add(val: Any) -> None:
        for tid in _collect_int_ids(val):
            if tid not in seen:
                seen.add(tid)
                ordered.append(tid)

    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
    if model is not None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            _add(getattr(cfg, "eos_token_id", None))
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None:
                _add(getattr(text_cfg, "eos_token_id", None))
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            _add(getattr(gen_cfg, "eos_token_id", None))
    if not ordered and tokenizer is not None:
        _add(getattr(tokenizer, "pad_token_id", None))
    return ordered


def resolve_pad_token_id(tokenizer: Any, stop_token_ids: Sequence[int]) -> int | None:
    pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
    if isinstance(pad_id, int) and not isinstance(pad_id, bool):
        return int(pad_id)
    return int(stop_token_ids[0]) if stop_token_ids else None


def slice_completion_at_stop(
    generated_ids: Sequence[int],
    stop_token_ids: Sequence[int],
    max_tokens: int,
) -> tuple[list[int], str]:
    """Trim completion tokens at the first stop token and determine stop_reason.

    Hitting an EOS token—even at the final allowed token index—yields ``"stop"``.
    Otherwise reaching ``max_tokens`` yields ``"length"``.
    """
    stop_set = {int(t) for t in stop_token_ids}
    ids = [int(t) for t in generated_ids]
    for idx, tok in enumerate(ids):
        if tok in stop_set:
            return ids[:idx], "stop"
    if len(ids) >= int(max_tokens):
        return ids[: int(max_tokens)], "length"
    return ids, "stop"


def run_torch_generate(
    model: Any,
    prompt_token_ids: Sequence[int],
    *,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None,
    stop_token_ids: Sequence[int],
    pad_token_id: int | None,
) -> list[dict[str, Any]]:
    """Run pure-PyTorch CausalLM generation using plain-primitive inputs/outputs.

    Safe to wrap directly with ``@spaces.GPU`` when ``model`` is module-global.
    """
    import torch

    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cpu")

    prompt_len = len(prompt_token_ids)
    input_ids = torch.tensor([list(prompt_token_ids)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    do_sample = float(temperature) > 0.0
    actual_return_sequences = int(num_samples) if do_sample else 1
    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_tokens),
        "do_sample": do_sample,
        "num_return_sequences": actual_return_sequences,
        "use_cache": True,
    }
    if stop_token_ids:
        gen_kwargs["eos_token_id"] = (
            list(stop_token_ids) if len(stop_token_ids) > 1 else int(stop_token_ids[0])
        )
    if pad_token_id is not None:
        gen_kwargs["pad_token_id"] = int(pad_token_id)
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        gen_kwargs["top_k"] = 0

    start = time.perf_counter()
    with torch.inference_mode():
        if do_sample and seed is not None and actual_return_sequences == 1:
            devices = (
                [device.index if device.index is not None else torch.cuda.current_device()]
                if getattr(device, "type", None) == "cuda"
                else []
            )
            with torch.random.fork_rng(devices=devices, enabled=True):
                torch.manual_seed(int(seed))
                if getattr(device, "type", None) == "cuda":
                    torch.cuda.manual_seed(int(seed))
                sequences = model.generate(**gen_kwargs)
        else:
            sequences = model.generate(**gen_kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    seq_rows = sequences.tolist()
    if not do_sample and int(num_samples) > 1:
        seq_rows = [list(seq_rows[0]) for _ in range(int(num_samples))]

    per_sample_latency = elapsed_ms / max(1, len(seq_rows))
    outputs: list[dict[str, Any]] = []
    for row in seq_rows:
        gen_part = row[prompt_len:]
        trimmed, stop_reason = slice_completion_at_stop(gen_part, stop_token_ids, int(max_tokens))
        outputs.append(
            {
                "completion_token_ids": trimmed,
                "stop_reason": stop_reason,
                "latency_ms": per_sample_latency,
            }
        )
    return outputs


def run_torch_score_bluff(
    model: Any,
    prompt_token_ids: Sequence[int],
    *,
    token_id_zero: int,
    token_id_one: int,
) -> dict[str, float]:
    """Single-forward binary belief logprob scorer with plain-primitive I/O."""
    import torch

    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cpu")

    input_ids = torch.tensor([list(prompt_token_ids)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    start = time.perf_counter()
    with torch.inference_mode():
        try:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=1,
            )
        except TypeError:
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        last_logits = out.logits[0, -1, :].float()
        log_probs = torch.log_softmax(last_logits, dim=-1)
        lp_zero = float(log_probs[int(token_id_zero)].item())
        lp_one = float(log_probs[int(token_id_one)].item())
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "logprob_zero": lp_zero,
        "logprob_one": lp_one,
        "latency_ms": elapsed_ms,
    }


class HFLocalBackend:
    """Hugging Face Transformers + PEFT backend duck-typed to TinkerBackend.

    Supports either:
    - Direct local PyTorch model execution (thread-safe via internal lock), or
    - Injected pure-primitive ``generate_fn`` / ``score_bluff_fn`` callables
      (for Hugging Face ZeroGPU ``@spaces.GPU`` workers without holding a global
      main-process lock across concurrent visitors).
    """

    backend_kind: str = "hf_local"

    def __init__(
        self,
        base_model: str = "Qwen/Qwen3.5-9B",
        *,
        adapter_id: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
        generate_fn: GenerateFn | None = None,
        score_bluff_fn: ScoreBluffFn | None = None,
        stop_token_ids: Sequence[int] | None = None,
        pad_token_id: int | None = None,
        merge_adapter: bool = True,
        torch_dtype: str = "bfloat16",
        device_map: str | None = None,
    ) -> None:
        self.base_model = str(base_model)
        self.adapter_id = str(adapter_id) if adapter_id is not None else None
        self.rates = dict(ZERO_RATES)
        self._tokenizer = tokenizer
        self._model = model
        self._generate_fn = generate_fn
        self._score_bluff_fn = score_bluff_fn
        self._explicit_stop_token_ids = (
            [int(t) for t in stop_token_ids] if stop_token_ids is not None else None
        )
        self._explicit_pad_token_id = int(pad_token_id) if pad_token_id is not None else None
        self._merge_adapter = bool(merge_adapter)
        self._torch_dtype = str(torch_dtype)
        self._device_map = device_map
        self._tok_lock = threading.RLock()
        self._model_lock = threading.RLock()

    def _validate_checkpoint(self, checkpoint: str | None) -> None:
        if checkpoint != self.adapter_id:
            raise ValueError(
                f"HFLocalBackend is loaded with adapter_id={self.adapter_id!r}, "
                f"cannot serve checkpoint={checkpoint!r}."
            )

    @property
    def tokenizer(self) -> Any:
        with self._tok_lock:
            if self._tokenizer is None:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            return self._tokenizer

    @property
    def model(self) -> Any:
        with self._model_lock:
            if self._model is None:
                import torch
                from transformers import AutoModelForCausalLM

                dtype = getattr(torch, self._torch_dtype, torch.bfloat16)
                load_kwargs: dict[str, Any] = {
                    "dtype": dtype,
                    "low_cpu_mem_usage": True,
                }
                if self._device_map is not None:
                    load_kwargs["device_map"] = self._device_map
                base = AutoModelForCausalLM.from_pretrained(self.base_model, **load_kwargs)
                if self.adapter_id is not None:
                    from peft import PeftModel

                    peft_kwargs: dict[str, Any] = {}
                    if self._device_map is None:
                        peft_kwargs["torch_device"] = "cpu"
                    loaded = PeftModel.from_pretrained(base, self.adapter_id, **peft_kwargs)
                    if self._merge_adapter:
                        loaded = loaded.merge_and_unload()
                    self._model = loaded.eval()
                else:
                    self._model = base.eval()
            return self._model

    def _resolve_stop_and_pad_ids(self) -> tuple[list[int], int | None]:
        tok = self.tokenizer
        if self._explicit_stop_token_ids is not None:
            stop_ids = list(self._explicit_stop_token_ids)
        else:
            model_for_cfg = self._model
            stop_ids = collect_stop_token_ids(tok, model_for_cfg)
        pad_id = (
            self._explicit_pad_token_id
            if self._explicit_pad_token_id is not None
            else resolve_pad_token_id(tok, stop_ids)
        )
        return stop_ids, pad_id

    def encode_messages(self, messages: list[dict[str, str]], *, generation: bool) -> list[int]:
        with self._tok_lock:
            return list(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=generation,
                    enable_thinking=False,
                    return_dict=False,
                )
            )

    def sample(
        self,
        messages: list[dict[str, str]],
        *,
        checkpoint: str | None = None,
        num_samples: int = 1,
        temperature: float = 0.45,
        top_p: float = 0.9,
        max_tokens: int = 256,
        seed: int | None = None,
    ) -> list[SampleResult]:
        if num_samples < 1 or max_tokens < 1:
            raise ValueError("num_samples and max_tokens must be positive.")
        self._validate_checkpoint(checkpoint)
        tokens = self.encode_messages(messages, generation=True)
        stop_ids, pad_id = self._resolve_stop_and_pad_ids()

        if self._generate_fn is not None:
            raw_outputs = self._generate_fn(
                list(tokens),
                num_samples=int(num_samples),
                temperature=float(temperature),
                top_p=float(top_p),
                max_tokens=int(max_tokens),
                seed=int(seed) if seed is not None and num_samples == 1 else None,
                stop_token_ids=list(stop_ids),
                pad_token_id=pad_id,
            )
        else:
            with self._model_lock:
                active_model = self.model
                if self._explicit_stop_token_ids is None:
                    stop_ids = collect_stop_token_ids(self.tokenizer, active_model)
                    if self._explicit_pad_token_id is None:
                        pad_id = resolve_pad_token_id(self.tokenizer, stop_ids)
                raw_outputs = run_torch_generate(
                    active_model,
                    tokens,
                    num_samples=int(num_samples),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    max_tokens=int(max_tokens),
                    seed=int(seed) if seed is not None and num_samples == 1 else None,
                    stop_token_ids=stop_ids,
                    pad_token_id=pad_id,
                )

        if len(raw_outputs) != num_samples:
            raise ModelResponseError(
                f"HFLocalBackend returned {len(raw_outputs)} samples; expected {num_samples}."
            )

        prompt_ids = tuple(int(t) for t in tokens)
        results: list[SampleResult] = []
        with self._tok_lock:
            tok = self.tokenizer
            for item in raw_outputs:
                comp_ids = [int(t) for t in item["completion_token_ids"]]
                text = tok.decode(comp_ids, skip_special_tokens=True)
                stop_reason = str(item["stop_reason"])
                latency_ms = float(item.get("latency_ms", 0.0))
                results.append(
                    SampleResult(
                        text=text,
                        prompt_tokens=len(tokens),
                        completion_tokens=len(comp_ids),
                        stop_reason=stop_reason,
                        latency_ms=latency_ms,
                        prompt_token_ids=prompt_ids,
                        completion_token_ids=tuple(comp_ids),
                    )
                )
        return results

    def score_bluff(
        self,
        messages: list[dict[str, str]],
        *,
        checkpoint: str | None = None,
    ) -> BluffScoreResult:
        """Normalize P('1'|context) against P('0'|context) via one forward pass."""
        self._validate_checkpoint(checkpoint)
        prefix = self.encode_messages(messages, generation=True)
        with self._tok_lock:
            label_tokens = [
                self.tokenizer.encode(label, add_special_tokens=False) for label in ("0", "1")
            ]
        if any(len(toks) != 1 for toks in label_tokens) or label_tokens[0] == label_tokens[1]:
            raise ValueError("Binary belief labels 0 and 1 must be distinct single tokens.")
        tid_zero = int(label_tokens[0][0])
        tid_one = int(label_tokens[1][0])

        if self._score_bluff_fn is not None:
            scored = self._score_bluff_fn(
                list(prefix),
                token_id_zero=tid_zero,
                token_id_one=tid_one,
            )
        else:
            with self._model_lock:
                scored = run_torch_score_bluff(
                    self.model,
                    prefix,
                    token_id_zero=tid_zero,
                    token_id_one=tid_one,
                )

        lp_zero = float(scored["logprob_zero"])
        lp_one = float(scored["logprob_one"])
        latency_ms = float(scored.get("latency_ms", 0.0))
        for lp in (lp_zero, lp_one):
            if not math.isfinite(lp) or lp > 1e-6:
                raise ModelResponseError(
                    "HFLocalBackend did not return a finite nonpositive log probability for the belief label."
                )
        lp_zero = min(0.0, lp_zero)
        lp_one = min(0.0, lp_one)
        diff = lp_one - lp_zero
        prob = 1.0 / (1.0 + math.exp(-diff)) if diff >= 0 else math.exp(diff) / (1.0 + math.exp(diff))
        return BluffScoreResult(
            probability=prob,
            logprob_zero=lp_zero,
            logprob_one=lp_one,
            prompt_tokens=len(prefix),
            belief_completion_tokens_upper_bound=0,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )
