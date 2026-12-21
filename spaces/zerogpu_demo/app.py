"""Hugging Face Spaces ZeroGPU entrypoint for Liar's Bar AI (Qwen3.5-9B v6 RL)."""

from __future__ import annotations

import spaces  # Must be imported before torch / transformers on Hugging Face ZeroGPU.

import json
import os
from pathlib import Path
import sys
from typing import Any

APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from liars_agent.training.hf_local_backend import (
    HFLocalBackend,
    collect_stop_token_ids,
    resolve_pad_token_id,
    run_torch_generate,
    run_torch_score_bluff,
)
from liars_agent.ui.app import create_ui
from liars_agent.ui.presentation import build_ui_launch_kwargs


def _resolve_app_path(raw: Any) -> Any:
    if not isinstance(raw, str) or not raw.strip():
        return raw
    path = Path(raw)
    return str(path if path.is_absolute() else (APP_DIR / path).resolve())


def _load_demo_config() -> tuple[dict[str, Any], str, str]:
    cfg_path = APP_DIR / "configs" / "hf_zerogpu_demo.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for key in ("rl_adapter", "classifier_weights"):
        if cfg.get(key):
            cfg[key] = _resolve_app_path(cfg[key])
    adapter_meta = json.loads(Path(cfg["rl_adapter"]).read_text(encoding="utf-8"))
    base_model = os.environ.get("LIARS_BASE_MODEL", str(cfg["base_model"]))
    adapter_id = os.environ.get("LIARS_ADAPTER_ID", str(adapter_meta["hf_repo_id"]))
    # Keep config and adapter metadata synchronized if env overrides are provided.
    cfg["base_model"] = base_model
    adapter_meta["base_model"] = base_model
    adapter_meta["hf_repo_id"] = adapter_id
    cfg["rl_adapter"] = adapter_meta
    return cfg, base_model, adapter_id


DEMO_CONFIG, BASE_MODEL_ID, ADAPTER_REPO_ID = _load_demo_config()

# Load tokenizer & model strictly on CPU first, merge LoRA on CPU, then move to CUDA
# so ZeroGPU captures the merged bfloat16 weights without initializing CUDA in main process.
TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
_BASE_MODEL = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
MODEL = PeftModel.from_pretrained(
    _BASE_MODEL,
    ADAPTER_REPO_ID,
    torch_device="cpu",
).merge_and_unload()
MODEL.eval()

STOP_TOKEN_IDS = collect_stop_token_ids(TOKENIZER, MODEL)
PAD_TOKEN_ID = resolve_pad_token_id(TOKENIZER, STOP_TOKEN_IDS)

MODEL.to("cuda")


@spaces.GPU(duration=30)
def gpu_generate(
    prompt_token_ids: list[int],
    *,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None,
    stop_token_ids: list[int],
    pad_token_id: int | None,
) -> list[dict[str, Any]]:
    return run_torch_generate(
        MODEL,
        prompt_token_ids,
        num_samples=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
    )


@spaces.GPU(duration=20)
def gpu_score_bluff(
    prompt_token_ids: list[int],
    *,
    token_id_zero: int,
    token_id_one: int,
) -> dict[str, float]:
    return run_torch_score_bluff(
        MODEL,
        prompt_token_ids,
        token_id_zero=token_id_zero,
        token_id_one=token_id_one,
    )


BACKEND = HFLocalBackend(
    base_model=BASE_MODEL_ID,
    adapter_id=ADAPTER_REPO_ID,
    tokenizer=TOKENIZER,
    generate_fn=gpu_generate,
    score_bluff_fn=gpu_score_bluff,
    stop_token_ids=STOP_TOKEN_IDS,
    pad_token_id=PAD_TOKEN_ID,
    merge_adapter=True,
)

demo = create_ui(
    DEMO_CONFIG,
    log_path=None,
    prewarm=False,
    backend_override=BACKEND,
    max_ai_steps_per_click=6,
    is_hf_demo=True,
)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        ssr_mode=False,
        **build_ui_launch_kwargs(),
    )
