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

DEMO_BANNER_MD = (
    "# 🃏 骗子酒馆 AI — Qwen3.5-9B (`adaptive_v6` RL) ZeroGPU 对局体验\n"
    f"基于 [`{ADAPTER_REPO_ID}`](https://huggingface.co/{ADAPTER_REPO_ID})（基座 `{BASE_MODEL_ID}`）单模型多牌风 LoRA-RL 驱动：\n"
    "- **4 种独立牌风 + 盲盒隐藏牌风 + 局势变速**：支持终局揭晓全场底牌、实弹位置、每步 AI 诈唬概率与盲盒牌风。\n"
    "- **ZeroGPU 配额说明**：公开访问默认使用**你自己的 Hugging Face ZeroGPU 免费/PRO 额度**（建议登录 HF 账号获得更高额度）；也可点击右上角 **Duplicate this Space** 复制到个人空间独立运行。\n"
    "- **省额度机制**：规则 Bot 与小分类器回合不消耗 GPU；4-AI 观战或长连续 AI 回合每次最多推进 6 步后自动暂停，点击「🔄 继续 AI 回合」即可继续。"
)

demo = create_ui(
    DEMO_CONFIG,
    log_path=None,
    prewarm=False,
    backend_override=BACKEND,
    max_ai_steps_per_click=6,
    demo_banner_md=DEMO_BANNER_MD,
)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(ssr_mode=False)
