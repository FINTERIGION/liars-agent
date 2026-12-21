"""Single source of truth for UI agent specs, presets, model factory, auth, and logging.

Deliberately avoids top-level imports of heavy/lazy frameworks (gradio, fastapi,
pydantic, tinker, transformers, llm_agent) so cold-start isolation tests and mock
patch targets remain intact.
"""

from __future__ import annotations

from dataclasses import replace
import fcntl
import importlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

from liars_agent.agents.base import BaseAgent
from liars_agent.agents.classifier_bot import SmallClassifierBot
from liars_agent.agents.rule_bots import create_rule_agent
from liars_agent.contracts import require_supported_contract
from liars_agent.training.v6_personas import V6_DEFAULT_SAMPLING_TEMPERATURE

AgentFactory = Callable[[str, int], BaseAgent]

RULE_CHOICES: list[str] = [
    "honest_conservative",
    "aggressive_bluffer",
    "card_counter",
    "paranoid_hunter",
    "chameleon_adaptive",
]

MODEL_MODES: dict[str, str] = {
    "qwen35_9b_zero_shot": "zero_shot",
    "qwen35_9b_lora_sft": "lora_sft",
    "qwen35_9b_lora_sft_blind_box": "lora_sft",
    "qwen35_9b_lora_rs": "lora_rs_improved",
    "qwen35_9b_lora_rl": "lora_rl",
    "qwen35_9b_lora_rl_v2": "lora_rl_v2",
    "qwen35_9b_lora_rl_blind_box": "lora_rl",
    "qwen35_9b_lora_rl_situational": "lora_rl",
    "qwen35_9b_lora_rl_tempo_clearer": "lora_rl",
    "qwen35_9b_lora_rl_mixed_bluffer": "lora_rl",
    "qwen35_9b_lora_rl_adaptive_hunter": "lora_rl",
    "qwen35_9b_lora_rl_balanced_companion": "lora_rl",
}

V6_PERSONA_SPEC_MAP: dict[str, tuple[str, str | None]] = {
    "qwen35_9b_lora_sft_blind_box": ("blind_box", None),
    "qwen35_9b_lora_rl_blind_box": ("blind_box", None),
    "qwen35_9b_lora_rl_situational": ("situational", None),
    "qwen35_9b_lora_rl_tempo_clearer": ("fixed", "tempo_clearer"),
    "qwen35_9b_lora_rl_mixed_bluffer": ("fixed", "mixed_bluffer"),
    "qwen35_9b_lora_rl_adaptive_hunter": ("fixed", "adaptive_hunter"),
    "qwen35_9b_lora_rl_balanced_companion": ("fixed", "balanced_companion"),
}

AGENT_LABELS: dict[str, str] = {
    "human": "真人玩家",
    "human_player": "真人玩家",
    "honest_conservative": "稳健诚实 (旧版v2/v3规则基线)",
    "aggressive_bluffer": "激进诈唬 (旧版v2/v3规则基线)",
    "card_counter": "记牌专家 (旧版v2/v3规则基线)",
    "paranoid_hunter": "多疑猎手 (旧版v2/v3规则基线)",
    "chameleon_adaptive": "变色龙 (旧版v2/v3规则基线)",
    "small_classifier": "小分类器 (ML)",
    "qwen35_9b_zero_shot": "Qwen3.5-9B Zero-Shot",
    "qwen35_9b_lora_sft": "Qwen3.5-9B LoRA-SFT",
    "qwen35_9b_lora_sft_blind_box": "Qwen3.5-9B SFT 盲盒 AI（未知牌风）",
    "qwen35_9b_lora_rs": "Qwen3.5-9B LoRA-RS",
    "qwen35_9b_lora_rl": "Qwen3.5-9B LoRA-RL",
    "qwen35_9b_lora_rl_v2": "Qwen3.5-9B LoRA-RL v2",
    "qwen35_9b_lora_rl_blind_box": "Qwen3.5-9B 盲盒陪玩 AI（未知牌风）",
    "qwen35_9b_lora_rl_situational": "Qwen3.5-9B 局势变速 AI",
    "qwen35_9b_lora_rl_tempo_clearer": "Qwen3.5-9B 节奏清牌流 AI",
    "qwen35_9b_lora_rl_mixed_bluffer": "Qwen3.5-9B 真假混打流 AI",
    "qwen35_9b_lora_rl_adaptive_hunter": "Qwen3.5-9B 鹰眼反制流 AI",
    "qwen35_9b_lora_rl_balanced_companion": "Qwen3.5-9B 均衡陪玩流 AI",
}

DEFAULT_HUMAN_LOG_PATH = Path("outputs/human_games/human_games.jsonl")
DEFAULT_MULTIPLAYER_LOG_PATH = Path("outputs/multiplayer_games/multiplayer_games.jsonl")
REPO_ROOT = Path(__file__).resolve().parents[3]


def agent_label(name: str) -> str:
    return AGENT_LABELS.get(name, name)


class _HumanPlayer(BaseAgent):
    def __init__(self) -> None:
        super().__init__("human_player", "human")

    def select_action(self, obs):
        raise RuntimeError("The human player must choose an action in the UI.")


def resolve_available_ai_choices(config: dict[str, Any] | None) -> list[str]:
    """Return deduplicated AI agent specs enabled by the given UI model config."""
    cfg = dict(config or {})
    is_v6_ui = cfg.get("method_version") == "adaptive_v6"
    choices: list[str] = list(RULE_CHOICES)
    if cfg.get("classifier_weights"):
        choices.append("small_classifier")
    if cfg.get("base_model") and cfg.get("enable_zero_shot", True):
        choices.append("qwen35_9b_zero_shot")
    if cfg.get("sft_adapter"):
        choices.append("qwen35_9b_lora_sft")
        if is_v6_ui:
            choices.append("qwen35_9b_lora_sft_blind_box")
    if cfg.get("rs_adapter"):
        choices.append("qwen35_9b_lora_rs")
    if cfg.get("rl_adapter"):
        choices.append("qwen35_9b_lora_rl")
        if is_v6_ui:
            choices.extend(
                k for k in V6_PERSONA_SPEC_MAP if k.startswith("qwen35_9b_lora_rl")
            )
    if cfg.get("rl_v2_adapter"):
        choices.append("qwen35_9b_lora_rl_v2")
    # Preserve order while ensuring zero duplicates.
    return list(dict.fromkeys(choices))


def resolve_default_ai_seats(config: dict[str, Any] | None) -> tuple[str, str, str]:
    """Return the default 3 AI specs for seats 1..3."""
    cfg = dict(config or {})
    is_v6_ui = cfg.get("method_version") == "adaptive_v6"
    ai_choices = resolve_available_ai_choices(cfg)
    if is_v6_ui and "qwen35_9b_lora_rl_blind_box" in ai_choices:
        return (
            "qwen35_9b_lora_rl_blind_box",
            "qwen35_9b_lora_rl_blind_box",
            "qwen35_9b_lora_rl_blind_box",
        )
    s1 = (
        "qwen35_9b_lora_rl"
        if "qwen35_9b_lora_rl" in ai_choices
        else (
            "qwen35_9b_lora_sft"
            if "qwen35_9b_lora_sft" in ai_choices
            else "honest_conservative"
        )
    )
    s2 = (
        "qwen35_9b_lora_rl_v2"
        if "qwen35_9b_lora_rl_v2" in ai_choices
        else (
            "qwen35_9b_lora_sft"
            if "qwen35_9b_lora_rl" in ai_choices and "qwen35_9b_lora_sft" in ai_choices
            else (
                "qwen35_9b_lora_rs"
                if "qwen35_9b_lora_rs" in ai_choices
                else "aggressive_bluffer"
            )
        )
    )
    s3 = (
        "qwen35_9b_lora_sft"
        if (
            "qwen35_9b_lora_rl" in ai_choices
            and "qwen35_9b_lora_rl_v2" in ai_choices
            and "qwen35_9b_lora_sft" in ai_choices
        )
        else "card_counter"
    )
    return (s1, s2, s3)


def resolve_default_temperature(config: dict[str, Any] | None) -> float:
    """Return the default clamped sampling temperature in [0.2, 0.9] step 0.05."""
    cfg = dict(config or {})
    is_v6_ui = cfg.get("method_version") == "adaptive_v6"
    default_temp = float(
        cfg.get("sampling", {}).get(
            "temperature",
            V6_DEFAULT_SAMPLING_TEMPERATURE if is_v6_ui else 0.55,
        )
    )
    return min(0.9, max(0.2, round(default_temp / 0.05) * 0.05))


def resolve_ai_preset(preset_name: str, ai_choices: Sequence[str]) -> tuple[str, str, str]:
    """Resolve one of the 4 canonical AI table presets into 3 AI seat specs."""
    available = set(ai_choices)
    if preset_name == "blindbox":
        if "qwen35_9b_lora_rl_blind_box" in available:
            return (
                "qwen35_9b_lora_rl_blind_box",
                "qwen35_9b_lora_rl_blind_box",
                "qwen35_9b_lora_rl_blind_box",
            )
        if "qwen35_9b_lora_sft_blind_box" in available:
            return (
                "qwen35_9b_lora_sft_blind_box",
                "qwen35_9b_lora_sft_blind_box",
                "qwen35_9b_lora_sft_blind_box",
            )
        if "qwen35_9b_lora_rl" in available:
            return ("qwen35_9b_lora_rl", "qwen35_9b_lora_rl", "qwen35_9b_lora_rl")
        return ("card_counter", "aggressive_bluffer", "chameleon_adaptive")
    if preset_name == "mixed":
        if "qwen35_9b_lora_rl" in available:
            return (
                "qwen35_9b_lora_rl",
                "qwen35_9b_lora_sft" if "qwen35_9b_lora_sft" in available else "chameleon_adaptive",
                "card_counter",
            )
        return (
            "qwen35_9b_lora_sft" if "qwen35_9b_lora_sft" in available else "card_counter",
            "qwen35_9b_lora_rs" if "qwen35_9b_lora_rs" in available else "chameleon_adaptive",
            "card_counter",
        )
    if preset_name == "hard":
        if "qwen35_9b_lora_rl" in available:
            s2 = "qwen35_9b_lora_rl_v2" if "qwen35_9b_lora_rl_v2" in available else "qwen35_9b_lora_rl"
            s3 = "qwen35_9b_lora_sft" if "qwen35_9b_lora_sft" in available else "qwen35_9b_lora_rl"
            return ("qwen35_9b_lora_rl", s2, s3)
        if "qwen35_9b_lora_sft" in available and "qwen35_9b_lora_rs" in available:
            return ("qwen35_9b_lora_sft", "qwen35_9b_lora_rs", "qwen35_9b_lora_sft")
        return ("card_counter", "chameleon_adaptive", "paranoid_hunter")
    if preset_name == "rule":
        return ("card_counter", "aggressive_bluffer", "chameleon_adaptive")
    raise ValueError(f"Unsupported preset name: {preset_name!r}")


def assign_blind_box_personas_to_agents(
    agents: list[BaseAgent],
    environment_seed: int,
) -> list[str | None]:
    """Deterministically assign pairwise-distinct initial blind-box personas to blind_box seats."""
    assigned_by_seat: list[str | None] = [None] * len(agents)
    blind_box_indices = [
        idx
        for idx, ag in enumerate(agents)
        if getattr(getattr(ag, "persona_scheduler", None), "mode", None) == "blind_box"
    ]
    if blind_box_indices:
        from liars_agent.training.v6_personas import assign_distinct_blind_box_personas

        assigned = assign_distinct_blind_box_personas(len(blind_box_indices), environment_seed)
        for seat_idx, pid in zip(blind_box_indices, assigned):
            sched = getattr(agents[seat_idx], "persona_scheduler")
            agents[seat_idx].persona_scheduler = replace(
                sched,
                initial_persona_id=pid,
                seed=environment_seed + seat_idx,
            )
            assigned_by_seat[seat_idx] = pid
    return assigned_by_seat


def extract_v6_persona_chains(replay: Any) -> dict[int, list[tuple[int, str]]]:
    """Extract per-seat (round_id, persona_id) switch chains from a completed replay."""
    if replay is None:
        return {}
    from liars_agent.training.v6_personas import parse_persona_from_style_tag

    steps = replay.get("steps", []) if isinstance(replay, dict) else getattr(replay, "steps", [])
    by_seat: dict[int, list[tuple[int, str]]] = {}
    for step in steps:
        if isinstance(step, dict):
            dec = step.get("decision_record") or {}
            actor_seat = int(step["actor_seat"])
            round_id = int(step["round_id"])
        else:
            dec = getattr(step, "decision_record", None) or {}
            actor_seat = int(step.actor_seat)
            round_id = int(step.round_id)
        pid = parse_persona_from_style_tag(dec.get("estimated_opponent_style"))
        if pid is None:
            continue
        hist = by_seat.setdefault(actor_seat, [])
        if not hist or hist[-1][1] != pid:
            hist.append((round_id, pid))
    return by_seat


def build_agent_by_spec(spec: str, seed: int = 42) -> BaseAgent:
    """Build agents that need no model credentials or training checkpoint."""
    if spec == "human":
        return _HumanPlayer()
    if spec in MODEL_MODES:
        raise ValueError("A model configuration is required for a language-model player.")
    if spec == "small_classifier":
        raise ValueError("Trained classifier weights are required.")
    return create_rule_agent(spec, name=spec, seed=seed)


def configured_agent_factory(
    config: dict[str, Any],
    *,
    prewarm: bool = False,
    budget_limit_override: float | None = None,
    session_budget_usd: float | None = None,
    backend_override: Any = None,
) -> AgentFactory:
    """Share a model service while keeping each player's game state separate."""
    method_version = require_supported_contract(config, "UI model config")
    sampling = config.get("sampling", {})
    if sampling.get("fallback_strategy", "card_counter_safe") != "card_counter_safe":
        raise ValueError("The supported model fallback is card_counter_safe.")

    backend_kind = str(config.get("backend", "tinker")).strip().lower()
    is_hf_local = backend_kind == "hf_local" or (
        backend_override is not None
        and getattr(backend_override, "backend_kind", "tinker") == "hf_local"
    )
    if backend_kind not in ("tinker", "hf_local"):
        raise ValueError(f"Unsupported UI model backend: {backend_kind!r}")

    if budget_limit_override is not None:
        if (
            not isinstance(budget_limit_override, (int, float))
            or isinstance(budget_limit_override, bool)
            or not math.isfinite(float(budget_limit_override))
            or float(budget_limit_override) <= 0.0
            or float(budget_limit_override) > 5000.0
        ):
            raise ValueError("budget_limit_override must be finite and in (0, 5000].")

    if session_budget_usd is not None:
        if (
            not isinstance(session_budget_usd, (int, float))
            or isinstance(session_budget_usd, bool)
            or not math.isfinite(float(session_budget_usd))
            or float(session_budget_usd) <= 0.0
        ):
            raise ValueError("session_budget_usd must be finite and > 0.")

    raw_cfg_limit = config.get("budget_limit_usd")
    effective_budget_limit = raw_cfg_limit
    if budget_limit_override is not None:
        if isinstance(raw_cfg_limit, (int, float)) and not isinstance(raw_cfg_limit, bool) and math.isfinite(float(raw_cfg_limit)) and float(raw_cfg_limit) > 0:
            effective_budget_limit = min(float(raw_cfg_limit), float(budget_limit_override))
        else:
            effective_budget_limit = float(budget_limit_override)

    backend = backend_override
    backend_lock = threading.Lock()
    session_budget_lock = threading.RLock()
    session_baseline_spent: float | None = None

    def _capture_session_baseline(active_backend: Any) -> None:
        nonlocal session_baseline_spent
        if session_budget_usd is None:
            return
        with session_budget_lock:
            if session_baseline_spent is not None:
                return
            ledger = getattr(active_backend, "ledger", None)
            if ledger is not None and hasattr(ledger, "snapshot"):
                snap = ledger.snapshot()
                session_baseline_spent = float(snap.get("estimated_cost_usd", 0.0)) + float(
                    snap.get("reserved_unknown_usd", 0.0)
                )

    def _resolve_hf_adapter_id() -> str | None:
        direct = config.get("hf_repo_id")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        for key in ("rl_adapter", "rl_v2_adapter", "sft_adapter", "rs_adapter"):
            val = config.get(key)
            if not val:
                continue
            if isinstance(val, dict):
                cand = val.get("hf_repo_id") or val.get("local_adapter_dir")
                if isinstance(cand, str) and cand.strip():
                    return cand.strip()
                continue
            p = Path(val)
            if p.is_dir():
                if (p / "adapter_metadata.json").exists():
                    meta_file = p / "adapter_metadata.json"
                else:
                    meta_file = p / "contract_metadata.json"
                if meta_file.exists():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    cand = meta.get("hf_repo_id") or meta.get("local_adapter_dir")
                    if isinstance(cand, str) and cand.strip():
                        return cand.strip()
                if (p / "adapter_config.json").exists():
                    return str(p)
            elif p.exists():
                meta = json.loads(p.read_text(encoding="utf-8"))
                cand = meta.get("hf_repo_id") or meta.get("local_adapter_dir")
                if isinstance(cand, str) and cand.strip():
                    return cand.strip()
        return None

    def _get_backend():
        nonlocal backend
        with backend_lock:
            if backend is None:
                if is_hf_local:
                    from liars_agent.training.hf_local_backend import HFLocalBackend

                    backend = HFLocalBackend(
                        base_model=config["base_model"],
                        adapter_id=_resolve_hf_adapter_id(),
                        merge_adapter=bool(config.get("merge_adapter", True)),
                        torch_dtype=str(config.get("torch_dtype", "bfloat16")),
                        device_map=config.get("device_map"),
                    )
                else:
                    from liars_agent.training.tinker_backend import TinkerBackend

                    if effective_budget_limit is None:
                        raise KeyError("budget_limit_usd")
                    backend = TinkerBackend(
                        base_model=config["base_model"],
                        budget_path=config["budget_path"],
                        budget_limit_usd=effective_budget_limit,
                    )
                    _capture_session_baseline(backend)
            return backend

    def is_backend_initialized() -> bool:
        with backend_lock:
            return backend is not None

    def check_session_budget() -> None:
        if session_budget_usd is None:
            return
        with backend_lock:
            active_backend = backend
        if active_backend is None:
            return
        ledger = getattr(active_backend, "ledger", None)
        if ledger is None or not hasattr(ledger, "snapshot"):
            return
        with session_budget_lock:
            if session_baseline_spent is None:
                _capture_session_baseline(active_backend)
            snap = ledger.snapshot()
            spent = float(snap.get("estimated_cost_usd", 0.0))
            reserved = float(snap.get("reserved_unknown_usd", 0.0))
            delta = max(0.0, (spent + reserved) - float(session_baseline_spent or 0.0))
            if delta >= float(session_budget_usd):
                from liars_agent.training.tinker_backend import BudgetExceededError

                raise BudgetExceededError(
                    f"Session incremental LLM spend (${delta:.4f}) reached "
                    f"session budget limit (${float(session_budget_usd):.2f})."
                )

    prewarm_started = False
    prewarm_lock = threading.Lock()

    def start_prewarm() -> threading.Thread | None:
        nonlocal prewarm_started
        if is_hf_local or backend_override is not None or not config.get("base_model"):
            return None
        with prewarm_lock:
            if prewarm_started:
                return None
            prewarm_started = True
        # Construct TinkerBackend and pre-import lazy dependencies on the caller
        # thread before spawning the worker thread so prewarming cannot deadlock
        # with Gradio/FastAPI on Python module import locks (e.g. pydantic.v1).
        try:
            warm_backend = _get_backend()
        except Exception:
            with prewarm_lock:
                prewarm_started = False
            return None
        try:
            from transformers import AutoTokenizer  # noqa: F401
        except Exception:
            pass
        for mod_name in (
            "tinker.lib.retry_handler",
            "tinker.lib.public_interfaces.sampling_client",
            "tinker.resources.service",
            "tinker.resources.sampling",
            "tinker.resources.futures",
        ):
            try:
                importlib.import_module(mod_name)
            except Exception:
                pass

        def _warm() -> None:
            try:
                _ = warm_backend.tokenizer
                warm_backend.preflight()
                for key in ("rl_adapter", "rl_v2_adapter", "sft_adapter", "rs_adapter"):
                    path_val = config.get(key)
                    if path_val and Path(path_val).exists():
                        meta = json.loads(Path(path_val).read_text(encoding="utf-8"))
                        sp = meta.get("sampler_path")
                        if isinstance(sp, str) and sp.startswith("tinker://"):
                            warm_backend.sampling_client(sp)
            except Exception:
                pass

        thread = threading.Thread(target=_warm, daemon=True)
        thread.start()
        return thread

    def factory(spec: str, seed: int) -> BaseAgent:
        if spec == "small_classifier":
            return SmallClassifierBot.load_weights(
                config["classifier_weights"], method_version=method_version
            )
        if spec not in MODEL_MODES:
            return build_agent_by_spec(spec, seed)
        if spec == "qwen35_9b_zero_shot" and not config.get("enable_zero_shot", True):
            raise ValueError("Zero-shot mode is disabled in this UI configuration.")
        from liars_agent.agents.llm_agent import LLMAgent

        active_backend = _get_backend()
        adapter = None
        if spec.startswith("qwen35_9b_lora_sft"):
            adapter = config["sft_adapter"]
        elif spec.endswith("lora_rs"):
            adapter = config["rs_adapter"]
        elif spec.endswith("lora_rl_v2"):
            adapter = config["rl_v2_adapter"]
        elif spec.startswith("qwen35_9b_lora_rl"):
            adapter = config["rl_adapter"]
        scheduler = None
        if method_version == "adaptive_v6":
            from liars_agent.training.v6_personas import (
                DEFAULT_V6_PERSONA_ID,
                SituationPersonaScheduler,
            )

            if spec in V6_PERSONA_SPEC_MAP:
                sched_mode, fixed_pid = V6_PERSONA_SPEC_MAP[spec]
                scheduler = SituationPersonaScheduler(
                    mode=sched_mode,
                    initial_persona_id=fixed_pid or DEFAULT_V6_PERSONA_ID,
                    seed=seed,
                )
            elif spec == "qwen35_9b_lora_rl":
                scheduler = SituationPersonaScheduler(mode="blind_box", seed=seed)
        return LLMAgent(
            name=spec,
            mode=MODEL_MODES[spec],
            model_version=config["base_model"],
            backend=active_backend,
            adapter_path=adapter,
            seed=seed,
            temperature=sampling.get(
                "temperature",
                V6_DEFAULT_SAMPLING_TEMPERATURE if method_version == "adaptive_v6" else 0.2,
            ),
            top_p=sampling.get("top_p", 0.9),
            max_new_tokens=sampling.get("max_new_tokens", 256),
            method_version=method_version,
            shortcut_single_legal_action=True,
            persona_scheduler=scheduler,
        )

    setattr(factory, "start_prewarm", start_prewarm)
    setattr(factory, "check_session_budget", check_session_budget)
    setattr(factory, "is_backend_initialized", is_backend_initialized)
    if prewarm:
        start_prewarm()
    return factory


def append_game_log(log_path: str | Path, record: dict[str, Any]) -> Path:
    """Append one completed UI game record to a JSONL file with an exclusive file lock + fsync."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return path


def parse_auth_credentials(raw: str | None) -> list[tuple[str, str]] | None:
    """Parse `user:pass` (or comma-separated `u1:p1,u2:p2`) for basic/session auth."""
    if raw is None or not raw.strip():
        return None
    pairs: list[tuple[str, str]] = []
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("Invalid --auth format; expected `username:password`.")
        user, password = item.split(":", 1)
        if not user.strip() or not password:
            raise ValueError("Auth username and password must both be non-empty.")
        pairs.append((user.strip(), password))
    if not pairs:
        raise ValueError("No valid `username:password` credentials found.")
    return pairs


def validate_multiplayer_log_path(
    log_path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse writing multiplayer demo logs into frozen holdout/archive directories."""
    raw = str(log_path).strip()
    if not raw:
        raise ValueError("log_path must be a non-empty file path.")
    path = Path(raw)
    root = (repo_root or REPO_ROOT).resolve()
    resolved = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()

    # Check both resolved path under repo_root and explicit relative segments.
    results_dir = (root / "results").resolve()
    try:
        resolved.relative_to(results_dir)
        raise ValueError(
            f"Refusing to write multiplayer logs inside frozen results archive: {resolved}"
        )
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise

    outputs_runs_dir = (root / "outputs" / "runs").resolve()
    try:
        rel_runs = resolved.relative_to(outputs_runs_dir)
        if len(rel_runs.parts) >= 2 and rel_runs.parts[1] == "human_eval":
            raise ValueError(
                f"Refusing to write multiplayer logs inside frozen run human_eval directory: {resolved}"
            )
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise

    parts = path.parts
    if parts and parts[0] == "results":
        raise ValueError(f"Refusing to write multiplayer logs inside results/: {path}")
    for idx in range(len(parts) - 2):
        if parts[idx] == "outputs" and parts[idx + 1] == "runs":
            if idx + 3 < len(parts) and parts[idx + 3] == "human_eval":
                raise ValueError(
                    f"Refusing to write multiplayer logs inside outputs/runs/*/human_eval/: {path}"
                )
    return path
