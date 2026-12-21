"""Gradio human games and post-game decision replay workbench."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import random
import secrets
import threading
from typing import Any
from uuid import uuid4

from liars_agent.agents.base import BaseAgent, describe_action, public_opponent_profile
from liars_agent.engine.replay import GameReplayBundle, verify_replay_determinism
from liars_agent.engine.state import LiarsBarEngine
from liars_agent.engine.types import (
    AgentDecisionRecord,
    CandidateAction,
    are_cards_truthful,
    sort_cards,
)
from liars_agent.evaluation.metrics import compute_behavioral_profile
from liars_agent.ui.common import (
    AGENT_LABELS,
    DEFAULT_HUMAN_LOG_PATH,
    MODEL_MODES,
    RULE_CHOICES,
    V6_PERSONA_SPEC_MAP,
    AgentFactory,
    _HumanPlayer,
    agent_label as _agent_label,
    append_game_log,
    assign_blind_box_personas_to_agents,
    build_agent_by_spec,
    configured_agent_factory,
    extract_v6_persona_chains,
    parse_auth_credentials,
    resolve_ai_preset,
    resolve_available_ai_choices,
    resolve_default_ai_seats,
    resolve_default_temperature,
)
from liars_agent.ui.presentation import (
    HAND_WIDGET_HTML_TEMPLATE,
    HAND_WIDGET_JS,
    LANG_CHOICES,
    agent_label_i18n,
    build_hand_widget_payload,
    build_ui_launch_kwargs,
    normalize_lang,
    persona_display_name,
    render_hero_html,
    render_lineup_strip_html,
    render_logs_html,
    render_persona_reveal_html,
    render_replay_board_html,
    render_replay_markdown,
    render_rules_guide_html,
    render_table_html,
    ui_text,
)


def load_human_game_logs(log_path: str | Path | None) -> list[dict[str, Any]]:
    if not log_path:
        return []
    path = Path(log_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            text = line.strip()
            if not text:
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError:
                continue
    return records


def summarize_human_game_logs(log_path: str | Path | None, lang: str = "zh") -> str:
    """Render a compact Markdown summary of saved human games."""
    en = normalize_lang(lang) == "en"
    if not log_path:
        return "Local game log saving is disabled." if en else "未启用本地对局日志保存。"
    path = Path(log_path)
    records = load_human_game_logs(path)
    human_records = [r for r in records if r.get("human_seat") is not None]
    if not human_records:
        if en:
            return (
                f"📁 Log path: `{path}`\n\n"
                "No completed human games yet. Finished games are automatically saved with full replays."
            )
        return (
            f"📁 日志路径：`{path}`\n\n"
            "尚无已完成的真人对局记录。每局结束后会自动保存完整回放与战绩。"
        )
    total = len(human_records)
    wins = sum(1 for r in human_records if r.get("human_won"))
    win_rate = wins / total * 100.0
    seat_stats: dict[int, list[int]] = {}
    for rec in human_records:
        seat = int(rec["human_seat"])
        seat_stats.setdefault(seat, [0, 0])
        seat_stats[seat][1] += 1
        if rec.get("human_won"):
            seat_stats[seat][0] += 1
    seat_summary = " / ".join(
        f"Seat {s}: {w}/{n}" for s, (w, n) in sorted(seat_stats.items())
    )
    recent_lines = []
    for rec in human_records[-5:][::-1]:
        seat = rec.get("human_seat")
        won = ("🏆 Win" if rec.get("human_won") else "💀 Loss") if en else ("🏆 胜" if rec.get("human_won") else "💀 负")
        names = rec.get("seat_agent_names", [])
        opponents = ", ".join(
            f"S{i}:{agent_label_i18n(n, lang)}" for i, n in enumerate(names) if i != seat
        )
        ts = str(rec.get("saved_at", ""))[:19].replace("T", " ")
        if en:
            recent_lines.append(
                f"- `{ts}` | **{won}** (You=Seat {seat}, {rec.get('total_rounds', '?')} rounds) | Opponents: {opponents}"
            )
        else:
            recent_lines.append(
                f"- `{ts}` | **{won}** (你=Seat {seat}, {rec.get('total_rounds', '?')} 小局) | 对手：{opponents}"
            )
    if en:
        return (
            f"📁 Log path: `{path}` (**{len(records)}** saved games, **{total}** human games)\n\n"
            f"- **Human Win Rate**: **{wins} / {total} ({win_rate:.1f}%)** (4-player random baseline 25.0%)\n"
            f"- **By Seat**: {seat_summary}\n\n"
            "**Recent 5 Human Games:**\n" + "\n".join(recent_lines)
        )
    return (
        f"📁 日志路径：`{path}`（已保存 **{len(records)}** 局，其中真人局 **{total}** 局）\n\n"
        f"- **真人胜率**：**{wins} / {total} ({win_rate:.1f}%)**（四人随机基准 25.0%）\n"
        f"- **各座位战绩**：{seat_summary}\n\n"
        "**最近 5 局真人记录：**\n" + "\n".join(recent_lines)
    )


class InteractiveSessionManager:
    """One browser session's game, human seat, card selection state, and completed replay."""

    def __init__(
        self,
        agent_factory: AgentFactory = build_agent_by_spec,
        log_path: str | Path | None = None,
    ) -> None:
        self.agent_factory = agent_factory
        self.log_path = Path(log_path) if log_path is not None else None
        self.engine: LiarsBarEngine | None = None
        self.agents: list[BaseAgent] = []
        self.human_seat: int | None = 0
        self.latest_replay: GameReplayBundle | None = None
        self.ai_error: str | None = None
        self.debug_seed_enabled = False
        self.last_saved_game_id: str | None = None
        self.last_log_error: str | None = None
        # UI interaction state stored inside the single session gr.State
        self._lock = threading.RLock()
        self.selected_card_indices: list[int] = []
        self.paused_by_step_limit: bool = False
        self.paused_steps_advanced: int = 0
        self.is_ai_streaming: bool = False
        self.ui_lang: str = "zh"

    def start_game(
        self,
        seat0_spec: str = "human",
        seat1_spec: str = "honest_conservative",
        seat2_spec: str = "aggressive_bluffer",
        seat3_spec: str = "card_counter",
        game_seed: int | None = None,
        *,
        auto_advance: bool = True,
        include_belief: bool = True,
        temperature_override: float | None = None,
    ) -> dict[str, Any]:
        """Create an unpredictable game by default; an explicit seed is debugging only."""
        with self._lock:
            specs = [seat0_spec, seat1_spec, seat2_spec, seat3_spec]
            human_seats = [idx for idx, spec in enumerate(specs) if spec == "human"]
            if len(human_seats) > 1:
                raise ValueError("At most one seat can be controlled by a human.")
            self.debug_seed_enabled = game_seed is not None
            environment_seed = secrets.randbits(128) if game_seed is None else game_seed
            agents = [
                self.agent_factory(spec, secrets.randbits(64) if game_seed is None else game_seed + idx)
                for idx, spec in enumerate(specs)
            ]
            assign_blind_box_personas_to_agents(agents, environment_seed)
            for agent in agents:
                if hasattr(agent, "include_belief_in_select"):
                    agent.include_belief_in_select = bool(include_belief)
                if temperature_override is not None and hasattr(agent, "temperature"):
                    agent.temperature = float(temperature_override)
            self.engine = LiarsBarEngine(game_id=f"ui_{uuid4().hex}", game_seed=environment_seed)
            self.human_seat = human_seats[0] if human_seats else None
            self.agents = agents
            self.latest_replay = None
            self.ai_error = None
            self.last_log_error = None
            self.selected_card_indices = []
            self.paused_by_step_limit = False
            self.paused_steps_advanced = 0
            if auto_advance:
                self._advance_ai_turns_until_human_or_end()
            return self.get_current_view()

    def _persist_completed_game_if_needed(self) -> None:
        if self.log_path is None or self.engine is None or self.latest_replay is None:
            return
        if self.last_saved_game_id == self.engine.game_id:
            return
        try:
            profiles_info = self.get_session_profiles()
            record = {
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "game_id": self.engine.game_id,
                "human_seat": self.human_seat,
                "seat_agent_names": list(self.latest_replay.seat_agent_names),
                "winner_seat": self.engine.winner_seat,
                "human_won": (
                    self.engine.winner_seat == self.human_seat
                    if self.human_seat is not None
                    else None
                ),
                "total_rounds": self.latest_replay.total_rounds,
                "total_steps": self.latest_replay.total_steps,
                "debug_seed_enabled": self.debug_seed_enabled,
                "trajectory_hash": profiles_info.get("trajectory_hash"),
                "replay_deterministic_verified": profiles_info.get("replay_deterministic_verified"),
                "profiles": profiles_info.get("profiles", {}),
                "replay": self.latest_replay.to_dict(),
            }
            append_game_log(self.log_path, record)
            self.last_saved_game_id = self.engine.game_id
            self.last_log_error = None
        except Exception as exc:
            self.last_log_error = f"{type(exc).__name__}: {exc}"

    def needs_ai_turn(self) -> bool:
        with self._lock:
            if self.engine is None or self.engine.is_game_over() or self.ai_error:
                return False
            turn = self.engine.current_turn_seat
            return self.human_seat is None or turn != self.human_seat

    def _finalize_if_over(self) -> None:
        if self.engine is not None and self.engine.is_game_over():
            if self.latest_replay is None:
                self.latest_replay = GameReplayBundle.from_engine(
                    self.engine, seat_agent_names=[a.name for a in self.agents]
                )
            self._persist_completed_game_if_needed()

    def step_one_ai_turn(self, *, include_belief: bool | None = None) -> bool:
        """Advance exactly one AI decision step so the UI can stream updates turn-by-turn."""
        with self._lock:
            assert self.engine is not None
            self.ai_error = None
            self.paused_by_step_limit = False
            self.paused_steps_advanced = 0
            self.selected_card_indices = []
            if self.engine.is_game_over():
                self._finalize_if_over()
                return False
            turn = self.engine.current_turn_seat
            if self.human_seat is not None and turn == self.human_seat:
                return False
            agent = self.agents[turn]
            if include_belief is not None and hasattr(agent, "include_belief_in_select"):
                agent.include_belief_in_select = bool(include_belief)
            obs = self.engine.get_observation(turn)
            try:
                act, rec = agent.select_action(obs)
            except Exception as exc:
                # Retain the exact pending turn and every completed step for retry.
                self.ai_error = f"Seat {turn}: {type(exc).__name__}: {exc}"
                return False
            self.engine.step(act, rec)
            self._finalize_if_over()
            return self.needs_ai_turn()

    def _advance_ai_turns_until_human_or_end(self) -> None:
        assert self.engine is not None
        self.ai_error = None
        while self.needs_ai_turn():
            if not self.step_one_ai_turn():
                break
        self._finalize_if_over()

    def resume_ai_turns(self) -> dict[str, Any]:
        with self._lock:
            if self.engine is None or self.engine.is_game_over():
                raise ValueError("Game is not active.")
            if self.human_seat is not None and self.engine.current_turn_seat == self.human_seat:
                raise ValueError("It is the human player's turn.")
            self.paused_by_step_limit = False
            self.paused_steps_advanced = 0
            self.selected_card_indices = []
            self._advance_ai_turns_until_human_or_end()
            return self.get_current_view()

    def submit_human_action(self, action_id: str, *, auto_advance: bool = True) -> dict[str, Any]:
        with self._lock:
            if self.engine is None or self.engine.is_game_over():
                raise ValueError("Game is not active.")
            if self.human_seat is None or self.engine.current_turn_seat != self.human_seat:
                raise ValueError("It is not the human player's turn.")
            obs = self.engine.get_observation(self.human_seat)
            action = next((action for action in obs.legal_actions if action.action_id == action_id), None)
            if action is None:
                raise ValueError("Action is not legal in the current state.")
            self.selected_card_indices = []
            self.paused_by_step_limit = False
            self.paused_steps_advanced = 0
            self.engine.step(
                action,
                decision_record=AgentDecisionRecord(
                    rationale=describe_action(obs, action),
                    rationale_source="action_description",
                    belief_source="not_requested",
                    opponent_profile=public_opponent_profile(obs),
                ),
            )
            if auto_advance:
                self._advance_ai_turns_until_human_or_end()
            else:
                self._finalize_if_over()
            return self.get_current_view()

    def is_human_turn(self) -> bool:
        with self._lock:
            return (
                self.engine is not None
                and not self.engine.is_game_over()
                and self.human_seat is not None
                and self.engine.current_turn_seat == self.human_seat
                and not self.ai_error
                and not self.paused_by_step_limit
            )

    def toggle_card_selection(self, index: int) -> list[int]:
        """Toggle one hand card slot (0-based) for play selection (max 3 cards)."""
        with self._lock:
            if self.is_ai_streaming or not self.is_human_turn():
                return list(self.selected_card_indices)
            assert self.engine is not None and self.human_seat is not None
            obs = self.engine.get_observation(self.human_seat)
            if not any(a.action_type == "PLAY" for a in obs.legal_actions):
                self.selected_card_indices = []
                return []
            hand_len = len(obs.own_hand)
            self.selected_card_indices = sorted(
                i for i in set(self.selected_card_indices) if 0 <= i < hand_len
            )
            idx = int(index)
            if idx < 0 or idx >= hand_len:
                return list(self.selected_card_indices)
            if idx in self.selected_card_indices:
                self.selected_card_indices.remove(idx)
            elif len(self.selected_card_indices) < 3:
                self.selected_card_indices.append(idx)
                self.selected_card_indices.sort()
            return list(self.selected_card_indices)

    def clear_card_selection(self) -> list[int]:
        with self._lock:
            self.selected_card_indices = []
            return []

    def resolve_selected_play_action(self) -> CandidateAction | None:
        """Map currently selected hand indices to the unique legal PLAY CandidateAction."""
        with self._lock:
            if not self.is_human_turn() or not self.selected_card_indices:
                return None
            assert self.engine is not None and self.human_seat is not None
            obs = self.engine.get_observation(self.human_seat)
            hand = obs.own_hand
            valid = sorted(i for i in set(self.selected_card_indices) if 0 <= i < len(hand))
            if not (1 <= len(valid) <= 3):
                return None
            picked = sort_cards([hand[i] for i in valid])
            return next(
                (a for a in obs.legal_actions if a.action_type == "PLAY" and a.cards == picked),
                None,
            )

    def get_challenge_action(self) -> CandidateAction | None:
        """Return the legal CHALLENGE CandidateAction if human can challenge right now."""
        with self._lock:
            if not self.is_human_turn():
                return None
            assert self.engine is not None and self.human_seat is not None
            obs = self.engine.get_observation(self.human_seat)
            return next((a for a in obs.legal_actions if a.action_type == "CHALLENGE"), None)

    def get_current_view(self) -> dict[str, Any]:
        with self._lock:
            if self.engine is None:
                return {"status": "idle"}
            # The human always sees their own seat, including after elimination.
            obs_seat = self.human_seat if self.human_seat is not None else 0
            obs = self.engine.get_observation(obs_seat)
            if self.ai_error:
                status = "paused_ai"
            elif self.engine.is_game_over():
                status = "finished"
            elif self.paused_by_step_limit:
                status = "paused_step_limit"
            else:
                status = "active"
            return {
                "status": status,
                "game_id": self.engine.game_id,
                "debug_seed_enabled": self.debug_seed_enabled,
                "ai_error": self.ai_error,
                "is_game_over": self.engine.is_game_over(),
                "winner_seat": self.engine.winner_seat,
                "human_seat": self.human_seat,
                "seat_agents": [a.name for a in self.agents],
                "current_turn_seat": self.engine.current_turn_seat,
                "observation": obs.to_dict(),
                "total_logged_steps": len(self.engine.step_truth_logs),
            }

    def human_action_choices(self, lang: str = "zh") -> list[tuple[str, str]]:
        with self._lock:
            if (
                self.engine is None
                or self.engine.is_game_over()
                or self.human_seat is None
                or self.engine.current_turn_seat != self.human_seat
            ):
                return []
            en = normalize_lang(lang) == "en"
            obs = self.engine.get_observation(self.human_seat)
            actions = obs.legal_actions
            only_challenge = len(actions) == 1 and actions[0].action_type == "CHALLENGE"
            choices: list[tuple[str, str]] = []
            for action in actions:
                if action.action_type == "CHALLENGE":
                    if obs.last_claim is not None:
                        if en:
                            prefix = "⚠️ Forced Challenge" if only_challenge else "🎯 Challenge"
                            label = (
                                f"{prefix} (Seat {obs.last_claim.claimer_seat} claimed "
                                f"{obs.last_claim.claimed_count}× {obs.last_claim.claimed_rank})"
                            )
                        else:
                            prefix = "⚠️ 强制质疑" if only_challenge else "🎯 质疑上家"
                            label = (
                                f"{prefix}（Seat {obs.last_claim.claimer_seat} 声称 "
                                f"{obs.last_claim.claimed_count} 张 {obs.last_claim.claimed_rank}）"
                            )
                    else:
                        label = "Challenge" if en else "质疑上家"
                else:
                    truthful = are_cards_truthful(action.cards, obs.target_rank)
                    if en:
                        tag = "Truthful" if truthful else "Bluff"
                        label = f"Play {len(action.cards)}: {' / '.join(action.cards)} ({tag})"
                    else:
                        tag = "全真" if truthful else "诈唬"
                        label = f"出 {len(action.cards)} 张：{' / '.join(action.cards)}（{tag}）"
                choices.append((label, action.action_id))
            return choices

    def inspect_replay_step(self, step_index: int) -> dict[str, Any]:
        """Private cards and decision-time observations become visible at game end."""
        with self._lock:
            if self.engine is None:
                return {"status": "idle"}
            if not self.engine.is_game_over():
                return {
                    "status": "对局结束后开放完整决策复盘。",
                    "current_view": self.get_current_view(),
                }
            if not self.engine.step_truth_logs:
                return {"error": "No steps recorded yet."}
            idx = max(0, min(len(self.engine.step_truth_logs) - 1, int(step_index)))
            step = self.engine.step_truth_logs[idx]
            return {
                "step_index": idx,
                "total_steps": len(self.engine.step_truth_logs),
                "round_id": step.round_id,
                "step_id": step.step_id,
                "actor_seat": step.actor_seat,
                "actor_agent": self.agents[step.actor_seat].name,
                "action_description": step.decision_record.get("rationale", ""),
                "description_source": step.decision_record.get("rationale_source", "unknown"),
                "decision_time_visible": step.observation,
                "agent_decision_and_belief": {
                    "chosen_action": step.chosen_action,
                    **step.decision_record,
                },
                "post_hoc_ground_truth": {
                    "all_players_true_hands": {
                        str(seat): cards for seat, cards in step.ground_truth_hands.items()
                    },
                    "all_players_fatal_chambers": {
                        str(seat): slot for seat, slot in step.ground_truth_fatal_chambers.items()
                    },
                    "pending_claim_actual_cards": step.pending_claim_actual_cards,
                    "pending_claim_was_bluff": step.pending_claim_was_bluff,
                    "round_resolution": step.round_resolution,
                },
            }

    def get_session_profiles(self) -> dict[str, Any]:
        with self._lock:
            if self.latest_replay is None:
                return {}
            replay = self.latest_replay.to_dict()
            return {
                "replay_deterministic_verified": verify_replay_determinism(self.latest_replay),
                "trajectory_hash": self.latest_replay.compute_trajectory_hash(),
                "profiles": {
                    name: compute_behavioral_profile([replay], name)
                    for name in sorted(set(self.latest_replay.seat_agent_names))
                },
            }


def summarize_replay_personas(replay: GameReplayBundle | None, lang: str = "zh") -> str:
    """Summarize each seat's initial persona and mid-game persona switches after game completion."""
    if replay is None:
        return ""
    en = normalize_lang(lang) == "en"
    by_seat = extract_v6_persona_chains(replay)
    if not by_seat:
        return ""
    header = (
        "**🎭 Post-Game Blind-Box Persona Reveal (Hidden During Play):**"
        if en
        else "**🎭 终局盲盒牌风揭晓（对局中严格隐藏）：**"
    )
    lines = [header]
    for seat in sorted(by_seat):
        chain = by_seat[seat]
        first_r, first_pid = chain[0]
        if en:
            parts = [f"Start(R{first_r}) **{persona_display_name(first_pid, 'en')}** (`{first_pid}`)"]
            for sw_r, sw_pid in chain[1:]:
                parts.append(f"R{sw_r} switch → **{persona_display_name(sw_pid, 'en')}** (`{sw_pid}`)")
            lines.append(
                f"- **Seat {seat}** ({agent_label_i18n(replay.seat_agent_names[seat], 'en')}): " + " | ".join(parts)
            )
        else:
            parts = [f"开局(R{first_r}) **{persona_display_name(first_pid, 'zh')}**(`{first_pid}`)"]
            for sw_r, sw_pid in chain[1:]:
                parts.append(f"R{sw_r} 变脸 → **{persona_display_name(sw_pid, 'zh')}**(`{sw_pid}`)")
            lines.append(
                f"- **Seat {seat}**（{_agent_label(replay.seat_agent_names[seat])}）：" + " ｜ ".join(parts)
            )
    return "\n".join(lines)


def _extract_model_ids(config: dict[str, Any]) -> tuple[str | None, str | None]:
    base_model = config.get("base_model")
    adapter_id = config.get("hf_repo_id")
    if not adapter_id:
        rl_adapter = config.get("rl_adapter")
        if isinstance(rl_adapter, dict):
            adapter_id = rl_adapter.get("hf_repo_id")
        elif isinstance(rl_adapter, (str, Path)) and Path(rl_adapter).is_file():
            try:
                meta = json.loads(Path(rl_adapter).read_text(encoding="utf-8"))
                adapter_id = meta.get("hf_repo_id")
            except Exception:
                pass
    return (
        str(base_model) if isinstance(base_model, str) and base_model.strip() else None,
        str(adapter_id) if isinstance(adapter_id, str) and adapter_id.strip() else None,
    )


def create_ui(
    model_config: dict[str, Any] | None = None,
    log_path: str | Path | None = None,
    *,
    prewarm: bool = False,
    backend_override: Any = None,
    max_ai_steps_per_click: int | None = None,
    demo_banner_md: str | None = None,
    is_hf_demo: bool = False,
):
    """Construct the UI without starting a server (also used by UI tests)."""
    import gradio as gr

    if max_ai_steps_per_click is not None and (
        isinstance(max_ai_steps_per_click, bool) or int(max_ai_steps_per_click) < 1
    ):
        raise ValueError("max_ai_steps_per_click must be a positive integer or None.")

    config = dict(model_config or {})
    agent_factory = (
        configured_agent_factory(config, prewarm=False, backend_override=backend_override)
        if config
        else build_agent_by_spec
    )
    ai_choices = resolve_available_ai_choices(config)
    default_s1, default_s2, default_s3 = resolve_default_ai_seats(config)
    default_temp = resolve_default_temperature(config)
    base_model_id, adapter_repo_id = _extract_model_ids(config)

    has_sft = "qwen35_9b_lora_sft" in ai_choices
    has_rlv2 = "qwen35_9b_lora_rl_v2" in ai_choices
    has_v6_fixed_trio = all(
        spec in ai_choices
        for spec in (
            "qwen35_9b_lora_rl_tempo_clearer",
            "qwen35_9b_lora_rl_mixed_bluffer",
            "qwen35_9b_lora_rl_adaptive_hunter",
        )
    )

    def _seat_choices_for_lang(lang: str) -> list[tuple[str, str]]:
        t = ui_text(lang)
        return [(t["seat_human_choice"], "human")] + [(agent_label_i18n(c, lang), c) for c in ai_choices]

    def _preset_labels_for_lang(lang: str) -> tuple[str, str, str, str]:
        t = ui_text(lang)
        mixed_lbl = t["preset_mixed_sft"] if has_sft else t["preset_mixed_nosft"]
        if has_rlv2 or has_sft:
            hard_lbl = t["preset_hard_multi"]
        elif has_v6_fixed_trio:
            hard_lbl = t["preset_hard_trio"]
        else:
            hard_lbl = t["preset_hard_3rl"]
        return (t["preset_blindbox"], hard_lbl, mixed_lbl, t["preset_rule"])

    def _preset_specs(preset_key: str) -> tuple[str, str, str, str]:
        if preset_key == "hard" and not (has_rlv2 or has_sft) and has_v6_fixed_trio:
            return (
                "human",
                "qwen35_9b_lora_rl_tempo_clearer",
                "qwen35_9b_lora_rl_mixed_bluffer",
                "qwen35_9b_lora_rl_adaptive_hunter",
            )
        return ("human", *resolve_ai_preset(preset_key, ai_choices))

    def _detect_active_preset(specs: tuple[str, str, str, str]) -> str | None:
        for key in ("blindbox", "hard", "mixed", "rule"):
            if specs == _preset_specs(key):
                return key
        return None

    def _build_status_text(session: InteractiveSessionManager, eff_lang: str, finished: bool, effective_step_pause: bool) -> str:
        en = eff_lang == "en"
        parts = []
        if session.ai_error:
            parts.append(
                f"⚠️ AI turn paused: {session.ai_error}. Completed steps preserved — click '🔄 Continue AI Turns'."
                if en
                else f"⚠️ AI 回合暂停：{session.ai_error}。已完成步骤保留，可点击「🔄 继续 AI 回合」。"
            )
        elif effective_step_pause:
            parts.append(
                f"⏸️ Advanced {session.paused_steps_advanced} AI step(s); click '🔄 Continue AI Turns' to resume."
                if en
                else f"⏸️ 本次已推进 {session.paused_steps_advanced} 步 AI 回合，点击「🔄 继续 AI 回合」继续。"
            )
        if session.last_log_error:
            parts.append(
                f"⚠️ Failed to save log: {session.last_log_error}"
                if en
                else f"⚠️ 日志写入失败：{session.last_log_error}"
            )
        elif finished and session.log_path is not None:
            parts.append(
                f"💾 Replay auto-saved to `{session.log_path}`."
                if en
                else f"💾 本局回放已自动保存至 `{session.log_path}`。"
            )
        return "\n\n".join(parts)

    init_lang = "zh"
    init_t = ui_text(init_lang)
    init_seat_choices = _seat_choices_for_lang(init_lang)
    init_p_bb, init_p_hard, init_p_mixed, init_p_rule = _preset_labels_for_lang(init_lang)
    init_specs = ("human", default_s1, default_s2, default_s3)
    init_active_preset = _detect_active_preset(init_specs)

    with gr.Blocks(title="骗子酒馆 AI · Liar's Bar AI") as demo:
        # Single gr.State (required by test_ui_sessions.py)
        session_state = gr.State(None)

        # Clean Minimal Topbar + Language Switch
        with gr.Row(equal_height=False):
            with gr.Column(scale=6, min_width=320):
                if demo_banner_md is not None:
                    hero_html = gr.Markdown(demo_banner_md)
                else:
                    hero_html = gr.HTML(
                        value=render_hero_html(
                            init_lang,
                            base_model_id=base_model_id,
                            adapter_repo_id=adapter_repo_id,
                            is_hf_demo=is_hf_demo,
                            has_log=log_path is not None,
                        ),
                        apply_default_css=False,
                    )
            with gr.Column(scale=1, min_width=155):
                lang_radio = gr.Radio(
                    choices=LANG_CHOICES,
                    value=init_lang,
                    show_label=False,
                    container=False,
                    elem_classes=["lb-lang-toggle"],
                )

        # Clean Preset Row + Primary Start Button
        with gr.Row(elem_classes=["lb-preset-bar"]):
            preset_blindbox_btn = gr.Button(
                init_p_bb,
                size="sm",
                variant="primary" if init_active_preset == "blindbox" else "secondary",
                elem_classes=["lb-preset-btn"],
            )
            preset_hard_btn = gr.Button(
                init_p_hard,
                size="sm",
                variant="primary" if init_active_preset == "hard" else "secondary",
                elem_classes=["lb-preset-btn"],
            )
            preset_mixed_btn = gr.Button(
                init_p_mixed,
                size="sm",
                variant="primary" if init_active_preset == "mixed" else "secondary",
                elem_classes=["lb-preset-btn"],
            )
            preset_rule_btn = gr.Button(
                init_p_rule,
                size="sm",
                variant="primary" if init_active_preset == "rule" else "secondary",
                elem_classes=["lb-preset-btn"],
            )
            start_btn = gr.Button(
                init_t["start_btn"],
                variant="primary",
                elem_classes=["lb-start-btn"],
            )

        lineup_strip_html = gr.HTML(
            value=render_lineup_strip_html(
                init_specs, init_lang, randomize_seats=False, temperature=default_temp
            ),
            apply_default_css=False,
        )

        # Collapsible Custom Seats & Rules Drawers
        with gr.Accordion(init_t["setup_accordion"], open=False) as setup_accordion:
            with gr.Row():
                s0 = gr.Dropdown(init_seat_choices, value="human", label="Seat 0")
                s1 = gr.Dropdown(init_seat_choices, value=default_s1, label="Seat 1")
                s2 = gr.Dropdown(init_seat_choices, value=default_s2, label="Seat 2")
                s3 = gr.Dropdown(init_seat_choices, value=default_s3, label="Seat 3")
            with gr.Row():
                temp_slider = gr.Slider(
                    0.2, 0.9, value=default_temp, step=0.05, label=init_t["temp_label"]
                )
                random_seat_cb = gr.Checkbox(value=False, label=init_t["random_seat_label"])
            with gr.Accordion(init_t["research_accordion"], open=False) as research_accordion:
                with gr.Row():
                    research_belief_head_cb = gr.Checkbox(
                        value=False,
                        label=init_t["belief_head_label"],
                    )
                    debug_seed = gr.Checkbox(value=False, label=init_t["debug_seed_label"])
                    seed_in = gr.Number(
                        value=2026,
                        label=init_t["seed_label"],
                        precision=0,
                        interactive=False,
                    )

        with gr.Accordion(init_t["guide_accordion"], open=False) as guide_accordion:
            guide_html = gr.HTML(
                value=render_rules_guide_html(init_lang, is_hf_demo=is_hf_demo),
                apply_default_css=False,
            )

        # Modern Multiplayer-WebUI-Style Game Board (Banner, Flash, 4 Seats, Pending Claim)
        table_html = gr.HTML(
            value=render_table_html({"status": "idle"}, init_lang),
            apply_default_css=False,
        )

        # Zero-Lag Pure Client-Side Hand Console (0ms card selection, server call only on Play/Challenge!)
        hand_widget = gr.HTML(
            value=build_hand_widget_payload({"status": "idle"}, init_lang),
            html_template=HAND_WIDGET_HTML_TEMPLATE,
            js_on_load=HAND_WIDGET_JS,
            apply_default_css=False,
        )

        # Contextual Resume / Play Again Controls (only visible when needed)
        with gr.Row():
            resume_btn = gr.Button(
                init_t["resume_btn"],
                variant="primary",
                interactive=False,
                visible=False,
                elem_classes=["lb-resume-btn"],
            )
            rematch_btn = gr.Button(
                init_t["play_again_btn"],
                variant="primary",
                interactive=False,
                visible=False,
                elem_classes=["lb-rematch-btn"],
            )

        ai_status = gr.Markdown()

        # 2-Column Public Round Logs (below hand console, matching multiplayer WebUI flow)
        logs_html = gr.HTML(value="", apply_default_css=False)

        # Collapsed Legacy Action List (preserves submit_action API & accessibility)
        with gr.Accordion(init_t["legacy_accordion"], open=False) as legacy_accordion:
            action_in = gr.Radio([], label=init_t["legacy_radio_label"], interactive=False)
            action_btn = gr.Button(init_t["legacy_submit_btn"], variant="primary", interactive=False)

        # Post-Game Visual Replay & Blind-Box Persona Reveal (auto-opens on game over)
        with gr.Accordion(init_t["replay_accordion"], open=False) as replay_accordion:
            persona_reveal_html = gr.HTML(value="", apply_default_css=False)
            with gr.Row():
                replay_first_btn = gr.Button(init_t["replay_first"], size="sm", interactive=False, scale=1)
                replay_prev_btn = gr.Button(init_t["replay_prev"], size="sm", interactive=False, scale=1)
                step_slider = gr.Slider(
                    0, 1, value=0, step=1, interactive=False, label=init_t["replay_slider_label"], scale=5
                )
                replay_next_btn = gr.Button(init_t["replay_next"], size="sm", interactive=False, scale=1)
                replay_last_btn = gr.Button(init_t["replay_last"], size="sm", interactive=False, scale=1)
                inspect_btn = gr.Button(init_t["replay_inspect_btn"], size="sm", interactive=False, scale=1)
            replay_board_html = gr.HTML(
                value=render_replay_board_html({}, init_lang),
                apply_default_css=False,
            )
            replay_md = gr.Markdown(f"*{init_t['err_replay_locked']}*")
            with gr.Accordion(init_t["replay_raw_accordion"], open=False) as replay_raw_accordion:
                replay_out = gr.JSON(label=init_t["replay_json_label"])
                profile_out = gr.JSON(label=init_t["profile_json_label"])

        with gr.Accordion(
            init_t["log_accordion"], open=True, visible=log_path is not None
        ) as log_accordion:
            log_summary_md = gr.Markdown(value=summarize_human_game_logs(log_path, init_lang))

        with gr.Accordion(init_t["raw_obs_accordion"], open=False) as raw_obs_accordion:
            state_out = gr.JSON(label=init_t["raw_obs_label"])

        def render(
            session: InteractiveSessionManager,
            *,
            reset_replay: bool = False,
            paused_by_step_limit: bool | None = None,
            steps_advanced: int | None = None,
            lang: str | None = None,
        ):
            eff_lang = normalize_lang(lang if lang is not None else session.ui_lang)
            session.ui_lang = eff_lang
            t = ui_text(eff_lang)

            if paused_by_step_limit is not None:
                session.paused_by_step_limit = bool(paused_by_step_limit)
            if steps_advanced is not None:
                session.paused_steps_advanced = int(steps_advanced)

            view = session.get_current_view()
            choices = session.human_action_choices(eff_lang)
            finished = session.engine is not None and session.engine.is_game_over()
            total_steps = len(session.engine.step_truth_logs) if session.engine else 0
            effective_step_pause = bool(
                session.paused_by_step_limit and not session.ai_error and not finished
            )
            if effective_step_pause:
                view = dict(view, status="paused_step_limit")

            status_text = _build_status_text(session, eff_lang, finished, effective_step_pause)

            # Avoid heavy JSON serialization and disk log re-reads on every mid-game tick.
            if finished:
                first_replay = session.inspect_replay_step(0)
                persona_reveal_md = summarize_replay_personas(session.latest_replay, eff_lang)
                persona_reveal_upd = render_persona_reveal_html(session.latest_replay, eff_lang)
                replay_board_upd = render_replay_board_html(first_replay, eff_lang)
                slider_upd = gr.Slider(
                    minimum=0,
                    maximum=max(1, total_steps - 1),
                    value=0,
                    interactive=True,
                    label=t["replay_slider_label"],
                )
                inspect_upd = gr.Button(value=t["replay_inspect_btn"], interactive=True)
                nav_first_upd = gr.Button(value=t["replay_first"], interactive=True)
                nav_prev_upd = gr.Button(value=t["replay_prev"], interactive=True)
                nav_next_upd = gr.Button(value=t["replay_next"], interactive=True)
                nav_last_upd = gr.Button(value=t["replay_last"], interactive=True)
                replay_acc_upd = gr.Accordion(open=True, label=t["replay_accordion"])
                base_replay_md = render_replay_markdown(first_replay, eff_lang)
                replay_md_upd = (
                    f"{persona_reveal_md}\n\n---\n\n{base_replay_md}"
                    if persona_reveal_md
                    else base_replay_md
                )
                replay_out_upd = first_replay
                profile_upd = session.get_session_profiles()
                log_summary_upd = summarize_human_game_logs(log_path, eff_lang)
                state_upd = view
            elif reset_replay:
                persona_reveal_upd = ""
                replay_board_upd = render_replay_board_html({}, eff_lang)
                slider_upd = gr.Slider(
                    minimum=0,
                    maximum=1,
                    value=0,
                    interactive=False,
                    label=t["replay_slider_label"],
                )
                inspect_upd = gr.Button(value=t["replay_inspect_btn"], interactive=False)
                nav_first_upd = gr.Button(value=t["replay_first"], interactive=False)
                nav_prev_upd = gr.Button(value=t["replay_prev"], interactive=False)
                nav_next_upd = gr.Button(value=t["replay_next"], interactive=False)
                nav_last_upd = gr.Button(value=t["replay_last"], interactive=False)
                replay_acc_upd = gr.Accordion(open=False, label=t["replay_accordion"])
                replay_md_upd = f"*{t['err_replay_locked']}*"
                replay_out_upd = None
                profile_upd = {}
                log_summary_upd = gr.skip()
                state_upd = None
            else:
                persona_reveal_upd = gr.skip()
                replay_board_upd = gr.skip()
                slider_upd = gr.skip()
                inspect_upd = gr.skip()
                nav_first_upd = gr.skip()
                nav_prev_upd = gr.skip()
                nav_next_upd = gr.skip()
                nav_last_upd = gr.skip()
                replay_acc_upd = gr.skip()
                replay_md_upd = gr.skip()
                replay_out_upd = gr.skip()
                profile_upd = gr.skip()
                log_summary_upd = gr.skip()
                state_upd = gr.skip()

            need_resume = bool(session.ai_error or effective_step_pause)

            return (
                # Indices 0..12 strictly preserved for existing unit tests!
                session,
                render_table_html(view, eff_lang),
                state_upd,
                gr.Radio(
                    choices=choices,
                    value=choices[0][1] if choices else None,
                    interactive=bool(choices),
                    label=t["legacy_radio_label"],
                ),
                gr.Button(value=t["legacy_submit_btn"], interactive=bool(choices)),
                gr.Button(value=t["resume_btn"], interactive=need_resume, visible=need_resume),
                status_text,
                slider_upd,
                inspect_upd,
                replay_md_upd,
                replay_out_upd,
                profile_upd,
                log_summary_upd,
                # Indices 13..22: zero-lag hand widget, logs, rematch, visual replay
                build_hand_widget_payload(view, eff_lang),
                render_logs_html(view, eff_lang),
                gr.Button(value=t["play_again_btn"], interactive=finished, visible=finished),
                persona_reveal_upd,
                replay_board_upd,
                replay_acc_upd,
                nav_first_upd,
                nav_prev_upd,
                nav_next_upd,
                nav_last_upd,
            )

        def _stream_ai_turns(session: InteractiveSessionManager, enable_belief_head: bool):
            steps_taken = 0
            step_cap = int(max_ai_steps_per_click) if max_ai_steps_per_click is not None else None
            session.is_ai_streaming = True
            try:
                while session.needs_ai_turn():
                    session.step_one_ai_turn(include_belief=bool(enable_belief_head))
                    steps_taken += 1
                    hit_cap = bool(
                        step_cap is not None and steps_taken >= step_cap and session.needs_ai_turn()
                    )
                    yield render(
                        session,
                        paused_by_step_limit=hit_cap,
                        steps_advanced=steps_taken if hit_cap else 0,
                        lang=session.ui_lang,
                    )
                    if hit_cap:
                        return
            finally:
                session.is_ai_streaming = False

        def on_start(
            a0,
            a1,
            a2,
            a3,
            enable_belief_head,
            temp_val,
            randomize_seats,
            use_debug_seed,
            seed,
            lang="zh",
        ):
            eff_lang = normalize_lang(lang)
            specs = [a0, a1, a2, a3]
            seed_int = int(seed or 0) if use_debug_seed else None
            if randomize_seats:
                rng = random.Random(seed_int) if seed_int is not None else random.SystemRandom()
                rng.shuffle(specs)
            session = InteractiveSessionManager(agent_factory, log_path=log_path)
            session.ui_lang = eff_lang
            try:
                session.start_game(
                    specs[0],
                    specs[1],
                    specs[2],
                    specs[3],
                    seed_int,
                    auto_advance=False,
                    include_belief=bool(enable_belief_head),
                    temperature_override=float(temp_val),
                )
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            yield render(session, reset_replay=True, paused_by_step_limit=False, steps_advanced=0, lang=eff_lang)
            yield from _stream_ai_turns(session, bool(enable_belief_head))

        def on_action(session, action_id, enable_belief_head, lang="zh"):
            eff_lang = normalize_lang(lang if session is None else (lang or session.ui_lang))
            t = ui_text(eff_lang)
            if session is None:
                raise gr.Error(t["err_start_first"])
            session.ui_lang = eff_lang
            try:
                session.submit_human_action(action_id, auto_advance=False)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            yield render(session, paused_by_step_limit=False, steps_advanced=0, lang=eff_lang)
            yield from _stream_ai_turns(session, bool(enable_belief_head))

        def on_hand_widget_action(session, enable_belief_head, lang, evt):
            eff_lang = normalize_lang(lang if session is None else (lang or session.ui_lang))
            t = ui_text(eff_lang)
            if session is None:
                raise gr.Error(t["err_start_first"])
            raw_data = getattr(evt, "_data", None)
            action_id = raw_data.get("action_id") if isinstance(raw_data, dict) else None
            if not action_id:
                raise gr.Error(t["err_no_cards_selected"])
            session.ui_lang = eff_lang
            try:
                session.submit_human_action(str(action_id), auto_advance=False)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            yield render(session, paused_by_step_limit=False, steps_advanced=0, lang=eff_lang)
            yield from _stream_ai_turns(session, bool(enable_belief_head))

        # Bind runtime EventData annotation explicitly (required under `from __future__ import annotations`)
        on_hand_widget_action.__annotations__["evt"] = gr.EventData

        def on_resume(session, enable_belief_head, lang="zh"):
            eff_lang = normalize_lang(lang if session is None else (lang or session.ui_lang))
            t = ui_text(eff_lang)
            if session is None:
                raise gr.Error(t["err_start_first"])
            if session.engine is None or session.engine.is_game_over():
                raise gr.Error(t["err_not_active"])
            if session.human_seat is not None and session.engine.current_turn_seat == session.human_seat:
                raise gr.Error(t["err_human_turn"])
            session.ui_lang = eff_lang
            session.ai_error = None
            session.paused_by_step_limit = False
            session.paused_steps_advanced = 0
            yield render(session, paused_by_step_limit=False, steps_advanced=0, lang=eff_lang)
            yield from _stream_ai_turns(session, bool(enable_belief_head))

        def on_inspect(session, index, lang="zh"):
            eff_lang = normalize_lang(lang if session is None else (lang or session.ui_lang))
            data = session.inspect_replay_step(int(index)) if session else {"status": "idle"}
            persona_reveal_md = (
                summarize_replay_personas(session.latest_replay, eff_lang)
                if session and session.latest_replay
                else ""
            )
            md = render_replay_markdown(data, eff_lang)
            if persona_reveal_md:
                md = f"{persona_reveal_md}\n\n---\n\n{md}"
            board_html = render_replay_board_html(data, eff_lang)
            return md, data, board_html

        def _make_step_nav_handler(mode: str):
            def _nav(session: InteractiveSessionManager | None, cur_idx, lang: str = "zh"):
                if session is None or session.engine is None or not session.engine.is_game_over():
                    return gr.skip(), gr.skip(), gr.skip(), gr.skip()
                total = len(session.engine.step_truth_logs)
                if total <= 0:
                    return gr.skip(), gr.skip(), gr.skip(), gr.skip()
                cur = int(cur_idx or 0)
                if mode == "first":
                    nxt = 0
                elif mode == "prev":
                    nxt = max(0, cur - 1)
                elif mode == "next":
                    nxt = min(total - 1, cur + 1)
                else:
                    nxt = total - 1
                md, data, board_html = on_inspect(session, nxt, lang)
                return nxt, md, data, board_html

            return _nav

        def _preset_handler(preset_key: str):
            def _apply(temp_val, randomize_seats, lang="zh"):
                eff_lang = normalize_lang(lang)
                specs = _preset_specs(preset_key)
                p_bb, p_hard, p_mixed, p_rule = _preset_labels_for_lang(eff_lang)
                strip = render_lineup_strip_html(
                    specs, eff_lang, randomize_seats=bool(randomize_seats), temperature=float(temp_val)
                )
                return (
                    specs[0],
                    specs[1],
                    specs[2],
                    specs[3],
                    strip,
                    gr.Button(value=p_bb, variant="primary" if preset_key == "blindbox" else "secondary"),
                    gr.Button(value=p_hard, variant="primary" if preset_key == "hard" else "secondary"),
                    gr.Button(value=p_mixed, variant="primary" if preset_key == "mixed" else "secondary"),
                    gr.Button(value=p_rule, variant="primary" if preset_key == "rule" else "secondary"),
                )

            return _apply

        def on_lineup_manual_change(a0, a1, a2, a3, temp_val, randomize_seats, lang="zh"):
            eff_lang = normalize_lang(lang)
            specs = (a0, a1, a2, a3)
            active = _detect_active_preset(specs)
            p_bb, p_hard, p_mixed, p_rule = _preset_labels_for_lang(eff_lang)
            strip = render_lineup_strip_html(
                specs, eff_lang, randomize_seats=bool(randomize_seats), temperature=float(temp_val)
            )
            return (
                strip,
                gr.Button(value=p_bb, variant="primary" if active == "blindbox" else "secondary"),
                gr.Button(value=p_hard, variant="primary" if active == "hard" else "secondary"),
                gr.Button(value=p_mixed, variant="primary" if active == "mixed" else "secondary"),
                gr.Button(value=p_rule, variant="primary" if active == "rule" else "secondary"),
            )

        def on_lang_change(
            lang,
            session,
            a0,
            a1,
            a2,
            a3,
            temp_val,
            randomize_seats,
            cur_step_idx,
        ):
            eff_lang = normalize_lang(lang)
            t = ui_text(eff_lang)
            seat_choices = _seat_choices_for_lang(eff_lang)
            valid_vals = {v for _, v in seat_choices}
            specs = (
                a0 if a0 in valid_vals else "human",
                a1 if a1 in valid_vals else default_s1,
                a2 if a2 in valid_vals else default_s2,
                a3 if a3 in valid_vals else default_s3,
            )
            active_preset = _detect_active_preset(specs)
            p_bb, p_hard, p_mixed, p_rule = _preset_labels_for_lang(eff_lang)

            hero_upd = (
                gr.skip()
                if demo_banner_md is not None
                else render_hero_html(
                    eff_lang,
                    base_model_id=base_model_id,
                    adapter_repo_id=adapter_repo_id,
                    is_hf_demo=is_hf_demo,
                    has_log=log_path is not None,
                )
            )
            guide_html_upd = render_rules_guide_html(eff_lang, is_hf_demo=is_hf_demo)
            lineup_upd = render_lineup_strip_html(
                specs, eff_lang, randomize_seats=bool(randomize_seats), temperature=float(temp_val)
            )

            if session is not None:
                session.ui_lang = eff_lang
                view = session.get_current_view()
                choices = session.human_action_choices(eff_lang)
                finished = session.engine is not None and session.engine.is_game_over()
                effective_step_pause = bool(
                    session.paused_by_step_limit and not session.ai_error and not finished
                )
                if effective_step_pause:
                    view = dict(view, status="paused_step_limit")
                need_resume = bool(session.ai_error or effective_step_pause)
                table_upd = render_table_html(view, eff_lang)
                hand_upd = build_hand_widget_payload(view, eff_lang)
                logs_upd = render_logs_html(view, eff_lang)
                radio_upd = gr.Radio(
                    choices=choices,
                    value=choices[0][1] if choices else None,
                    interactive=bool(choices),
                    label=t["legacy_radio_label"],
                )
                legacy_btn_upd = gr.Button(value=t["legacy_submit_btn"], interactive=bool(choices))
                resume_upd = gr.Button(
                    value=t["resume_btn"], interactive=need_resume, visible=need_resume
                )
                rematch_upd = gr.Button(
                    value=t["play_again_btn"], interactive=finished, visible=finished
                )
                ai_status_upd = _build_status_text(session, eff_lang, finished, effective_step_pause)
                if finished:
                    idx = int(cur_step_idx or 0)
                    r_md, _, r_board = on_inspect(session, idx, eff_lang)
                    p_rev_upd = render_persona_reveal_html(session.latest_replay, eff_lang)
                else:
                    r_md = f"*{t['err_replay_locked']}*"
                    r_board = render_replay_board_html({}, eff_lang)
                    p_rev_upd = ""
            else:
                view = {"status": "idle"}
                table_upd = render_table_html(view, eff_lang)
                hand_upd = build_hand_widget_payload(view, eff_lang)
                logs_upd = ""
                radio_upd = gr.Radio(
                    choices=[], value=None, interactive=False, label=t["legacy_radio_label"]
                )
                legacy_btn_upd = gr.Button(value=t["legacy_submit_btn"], interactive=False)
                resume_upd = gr.Button(value=t["resume_btn"], interactive=False, visible=False)
                rematch_upd = gr.Button(value=t["play_again_btn"], interactive=False, visible=False)
                ai_status_upd = ""
                r_md = f"*{t['err_replay_locked']}*"
                r_board = render_replay_board_html({}, eff_lang)
                p_rev_upd = ""

            finished_flag = bool(
                session is not None and session.engine is not None and session.engine.is_game_over()
            )
            return (
                hero_upd,                                                                         # 0
                gr.Button(value=p_bb, variant="primary" if active_preset == "blindbox" else "secondary"),  # 1
                gr.Button(value=p_hard, variant="primary" if active_preset == "hard" else "secondary"),    # 2
                gr.Button(value=p_mixed, variant="primary" if active_preset == "mixed" else "secondary"),  # 3
                gr.Button(value=p_rule, variant="primary" if active_preset == "rule" else "secondary"),    # 4
                gr.Button(value=t["start_btn"]),                                                  # 5
                lineup_upd,                                                                       # 6
                gr.Accordion(label=t["setup_accordion"]),                                         # 7
                gr.Dropdown(choices=seat_choices, value=specs[0], label="Seat 0"),                # 8
                gr.Dropdown(choices=seat_choices, value=specs[1], label="Seat 1"),                # 9
                gr.Dropdown(choices=seat_choices, value=specs[2], label="Seat 2"),                # 10
                gr.Dropdown(choices=seat_choices, value=specs[3], label="Seat 3"),                # 11
                gr.Slider(label=t["temp_label"]),                                                 # 12
                gr.Checkbox(label=t["random_seat_label"]),                                        # 13
                gr.Accordion(label=t["research_accordion"]),                                      # 14
                gr.Checkbox(label=t["belief_head_label"]),                                        # 15
                gr.Checkbox(label=t["debug_seed_label"]),                                         # 16
                gr.Number(label=t["seed_label"]),                                                 # 17
                gr.Accordion(label=t["guide_accordion"]),                                         # 18
                guide_html_upd,                                                                   # 19
                table_upd,                                                                        # 20
                hand_upd,                                                                         # 21
                resume_upd,                                                                       # 22
                rematch_upd,                                                                      # 23
                ai_status_upd,                                                                    # 24
                logs_upd,                                                                         # 25
                gr.Accordion(label=t["legacy_accordion"]),                                        # 26
                radio_upd,                                                                        # 27
                legacy_btn_upd,                                                                   # 28
                gr.Accordion(label=t["replay_accordion"]),                                        # 29
                p_rev_upd,                                                                        # 30
                gr.Button(value=t["replay_first"], interactive=finished_flag),                    # 31
                gr.Button(value=t["replay_prev"], interactive=finished_flag),                     # 32
                gr.Slider(label=t["replay_slider_label"]),                                        # 33
                gr.Button(value=t["replay_next"], interactive=finished_flag),                     # 34
                gr.Button(value=t["replay_last"], interactive=finished_flag),                     # 35
                gr.Button(value=t["replay_inspect_btn"], interactive=finished_flag),              # 36
                r_board,                                                                          # 37
                r_md,                                                                             # 38
                gr.Accordion(label=t["replay_raw_accordion"]),                                    # 39
                gr.Accordion(label=t["log_accordion"]),                                           # 40
                summarize_human_game_logs(log_path, eff_lang),                                    # 41
                gr.Accordion(label=t["raw_obs_accordion"]),                                       # 42
            )

        # Output tuple preserving exact historical indices [0..12]
        outputs = [
            session_state,        # 0
            table_html,           # 1
            state_out,            # 2
            action_in,            # 3
            action_btn,           # 4
            resume_btn,           # 5
            ai_status,            # 6
            step_slider,          # 7
            inspect_btn,          # 8
            replay_md,            # 9
            replay_out,           # 10
            profile_out,          # 11
            log_summary_md,       # 12
            hand_widget,          # 13
            logs_html,            # 14
            rematch_btn,          # 15
            persona_reveal_html,  # 16
            replay_board_html,    # 17
            replay_accordion,     # 18
            replay_first_btn,     # 19
            replay_prev_btn,      # 20
            replay_next_btn,      # 21
            replay_last_btn,      # 22
        ]

        start_inputs = [
            s0,
            s1,
            s2,
            s3,
            research_belief_head_cb,
            temp_slider,
            random_seat_cb,
            debug_seed,
            seed_in,
            lang_radio,
        ]

        # Canonical public API endpoints (strictly unique)
        start_btn.click(on_start, start_inputs, outputs, api_name="start_game")
        action_btn.click(
            on_action,
            [session_state, action_in, research_belief_head_cb, lang_radio],
            outputs,
            api_name="submit_action",
        )
        resume_btn.click(
            on_resume,
            [session_state, research_belief_head_cb, lang_radio],
            outputs,
            api_name="resume_ai",
        )
        inspect_btn.click(
            on_inspect,
            [session_state, step_slider, lang_radio],
            [replay_md, replay_out, replay_board_html],
            api_name="inspect_replay",
        )

        # Zero-lag client-side hand widget submit event (fires ONLY on Play / Challenge!)
        hand_widget.hand_action(
            on_hand_widget_action,
            [session_state, research_belief_head_cb, lang_radio],
            outputs,
            api_name=False,
        )
        rematch_btn.click(on_start, start_inputs, outputs, api_name=False)

        # Replay navigation controls
        step_slider.release(
            on_inspect,
            [session_state, step_slider, lang_radio],
            [replay_md, replay_out, replay_board_html],
            api_name=False,
        )
        for nav_btn, mode in (
            (replay_first_btn, "first"),
            (replay_prev_btn, "prev"),
            (replay_next_btn, "next"),
            (replay_last_btn, "last"),
        ):
            nav_btn.click(
                _make_step_nav_handler(mode),
                [session_state, step_slider, lang_radio],
                [step_slider, replay_md, replay_out, replay_board_html],
                queue=False,
                api_name=False,
            )

        # Presets & manual seat lineup feedback
        preset_outputs = [
            s0,
            s1,
            s2,
            s3,
            lineup_strip_html,
            preset_blindbox_btn,
            preset_hard_btn,
            preset_mixed_btn,
            preset_rule_btn,
        ]
        preset_inputs = [temp_slider, random_seat_cb, lang_radio]
        preset_blindbox_btn.click(
            _preset_handler("blindbox"), preset_inputs, preset_outputs, queue=False, api_name=False
        )
        preset_hard_btn.click(
            _preset_handler("hard"), preset_inputs, preset_outputs, queue=False, api_name=False
        )
        preset_mixed_btn.click(
            _preset_handler("mixed"), preset_inputs, preset_outputs, queue=False, api_name=False
        )
        preset_rule_btn.click(
            _preset_handler("rule"), preset_inputs, preset_outputs, queue=False, api_name=False
        )

        lineup_inputs = [s0, s1, s2, s3, temp_slider, random_seat_cb, lang_radio]
        lineup_outputs = [
            lineup_strip_html,
            preset_blindbox_btn,
            preset_hard_btn,
            preset_mixed_btn,
            preset_rule_btn,
        ]
        for ctrl in (s0, s1, s2, s3, temp_slider, random_seat_cb):
            ctrl.input(
                on_lineup_manual_change, lineup_inputs, lineup_outputs, queue=False, api_name=False
            )

        debug_seed.change(
            lambda enabled: gr.Number(interactive=enabled),
            debug_seed,
            seed_in,
            queue=False,
            api_name=False,
        )

        # Full ZH / EN bilingual switch
        lang_radio.change(
            on_lang_change,
            [lang_radio, session_state, s0, s1, s2, s3, temp_slider, random_seat_cb, step_slider],
            [
                hero_html,
                preset_blindbox_btn,
                preset_hard_btn,
                preset_mixed_btn,
                preset_rule_btn,
                start_btn,
                lineup_strip_html,
                setup_accordion,
                s0,
                s1,
                s2,
                s3,
                temp_slider,
                random_seat_cb,
                research_accordion,
                research_belief_head_cb,
                debug_seed,
                seed_in,
                guide_accordion,
                guide_html,
                table_html,
                hand_widget,
                resume_btn,
                rematch_btn,
                ai_status,
                logs_html,
                legacy_accordion,
                action_in,
                action_btn,
                replay_accordion,
                persona_reveal_html,
                replay_first_btn,
                replay_prev_btn,
                step_slider,
                replay_next_btn,
                replay_last_btn,
                inspect_btn,
                replay_board_html,
                replay_md,
                replay_raw_accordion,
                log_accordion,
                log_summary_md,
                raw_obs_accordion,
            ],
            queue=False,
            api_name=False,
        )

    if prewarm and hasattr(agent_factory, "start_prewarm"):
        agent_factory.start_prewarm()
    return demo


def launch_ui(
    host: str = "127.0.0.1",
    port: int = 7860,
    model_config: dict[str, Any] | None = None,
    log_path: str | Path | None = DEFAULT_HUMAN_LOG_PATH,
    *,
    share: bool = False,
    auth: tuple[str, str] | list[tuple[str, str]] | None = None,
    auth_message: str | None = None,
) -> None:
    for mod_name in ("gradio.http_server", "uvicorn"):
        try:
            importlib.import_module(mod_name)
        except Exception:
            pass
    demo = create_ui(model_config, log_path=log_path, prewarm=True)
    demo.queue(default_concurrency_limit=8).launch(
        server_name=host,
        server_port=port,
        share=share,
        auth=auth,
        auth_message=auth_message,
        ssr_mode=False,
        **build_ui_launch_kwargs(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Liar's Bar AI Workbench UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-config", type=Path, help="Pipeline-generated model/checkpoint YAML")
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_HUMAN_LOG_PATH,
        help="JSONL file to auto-save completed human/UI games",
    )
    parser.add_argument("--no-log", action="store_true", help="Disable automatic game log saving")
    parser.add_argument("--share", action="store_true", help="Expose a temporary public Gradio share link")
    parser.add_argument(
        "--auth",
        default=None,
        help="Basic auth credentials `user:pass` (or comma-separated pairs); defaults to LIARS_UI_AUTH env var",
    )
    parser.add_argument(
        "--auth-message",
        default="请输入体验账号与密码登录 骗子酒馆 AI 对局工作台。",
        help="Login prompt shown when --auth is enabled",
    )
    parser.add_argument(
        "--allow-anonymous-share",
        action="store_true",
        help="Explicitly allow --share without --auth (not recommended when a paid API is attached)",
    )
    args = parser.parse_args()
    config = None
    if args.model_config:
        import yaml

        config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    auth_pairs = parse_auth_credentials(
        args.auth if args.auth is not None else os.environ.get("LIARS_UI_AUTH")
    )
    if args.share and not auth_pairs and not args.allow_anonymous_share:
        parser.error(
            "--share requires --auth user:pass (or LIARS_UI_AUTH) unless --allow-anonymous-share is set."
        )
    launch_ui(
        host=args.host,
        port=args.port,
        model_config=config,
        log_path=None if args.no_log else args.log_path,
        share=args.share,
        auth=auth_pairs,
        auth_message=args.auth_message if auth_pairs else None,
    )
