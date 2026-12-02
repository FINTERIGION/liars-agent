"""Online RL (Paired GRPO / PPO) training on Tinker with discounted credit, on-policy belief anchor, and validation selection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import inspect
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Sequence

from liars_agent.agents.base import BaseAgent, describe_action, public_opponent_profile, split_play_actions
from liars_agent.agents.canonical_actions import action_to_canonical_id, resolve_canonical_action
from liars_agent.agents.prompt_builder import action_prompt_for_method, belief_prompt_for_method, validate_action_decision
from liars_agent.agents.rule_bots import CardCounterBot
from liars_agent.contracts import current_contract, require_contract
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import AgentDecisionRecord, CandidateAction, is_card_truthful
from liars_agent.training.action_supervision import (
    V6_ACTION_SUPERVISION_POLICY,
    action_target_completions,
    normalize_action_policy,
)
from liars_agent.training.tinker_backend import ModelResponseError, SampleResult, TinkerBackend, resolve_future
from liars_agent.training.tinker_train import _tokenize_sft_datum, validate_training_sample
from liars_agent.training.v6_personas import (
    DEFAULT_V6_PERSONA_ID,
    V6_PERSONA_BY_ID,
    V6_PERSONA_IDS,
    V6_VAL_MAX_REM0_FALSE_CHAL_RATE,
    V6_VAL_MAX_REM2_C1_FALSE_CHAL_RATE,
    compute_v6_persona_process_delta,
    is_v6_sad_probe_eligible,
    require_v6_persona_id,
)

SUPPORTED_RL_LOSS_FNS = ("ppo", "importance_sampling", "cispo", "gspo", "stable_reinforce")
_CLEARER_STYLE_TAGS = frozenset({
    "early_junk_truth_closer",
    "balanced_human_tempo",
    "junk_dumper_clearer",
    "tempo_truth_clearer",
    "unseen_adaptive_clearer",
    "unseen_human_baiter",
})


@dataclass(frozen=True)
class RLStepRecord:
    """One sampled decision turn from an online RL episode."""

    round_id: int
    step_id: int
    prompt_token_ids: tuple[int, ...]
    completion_token_ids: tuple[int, ...]
    completion_logprobs: tuple[float, ...]
    action_type: str
    was_fallback: bool
    challenge_succeeded: bool | None = None
    was_bluff_play: bool = False
    had_truth_card: bool = False
    caught_bluff_this_round: bool = False
    inline_p_bluff: float | None = None
    claim_count: int = 0
    cleared_hand: bool = False
    forced_trap_succeeded: bool = False
    pending_claim_was_bluff: bool | None = None
    # v6 optional telemetry (defaults preserve v2/v4/v5 100%)
    persona_id: str | None = None
    semantic_action_id: str | None = None
    was_pure_junk_bluff: bool = False
    was_mixed_bluff: bool = False
    was_truth_play: bool = False
    bluff_passed: bool = False
    had_multi_play_opp: bool = False
    claimer_style: str = ""
    own_hand_size_at_step: int = 5
    own_shots_taken_at_step: int = 0
    num_alive_at_step: int = 4
    sad_probe_eligible: bool = False
    pending_claimer_remaining: int | None = None
    pending_claimed_count: int = 0


@dataclass(frozen=True)
class OnPolicyBeliefSample:
    """Real engine-labelled binary belief observation collected during RL rollouts."""

    sample_id: str
    round_id: int
    system: str
    prompt: str
    completion: str
    claimer_remaining_cards: int | None = None


@dataclass(frozen=True)
class RLEpisodeResult:
    """Complete episode trajectory and outcome statistics for one paired rollout."""

    game_id: str
    seat: int
    won: bool
    round_penalized_seat: dict[int, int]
    steps: tuple[RLStepRecord, ...]
    on_policy_beliefs: tuple[OnPolicyBeliefSample, ...] = ()
    persona_id: str | None = None
    reached_1v1: bool = False
    aivat_win_value: float | None = None
    round_aivat_terms: tuple[tuple[int, int, float], ...] = ()

    @property
    def num_decisions(self) -> int:
        return len(self.steps)

    @property
    def num_fallbacks(self) -> int:
        return sum(1 for s in self.steps if s.was_fallback)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _binary_roc_auc(pairs: Sequence[tuple[float, int]]) -> float | None:
    """Compute exact Mann-Whitney ROC-AUC over `(probability, binary_label)` pairs."""
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _decode_consistent_prefixes(
    completion_token_ids: Sequence[int], tokenizer: Any
) -> tuple[str, list[str]] | None:
    """Incrementally decode completion prefixes; returns None if tokenizer decoding is inconsistent.

    Allows non-decreasing prefix lengths (`>=`) so EOS-terminated sequences (where `<|im_end|>`
    decodes to empty string under `skip_special_tokens=True`) remain valid.
    """
    if not completion_token_ids or tokenizer is None or not hasattr(tokenizer, "decode"):
        return None
    ids = [int(t) for t in completion_token_ids]

    def _dec(seq: Sequence[int]) -> str | None:
        try:
            out = tokenizer.decode(list(seq), skip_special_tokens=True)
        except TypeError:
            try:
                out = tokenizer.decode(list(seq))
            except Exception:
                return None
        except Exception:
            return None
        return out if isinstance(out, str) else None

    full_text = _dec(ids)
    if full_text is None:
        return None
    prefixes: list[str] = []
    prev_len = 0
    for i in range(1, len(ids) + 1):
        pref = _dec(ids[:i])
        if pref is None or len(pref) < prev_len or not full_text.startswith(pref):
            return None
        prefixes.append(pref)
        prev_len = len(pref)
    if not prefixes or prefixes[-1] != full_text:
        return None
    return full_text, prefixes


def find_action_token_start(completion_token_ids: Sequence[int], tokenizer: Any) -> int:
    """Locate the first completion token covering the value after `\"chosen_action_id\":`.

    Returns 0 when no consistent boundary can be localized (safe fallback to full-sequence advantage).
    """
    decoded = _decode_consistent_prefixes(completion_token_ids, tokenizer)
    if decoded is None:
        return 0
    full_text, prefixes = decoded
    key = '"chosen_action_id"'
    key_pos = full_text.find(key)
    if key_pos < 0:
        return 0
    colon_pos = full_text.find(":", key_pos + len(key))
    if colon_pos < 0:
        return 0
    target_char = colon_pos + 1
    while target_char < len(full_text) and full_text[target_char].isspace():
        target_char += 1
    if target_char >= len(full_text):
        return 0
    for i, pref in enumerate(prefixes):
        if len(pref) > target_char:
            return i
    return 0


def find_p_bluff_value_span(
    completion_token_ids: Sequence[int], tokenizer: Any
) -> tuple[int, int] | None:
    """Tightly locate the numeric `p_bluff` value token span `[val_start, val_end)`.

    Strictly verifies that the span never leaks left across the colon after `\"p_bluff\"`
    nor right into `\"chosen_action_id\"`. Returns None for `null`, malformed text, or merged tokens.
    """
    decoded = _decode_consistent_prefixes(completion_token_ids, tokenizer)
    if decoded is None:
        return None
    full_text, prefixes = decoded
    p_key = '"p_bluff"'
    c_key = '"chosen_action_id"'
    p_pos = full_text.find(p_key)
    key_pos = full_text.find(c_key)
    if p_pos < 0 or key_pos < 0 or p_pos >= key_pos:
        return None
    p_colon = full_text.find(":", p_pos + len(p_key))
    if p_colon < 0 or p_colon >= key_pos:
        return None
    val_char_start = p_colon + 1
    while val_char_start < key_pos and full_text[val_char_start].isspace():
        val_char_start += 1
    if val_char_start >= key_pos:
        return None
    try:
        val, length = json.JSONDecoder().raw_decode(full_text[val_char_start:])
    except (ValueError, json.JSONDecodeError):
        return None
    if type(val) not in (int, float) or not math.isfinite(float(val)) or not 0.0 <= float(val) <= 1.0:
        return None
    val_char_end = val_char_start + length
    if val_char_end > key_pos:
        return None
    val_start: int | None = None
    val_end: int | None = None
    for i, pref in enumerate(prefixes):
        if val_start is None and len(pref) > val_char_start:
            val_start = i
        if len(pref) >= val_char_end:
            val_end = i + 1
            break
    if val_start is None or val_end is None or val_start >= val_end:
        return None
    if val_start == 0 or len(prefixes[val_start - 1]) < p_colon + 1:
        return None
    if len(prefixes[val_end - 1]) > key_pos:
        return None
    return val_start, val_end


def compute_belief_brier_advantages(
    steps: Sequence[RLStepRecord],
    *,
    clip_advantage: float = 3.0,
) -> list[float]:
    """GDPO independent step-batch Leave-One-Out (LOO) Brier advantages for inline `p_bluff`.

    Uses strictly proper Brier reward `r_i = 1.0 - (p_i - y_i)^2` with a Leave-One-Out baseline
    so `E[r_i - b_{-i}]` remains uniquely maximized at `p_i = P(y_i = 1 | obs_i)`.
    Returns a list aligned with `steps` (0.0 for ineligible steps or when `n < 2` / `std < 1e-6`).
    """
    advs = [0.0] * len(steps)
    eligible: list[tuple[int, float]] = []
    for idx, st in enumerate(steps):
        if (
            not st.was_fallback
            and st.inline_p_bluff is not None
            and isinstance(st.pending_claim_was_bluff, bool)
            and math.isfinite(st.inline_p_bluff)
        ):
            y = 1.0 if st.pending_claim_was_bluff else 0.0
            p = min(1.0, max(0.0, float(st.inline_p_bluff)))
            r = 1.0 - (p - y) ** 2
            eligible.append((idx, r))
    n = len(eligible)
    if n < 2:
        return advs
    total = sum(r for _, r in eligible)
    mean_all = total / n
    std = math.sqrt(sum((r - mean_all) ** 2 for _, r in eligible) / n)
    if std < 1e-6:
        return advs
    for idx, r in eligible:
        loo_baseline = (total - r) / (n - 1)
        val = max(-clip_advantage, min(clip_advantage, (r - loo_baseline) / std))
        advs[idx] = float(val)
    return advs


def build_rl_datum(
    prompt_token_ids: Sequence[int],
    completion_token_ids: Sequence[int],
    completion_logprobs: Sequence[float],
    advantage: float,
    backend: TinkerBackend,
    max_seq_length: int,
    *,
    token_advantages: Sequence[float] | None = None,
) -> Any:
    """Construct a Tinker RL Datum (`target_tokens`, `logprobs`, `advantages`) with prompt masking."""
    prompt_ids = [int(t) for t in prompt_token_ids]
    comp_ids = [int(t) for t in completion_token_ids]
    comp_lps = [float(lp) for lp in completion_logprobs]
    if not prompt_ids:
        raise ValueError("RL datum requires non-empty prompt_token_ids.")
    if not comp_ids:
        raise ValueError("RL datum requires non-empty completion_token_ids.")
    if len(comp_ids) != len(comp_lps):
        raise ValueError("completion_token_ids and completion_logprobs must have the same length.")
    if any(not math.isfinite(lp) or lp > 1e-6 for lp in comp_lps):
        raise ValueError("completion_logprobs must be finite and nonpositive.")
    if token_advantages is not None:
        if len(token_advantages) != len(comp_ids):
            raise ValueError("token_advantages must have the same length as completion_token_ids.")
        comp_advs = [float(a) for a in token_advantages]
        if any(not math.isfinite(a) for a in comp_advs):
            raise ValueError("RL token_advantages must be finite.")
    else:
        if not math.isfinite(advantage):
            raise ValueError("RL advantage must be finite.")
        comp_advs = [float(advantage)] * len(comp_ids)
    full_tokens = prompt_ids + comp_ids
    if len(full_tokens) > max_seq_length:
        raise ValueError(
            f"RL rollout sequence has {len(full_tokens)} tokens, exceeding max_seq_length={max_seq_length}."
        )
    pad_len = len(prompt_ids) - 1
    target_tokens = full_tokens[1:]
    aligned_logprobs = [0.0] * pad_len + comp_lps
    aligned_advantages = [0.0] * pad_len + comp_advs
    return backend.sdk.Datum(
        model_input=backend.sdk.ModelInput.from_ints(full_tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": target_tokens,
            "logprobs": aligned_logprobs,
            "advantages": aligned_advantages,
        },
    )


def _episode_max_round(episode: RLEpisodeResult) -> int:
    max_round = max((s.round_id for s in episode.steps), default=1)
    if episode.round_penalized_seat:
        max_round = max(max_round, max(episode.round_penalized_seat.keys()))
    return max_round


def compute_step_returns(
    episode: RLEpisodeResult,
    *,
    win_weight: float = 0.70,
    round_survival_weight: float = 0.30,
    fallback_penalty: float = -1.0,
    gamma: float = 0.90,
    challenge_hit_bonus: float = 0.15,
    caught_bluff_penalty: float | None = None,
    truth_challenge_hit_bonus: float = 0.0,
    low_belief_panic_miss_penalty: float = 0.0,
    forced_trap_bonus: float = 0.0,
    causal_shot_penalty: float = 0.0,
    challenge_miss_penalty: float = 0.0,
    monotony_penalty: float = 0.0,
    use_v6_persona_shaping: bool = False,
) -> list[float]:
    """Compute round-discounted per-decision returns combining win, survival, precision, and legality."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")
    eff_caught_bluff_penalty = (
        (0.0 if use_v6_persona_shaping else -0.20)
        if caught_bluff_penalty is None
        else float(caught_bluff_penalty)
    )
    win_reward = 1.0 if episode.won else 0.0
    max_round = _episode_max_round(episode)
    spec = (
        V6_PERSONA_BY_ID[require_v6_persona_id(episode.persona_id or DEFAULT_V6_PERSONA_ID)]
        if use_v6_persona_shaping
        else None
    )

    # Precompute episode-level monotony trigger (only penalizes single-card plays when multi-card was legal!)
    apply_monotony = False
    if use_v6_persona_shaping and monotony_penalty != 0.0 and spec is not None:
        multi_opp_plays = [
            s for s in episode.steps
            if not s.was_fallback and s.action_type == "PLAY" and s.had_multi_play_opp
        ]
        if len(multi_opp_plays) >= 3:
            single_ratio = sum(1 for s in multi_opp_plays if s.claim_count == 1) / len(multi_opp_plays)
            apply_monotony = single_ratio > spec.max_single_card_ratio

    # Track per-round bonus caps (max 1 per round per process category to prevent farming)
    used_caps_by_round: dict[int, set[str]] = {}

    returns: list[float] = []
    for step in episode.steps:
        rounds_to_end = max(0, max_round - step.round_id)
        disc = gamma ** rounds_to_end
        penalized_seat = episode.round_penalized_seat.get(step.round_id)
        survived_round = 1.0 if (penalized_seat is not None and penalized_seat != episode.seat) else 0.0
        r = win_weight * disc * win_reward + round_survival_weight * survived_round

        if use_v6_persona_shaping and spec is not None:
            used_caps = used_caps_by_round.setdefault(step.round_id, set())
            low_belief_panic = bool(
                step.action_type == "CHALLENGE"
                and step.challenge_succeeded is False
                and not step.had_truth_card
                and step.inline_p_bluff is not None
                and step.inline_p_bluff < 0.35
            )
            delta, triggered_caps = compute_v6_persona_process_delta(
                spec,
                action_type=step.action_type,
                was_fallback=step.was_fallback,
                challenge_succeeded=step.challenge_succeeded,
                caught_bluff_this_round=step.caught_bluff_this_round,
                was_bluff_play=step.was_bluff_play,
                had_truth_card=step.had_truth_card,
                low_belief_panic_miss=low_belief_panic,
                is_hand_clear=step.cleared_hand,
                is_truth_play=step.was_truth_play,
                is_pure_junk_bluff=step.was_pure_junk_bluff,
                is_mixed_bluff=step.was_mixed_bluff,
                claim_count=step.claim_count,
                bluff_passed=step.bluff_passed,
                forced_trap_succeeded=step.forced_trap_succeeded,
                own_hand_size=step.own_hand_size_at_step,
                own_shots_taken=step.own_shots_taken_at_step,
                num_alive=step.num_alive_at_step,
                sad_probe_eligible=step.sad_probe_eligible,
                used_cap_categories=used_caps,
                truth_challenge_hit_bonus=truth_challenge_hit_bonus,
                caught_bluff_penalty=eff_caught_bluff_penalty,
                causal_shot_penalty=causal_shot_penalty,
                challenge_miss_penalty=challenge_miss_penalty,
                low_belief_panic_miss_penalty=low_belief_panic_miss_penalty,
                apply_monotony=apply_monotony,
                had_multi_play_opp=step.had_multi_play_opp,
                monotony_penalty=monotony_penalty,
            )
            used_caps.update(triggered_caps)
            r += delta
        else:
            if step.action_type == "CHALLENGE":
                if step.challenge_succeeded is True:
                    r += challenge_hit_bonus
                    if step.had_truth_card and truth_challenge_hit_bonus != 0.0:
                        r += truth_challenge_hit_bonus
                elif (
                    step.challenge_succeeded is False
                    and not step.had_truth_card
                    and low_belief_panic_miss_penalty != 0.0
                    and step.inline_p_bluff is not None
                    and step.inline_p_bluff < 0.35
                ):
                    r += low_belief_panic_miss_penalty
            if step.was_bluff_play and step.had_truth_card and step.caught_bluff_this_round:
                r += eff_caught_bluff_penalty
            if step.cleared_hand and step.forced_trap_succeeded and forced_trap_bonus != 0.0:
                r += forced_trap_bonus

        if step.was_fallback:
            r += fallback_penalty
        returns.append(float(r))
    return returns


def compute_group_relative_advantages(
    episodes: Sequence[RLEpisodeResult],
    *,
    win_weight: float = 0.70,
    round_survival_weight: float = 0.30,
    fallback_penalty: float = -1.0,
    clip_advantage: float = 3.0,
    gamma: float = 0.90,
    challenge_hit_bonus: float = 0.15,
    caught_bluff_penalty: float | None = None,
    truth_challenge_hit_bonus: float = 0.0,
    low_belief_panic_miss_penalty: float = 0.0,
    forced_trap_bonus: float = 0.0,
    causal_shot_penalty: float = 0.0,
    challenge_miss_penalty: float = 0.0,
    monotony_penalty: float = 0.0,
    use_v6_persona_shaping: bool = False,
    use_aivat_win: bool = False,
    min_advantage_std: float = 0.0,
) -> tuple[list[tuple[RLStepRecord, float]], dict[str, float]]:
    """GRPO group-relative normalization centering episode win outcomes BEFORE round discounting.

    For adaptive_v6 (`use_aivat_win=True`), augments discounted raw win outcomes with strictly
    future-only, F_{r-}-measurable discounted AIVAT Russian Roulette control variates
    `sum_{r >= step.round_id} gamma^((r - step.round_id) + 2*(n_r - 1)) * k_r` (0% discount-correlation
    bias, -22% to -26% shared-env_seed GRPO within-group variance and -42.5% cross-seed single-game
    variance) and applies Dr. GRPO `min_advantage_std` floor against noise inflation.
    """
    if not episodes:
        return [], {"mean_return": 0.0, "std_return": 0.0, "kept_steps": 0}
    per_ep_returns = [
        compute_step_returns(
            ep,
            win_weight=win_weight,
            round_survival_weight=round_survival_weight,
            fallback_penalty=fallback_penalty,
            gamma=gamma,
            challenge_hit_bonus=challenge_hit_bonus,
            caught_bluff_penalty=caught_bluff_penalty,
            truth_challenge_hit_bonus=truth_challenge_hit_bonus,
            low_belief_panic_miss_penalty=low_belief_panic_miss_penalty,
            forced_trap_bonus=forced_trap_bonus,
            causal_shot_penalty=causal_shot_penalty,
            challenge_miss_penalty=challenge_miss_penalty,
            monotony_penalty=monotony_penalty,
            use_v6_persona_shaping=use_v6_persona_shaping,
        )
        for ep in episodes
    ]
    ep_scores = [
        (sum(rets) / len(rets)) if rets else (win_weight * float(ep.won))
        for ep, rets in zip(episodes, per_ep_returns)
    ]
    mean_r = sum(ep_scores) / len(ep_scores)

    per_ep_local = [
        compute_step_returns(
            ep,
            win_weight=0.0,
            round_survival_weight=round_survival_weight,
            fallback_penalty=fallback_penalty,
            gamma=gamma,
            challenge_hit_bonus=challenge_hit_bonus,
            caught_bluff_penalty=caught_bluff_penalty,
            truth_challenge_hit_bonus=truth_challenge_hit_bonus,
            low_belief_panic_miss_penalty=low_belief_panic_miss_penalty,
            forced_trap_bonus=forced_trap_bonus,
            causal_shot_penalty=causal_shot_penalty,
            challenge_miss_penalty=challenge_miss_penalty,
            monotony_penalty=monotony_penalty,
            use_v6_persona_shaping=use_v6_persona_shaping,
        )
        for ep in episodes
    ]
    all_local = [r for rets in per_ep_local for r in rets]
    if not all_local:
        return [], {"mean_return": mean_r, "std_return": 0.0, "kept_steps": 0}

    mean_win = sum(1.0 if ep.won else 0.0 for ep in episodes) / len(episodes)
    local_mean = sum(all_local) / len(all_local)

    per_ep_aivat_fut: list[list[float]] = []
    all_aivat_fut: list[float] = []
    if use_aivat_win:
        for ep in episodes:
            ep_fut: list[float] = []
            terms = ep.round_aivat_terms
            for step in ep.steps:
                fut = sum(
                    (gamma ** (max(0, r - step.round_id) + 2.0 * max(0, n_r - 1))) * k_r
                    for r, n_r, k_r in terms
                    if r >= step.round_id
                )
                ep_fut.append(float(fut))
                all_aivat_fut.append(float(fut))
            per_ep_aivat_fut.append(ep_fut)
        mean_aivat_fut = sum(all_aivat_fut) / len(all_aivat_fut) if all_aivat_fut else 0.0
    else:
        per_ep_aivat_fut = [[0.0] * len(ep.steps) for ep in episodes]
        mean_aivat_fut = 0.0

    per_ep_u: list[list[float]] = []
    ep_u_means: list[float] = []
    for ep, local_rets, fut_list in zip(episodes, per_ep_local, per_ep_aivat_fut):
        win_val = 1.0 if ep.won else 0.0
        win_centered = win_val - mean_win
        max_round = _episode_max_round(ep)
        u_list: list[float] = []
        for step, loc_r, fut_val in zip(ep.steps, local_rets, fut_list):
            disc = gamma ** max(0, max_round - step.round_id)
            aivat_term = win_weight * (fut_val - mean_aivat_fut) if use_aivat_win else 0.0
            u_list.append(win_weight * disc * win_centered + aivat_term + (loc_r - local_mean))
        per_ep_u.append(u_list)
        ep_u_means.append((sum(u_list) / len(u_list)) if u_list else (win_weight * win_centered))

    ep_u_avg = sum(ep_u_means) / len(ep_u_means)
    ep_std = math.sqrt(sum((m - ep_u_avg) ** 2 for m in ep_u_means) / len(ep_u_means))
    all_u = [u for u_list in per_ep_u for u in u_list]
    step_rms = math.sqrt(sum(u * u for u in all_u) / len(all_u))
    raw_denom = max(ep_std, step_rms)
    if raw_denom < 1e-6:
        return [], {"mean_return": mean_r, "std_return": 0.0, "kept_steps": 0}
    denom = max(raw_denom, float(min_advantage_std))

    pairs: list[tuple[RLStepRecord, float]] = []
    for ep, u_list in zip(episodes, per_ep_u):
        for step, u in zip(ep.steps, u_list):
            adv = max(-clip_advantage, min(clip_advantage, u / denom))
            pairs.append((step, float(adv)))
    return pairs, {"mean_return": mean_r, "std_return": denom, "kept_steps": len(pairs)}


class _RLRolloutActor(BaseAgent):
    """Online sampling actor that records exact token IDs and sampling logprobs for RL."""

    def __init__(
        self,
        backend: TinkerBackend,
        sampling_client: Any,
        *,
        method_version: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        seed: int,
        record_steps: bool = True,
        persona_id: str | None = None,
    ) -> None:
        super().__init__(name="rl_policy_actor", style_tag="rl_policy")
        self.backend = backend
        self.sampling_client = sampling_client
        self.method_version = method_version
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.record_steps = record_steps
        self.persona_id = (
            require_v6_persona_id(persona_id or DEFAULT_V6_PERSONA_ID)
            if method_version == "adaptive_v6"
            else persona_id
        )
        self.fallback = CardCounterBot(name="rl_fallback", seed=seed + 17)
        self.recorded_steps: list[RLStepRecord] = []

    def select_action(self, obs: PlayerObservation) -> tuple[CandidateAction, AgentDecisionRecord]:
        style_tag = f"persona:{self.persona_id}" if self.method_version == "adaptive_v6" and self.persona_id else "unknown"
        if len(obs.legal_actions) == 1:
            action = obs.legal_actions[0]
            return action, AgentDecisionRecord(
                belief_bluff_prob=None,
                belief_source="none",
                estimated_opponent_style=style_tag,
                rationale=describe_action(obs, action),
                rationale_source="action_description",
                opponent_profile=public_opponent_profile(obs),
            )
        if self.method_version == "adaptive_v6":
            system, user = action_prompt_for_method(obs, self.method_version, persona_id=self.persona_id)
        else:
            system, user = action_prompt_for_method(obs, self.method_version)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        step_seed = _derive_seed(self.seed, "rl_step", obs.round_id, obs.step_id, obs.observer_seat)
        sample: SampleResult = self.backend.sample(
            messages,
            sampling_client=self.sampling_client,
            num_samples=1,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_new_tokens,
            seed=step_seed,
        )[0]
        if self.record_steps and (
            sample.prompt_token_ids is None
            or sample.completion_token_ids is None
            or sample.completion_logprobs is None
        ):
            raise ModelResponseError(
                "RL sampling requires prompt_token_ids, completion_token_ids, and completion_logprobs."
            )
        was_fallback = False
        inline_p_bluff: float | None = None
        semantic_id: str | None = None
        try:
            parsed = validate_action_decision(
                obs, sample.text.strip(), method_version=self.method_version
            )
            chosen_id = parsed["chosen_action_id"]
            if self.method_version == "adaptive_v6":
                action = resolve_canonical_action(obs, chosen_id, seed=step_seed)
                semantic_id = chosen_id
            else:
                by_id = {a.action_id: a for a in obs.legal_actions}
                action = by_id[chosen_id]
            if "p_bluff" in parsed and parsed["p_bluff"] is not None:
                inline_p_bluff = float(parsed["p_bluff"])
        except ValueError:
            was_fallback = True
            action, _ = self.fallback.select_action(obs)
            if self.method_version == "adaptive_v6":
                semantic_id = action_to_canonical_id(obs, action)

        if self.record_steps:
            truthful, _, _ = split_play_actions(obs)
            is_play = action.action_type == "PLAY"
            truth_in_play = sum(1 for c in action.cards if is_card_truthful(c, obs.target_rank)) if is_play else 0
            claim_count = len(action.cards) if is_play else 0
            is_truth_play = is_play and (truth_in_play == claim_count)
            is_bluff_play = is_play and (truth_in_play < claim_count)
            is_pure_junk = is_play and (truth_in_play == 0)
            is_mixed_bluff = is_play and (0 < truth_in_play < claim_count)
            cleared_hand = is_play and (len(action.cards) == len(obs.own_hand))
            had_multi_opp = any(a.action_type == "PLAY" and len(a.cards) >= 2 for a in obs.legal_actions)
            num_alive = sum(1 for p in obs.players_public_status if p.alive)
            sad_probe_eligible = (
                is_v6_sad_probe_eligible(obs, V6_PERSONA_BY_ID[self.persona_id])
                if (self.method_version == "adaptive_v6" and self.persona_id is not None)
                else False
            )
            assert sample.prompt_token_ids is not None
            assert sample.completion_token_ids is not None
            assert sample.completion_logprobs is not None
            self.recorded_steps.append(
                RLStepRecord(
                    round_id=obs.round_id,
                    step_id=obs.step_id,
                    prompt_token_ids=sample.prompt_token_ids,
                    completion_token_ids=sample.completion_token_ids,
                    completion_logprobs=sample.completion_logprobs,
                    action_type=action.action_type,
                    was_fallback=was_fallback,
                    was_bluff_play=is_bluff_play,
                    had_truth_card=bool(truthful),
                    inline_p_bluff=inline_p_bluff,
                    claim_count=claim_count,
                    cleared_hand=cleared_hand,
                    persona_id=self.persona_id,
                    semantic_action_id=semantic_id,
                    was_pure_junk_bluff=is_pure_junk,
                    was_mixed_bluff=is_mixed_bluff,
                    was_truth_play=is_truth_play,
                    had_multi_play_opp=had_multi_opp,
                    own_hand_size_at_step=len(obs.own_hand),
                    own_shots_taken_at_step=obs.own_shots_taken,
                    num_alive_at_step=num_alive,
                    sad_probe_eligible=sad_probe_eligible,
                    pending_claimer_remaining=(
                        obs.last_claim.claimer_remaining_cards if obs.last_claim is not None else None
                    ),
                    pending_claimed_count=(
                        obs.last_claim.claimed_count if obs.last_claim is not None else 0
                    ),
                )
            )
        return action, AgentDecisionRecord(
            belief_bluff_prob=inline_p_bluff,
            belief_source="model_inline" if inline_p_bluff is not None else "none",
            estimated_opponent_style=style_tag,
            rationale=describe_action(obs, action),
            rationale_source="action_description",
            opponent_profile=public_opponent_profile(obs),
            was_fallback=was_fallback,
            raw_output=sample.text,
            prompt_tokens=sample.prompt_tokens,
            completion_tokens=sample.completion_tokens,
            latency_ms=sample.latency_ms,
        )


def _run_single_rl_episode(
    backend: TinkerBackend,
    sampling_client: Any,
    opponent_factories: Sequence[Callable[[int], BaseAgent]],
    *,
    env_seed: int,
    seat: int,
    actor_seed: int,
    group_seed: int,
    game_id: str,
    method_version: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    collect_on_policy_beliefs: bool = True,
    record_steps: bool = True,
    persona_id: str | None = None,
) -> RLEpisodeResult:
    actor = _RLRolloutActor(
        backend,
        sampling_client,
        method_version=method_version,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        seed=actor_seed,
        record_steps=record_steps,
        persona_id=persona_id,
    )
    lineup: list[BaseAgent | None] = [None] * 4
    lineup[seat] = actor
    opp_idx = 0
    for s in range(4):
        if s != seat:
            lineup[s] = opponent_factories[opp_idx](_derive_seed(group_seed, "opp", s))
            opp_idx += 1
    engine = LiarsBarEngine(game_id=game_id, game_seed=env_seed)
    round_penalized: dict[int, int] = {}
    belief_samples: list[OnPolicyBeliefSample] = []
    round_aivat_terms: list[tuple[int, int, float]] = []
    reached_1v1 = False
    pending_own_play_idx: int | None = None
    pending_own_play_round: int | None = None

    while not engine.is_game_over():
        obs = engine.get_observation()
        turn = obs.observer_seat
        alive_before = sum(1 for a in engine.alive if a)
        my_alive_before = bool(engine.alive[seat])
        rem_before = [max(0, 6 - int(engine.shots_taken[s])) if engine.alive[s] else 0 for s in range(4)]
        if my_alive_before and alive_before == 2:
            reached_1v1 = True
        if (
            collect_on_policy_beliefs
            and turn == seat
            and obs.last_claim is not None
            and engine.pending_play is not None
        ):
            b_sys, b_usr = belief_prompt_for_method(obs, method_version)
            belief_samples.append(
                OnPolicyBeliefSample(
                    sample_id=f"{game_id}_r{obs.round_id}_s{obs.step_id}_belief",
                    round_id=obs.round_id,
                    system=b_sys,
                    prompt=b_usr,
                    completion=str(int(bool(engine.pending_play.is_bluff))),
                    claimer_remaining_cards=obs.last_claim.claimer_remaining_cards,
                )
            )
        agent = lineup[turn]
        assert agent is not None
        pending_bluff: bool | None = (
            bool(engine.pending_play.is_bluff)
            if (turn == seat and obs.last_claim is not None and engine.pending_play is not None)
            else None
        )
        claimer_style = ""
        if turn == seat and obs.last_claim is not None:
            claimer_agent = lineup[obs.last_claim.claimer_seat]
            if claimer_agent is not None:
                claimer_style = str(getattr(claimer_agent, "style_tag", ""))
        prev_recorded_len = len(actor.recorded_steps)
        act, rec = agent.select_action(obs)
        step_recorded = record_steps and turn == seat and len(actor.recorded_steps) > prev_recorded_len
        if step_recorded:
            actor.recorded_steps[-1] = replace(
                actor.recorded_steps[-1],
                pending_claim_was_bluff=pending_bluff,
                claimer_style=claimer_style,
            )
            if actor.recorded_steps[-1].action_type == "PLAY":
                pending_own_play_idx = len(actor.recorded_steps) - 1
                pending_own_play_round = obs.round_id
            else:
                pending_own_play_idx = None
                pending_own_play_round = None
        elif turn != seat and pending_own_play_idx is not None:
            if obs.round_id == pending_own_play_round and act.action_type == "PLAY":
                st_prev = actor.recorded_steps[pending_own_play_idx]
                if st_prev.was_bluff_play:
                    actor.recorded_steps[pending_own_play_idx] = replace(st_prev, bluff_passed=True)
            pending_own_play_idx = None
            pending_own_play_round = None

        res = engine.step(act, rec)
        if res is not None:
            pending_own_play_idx = None
            pending_own_play_round = None
            round_penalized[res.round_id] = res.penalized_seat
            # Exact unbiased chamber-aware AIVAT Russian Roulette control variate (Burch et al., 2018):
            # V_i(rem) = rem_i / sum_j(rem_j) accounts for remaining empty chambers after non-lethal shots,
            # guaranteeing E[k_r | F_{r-}] = 0 and reducing variance on both single-seat & paired 4-seat blocks.
            if my_alive_before and alive_before >= 2:
                pen = int(res.penalized_seat)
                p_lethal = 1.0 / max(1, 6 - int(res.shots_taken_before))
                rem_surv = list(rem_before)
                rem_surv[pen] = max(0, rem_surv[pen] - 1)
                rem_die = list(rem_before)
                rem_die[pen] = 0
                sum_surv = sum(rem_surv)
                sum_die = sum(rem_die)
                v_surv = (rem_surv[seat] / sum_surv) if sum_surv > 0 else 0.0
                v_die = (rem_die[seat] / sum_die) if sum_die > 0 else 0.0
                v_exp = p_lethal * v_die + (1.0 - p_lethal) * v_surv
                v_act = v_die if res.lethal_shot else v_surv
                k_r = v_exp - v_act
                round_aivat_terms.append((res.round_id, alive_before, float(k_r)))
            if record_steps and actor.recorded_steps:
                if (
                    step_recorded
                    and actor.recorded_steps[-1].round_id == res.round_id
                    and actor.recorded_steps[-1].action_type == "CHALLENGE"
                ):
                    actor.recorded_steps[-1] = replace(
                        actor.recorded_steps[-1],
                        challenge_succeeded=res.challenge_succeeded,
                    )
                elif res.claimer_seat == seat and res.was_bluff and res.challenge_succeeded:
                    for idx in range(len(actor.recorded_steps) - 1, -1, -1):
                        st = actor.recorded_steps[idx]
                        if st.round_id != res.round_id:
                            break
                        if st.action_type == "PLAY" and st.was_bluff_play and not st.bluff_passed:
                            actor.recorded_steps[idx] = replace(st, caught_bluff_this_round=True)
                            break
                elif res.claimer_seat == seat and res.forced_challenge and not res.challenge_succeeded:
                    for idx in range(len(actor.recorded_steps) - 1, -1, -1):
                        st = actor.recorded_steps[idx]
                        if st.round_id != res.round_id:
                            break
                        if st.action_type == "PLAY" and st.cleared_hand:
                            actor.recorded_steps[idx] = replace(st, forced_trap_succeeded=True)
                            break

    won = (engine.winner_seat == seat)
    aivat_win = float(won) + sum(k_r for _, _, k_r in round_aivat_terms)
    return RLEpisodeResult(
        game_id=engine.game_id,
        seat=seat,
        won=won,
        round_penalized_seat=round_penalized,
        steps=tuple(actor.recorded_steps),
        on_policy_beliefs=tuple(belief_samples),
        persona_id=actor.persona_id,
        reached_1v1=reached_1v1,
        aivat_win_value=aivat_win,
        round_aivat_terms=tuple(round_aivat_terms),
    )


def collect_paired_rl_group(
    backend: TinkerBackend,
    sampling_client: Any,
    opponent_factories: Sequence[Callable[[int], BaseAgent]],
    *,
    env_seed: int,
    seat: int,
    group_size: int,
    group_seed: int,
    game_prefix: str,
    method_version: str = "adaptive_v4",
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 256,
    rollout_workers: int = 1,
    collect_on_policy_beliefs: bool = True,
    persona_id: str | None = None,
) -> list[RLEpisodeResult]:
    """Run `group_size` paired full episodes sharing `(env_seed, seat, opponents, persona_id)` for GRPO."""
    if len(opponent_factories) != 3:
        raise ValueError("Liar's Bar requires exactly 3 opponent factories.")
    if group_size < 2:
        raise ValueError("Paired GRPO requires group_size >= 2.")

    def _run_one(sample_idx: int) -> RLEpisodeResult:
        return _run_single_rl_episode(
            backend,
            sampling_client,
            opponent_factories,
            env_seed=env_seed,
            seat=seat,
            actor_seed=_derive_seed(group_seed, "actor", sample_idx),
            group_seed=group_seed,
            game_id=f"{game_prefix}_g{sample_idx}",
            method_version=method_version,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            collect_on_policy_beliefs=collect_on_policy_beliefs,
            record_steps=True,
            persona_id=persona_id,
        )

    workers = max(1, min(int(rollout_workers), group_size))
    if workers == 1:
        return [_run_one(i) for i in range(group_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_one, range(group_size)))


def evaluate_rl_policy_on_validation(
    backend: TinkerBackend,
    sampling_client: Any,
    opponent_pool_sampler: Callable[[int], list[Callable[[int], BaseAgent]]],
    *,
    num_blocks: int,
    seed: int,
    method_version: str = "adaptive_v4",
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_new_tokens: int = 256,
    rollout_workers: int = 4,
) -> dict[str, Any]:
    """Run deterministic seat-rotated paired validation blocks (Latin-square personas for adaptive_v6)."""
    jobs: list[tuple[int, int, int, list[Callable[[int], BaseAgent]], str | None]] = []
    for block in range(num_blocks):
        block_seed = _derive_seed(seed, "rl_val_block", block)
        opps = opponent_pool_sampler(block_seed)
        shared_v6_env_seed = _derive_seed(block_seed, "env") if method_version == "adaptive_v6" else None
        for seat in range(4):
            env_seed = (
                shared_v6_env_seed
                if shared_v6_env_seed is not None
                else _derive_seed(block_seed, "env", seat)
            )
            pid = V6_PERSONA_IDS[(block + seat) % len(V6_PERSONA_IDS)] if method_version == "adaptive_v6" else None
            jobs.append((block, seat, env_seed, opps, pid))

    def _run_job(job: tuple[int, int, int, list[Callable[[int], BaseAgent]], str | None]) -> RLEpisodeResult:
        block, seat, env_seed, opps, pid = job
        g_seed = _derive_seed(seed, "rl_val_game", block, seat)
        return _run_single_rl_episode(
            backend,
            sampling_client,
            opps,
            env_seed=env_seed,
            seat=seat,
            actor_seed=_derive_seed(g_seed, "actor"),
            group_seed=g_seed,
            game_id=f"rl_val_b{block:02d}_s{seat}",
            method_version=method_version,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            collect_on_policy_beliefs=False,
            record_steps=True,
            persona_id=pid,
        )

    workers = max(1, min(int(rollout_workers), len(jobs)))
    if workers == 1:
        episodes = [_run_job(j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            episodes = list(pool.map(_run_job, jobs))

    total = len(episodes)
    wins = sum(1 for e in episodes if e.won)
    aivat_vals = [float(e.aivat_win_value) for e in episodes if e.aivat_win_value is not None]
    aivat_win_rate = round(sum(aivat_vals) / len(aivat_vals), 4) if aivat_vals else round(wins / max(1, total), 4)
    duel_eps = [e for e in episodes if e.reached_1v1]
    duel_1v1_win_rate = (
        round(sum(1 for e in duel_eps if e.won) / len(duel_eps), 4) if duel_eps else None
    )

    steps = [s for e in episodes for s in e.steps]
    fbs = sum(1 for s in steps if s.was_fallback)
    challs = [s for s in steps if s.action_type == "CHALLENGE"]
    chall_hits = sum(1 for s in challs if s.challenge_succeeded)
    truth_challs = [s for s in challs if s.had_truth_card]
    truth_chall_hits = sum(1 for s in truth_challs if s.challenge_succeeded)
    plays = [s for s in steps if s.action_type == "PLAY"]
    bluffs = sum(1 for s in plays if s.was_bluff_play)
    multi_plays = [s for s in plays if s.claim_count >= 2]
    multi_bluffs = sum(1 for s in multi_plays if s.was_bluff_play)
    multi_opp_plays = [s for s in plays if s.had_multi_play_opp]
    multi_play_ratio = (
        round(sum(1 for s in multi_opp_plays if s.claim_count >= 2) / len(multi_opp_plays), 4)
        if multi_opp_plays
        else (round(len(multi_plays) / len(plays), 4) if plays else 0.0)
    )
    hand_clears = sum(1 for s in plays if s.cleared_hand)
    inline_pairs = [
        (min(1.0, max(0.0, float(s.inline_p_bluff))), int(s.pending_claim_was_bluff))
        for s in steps
        if not s.was_fallback
        and s.inline_p_bluff is not None
        and isinstance(s.pending_claim_was_bluff, bool)
        and math.isfinite(s.inline_p_bluff)
    ]
    clearer_inline_pairs = [
        (min(1.0, max(0.0, float(s.inline_p_bluff))), int(s.pending_claim_was_bluff))
        for s in steps
        if not s.was_fallback
        and s.inline_p_bluff is not None
        and isinstance(s.pending_claim_was_bluff, bool)
        and math.isfinite(s.inline_p_bluff)
        and s.claimer_style in _CLEARER_STYLE_TAGS
    ]
    inline_brier = (
        round(sum((p - y) ** 2 for p, y in inline_pairs) / len(inline_pairs), 4)
        if inline_pairs
        else None
    )
    inline_auc_raw = _binary_roc_auc(inline_pairs)
    inline_auc = round(inline_auc_raw, 4) if inline_auc_raw is not None else None
    vs_clearer_auc_raw = _binary_roc_auc(clearer_inline_pairs)
    vs_clearer_inline_auc = round(vs_clearer_auc_raw, 4) if vs_clearer_auc_raw is not None else None

    per_persona_stats: dict[str, dict[str, Any]] = {}
    persona_multi_play_spread: float | None = None
    if method_version == "adaptive_v6":
        multi_ratios: list[float] = []
        for pid in V6_PERSONA_IDS:
            peps = [e for e in episodes if e.persona_id == pid]
            if not peps:
                continue
            psteps = [s for e in peps for s in e.steps]
            pplays = [s for s in psteps if s.action_type == "PLAY"]
            pmopp = [s for s in pplays if s.had_multi_play_opp]
            pmr = (
                sum(1 for s in pmopp if s.claim_count >= 2) / len(pmopp)
                if pmopp
                else (sum(1 for s in pplays if s.claim_count >= 2) / len(pplays) if pplays else None)
            )
            if pmr is not None:
                multi_ratios.append(pmr)
            paivat = [float(e.aivat_win_value) for e in peps if e.aivat_win_value is not None]
            per_persona_stats[pid] = {
                "games": len(peps),
                "win_rate": round(sum(1 for e in peps if e.won) / len(peps), 4),
                "aivat_win_rate": round(sum(paivat) / len(paivat), 4) if paivat else None,
                "multi_play_ratio": round(pmr, 4) if pmr is not None else None,
                "hand_clears": sum(1 for s in pplays if s.cleared_hand),
            }
        if len(multi_ratios) >= 2:
            persona_multi_play_spread = round(max(multi_ratios) - min(multi_ratios), 4)

    rem0_truth_steps = [
        s for s in steps
        if s.pending_claim_was_bluff is False and s.pending_claimer_remaining == 0
    ]
    rem0_truth_opps = len(rem0_truth_steps)
    rem0_truth_false_challenge_rate = (
        round(sum(1 for s in rem0_truth_steps if s.action_type == "CHALLENGE") / rem0_truth_opps, 4)
        if rem0_truth_opps
        else None
    )
    rem0_c3_truth_steps = [s for s in rem0_truth_steps if s.pending_claimed_count == 3]
    rem0_c3_truth_opps = len(rem0_c3_truth_steps)
    rem0_c3_truth_false_challenge_rate = (
        round(sum(1 for s in rem0_c3_truth_steps if s.action_type == "CHALLENGE") / rem0_c3_truth_opps, 4)
        if rem0_c3_truth_opps
        else None
    )
    rem2_c1_truth_steps = [
        s for s in steps
        if s.pending_claim_was_bluff is False
        and s.pending_claimer_remaining == 2
        and s.pending_claimed_count == 1
    ]
    rem2_c1_truth_opps = len(rem2_c1_truth_steps)
    rem2_c1_truth_false_challenge_rate = (
        round(sum(1 for s in rem2_c1_truth_steps if s.action_type == "CHALLENGE") / rem2_c1_truth_opps, 4)
        if rem2_c1_truth_opps
        else None
    )

    result: dict[str, Any] = {
        "num_blocks": num_blocks,
        "num_games": total,
        "wins": wins,
        "win_rate": round(wins / max(1, total), 4),
        "aivat_win_rate": aivat_win_rate,
        "duel_1v1_games": len(duel_eps),
        "duel_1v1_win_rate": duel_1v1_win_rate,
        "fallback_rate": round(fbs / max(1, len(steps)), 4),
        "challenge_hit_rate": round(chall_hits / len(challs), 4) if challs else None,
        "truth_card_challenges": len(truth_challs),
        "truth_card_challenge_hits": truth_chall_hits,
        "truth_card_challenge_hit_rate": round(truth_chall_hits / len(truth_challs), 4) if truth_challs else None,
        "bluff_rate": round(bluffs / len(plays), 4) if plays else None,
        "multi_play_ratio": multi_play_ratio,
        "multi_bluff_rate": round(multi_bluffs / len(multi_plays), 4) if multi_plays else None,
        "hand_clears": hand_clears,
        "inline_belief_count": len(inline_pairs),
        "inline_brier": inline_brier,
        "inline_auc": inline_auc,
        "vs_clearer_inline_auc": vs_clearer_inline_auc,
        "rem0_truth_opps": rem0_truth_opps,
        "rem0_truth_false_challenge_rate": rem0_truth_false_challenge_rate,
        "rem0_c3_truth_opps": rem0_c3_truth_opps,
        "rem0_c3_truth_false_challenge_rate": rem0_c3_truth_false_challenge_rate,
        "rem2_c1_truth_opps": rem2_c1_truth_opps,
        "rem2_c1_truth_false_challenge_rate": rem2_c1_truth_false_challenge_rate,
    }
    if method_version == "adaptive_v6":
        result["persona_multi_play_spread"] = persona_multi_play_spread
        result["per_persona_stats"] = per_persona_stats
    return result


def _refresh_inflight_sampler(client: Any, backend: TinkerBackend, step: int) -> Any:
    if hasattr(client, "save_weights_and_get_sampling_client"):
        fn = client.save_weights_and_get_sampling_client
        try:
            sig = inspect.signature(fn)
            if "retry_config" in sig.parameters:
                from tinker.lib.retry_handler import RetryConfig
                return resolve_future(fn(retry_config=RetryConfig(enable_retry_logic=False)))
        except (TypeError, ValueError, ImportError):
            pass
        return resolve_future(fn())
    sampler_path = resolve_future(client.save_weights_for_sampler(f"rl-step-{step:04d}")).path
    return backend.sampling_client(sampler_path, fresh=True)


def compute_v6_aux_weight_scales(
    *,
    num_rl_datums: int,
    rl_action_grad_mass: float,
    belief_aux_count: int,
    action_aux_count: int,
    belief_aux_weight: float,
    action_aux_weight: float,
) -> tuple[float, float]:
    """Scale-invariant per-sample CE weights under Tinker SUM reduction.

    With `action_aux_weight=0.15`, `num_rl_datums=250`, `rl_action_grad_mass~800`:
    - Total action_aux CE mass = `0.15 * 250 = 37.5` (~4.7% of raw `rl_action_grad_mass`,
      ~1.5% raw on decision tokens / ~6-10% of coherent net PPO action gradient after
      positive/negative advantage cancellation; ~31x stronger than unscaled 1.2).
    - Total belief_aux CE mass = `0.25 * min(64, max(8, 0.25 * 250)) = 15.6` (~5.6% of
      raw Brier mass), preventing binary belief-head drift without overpowering PPO.
    """
    n_rl = max(1, int(num_rl_datums))
    eff_act_budget = max(float(n_rl), 0.25 * max(0.0, float(rl_action_grad_mass)))
    per_act_state_w = (
        float(action_aux_weight) * eff_act_budget / max(1, int(action_aux_count))
        if action_aux_count > 0 and action_aux_weight > 0.0
        else 0.0
    )
    eff_bel_budget = min(64.0, max(8.0, 0.25 * float(n_rl)))
    per_bel_w = (
        float(belief_aux_weight) * eff_bel_budget / max(1, int(belief_aux_count))
        if belief_aux_count > 0 and belief_aux_weight > 0.0
        else 0.0
    )
    return per_bel_w, per_act_state_w


def _v6_val_selection_key(
    val_metrics: dict[str, Any],
    *,
    min_val_truth_challenges: int,
    eval_blocks: int,
) -> tuple[int, int, float, float]:
    """Anti-deadlock lexicographic selection key for adaptive_v6 RL checkpoints."""
    multi_ratio = float(val_metrics.get("multi_play_ratio") or 0.0)
    clears = int(val_metrics.get("hand_clears") or 0)
    tr_ch = int(val_metrics.get("truth_card_challenges") or 0)
    inline_auc = val_metrics.get("inline_auc")
    vs_clr_auc = val_metrics.get("vs_clearer_inline_auc")
    spread = val_metrics.get("persona_multi_play_spread")
    fb = float(val_metrics.get("fallback_rate") or 0.0)
    rem0_opps = int(val_metrics.get("rem0_truth_opps") or 0)
    rem0_fcr = val_metrics.get("rem0_truth_false_challenge_rate")
    rem2_c1_opps = int(val_metrics.get("rem2_c1_truth_opps") or 0)
    rem2_c1_fcr = val_metrics.get("rem2_c1_truth_false_challenge_rate")

    gates = [
        multi_ratio >= 0.20,
        clears >= max(1, eval_blocks // 4),
        tr_ch >= min_val_truth_challenges,
        (inline_auc is None or float(inline_auc) >= 0.62),
        (vs_clr_auc is None or float(vs_clr_auc) >= 0.55),
        (spread is None or float(spread) >= 0.08),
        fb <= 0.02,
        (rem0_opps < 3 or rem0_fcr is None or float(rem0_fcr) <= V6_VAL_MAX_REM0_FALSE_CHAL_RATE),
        (rem2_c1_opps < 3 or rem2_c1_fcr is None or float(rem2_c1_fcr) <= V6_VAL_MAX_REM2_C1_FALSE_CHAL_RATE),
    ]
    num_passed = sum(int(g) for g in gates)
    meets_all = int(num_passed == len(gates))

    aivat_w = float(val_metrics.get("aivat_win_rate", val_metrics.get("win_rate", 0.0)))
    duel_w = float(val_metrics["duel_1v1_win_rate"]) if val_metrics.get("duel_1v1_win_rate") is not None else aivat_w
    auc_s = float(inline_auc) if inline_auc is not None else 0.50
    multi_s = min(1.0, multi_ratio / 0.35)
    composite = 0.55 * aivat_w + 0.15 * duel_w + 0.15 * auc_s + 0.15 * multi_s
    return (meets_all, num_passed, round(composite, 6), -fb)


def run_tinker_lora_rl(
    *,
    output_dir: str | Path,
    source_metadata: dict[str, Any],
    opponent_pool_sampler: Callable[[int], list[Callable[[int], BaseAgent]]],
    belief_train_path: str | Path | None = None,
    action_train_path: str | Path | None = None,
    action_supervision_policy: dict[str, Any] | None = None,
    base_model: str = "Qwen/Qwen3.5-9B",
    lora_rank: int = 16,
    train_attn: bool = True,
    train_mlp: bool = True,
    train_unembed: bool = False,
    num_steps: int = 30,
    groups_per_step: int = 4,
    group_size: int = 4,
    learning_rate: float = 2.0e-5,
    loss_fn: str = "ppo",
    loss_fn_config: dict[str, Any] | None = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 256,
    max_seq_length: int = 16384,
    win_weight: float = 0.70,
    round_survival_weight: float = 0.30,
    fallback_penalty: float = -1.0,
    clip_advantage: float = 3.0,
    gamma: float = 0.90,
    challenge_hit_bonus: float = 0.15,
    caught_bluff_penalty: float | None = None,
    truth_challenge_hit_bonus: float = 0.0,
    low_belief_panic_miss_penalty: float = 0.0,
    forced_trap_bonus: float = 0.0,
    causal_shot_penalty: float = 0.0,
    challenge_miss_penalty: float = 0.0,
    monotony_penalty: float = 0.0,
    use_aivat_win: bool = False,
    min_advantage_std: float = 0.0,
    belief_aux_batch_size: int = 8,
    belief_aux_weight: float = 0.25,
    on_policy_belief_ratio: float = 0.50,
    belief_reward_scale: float = 0.0,
    action_aux_batch_size: int = 0,
    action_aux_weight: float = 0.15,
    rollout_workers: int = 4,
    eval_every_steps: int = 0,
    eval_blocks: int = 6,
    eval_temperature: float = 0.2,
    eval_opponent_sampler: Callable[[int], list[Callable[[int], BaseAgent]]] | None = None,
    min_val_truth_challenges: int = 0,
    on_snapshot_saved: Callable[[int, str], None] | None = None,
    checkpoint_every_steps: int = 10,
    seed: int = 42,
    method_version: str = "adaptive_v4",
    stage_name: str = "rl",
    budget_path: str | Path = "outputs/budget_usage.jsonl",
    budget_limit_usd: float = 5000.0,
    backend: TinkerBackend | None = None,
) -> dict[str, Any]:
    """Run paired GRPO/PPO online RL from an SFT state checkpoint on Tinker."""
    if loss_fn not in SUPPORTED_RL_LOSS_FNS:
        raise ValueError(f"Unsupported RL loss_fn: {loss_fn}; expected one of {SUPPORTED_RL_LOSS_FNS}.")
    if num_steps < 1 or groups_per_step < 1 or group_size < 2 or learning_rate <= 0:
        raise ValueError("RL requires num_steps>=1, groups_per_step>=1, group_size>=2, and learning_rate>0.")
    if checkpoint_every_steps < 1:
        raise ValueError("checkpoint_every_steps must be >= 1.")
    if not math.isfinite(belief_reward_scale) or belief_reward_scale < 0.0:
        raise ValueError("belief_reward_scale must be a finite non-negative float.")
    if not math.isfinite(min_advantage_std) or min_advantage_std < 0.0:
        raise ValueError("min_advantage_std must be a finite non-negative float.")

    is_v6 = method_version == "adaptive_v6"
    eff_caught_bluff_penalty = (
        (0.0 if is_v6 else -0.20)
        if caught_bluff_penalty is None
        else float(caught_bluff_penalty)
    )
    lora_config = {
        "r": lora_rank,
        "train_mlp": train_mlp,
        "train_attn": train_attn,
        "train_unembed": train_unembed,
    }
    require_contract(source_metadata, "RL source SFT metadata", method_version=method_version)
    source_state = source_metadata.get("state_path")
    if not isinstance(source_state, str) or not source_state.startswith("tinker://"):
        raise ValueError("RL requires a valid tinker:// source SFT state_path.")
    if source_metadata.get("base_model") != base_model:
        raise ValueError("RL source SFT base_model does not match requested base_model.")
    source_lora = source_metadata.get("lora_config")
    if source_lora != lora_config or any(type(source_lora[k]) is not type(v) for k, v in lora_config.items()):
        raise ValueError("RL source SFT LoRA configuration differs from requested rank/layers.")

    belief_rows: list[dict[str, Any]] = []
    if belief_aux_batch_size > 0 and belief_train_path is not None:
        for row in _iter_jsonl(Path(belief_train_path)):
            validate_training_sample(row, method_version=method_version)
            if row["task"] == "belief":
                belief_rows.append(row)
        if not belief_rows:
            raise ValueError("belief_train_path contains no valid belief rows.")

    resolved_action_policy = (
        normalize_action_policy(
            V6_ACTION_SUPERVISION_POLICY if (action_supervision_policy is None and is_v6) else action_supervision_policy
        )
        if (action_aux_batch_size > 0 and action_train_path is not None)
        else None
    )
    action_aux_rows: list[dict[str, Any]] = []
    action_aux_by_persona: dict[str, list[dict[str, Any]]] = {pid: [] for pid in V6_PERSONA_IDS}
    if action_aux_batch_size > 0 and action_train_path is not None:
        for row in _iter_jsonl(Path(action_train_path)):
            validate_training_sample(
                row,
                action_supervision_policy=resolved_action_policy,
                method_version=method_version,
            )
            if row["task"] == "action":
                action_aux_rows.append(row)
                pid = row.get("persona_id")
                if pid in action_aux_by_persona:
                    action_aux_by_persona[pid].append(row)
        if not action_aux_rows:
            raise ValueError("action_train_path contains no valid action rows.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "rl_progress.json"
    metrics_path = out / "rl_metrics.jsonl"

    start_step = 0
    resume_state = source_state
    resume_with_optimizer = False
    history: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    if progress_path.exists():
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        require_contract(saved, "RL progress", method_version=method_version)
        if saved.get("source_state_path") != source_state or saved.get("loss_fn") != loss_fn:
            raise ValueError("Existing RL progress does not match current source_state_path or loss_fn.")
        start_step = int(saved["completed_steps"])
        resume_state = str(saved["state_path"])
        resume_with_optimizer = True
        best_record = saved.get("best_checkpoint")
        if metrics_path.exists():
            history = list(_iter_jsonl(metrics_path))

    backend = backend or TinkerBackend(
        base_model=base_model,
        budget_path=budget_path,
        budget_limit_usd=budget_limit_usd,
    )
    backend.preflight()
    t0 = time.perf_counter()

    if resume_with_optimizer:
        client = resolve_future(backend.service.create_training_client_from_state_with_optimizer(resume_state))
    else:
        client = resolve_future(backend.service.create_training_client_from_state(resume_state))

    sampler_client = _refresh_inflight_sampler(client, backend, start_step)
    latest_state_path = resume_state
    latest_sampler_path: str | None = source_metadata.get("sampler_path")
    val_sampler_fn = eval_opponent_sampler or opponent_pool_sampler
    on_policy_belief_early: list[OnPolicyBeliefSample] = []
    on_policy_belief_late: list[OnPolicyBeliefSample] = []

    for step in range(start_step + 1, num_steps + 1):
        step_t0 = time.perf_counter()
        rl_datums: list[Any] = []
        step_episodes: list[RLEpisodeResult] = []
        step_pairs: list[tuple[RLStepRecord, float]] = []
        skipped_groups = 0

        # Deterministic step-level permutation over all 4 v6 personas so every step covers all personas
        step_personas: list[str] = list(V6_PERSONA_IDS)
        if is_v6:
            random.Random(_derive_seed(seed, "rl_step_personas", step)).shuffle(step_personas)

        # Pass 1: collect all paired rollout groups, update dual early/late belief buffers,
        # and filter kept (step, adv_action) pairs by max_seq_length before computing step-batch GDPO.
        for g_idx in range(groups_per_step):
            group_seed = _derive_seed(seed, "rl_group", step, g_idx)
            env_seed = _derive_seed(group_seed, "env")
            seat = (step * groups_per_step + g_idx) % 4
            opp_factories = opponent_pool_sampler(group_seed)
            group_persona = step_personas[g_idx % len(step_personas)] if is_v6 else None
            episodes = collect_paired_rl_group(
                backend,
                sampler_client,
                opp_factories,
                env_seed=env_seed,
                seat=seat,
                group_size=group_size,
                group_seed=group_seed,
                game_prefix=f"rl_s{step:04d}_g{g_idx:02d}",
                method_version=method_version,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                rollout_workers=rollout_workers,
                collect_on_policy_beliefs=(belief_aux_batch_size > 0 and on_policy_belief_ratio > 0),
                persona_id=group_persona,
            )
            step_episodes.extend(episodes)
            for ep in episodes:
                for b in ep.on_policy_beliefs:
                    if is_v6:
                        is_early_bucket = (
                            b.claimer_remaining_cards >= 1
                            if b.claimer_remaining_cards is not None
                            else b.round_id < 3
                        )
                    else:
                        is_early_bucket = b.round_id < 3
                    if is_early_bucket:
                        on_policy_belief_early.append(b)
                    else:
                        on_policy_belief_late.append(b)
            if len(on_policy_belief_early) > 1024:
                on_policy_belief_early = on_policy_belief_early[-1024:]
            if len(on_policy_belief_late) > 2048:
                on_policy_belief_late = on_policy_belief_late[-2048:]

            pairs, _ = compute_group_relative_advantages(
                episodes,
                win_weight=win_weight,
                round_survival_weight=round_survival_weight,
                fallback_penalty=fallback_penalty,
                clip_advantage=clip_advantage,
                gamma=gamma,
                challenge_hit_bonus=challenge_hit_bonus,
                caught_bluff_penalty=eff_caught_bluff_penalty,
                truth_challenge_hit_bonus=truth_challenge_hit_bonus,
                low_belief_panic_miss_penalty=low_belief_panic_miss_penalty,
                forced_trap_bonus=forced_trap_bonus,
                causal_shot_penalty=causal_shot_penalty,
                challenge_miss_penalty=challenge_miss_penalty,
                monotony_penalty=monotony_penalty,
                use_v6_persona_shaping=is_v6,
                use_aivat_win=use_aivat_win,
                min_advantage_std=min_advantage_std,
            )
            if not pairs:
                skipped_groups += 1
                continue
            for rec, adv in pairs:
                if len(rec.prompt_token_ids) + len(rec.completion_token_ids) > max_seq_length:
                    continue
                step_pairs.append((rec, adv))

        # Pass 2: compute step-batch LOO GDPO Brier advantages once, then build MRTPO-routed rl_datums
        belief_advs = (
            compute_belief_brier_advantages(
                [rec for rec, _ in step_pairs],
                clip_advantage=clip_advantage,
            )
            if (method_version in ("adaptive_v5", "adaptive_v6") and belief_reward_scale > 0.0)
            else [0.0] * len(step_pairs)
        )
        tok = getattr(backend, "tokenizer", None)
        mrtpo_masked_steps = 0
        brier_routed_steps = 0
        rl_action_grad_mass = 0.0
        rl_belief_grad_mass = 0.0
        for (rec, adv_action), adv_belief in zip(step_pairs, belief_advs):
            token_advs: list[float] | None = None
            if method_version in ("adaptive_v5", "adaptive_v6") and not rec.was_fallback:
                m_len = len(rec.completion_token_ids)
                action_start = find_action_token_start(rec.completion_token_ids, tok)
                if 0 < action_start < m_len:
                    comp_advs = [0.0] * m_len
                    # Dr. GRPO / POAD bounded action-span length normalization for v6 semantic IDs
                    if is_v6:
                        n_act = max(1, m_len - action_start)
                        act_scale = min(1.5, 4.0 / n_act)
                    else:
                        act_scale = 1.0
                    eff_act_adv = float(adv_action) * act_scale
                    for idx_t in range(action_start, m_len):
                        comp_advs[idx_t] = eff_act_adv
                    rl_action_grad_mass += abs(eff_act_adv) * (m_len - action_start)
                    mrtpo_masked_steps += 1
                    if belief_reward_scale > 0.0 and adv_belief != 0.0:
                        val_span = find_p_bluff_value_span(rec.completion_token_ids, tok)
                        if val_span is not None:
                            val_start, val_end = val_span
                            if 0 <= val_start < val_end <= action_start:
                                if is_v6:
                                    n_val = max(1, val_end - val_start)
                                    val_scale = min(1.5, 3.0 / n_val)
                                else:
                                    val_scale = 1.0
                                b_adv = float(belief_reward_scale * adv_belief) * val_scale
                                for idx_t in range(val_start, val_end):
                                    comp_advs[idx_t] = b_adv
                                rl_belief_grad_mass += abs(b_adv) * (val_end - val_start)
                                brier_routed_steps += 1
                    token_advs = comp_advs
            if token_advs is None:
                rl_action_grad_mass += abs(float(adv_action)) * len(rec.completion_token_ids)
            rl_datums.append(
                build_rl_datum(
                    rec.prompt_token_ids,
                    rec.completion_token_ids,
                    rec.completion_logprobs,
                    adv_action,
                    backend,
                    max_seq_length,
                    token_advantages=token_advs,
                )
            )

        # Warmup (first 10% steps) + cosine LR decay to 10% floor
        warmup_steps = max(1, int(round(num_steps * 0.10))) if num_steps >= 10 else 0
        if warmup_steps > 0 and step <= warmup_steps:
            step_lr = learning_rate * (step / warmup_steps)
        else:
            denom_steps = max(1, num_steps - warmup_steps)
            progress_frac = min(1.0, (step - warmup_steps) / denom_steps)
            step_lr = learning_rate * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress_frac)))

        updated = False
        on_policy_beliefs_used = 0
        on_policy_early_used = 0
        on_policy_late_used = 0
        action_aux_used = 0
        aux_belief_weight_sum = 0.0
        aux_action_weight_sum = 0.0
        aux_datums: list[Any] = []
        pending_belief_specs: list[tuple[str, str, str, str]] = []
        total_on_policy_avail = len(on_policy_belief_early) + len(on_policy_belief_late)
        if (
            rl_datums
            and belief_aux_batch_size > 0
            and belief_aux_weight > 0
            and (bool(belief_rows) or total_on_policy_avail > 0)
        ):
            b_rng = random.Random(_derive_seed(seed, "rl_belief_aux", step))
            n_on_policy = (
                min(
                    total_on_policy_avail,
                    int(round(belief_aux_batch_size * max(0.0, min(1.0, on_policy_belief_ratio)))),
                )
                if total_on_policy_avail > 0
                else 0
            )
            n_offline = belief_aux_batch_size - n_on_policy
            early_sample_prob = 0.50 if is_v6 else 0.30
            for _ in range(n_on_policy):
                if on_policy_belief_early and on_policy_belief_late:
                    if b_rng.random() < early_sample_prob:
                        b = b_rng.choice(on_policy_belief_early)
                        on_policy_early_used += 1
                    else:
                        b = b_rng.choice(on_policy_belief_late)
                        on_policy_late_used += 1
                elif on_policy_belief_early:
                    b = b_rng.choice(on_policy_belief_early)
                    on_policy_early_used += 1
                else:
                    b = b_rng.choice(on_policy_belief_late)
                    on_policy_late_used += 1
                pending_belief_specs.append((b.system, b.prompt, b.completion, b.sample_id))
            on_policy_beliefs_used = on_policy_early_used + on_policy_late_used
            if n_offline > 0 and belief_rows:
                for r in (b_rng.choice(belief_rows) for _ in range(n_offline)):
                    pending_belief_specs.append((r["system"], r["prompt"], r["completion"], r.get("sample_id", "?")))

        # Forward-KL SFT Action Anchor (DPH-RL): pre-validate states so scaling uses actual valid aux count
        valid_action_groups: list[tuple[dict[str, Any], list[str]]] = []
        if (
            rl_datums
            and action_aux_batch_size > 0
            and action_aux_weight > 0
            and action_aux_rows
        ):
            a_rng = random.Random(_derive_seed(seed, "rl_action_aux", step))
            nonempty_personas = [pid for pid in V6_PERSONA_IDS if action_aux_by_persona[pid]]
            for a_idx in range(action_aux_batch_size):
                if is_v6 and nonempty_personas:
                    pid = nonempty_personas[a_idx % len(nonempty_personas)]
                    row = a_rng.choice(action_aux_by_persona[pid])
                else:
                    row = a_rng.choice(action_aux_rows)
                completions = action_target_completions(row, resolved_action_policy)
                valid_comps: list[str] = []
                for comp in completions:
                    try:
                        _tokenize_sft_datum(
                            row["system"],
                            row["prompt"],
                            "action",
                            comp,
                            row.get("sample_id", "?"),
                            backend,
                            max_seq_length,
                            sample_weight=1.0,
                        )
                        valid_comps.append(comp)
                    except ValueError:
                        continue
                if valid_comps:
                    valid_action_groups.append((row, valid_comps))

        if is_v6:
            per_bel_w, per_act_state_w = compute_v6_aux_weight_scales(
                num_rl_datums=len(rl_datums),
                rl_action_grad_mass=rl_action_grad_mass,
                belief_aux_count=len(pending_belief_specs),
                action_aux_count=len(valid_action_groups),
                belief_aux_weight=belief_aux_weight,
                action_aux_weight=action_aux_weight,
            )
        else:
            per_bel_w = float(belief_aux_weight)
            per_act_state_w = float(action_aux_weight)

        for sys_txt, prm_txt, cmp_txt, sid_txt in pending_belief_specs:
            aux_datums.append(
                _tokenize_sft_datum(
                    sys_txt,
                    prm_txt,
                    "belief",
                    cmp_txt,
                    sid_txt,
                    backend,
                    max_seq_length,
                    sample_weight=per_bel_w,
                )
            )
            aux_belief_weight_sum += per_bel_w

        for row, valid_comps in valid_action_groups:
            per_target_w = per_act_state_w / max(1, len(valid_comps))
            for comp in valid_comps:
                aux_datums.append(
                    _tokenize_sft_datum(
                        row["system"],
                        row["prompt"],
                        "action",
                        comp,
                        row.get("sample_id", "?"),
                        backend,
                        max_seq_length,
                        sample_weight=per_target_w,
                    )
                )
                aux_action_weight_sum += per_target_w
            action_aux_used += 1

        use_aux = bool(aux_datums)
        if rl_datums:
            backend.run_training_batch(
                client,
                rl_datums,
                learning_rate=step_lr,
                loss_fn=loss_fn,
                loss_fn_config=loss_fn_config,
                step_optimizer=(not use_aux),
            )
            if use_aux:
                backend.run_training_batch(
                    client,
                    aux_datums,
                    learning_rate=step_lr,
                    loss_fn="cross_entropy",
                    step_optimizer=True,
                )
            updated = True
            sampler_client = _refresh_inflight_sampler(client, backend, step)

        total_eps = len(step_episodes)
        wins = sum(1 for e in step_episodes if e.won)
        step_aivat_vals = [float(e.aivat_win_value) for e in step_episodes if e.aivat_win_value is not None]
        step_aivat_win = round(sum(step_aivat_vals) / len(step_aivat_vals), 4) if step_aivat_vals else None
        all_steps = [s for e in step_episodes for s in e.steps]
        fallbacks = sum(1 for s in all_steps if s.was_fallback)
        challs = [s for s in all_steps if s.action_type == "CHALLENGE"]
        chall_hits = sum(1 for s in challs if s.challenge_succeeded)
        truth_challs_list = [s for s in challs if s.had_truth_card]
        truth_challs = len(truth_challs_list)
        truth_chall_hits = sum(1 for s in truth_challs_list if s.challenge_succeeded)
        plays = [s for s in all_steps if s.action_type == "PLAY"]
        bluffs = sum(1 for s in plays if s.was_bluff_play)
        multi_plays = [s for s in plays if s.claim_count >= 2]
        multi_bluffs = sum(1 for s in multi_plays if s.was_bluff_play)
        multi_opp_plays = [s for s in plays if s.had_multi_play_opp]
        step_multi_play_ratio = (
            round(sum(1 for s in multi_opp_plays if s.claim_count >= 2) / len(multi_opp_plays), 4)
            if multi_opp_plays
            else (round(len(multi_plays) / len(plays), 4) if plays else None)
        )
        hand_clears = sum(1 for s in plays if s.cleared_hand)
        step_inline_pairs = [
            (min(1.0, max(0.0, float(s.inline_p_bluff))), int(s.pending_claim_was_bluff))
            for s in all_steps
            if not s.was_fallback
            and s.inline_p_bluff is not None
            and isinstance(s.pending_claim_was_bluff, bool)
            and math.isfinite(s.inline_p_bluff)
        ]
        step_inline_brier = (
            round(sum((p - y) ** 2 for p, y in step_inline_pairs) / len(step_inline_pairs), 4)
            if step_inline_pairs
            else None
        )
        step_inline_auc_raw = _binary_roc_auc(step_inline_pairs)
        step_inline_auc = round(step_inline_auc_raw, 4) if step_inline_auc_raw is not None else None

        val_metrics: dict[str, Any] | None = None
        if eval_every_steps > 0 and (step % eval_every_steps == 0 or step == num_steps):
            val_metrics = evaluate_rl_policy_on_validation(
                backend,
                sampler_client,
                val_sampler_fn,
                num_blocks=eval_blocks,
                seed=_derive_seed(seed, "rl_val_fixed"),
                method_version=method_version,
                temperature=eval_temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                rollout_workers=rollout_workers,
            )

        step_record = {
            "step": step,
            "learning_rate": step_lr,
            "episodes": total_eps,
            "win_rate": round(wins / max(1, total_eps), 4),
            "aivat_win_rate": step_aivat_win,
            "num_decisions": len(all_steps),
            "rl_datums": len(rl_datums),
            "mrtpo_masked_steps": mrtpo_masked_steps,
            "brier_routed_steps": brier_routed_steps,
            "skipped_groups": skipped_groups,
            "updated": updated,
            "fallback_rate": round(fallbacks / max(1, len(all_steps)), 4),
            "challenge_hit_rate": round(chall_hits / len(challs), 4) if challs else None,
            "truth_card_challenges": truth_challs,
            "truth_card_challenge_hits": truth_chall_hits,
            "bluff_rate": round(bluffs / len(plays), 4) if plays else None,
            "multi_play_ratio": step_multi_play_ratio,
            "multi_bluff_rate": round(multi_bluffs / len(multi_plays), 4) if multi_plays else None,
            "hand_clears": hand_clears,
            "inline_belief_count": len(step_inline_pairs),
            "inline_brier": step_inline_brier,
            "inline_auc": step_inline_auc,
            "on_policy_beliefs_used": on_policy_beliefs_used,
            "on_policy_early_used": on_policy_early_used,
            "on_policy_late_used": on_policy_late_used,
            "action_aux_used": action_aux_used,
            "rl_action_grad_mass": round(rl_action_grad_mass, 4),
            "rl_belief_grad_mass": round(rl_belief_grad_mass, 4),
            "aux_action_weight_sum": round(aux_action_weight_sum, 4),
            "aux_belief_weight_sum": round(aux_belief_weight_sum, 4),
            "aux_to_rl_action_ratio": (
                round(aux_action_weight_sum / rl_action_grad_mass, 4)
                if rl_action_grad_mass > 0.0
                else None
            ),
            "validation": val_metrics,
            "wall_time_sec": round(time.perf_counter() - step_t0, 2),
            "budget_spent_usd": round(backend.ledger.snapshot()["estimated_cost_usd"], 4),
        }
        history.append(step_record)
        _append_jsonl(metrics_path, step_record)
        val_txt = ""
        if val_metrics:
            val_txt = (
                f" val_win={val_metrics['win_rate']*100:5.1f}%"
                f" val_tr_ch={val_metrics.get('truth_card_challenges', 0)}"
            )
            if is_v6 and val_metrics.get("aivat_win_rate") is not None:
                val_txt += f" val_aivat={val_metrics['aivat_win_rate']*100:5.1f}%"
            if is_v6 and val_metrics.get("multi_play_ratio") is not None:
                val_txt += f" val_multi={val_metrics['multi_play_ratio']*100:4.1f}%"
            if val_metrics.get("inline_brier") is not None:
                val_txt += f" val_brier={val_metrics['inline_brier']:.4f}"
            if val_metrics.get("inline_auc") is not None:
                val_txt += f" val_auc={val_metrics['inline_auc']:.3f}"
        print(
            f"[RL step {step:03d}/{num_steps}] win={step_record['win_rate']*100:5.1f}%{val_txt} "
            f"datums={len(rl_datums)} fb={step_record['fallback_rate']*100:4.1f}% "
            f"chal_hit={step_record['challenge_hit_rate']} tr_ch={truth_chall_hits}/{truth_challs} "
            f"clr={hand_clears} spent=${step_record['budget_spent_usd']:.2f}",
            flush=True,
        )

        need_save = (step % checkpoint_every_steps == 0 or step == num_steps or val_metrics is not None)
        if need_save:
            tag = f"{stage_name}-final" if step == num_steps else f"{stage_name}-step-{step:04d}"
            latest_state_path = resolve_future(client.save_state(tag)).path
            latest_sampler_path = resolve_future(client.save_weights_for_sampler(tag)).path
            if on_snapshot_saved is not None:
                on_snapshot_saved(step, latest_sampler_path)
            if val_metrics is not None:
                if is_v6:
                    cand_key = _v6_val_selection_key(
                        val_metrics,
                        min_val_truth_challenges=min_val_truth_challenges,
                        eval_blocks=eval_blocks,
                    )
                    best_key = (
                        _v6_val_selection_key(
                            best_record,
                            min_val_truth_challenges=min_val_truth_challenges,
                            eval_blocks=eval_blocks,
                        )
                        if best_record is not None
                        else None
                    )
                else:
                    meets_gate = int(val_metrics.get("truth_card_challenges", 0)) >= min_val_truth_challenges
                    best_meets_gate = (
                        int(best_record.get("truth_card_challenges", 0)) >= min_val_truth_challenges
                        if best_record is not None
                        else False
                    )
                    cand_key = (
                        int(meets_gate),
                        val_metrics["win_rate"],
                        val_metrics["challenge_hit_rate"] or 0.0,
                        -val_metrics["fallback_rate"],
                    )
                    best_key = (
                        (
                            int(best_meets_gate),
                            best_record["win_rate"],
                            best_record.get("challenge_hit_rate") or 0.0,
                            -best_record.get("fallback_rate", 0.0),
                        )
                        if best_record is not None
                        else None
                    )
                is_better = best_key is None or cand_key >= best_key
                if is_better:
                    best_record = {
                        "step": step,
                        "win_rate": val_metrics["win_rate"],
                        "aivat_win_rate": val_metrics.get("aivat_win_rate"),
                        "duel_1v1_win_rate": val_metrics.get("duel_1v1_win_rate"),
                        "challenge_hit_rate": val_metrics["challenge_hit_rate"],
                        "truth_card_challenges": val_metrics.get("truth_card_challenges", 0),
                        "truth_card_challenge_hit_rate": val_metrics.get("truth_card_challenge_hit_rate"),
                        "multi_play_ratio": val_metrics.get("multi_play_ratio"),
                        "multi_bluff_rate": val_metrics.get("multi_bluff_rate"),
                        "hand_clears": val_metrics.get("hand_clears", 0),
                        "inline_belief_count": val_metrics.get("inline_belief_count", 0),
                        "inline_brier": val_metrics.get("inline_brier"),
                        "inline_auc": val_metrics.get("inline_auc"),
                        "vs_clearer_inline_auc": val_metrics.get("vs_clearer_inline_auc"),
                        "persona_multi_play_spread": val_metrics.get("persona_multi_play_spread"),
                        "rem0_truth_opps": val_metrics.get("rem0_truth_opps", 0),
                        "rem0_truth_false_challenge_rate": val_metrics.get("rem0_truth_false_challenge_rate"),
                        "rem0_c3_truth_opps": val_metrics.get("rem0_c3_truth_opps", 0),
                        "rem0_c3_truth_false_challenge_rate": val_metrics.get("rem0_c3_truth_false_challenge_rate"),
                        "rem2_c1_truth_opps": val_metrics.get("rem2_c1_truth_opps", 0),
                        "rem2_c1_truth_false_challenge_rate": val_metrics.get("rem2_c1_truth_false_challenge_rate"),
                        "fallback_rate": val_metrics["fallback_rate"],
                        "state_path": latest_state_path,
                        "sampler_path": latest_sampler_path,
                    }
            _write_json(
                progress_path,
                {
                    "contract": current_contract(method_version),
                    "source_state_path": source_state,
                    "loss_fn": loss_fn,
                    "completed_steps": step,
                    "state_path": latest_state_path,
                    "sampler_path": latest_sampler_path,
                    "best_checkpoint": best_record,
                },
            )

    if latest_sampler_path is None:
        latest_sampler_path = resolve_future(client.save_weights_for_sampler(f"{stage_name}-final")).path

    selected_sampler = best_record["sampler_path"] if best_record is not None else latest_sampler_path
    selected_state = best_record["state_path"] if best_record is not None else latest_state_path

    metadata = {
        "contract": current_contract(method_version),
        "method_version": method_version,
        "adapter_name": f"qwen35_9b_liars_lora_{stage_name}_{method_version}",
        "base_model": base_model,
        "platform": "tinker",
        "backend": "tinker",
        "stage": "rl",
        "rl_variant": stage_name,
        "training_status": "complete",
        "formal_training_complete": True,
        "tasks": ["action", "belief"],
        "source_sft_state_path": source_state,
        "lora_config": lora_config,
        "sampler_path": selected_sampler,
        "state_path": selected_state,
        "final_sampler_path": latest_sampler_path,
        "final_state_path": latest_state_path,
        "best_checkpoint": best_record,
        "rl_config": {
            "loss_fn": loss_fn,
            "loss_fn_config": loss_fn_config,
            "num_steps": num_steps,
            "groups_per_step": groups_per_step,
            "group_size": group_size,
            "learning_rate": learning_rate,
            "temperature": temperature,
            "top_p": top_p,
            "win_weight": win_weight,
            "round_survival_weight": round_survival_weight,
            "fallback_penalty": fallback_penalty,
            "clip_advantage": clip_advantage,
            "gamma": gamma,
            "challenge_hit_bonus": challenge_hit_bonus,
            "caught_bluff_penalty": eff_caught_bluff_penalty,
            "truth_challenge_hit_bonus": truth_challenge_hit_bonus,
            "low_belief_panic_miss_penalty": low_belief_panic_miss_penalty,
            "forced_trap_bonus": forced_trap_bonus,
            "causal_shot_penalty": causal_shot_penalty,
            "challenge_miss_penalty": challenge_miss_penalty,
            "monotony_penalty": monotony_penalty,
            "use_aivat_win": use_aivat_win,
            "min_advantage_std": min_advantage_std,
            "min_val_truth_challenges": min_val_truth_challenges,
            "belief_aux_batch_size": belief_aux_batch_size,
            "belief_aux_weight": belief_aux_weight,
            "on_policy_belief_ratio": on_policy_belief_ratio,
            "belief_reward_scale": belief_reward_scale,
            "action_aux_batch_size": action_aux_batch_size,
            "action_aux_weight": action_aux_weight,
            "rollout_workers": rollout_workers,
            "eval_every_steps": eval_every_steps,
            "eval_blocks": eval_blocks,
            "eval_temperature": eval_temperature,
            "seed": seed,
        },
        "summary": {
            "total_steps": num_steps,
            "mean_win_rate": round(sum(h["win_rate"] for h in history) / max(1, len(history)), 4),
            "final_5_win_rate": round(
                sum(h["win_rate"] for h in history[-5:]) / max(1, len(history[-5:])), 4
            ),
            "best_val_step": best_record["step"] if best_record else None,
            "best_val_win_rate": best_record["win_rate"] if best_record else None,
            "best_val_aivat_win_rate": best_record.get("aivat_win_rate") if best_record else None,
            "wall_time_sec": round(time.perf_counter() - t0, 2),
        },
        "cost_accounting": backend.ledger.snapshot(),
    }
    _write_json(out / "adapter_metadata.json", metadata)
    return metadata
