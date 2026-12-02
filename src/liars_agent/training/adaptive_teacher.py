"""History-posterior Bayesian opponent inference, calibrated v4 posterior teacher, and count-history classifier."""

from __future__ import annotations

import copy
from functools import lru_cache
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence, Tuple

from liars_agent.agents.base import (
    BaseAgent,
    describe_action,
    public_opponent_profile,
    split_play_actions,
)
from liars_agent.agents.canonical_actions import (
    CanonicalAction,
    action_to_canonical_id,
    canonical_legal_actions,
    resolve_canonical_action,
)
from liars_agent.agents.prompt_builder import (
    BELIEF_SYSTEM_PROMPT_V4,
    SYSTEM_PROMPT_V4,
    action_prompt_for_method,
    belief_prompt_for_method,
    build_bluff_user_prompt,
    build_user_prompt,
    format_action_completion,
    quantize_bluff_prob,
    validate_action_decision,
)
from liars_agent.contracts import current_contract, require_contract, require_supported_contract
from liars_agent.engine.observation import PlayerObservation, compute_hand_capacity_prior
from liars_agent.engine.replay import GameReplayBundle, verify_replay_determinism
from liars_agent.engine.state import LiarsBarEngine, PendingPlayTruth, _derive_seed
from liars_agent.engine.types import (
    AgentDecisionRecord,
    CandidateAction,
    ClaimEvent,
    PlayerPublicInfo,
    PublicEvent,
    RoundResolution,
    is_card_truthful,
    sort_cards,
)
from liars_agent.training.adaptive_opponents import (
    ARCHETYPE_BY_ID,
    BALANCED_HUMAN_TEMPO,
    EARLY_JUNK_TRUTH_CLOSER,
    JUNK_DUMPER_CLEARER,
    TEMPO_TRUTH_CLEARER,
    ArchetypeSpec,
    MidGameSwitcherBot,
    ParameterizedArchetypeBot,
    V4_TRAIN_ARCHETYPES,
    V5_TRAIN_ARCHETYPES,
    V6_TRAIN_ARCHETYPES,
    extract_count_conditioned_profile,
)
from liars_agent.training.v6_personas import (
    DEFAULT_V6_PERSONA_ID,
    V6_DEFAULT_CAUSAL_SHOT_PENALTY,
    V6_DEFAULT_CHALLENGE_MISS_PENALTY,
    V6_DEFAULT_GAMMA,
    V6_DEFAULT_LOW_BELIEF_PANIC_PENALTY,
    V6_DEFAULT_ROUND_SURVIVAL_WEIGHT,
    V6_DEFAULT_WIN_WEIGHT,
    V6_PERSONA_BY_ID,
    V6_PERSONA_IDS,
    V6_RIDGE_HIGH_RISK_BRAKE,
    V6_TEACHER_AFFINE_OFFSET,
    V6_TEACHER_AFFINE_SCALE,
    compute_v6_persona_process_delta,
    is_v6_sad_probe_eligible,
    require_v6_persona_id,
)


V6_BELIEF_FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "own_hand_len_norm",
    "own_truth_ratio",
    "own_lethal_prob",
    "claimed_count_norm",
    "is_single_claim",
    "is_multi_claim",
    "capacity_shortage",
    "claimer_empty_rem0",
    "count_matched_bluff_rate",
    "count_matched_reveal_strength",
    "count_opp_bluff_rate",
    "count_opp_reveal_strength",
    "recent_bluff_rate",
    "recent_reveal_strength",
    "claimer_multi_play_rate",
    "claimer_vol_challenge_rate",
    "round_id_norm",
    "is_penultimate_rem1",
    "phase_matched_bluff_rate",
    "phase_matched_reveal_strength",
    "phase_opp_bluff_rate",
    "is_early_ge2_and_multi",
    "early_unchallenged_multi_signal",
    "logit_bayes_posterior",
    "posterior_confidence",
)
V6_ACTIVE_BELIEF_WEIGHT_INDICES: tuple[int, ...] = (0, 8, 13, 18, 19, 23, 24, 25)


def _clamp(p: float, eps: float = 0.02) -> float:
    return min(1.0 - eps, max(eps, p))


def _logit(p: float) -> float:
    pc = _clamp(p, eps=1e-4)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


@lru_cache(maxsize=128)
def _spec_obs_log_terms(spec: ArchetypeSpec) -> tuple[float, ...]:
    """Precompute static log-likelihood constants for an ArchetypeSpec (exact algebraic match)."""
    p_multi = _clamp(spec.obs_p_multi_play)
    p_ch_s = _clamp(spec.single_challenge_base)
    p_ch_m = _clamp(spec.multi_challenge_base)
    p_ch_u = _clamp(spec.obs_p_voluntary_challenge)
    p_bs = _clamp(spec.obs_p_bluff_given_single)
    p_bm = _clamp(spec.obs_p_bluff_given_multi)
    p_be = _clamp(
        spec.obs_p_bluff_given_early
        if spec.obs_p_bluff_given_early is not None
        else spec.obs_p_bluff_given_multi
    )
    p_bl = _clamp(
        spec.obs_p_bluff_given_late
        if spec.obs_p_bluff_given_late is not None
        else spec.obs_p_bluff_given_multi
    )
    p_bl_single = _clamp(
        spec.obs_p_bluff_given_late
        if spec.obs_p_bluff_given_late is not None
        else spec.obs_p_bluff_given_single
    )
    return (
        math.log(p_multi),
        math.log(1.0 - p_multi),
        math.log(p_ch_s),
        math.log(1.0 - p_ch_s),
        math.log(p_ch_m),
        math.log(1.0 - p_ch_m),
        math.log(p_ch_u),
        math.log(1.0 - p_ch_u),
        math.log(p_bs),
        math.log(1.0 - p_bs),
        math.log(p_bm),
        math.log(1.0 - p_bm),
        math.log(p_be),
        math.log(1.0 - p_be),
        math.log(p_bl),
        math.log(1.0 - p_bl),
        math.log(p_bl_single),
        math.log(1.0 - p_bl_single),
    )


def infer_opponent_posteriors(
    obs: PlayerObservation,
    archetypes: Sequence[ArchetypeSpec] = V4_TRAIN_ARCHETYPES,
    recency_decay: float = 0.90,
    event_recency_decay: float | None = None,
    phase_aware: bool = False,
) -> dict[int, dict[str, float]]:
    """Pure-observation Bayesian posterior P(archetype | public_history) for each seat.

    Uses ONLY public events and public round resolutions in `obs`. Never reads hidden
    identities, true hands, or seeds. Recency decay (<1.0) enables adapting to mid-game
    strategy switches while retaining earlier evidence.
    """
    if not archetypes:
        raise ValueError("archetypes must be non-empty.")
    ev_decay = recency_decay if event_recency_decay is None else event_recency_decay

    seat_ids = [player.seat for player in obs.players_public_status]
    events_by_seat: dict[int, list[tuple[PublicEvent, int | None]]] = {s: [] for s in seat_ids}
    prev_round: int | None = None
    prev_claimed_count: int | None = None
    for ev in (*obs.past_public_actions, *obs.current_round_history):
        if ev.round_id != prev_round:
            prev_round = ev.round_id
            prev_claimed_count = None
        bucket = events_by_seat.get(ev.actor_seat)
        if bucket is not None:
            bucket.append((ev, prev_claimed_count))
        prev_claimed_count = ev.claimed_count if ev.action_type == "PLAY" else None

    reveals_by_seat: dict[int, list[RoundResolution]] = {s: [] for s in seat_ids}
    for rev in obs.past_rounds_history:
        rb = reveals_by_seat.get(rev.claimer_seat)
        if rb is not None:
            rb.append(rev)

    last_play_by_round: dict[int, PublicEvent] = {}
    if phase_aware:
        for ev in obs.past_public_actions:
            if ev.action_type != "PLAY":
                continue
            prev_ev = last_play_by_round.get(ev.round_id)
            if prev_ev is None or ev.step_id >= prev_ev.step_id:
                last_play_by_round[ev.round_id] = ev

    spec_terms = [_spec_obs_log_terms(spec) for spec in archetypes]
    posteriors: dict[int, dict[str, float]] = {}

    for seat in seat_ids:
        seat_events = events_by_seat[seat]
        seat_reveals = reveals_by_seat[seat]

        w_pm = w_ps = 0.0
        w_chs = w_pls = 0.0
        w_chm = w_plm = 0.0
        w_chu = w_plu = 0.0
        n_ev = len(seat_events)
        w_rec = 1.0
        for idx in range(n_ev - 1, -1, -1):
            ev, prev_cc = seat_events[idx]
            atype = ev.action_type
            if atype == "PLAY":
                if ev.claimed_count is not None and ev.claimed_count >= 2:
                    w_pm += 0.25 * w_rec
                else:
                    w_ps += 0.25 * w_rec
            if ev.step_id > 1 and not ev.forced_challenge:
                if prev_cc == 1:
                    if atype == "CHALLENGE":
                        w_chs += 0.65 * w_rec
                    elif atype == "PLAY":
                        w_pls += 0.25 * w_rec
                elif prev_cc is not None and prev_cc >= 2:
                    if atype == "CHALLENGE":
                        w_chm += 0.65 * w_rec
                    elif atype == "PLAY":
                        w_plm += 0.25 * w_rec
                else:
                    if atype == "CHALLENGE":
                        w_chu += 0.65 * w_rec
                    elif atype == "PLAY":
                        w_plu += 0.25 * w_rec
            w_rec *= ev_decay

        w_rsb = w_rst = w_rmb = w_rmt = 0.0
        w_reb = w_ret = w_rlmb = w_rlmt = w_rlsb = w_rlst = 0.0
        n_rev = len(seat_reveals)
        w_rec = 1.0
        for idx in range(n_rev - 1, -1, -1):
            rev = seat_reveals[idx]
            routed_phase = False
            if phase_aware:
                ev_m = last_play_by_round.get(rev.round_id)
                if (
                    ev_m is not None
                    and ev_m.actor_seat == rev.claimer_seat
                    and ev_m.claimed_count == rev.claimed_count
                ):
                    if ev_m.actor_remaining_cards == 0:
                        if rev.claimed_count == 1:
                            if rev.was_bluff:
                                w_rlsb += 1.8 * w_rec
                            else:
                                w_rlst += 1.8 * w_rec
                        else:
                            if rev.was_bluff:
                                w_rlmb += 1.8 * w_rec
                            else:
                                w_rlmt += 1.8 * w_rec
                        routed_phase = True
                    elif rev.claimed_count >= 2 and ev_m.actor_remaining_cards >= 2:
                        if rev.was_bluff:
                            w_reb += 1.8 * w_rec
                        else:
                            w_ret += 1.8 * w_rec
                        routed_phase = True
            if not routed_phase:
                if rev.claimed_count == 1:
                    if rev.was_bluff:
                        w_rsb += 1.8 * w_rec
                    else:
                        w_rst += 1.8 * w_rec
                else:
                    if rev.was_bluff:
                        w_rmb += 1.8 * w_rec
                    else:
                        w_rmt += 1.8 * w_rec
            w_rec *= recency_decay

        log_weights = [
            (
                w_pm * t[0] + w_ps * t[1]
                + w_chs * t[2] + w_pls * t[3]
                + w_chm * t[4] + w_plm * t[5]
                + w_chu * t[6] + w_plu * t[7]
                + w_rsb * t[8] + w_rst * t[9]
                + w_rmb * t[10] + w_rmt * t[11]
                + (
                    w_reb * t[12] + w_ret * t[13]
                    + w_rlmb * t[14] + w_rlmt * t[15]
                    + w_rlsb * t[16] + w_rlst * t[17]
                    if phase_aware
                    else 0.0
                )
            )
            for t in spec_terms
        ]

        max_lw = max(log_weights)
        exps = [math.exp(lw - max_lw) for lw in log_weights]
        total = sum(exps)
        inv_total = 1.0 / total
        posteriors[seat] = {
            spec.archetype_id: exps[i] * inv_total for i, spec in enumerate(archetypes)
        }
    return posteriors


def _archetype_bayes_bluff_prob(
    spec: ArchetypeSpec,
    claimed_count: int,
    capacity: float,
    claimer_shots: int,
    *,
    claimer_remaining_cards: int | None = None,
    initial_5card_capacity: float | None = None,
    other_active_from_claimer: int | None = None,
) -> float:
    """Exact Bayes' rule P(bluff | claimed_count, capacity, archetype) without double-counting (1-capacity).

    Accounts for claim-size selection likelihood and (when `claimer_remaining_cards` is provided
    for v6 phase-aware inference) early junk-dump boost & universal rem==0 5-card filtration /
    non-suicidal clear likelihood cleanly separated from penultimate rem==1 junk dumps.
    """
    if capacity <= 0.0:
        return 1.0
    mult = spec.high_risk_bluff_multiplier if claimer_shots >= 2 else 1.0
    if claimed_count == 1:
        p_vol = _clamp(spec.single_bluff_when_has_truth * mult, eps=0.02)
        q_truth = _clamp(1.0 - spec.truth_multi_bias, eps=0.05)
        q_bluff = _clamp(1.0 - spec.bluff_multi_bias, eps=0.05)
    else:
        p_vol = _clamp(spec.multi_bluff_when_has_truth * mult, eps=0.02)
        q_truth = _clamp(spec.truth_multi_bias, eps=0.05)
        q_bluff = _clamp(spec.bluff_multi_bias, eps=0.05)

    eff_cap = capacity
    if claimer_remaining_cards is not None:
        if spec.early_bluff_boost > 0.0 and claimer_remaining_cards >= 2:
            p_vol = _clamp(p_vol + spec.early_bluff_boost, eps=0.02)
        elif claimer_remaining_cards == 0:
            if spec.late_truth_lock:
                if initial_5card_capacity is not None:
                    eff_cap = max(eff_cap, 0.85 * initial_5card_capacity)
                p_vol = 0.03
                q_truth = max(q_truth, 0.92)
                q_bluff = min(q_bluff, 0.15)
            elif spec.prioritize_truth_hand_clear:
                if initial_5card_capacity is not None:
                    eff_cap = max(eff_cap, 0.85 * initial_5card_capacity)
                p_vol = min(p_vol, 0.08)
                q_truth = max(q_truth, 0.88)
                q_bluff = min(q_bluff, 0.28)
            else:
                if initial_5card_capacity is not None:
                    eff_cap = max(eff_cap, 0.72 * initial_5card_capacity)
                p_vol = min(p_vol, 0.15)
                q_truth = max(q_truth, 0.82)
                q_bluff = min(q_bluff, 0.35)
            if other_active_from_claimer is not None and other_active_from_claimer <= 1:
                p_vol = min(p_vol, 0.04)
                q_bluff = min(q_bluff, 0.10)

    # Likelihood of observing this claim size via bluff vs via truthful play
    num = ((1.0 - eff_cap) + eff_cap * p_vol) * q_bluff
    den = num + (eff_cap * (1.0 - p_vol)) * q_truth
    if den <= 0.0:
        return 0.5
    return _clamp(num / den, eps=0.02)


def _phase_matched_reveal_shrinkage(
    obs: PlayerObservation,
    claimer_seat: int,
    claimed_count: int,
    claimer_remaining_cards: int,
    p_bayes: float,
    recency_decay: float,
) -> float:
    """Recency-weighted Beta-Binomial shrinkage cleanly separating rem==0 clears from rem>=1 plays."""
    last_play_by_round: dict[int, PublicEvent] = {}
    for ev in obs.past_public_actions:
        if ev.action_type != "PLAY":
            continue
        prev_ev = last_play_by_round.get(ev.round_id)
        if prev_ev is None or ev.step_id >= prev_ev.step_id:
            last_play_by_round[ev.round_id] = ev

    matched_revs: list[RoundResolution] = []
    if claimer_remaining_cards == 0:
        for rev in obs.past_rounds_history:
            if rev.claimer_seat != claimer_seat:
                continue
            ev_m = last_play_by_round.get(rev.round_id)
            if (
                ev_m is not None
                and ev_m.actor_seat == rev.claimer_seat
                and ev_m.claimed_count == rev.claimed_count
                and ev_m.actor_remaining_cards == 0
            ):
                matched_revs.append(rev)
    elif claimed_count == 1:
        for rev in obs.past_rounds_history:
            if rev.claimer_seat != claimer_seat or rev.claimed_count != 1:
                continue
            ev_m = last_play_by_round.get(rev.round_id)
            if (
                ev_m is not None
                and ev_m.actor_seat == rev.claimer_seat
                and ev_m.claimed_count == rev.claimed_count
                and ev_m.actor_remaining_cards == 0
            ):
                continue
            matched_revs.append(rev)
    else:
        for rev in obs.past_rounds_history:
            if rev.claimer_seat != claimer_seat or rev.claimed_count < 2:
                continue
            ev_m = last_play_by_round.get(rev.round_id)
            if (
                ev_m is not None
                and ev_m.actor_seat == rev.claimer_seat
                and ev_m.claimed_count == rev.claimed_count
                and ev_m.actor_remaining_cards >= 1
            ):
                matched_revs.append(rev)
    if not matched_revs:
        return p_bayes
    w_n = 0.0
    w_bluffs = 0.0
    w_rec = 1.0
    for idx in range(len(matched_revs) - 1, -1, -1):
        w_n += w_rec
        if matched_revs[idx].was_bluff:
            w_bluffs += w_rec
        w_rec *= recency_decay
    emp = (w_bluffs + 2.0 * p_bayes) / (w_n + 2.0)
    w = min(0.65, w_n / (w_n + 2.0))
    return (1.0 - w) * p_bayes + w * emp


def _compute_bayes_bluff_prob(
    obs: PlayerObservation,
    post: dict[str, float],
    archetypes: Sequence[ArchetypeSpec],
    recency_decay: float,
    *,
    phase_aware: bool,
    recency_weighted_shrinkage: bool,
) -> float:
    """Shared exact Bayes mixture + reveal shrinkage used by both `posterior_bluff_probability` and `CalibratedPosteriorBelief`."""
    assert obs.last_claim is not None
    capacity = obs.hand_capacity_prior if obs.hand_capacity_prior is not None else 0.5
    if capacity <= 0.0:
        return 1.0
    claim = obs.last_claim
    claimer_shots = 0
    for p in obs.players_public_status:
        if p.seat == claim.claimer_seat:
            claimer_shots = p.shots_taken
            break
    other_active_from_claimer = (
        sum(
            1
            for p in obs.players_public_status
            if p.alive and p.hand_count > 0 and p.seat != claim.claimer_seat
        )
        if phase_aware
        else None
    )
    cap5 = (
        compute_hand_capacity_prior(
            known_own_cards=obs.own_known_cards_this_round,
            target_rank=obs.target_rank,
            claimed_count=claim.claimed_count,
            claimer_hand_size_before_play=5,
        )
        if phase_aware
        else None
    )
    p_bayes = sum(
        post[spec.archetype_id]
        * _archetype_bayes_bluff_prob(
            spec,
            claim.claimed_count,
            capacity,
            claimer_shots,
            claimer_remaining_cards=(claim.claimer_remaining_cards if phase_aware else None),
            initial_5card_capacity=cap5,
            other_active_from_claimer=other_active_from_claimer,
        )
        for spec in archetypes
    )

    # Direct Beta-Binomial shrinkage on exact (seat, phase or count_bucket) reveals for unseen extreme tells
    if phase_aware:
        p_bayes = _phase_matched_reveal_shrinkage(
            obs,
            claim.claimer_seat,
            claim.claimed_count,
            claim.claimer_remaining_cards,
            p_bayes,
            recency_decay,
        )
    elif recency_weighted_shrinkage:
        is_single = claim.claimed_count == 1
        bucket_revs = [
            r for r in obs.past_rounds_history
            if r.claimer_seat == claim.claimer_seat
            and ((r.claimed_count == 1) if is_single else (r.claimed_count >= 2))
        ]
        if bucket_revs:
            w_n = 0.0
            w_bluffs = 0.0
            w_rec = 1.0
            for idx in range(len(bucket_revs) - 1, -1, -1):
                w_n += w_rec
                if bucket_revs[idx].was_bluff:
                    w_bluffs += w_rec
                w_rec *= recency_decay
            emp = (w_bluffs + 2.0 * p_bayes) / (w_n + 2.0)
            w = min(0.65, w_n / (w_n + 2.0))
            p_bayes = (1.0 - w) * p_bayes + w * emp
    else:
        prof = extract_count_conditioned_profile(obs)[str(claim.claimer_seat)]
        if claim.claimed_count == 1 and prof["single_reveals"] > 0:
            n_r = prof["single_reveals"]
            emp = (prof["single_bluffs"] + 2.0 * p_bayes) / (n_r + 2.0)
            w = min(0.65, n_r / (n_r + 2.0))
            p_bayes = (1.0 - w) * p_bayes + w * emp
        elif claim.claimed_count >= 2 and prof["multi_reveals"] > 0:
            n_r = prof["multi_reveals"]
            emp = (prof["multi_bluffs"] + 2.0 * p_bayes) / (n_r + 2.0)
            w = min(0.65, n_r / (n_r + 2.0))
            p_bayes = (1.0 - w) * p_bayes + w * emp

    return min(0.99, max(0.01, p_bayes))


def posterior_bluff_probability(
    obs: PlayerObservation,
    archetypes: Sequence[ArchetypeSpec] = V4_TRAIN_ARCHETYPES,
    recency_decay: float = 0.90,
    recency_weighted_shrinkage: bool = False,
    phase_aware: bool = False,
) -> float | None:
    """Zero-training exact Bayes' rule posterior bluff probability over archetypes + direct reveal shrinkage."""
    if obs.last_claim is None:
        return None
    capacity = obs.hand_capacity_prior
    if capacity is None:
        capacity = 0.5
    if capacity <= 0.0:
        return 1.0

    ev_decay = max(recency_decay, 0.90) if recency_weighted_shrinkage else recency_decay
    post = infer_opponent_posteriors(
        obs,
        archetypes=archetypes,
        recency_decay=recency_decay,
        event_recency_decay=ev_decay,
        phase_aware=phase_aware,
    )[obs.last_claim.claimer_seat]
    return _compute_bayes_bluff_prob(
        obs,
        post,
        archetypes,
        recency_decay,
        phase_aware=phase_aware,
        recency_weighted_shrinkage=recency_weighted_shrinkage,
    )


def extract_v4_belief_features(obs: PlayerObservation, include_history: bool = True) -> list[float]:
    """18-dim feature vector adding count-conditioned & recency-window public history stats."""
    hand_len = len(obs.own_hand)
    own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
    own_truth_ratio = own_truth / max(1, hand_len)
    own_lethal = obs.own_next_shot_lethal_prob

    if obs.last_claim is None:
        return [1.0, hand_len / 5.0, own_truth_ratio, own_lethal] + [0.0] * 14

    claim = obs.last_claim
    cap = obs.hand_capacity_prior if obs.hand_capacity_prior is not None else 0.5
    shortage = 1.0 - cap
    is_single = 1.0 if claim.claimed_count == 1 else 0.0
    is_multi = 1.0 if claim.claimed_count >= 2 else 0.0
    empty_claimer = 1.0 if claim.claimer_remaining_cards == 0 else 0.0

    if not include_history:
        return [
            1.0,
            hand_len / 5.0,
            own_truth_ratio,
            own_lethal,
            claim.claimed_count / 3.0,
            is_single,
            is_multi,
            shortage,
            empty_claimer,
            0.5, 0.0,
            0.5, 0.0,
            0.5, 0.0,
            0.5,
            0.25,
            obs.round_id / 10.0,
        ]

    prof = extract_count_conditioned_profile(obs)[str(claim.claimer_seat)]
    single_rate = (prof["single_bluffs"] + 0.5) / (prof["single_reveals"] + 1.0)
    multi_rate = (prof["multi_bluffs"] + 0.5) / (prof["multi_reveals"] + 1.0)
    matched_rate = single_rate if is_single else multi_rate
    matched_n = prof["single_reveals"] if is_single else prof["multi_reveals"]
    opp_rate = multi_rate if is_single else single_rate
    opp_n = prof["multi_reveals"] if is_single else prof["single_reveals"]

    recent_rate = (prof["recent_bluffs"] + 0.5) / (prof["recent_reveals"] + 1.0)
    recent_strength = min(1.0, prof["recent_reveals"] / 3.0)
    multi_play_rate = prof["multi_play_rate"] if prof["multi_play_rate"] is not None else 0.5
    vol_ch_rate = prof["voluntary_challenge_rate"] if prof["voluntary_challenge_rate"] is not None else 0.25

    return [
        1.0,
        hand_len / 5.0,
        own_truth_ratio,
        own_lethal,
        claim.claimed_count / 3.0,
        is_single,
        is_multi,
        shortage,
        empty_claimer,
        matched_rate,
        min(1.0, matched_n / 3.0),
        opp_rate,
        min(1.0, opp_n / 3.0),
        recent_rate,
        recent_strength,
        multi_play_rate,
        vol_ch_rate,
        obs.round_id / 10.0,
    ]


def extract_v6_belief_features(obs: PlayerObservation, include_history: bool = True) -> list[float]:
    """24-dim feature vector extending v4's 18 features with 6 phase-split (rem==0 vs rem==1 vs rem>=2) & censoring cues."""
    base = extract_v4_belief_features(obs, include_history=include_history)
    if obs.last_claim is None or not include_history:
        return base + [0.0, 0.5, 0.0, 0.5, 0.0, 0.0]

    claim = obs.last_claim
    rem = claim.claimer_remaining_cards
    is_penultimate_rem1 = 1.0 if rem == 1 else 0.0
    prof = extract_count_conditioned_profile(obs)[str(claim.claimer_seat)]

    clear_rate = (prof["clear_bluffs"] + 0.5) / (prof["clear_reveals"] + 1.0)
    nonclear_multi_n = prof["early_multi_reveals"] + prof["penultimate_multi_reveals"]
    nonclear_multi_rate = (
        prof["early_multi_bluffs"] + prof["penultimate_multi_bluffs"] + 0.5
    ) / (nonclear_multi_n + 1.0)
    nonclear_single_n = prof["nonclear_single_reveals"]
    nonclear_single_rate = (prof["nonclear_single_bluffs"] + 0.5) / (nonclear_single_n + 1.0)
    if rem == 0:
        phase_matched_rate = clear_rate
        phase_matched_n = prof["clear_reveals"]
        phase_opp_rate = nonclear_multi_rate
    elif claim.claimed_count == 1:
        phase_matched_rate = nonclear_single_rate
        phase_matched_n = nonclear_single_n
        phase_opp_rate = nonclear_multi_rate
    else:
        phase_matched_rate = nonclear_multi_rate
        phase_matched_n = nonclear_multi_n
        phase_opp_rate = clear_rate

    phase_matched_strength = min(1.0, phase_matched_n / 3.0)
    is_early_and_multi = 1.0 if (rem >= 2 and claim.claimed_count >= 2) else 0.0
    censor_mag = min(1.0, prof["early_unchallenged_multi_plays"] / 4.0)
    early_unchallenged_multi_signal = censor_mag * (1.0 if rem >= 2 else (-0.5 if rem == 0 else 0.0))

    return base + [
        is_penultimate_rem1,
        phase_matched_rate,
        phase_matched_strength,
        phase_opp_rate,
        is_early_and_multi,
        early_unchallenged_multi_signal,
    ]


class CountHistoryLogisticClassifier:
    """Lightweight logistic regression over count-conditioned public history features."""

    def __init__(self, include_history: bool = True) -> None:
        self.include_history = include_history
        self.weights: list[float] = [0.0] * 18

    def predict(self, obs: PlayerObservation) -> float:
        if obs.last_claim is None:
            return 0.0
        if (obs.hand_capacity_prior or 0.0) <= 0.0:
            return 1.0
        x = extract_v4_belief_features(obs, include_history=self.include_history)
        return _sigmoid(sum(w * xi for w, xi in zip(self.weights, x)))

    def fit(
        self,
        samples: Sequence[tuple[PlayerObservation, int]],
        lr: float = 0.08,
        epochs: int = 25,
        l2: float = 1e-3,
    ) -> None:
        feats = [(extract_v4_belief_features(obs, include_history=self.include_history), float(y)) for obs, y in samples]
        w = [0.0] * 18
        for ep in range(epochs):
            step_lr = lr / (1.0 + 0.08 * ep)
            for x, y in feats:
                p = _sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
                err = p - y
                for j in range(len(w)):
                    w[j] -= step_lr * (err * x[j] + l2 * w[j])
        self.weights = w


class CalibratedPosteriorBelief:
    """Calibrates the exact Bayes' rule posterior + count/phase-conditioned history features on training games."""

    def __init__(
        self,
        archetypes: Sequence[ArchetypeSpec] = V4_TRAIN_ARCHETYPES,
        recency_decay: float = 0.90,
        recency_weighted_shrinkage: bool = False,
        feature_version: str = "v4",
        phase_aware_shrinkage: bool = False,
    ) -> None:
        if feature_version not in ("v4", "v6"):
            raise ValueError(f"Unsupported CalibratedPosteriorBelief feature_version: {feature_version!r}")
        self.archetypes = tuple(archetypes)
        self.recency_decay = recency_decay
        self.recency_weighted_shrinkage = bool(recency_weighted_shrinkage)
        self.feature_version = feature_version
        self.phase_aware_shrinkage = bool(phase_aware_shrinkage)
        self._base_dim = 24 if feature_version == "v6" else 18
        self.weights: list[float] = [0.0] * (self._base_dim + 2)

    def _features(self, obs: PlayerObservation) -> list[float]:
        if self.feature_version == "v6":
            base = extract_v6_belief_features(obs, include_history=True)
        else:
            base = extract_v4_belief_features(obs, include_history=True)
        if obs.last_claim is None:
            return base + [0.0, 0.0]
        ev_decay = max(self.recency_decay, 0.90) if self.recency_weighted_shrinkage else self.recency_decay
        use_phase = self.phase_aware_shrinkage or self.feature_version == "v6"
        post = infer_opponent_posteriors(
            obs,
            archetypes=self.archetypes,
            recency_decay=self.recency_decay,
            event_recency_decay=ev_decay,
            phase_aware=use_phase,
        )[obs.last_claim.claimer_seat]
        p_bayes = _compute_bayes_bluff_prob(
            obs,
            post,
            self.archetypes,
            self.recency_decay,
            phase_aware=use_phase,
            recency_weighted_shrinkage=self.recency_weighted_shrinkage,
        )
        ent = -sum(v * math.log(max(1e-12, v)) for v in post.values())
        max_ent = math.log(max(2, len(post)))
        conf = max(0.0, min(1.0, 1.0 - ent / max_ent))
        return base + [_logit(p_bayes), conf]

    def predict(self, obs: PlayerObservation) -> float:
        if obs.last_claim is None:
            return 0.0
        if (obs.hand_capacity_prior or 0.0) <= 0.0:
            return 1.0
        x = self._features(obs)
        return _sigmoid(sum(w * xi for w, xi in zip(self.weights, x)))

    def fit(
        self,
        samples: Sequence[tuple[PlayerObservation, int]],
        lr: float = 0.04,
        epochs: int = 25,
        l2: float = 5e-3,
        *,
        monotonic_reveals: bool = False,
    ) -> None:
        """Fit residual calibration anchored around exact Bayes logit (w[bayes_idx] regularized toward 1.0).

        For `feature_version="v6"`, only the 8 orthogonal active weights
        `V6_ACTIVE_BELIEF_WEIGHT_INDICES = (0, 8, 13, 18, 19, 23, 24, 25)` are updated
        (18 collinear/phase-blind/global-prior residual weights remain strictly 0.0), using
        deterministic full-batch convex gradient descent over non-forced decision steps
        (`len(obs.legal_actions) > 1`, falling back to all samples if empty), with L2 anchor
        regularization (`>=0.005`), residual shrinkage (`>=0.06`), `w[24]` anchored to 1.0
        (floor 0.90 if `monotonic_reveals`), `w[13], w[19], w[23] >= 0.0`, and `w[8] <= 0.0`.
        For `feature_version="v4"`, v4/v5 fitting behavior is preserved bit-for-bit.
        """
        sample_list = list(samples)
        total_dim = self._base_dim + 2
        bayes_idx = self._base_dim
        w = [0.0] * total_dim
        w[bayes_idx] = 1.0
        if self.feature_version == "v6":
            non_forced = [(obs, y) for obs, y in sample_list if len(obs.legal_actions) > 1]
            fit_samples = non_forced if non_forced else sample_list
            feats = [(self._features(obs), float(y)) for obs, y in fit_samples]
            if not feats:
                self.weights = w
                return
            active_indices = V6_ACTIVE_BELIEF_WEIGHT_INDICES
            w_bayes_floor = 0.90 if monotonic_reveals else 0.85
            mono_pos_indices: tuple[int, ...] = (13, 19, 23)
            reg_anchor = max(l2, 0.005)
            reg_resid = max(l2 * 12.0, 0.06)
            n = len(feats)
            steps = max(200, int(epochs) * 8)
            batch_lr = 0.5
            for _ in range(steps):
                grads = {j: 0.0 for j in active_indices}
                for x, y in feats:
                    z = sum(w[j] * x[j] for j in active_indices)
                    err = _sigmoid(z) - y
                    for j in active_indices:
                        grads[j] += err * x[j]
                for j in active_indices:
                    target = 1.0 if j == bayes_idx else 0.0
                    reg_scale = reg_anchor if j in (0, bayes_idx) else reg_resid
                    w[j] -= batch_lr * (grads[j] / n + reg_scale * (w[j] - target))
                w[bayes_idx] = max(w_bayes_floor, min(1.35, w[bayes_idx]))
                if monotonic_reveals:
                    for idx in mono_pos_indices:
                        if w[idx] < 0.0:
                            w[idx] = 0.0
                    if w[8] > 0.0:
                        w[8] = 0.0
            self.weights = w
            return

        feats = [(self._features(obs), float(y)) for obs, y in sample_list]

        w_bayes_floor = 0.85 if monotonic_reveals else 0.75
        mono_indices = (9, 13)
        for ep in range(epochs):
            step_lr = lr / (1.0 + 0.10 * ep)
            for x, y in feats:
                p = _sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
                err = p - y
                for j in range(len(w)):
                    target = 1.0 if j == bayes_idx else 0.0
                    reg_scale = (l2 * 2.0) if j == bayes_idx else l2
                    w[j] -= step_lr * (err * x[j] + reg_scale * (w[j] - target))
            w[bayes_idx] = max(w_bayes_floor, min(1.35, w[bayes_idx]))
            if monotonic_reveals:
                # Enforce non-negativity on same-bucket & recent revealed bluff rates only.
                for idx in mono_indices:
                    if w[idx] < 0.0:
                        w[idx] = 0.0
        self.weights = w

    def save(self, path: str | Path, *, method_version: str = "adaptive_v4") -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "contract": current_contract(method_version),
            "method_version": method_version,
            "recency_decay": self.recency_decay,
            "recency_weighted_shrinkage": self.recency_weighted_shrinkage,
            "archetype_ids": [spec.archetype_id for spec in self.archetypes],
            "weights": [round(float(w), 6) for w in self.weights],
        }
        if self.feature_version != "v4" or self.phase_aware_shrinkage:
            payload["feature_version"] = self.feature_version
            payload["phase_aware_shrinkage"] = self.phase_aware_shrinkage
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, method_version: str | None = None) -> CalibratedPosteriorBelief:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if method_version is not None:
            require_contract(data, f"{method_version} calibrated posterior", method_version=method_version)
        else:
            require_supported_contract(data, "calibrated posterior")
        arch_ids = data.get("archetype_ids")
        if isinstance(arch_ids, list) and arch_ids:
            archetypes = tuple(ARCHETYPE_BY_ID[aid] for aid in arch_ids)
        else:
            archetypes = V4_TRAIN_ARCHETYPES
        feature_version = str(data.get("feature_version", "v4"))
        phase_aware_shrinkage = bool(data.get("phase_aware_shrinkage", feature_version == "v6"))
        model = cls(
            archetypes=archetypes,
            recency_decay=float(data.get("recency_decay", 0.90)),
            recency_weighted_shrinkage=bool(data.get("recency_weighted_shrinkage", False)),
            feature_version=feature_version,
            phase_aware_shrinkage=phase_aware_shrinkage,
        )
        expected_dim = 26 if feature_version == "v6" else 20
        weights = [float(v) for v in data["weights"]]
        if len(weights) != expected_dim or not all(math.isfinite(w) for w in weights):
            raise ValueError(f"CalibratedPosteriorBelief ({feature_version}) weights must contain {expected_dim} finite floats.")
        model.weights = weights
        return model


def _sample_from_posterior(
    dist: dict[str, float], archetypes: Sequence[ArchetypeSpec], rng: random.Random
) -> ArchetypeSpec:
    u = rng.random()
    acc = 0.0
    for spec in archetypes:
        acc += dist[spec.archetype_id]
        if u <= acc:
            return spec
    return archetypes[-1]


def sample_posterior_rollout_state(
    obs: PlayerObservation,
    seat_specs: dict[int, ArchetypeSpec],
    seed: int,
    target_bluff_prob: float | None = None,
    force_bluff: bool | None = None,
) -> LiarsBarEngine:
    """Exact O(1) constructive hidden-world sampler matching target posterior bluff probability.

    Preserves exact 20-card deck conservation and observer's known cards, while ensuring
    that the rollout world's `pending_play.is_bluff` frequency matches `target_bluff_prob`
    (respecting exact combinatorial impossibility when remaining truth < claimed_count).
    """
    rng = random.Random(seed)
    statuses = sorted(obs.players_public_status, key=lambda p: p.seat)
    sim = LiarsBarEngine(game_id="posterior_rollout", game_seed=_derive_seed(seed, "future"), record_truth=False)
    sim.alive = [p.alive for p in statuses]
    sim.shots_taken = [p.shots_taken for p in statuses]
    sim.fatal_chamber_slot = [
        rng.randint(p.shots_taken + 1, p.max_chambers) if p.alive else p.shots_taken
        for p in statuses
    ]
    deck = sim._build_full_deck()
    for card in obs.own_hand + obs.own_played_cards_this_round:
        deck.remove(card)
    rng.shuffle(deck)

    sim.hands = [[] for _ in statuses]
    sim.played_cards_this_round = [[] for _ in statuses]
    sim.round_id, sim.step_id, sim.target_rank = obs.round_id, obs.step_id, obs.target_rank
    sim.current_turn_seat = obs.observer_seat
    sim.current_round_history = list(obs.current_round_history)
    sim.past_public_actions = list(obs.past_public_actions)
    sim.past_rounds_history = list(obs.past_rounds_history)
    sim.pending_play = None

    for p in statuses:
        if p.alive and p.seat == obs.observer_seat:
            sim.hands[p.seat] = list(obs.own_hand)
            sim.played_cards_this_round[p.seat] = list(obs.own_played_cards_this_round)

    claimer_seat = obs.last_claim.claimer_seat if obs.last_claim is not None else None
    if claimer_seat is not None:
        claim = obs.last_claim
        assert claim is not None
        truth_pool = [c for c in deck if is_card_truthful(c, obs.target_rank)]
        false_pool = [c for c in deck if not is_card_truthful(c, obs.target_rank)]
        can_truth = len(truth_pool) >= claim.claimed_count
        can_bluff = len(false_pool) >= 1 and len(deck) >= claim.claimed_count

        if target_bluff_prob is None:
            cap = obs.hand_capacity_prior if obs.hand_capacity_prior is not None else 0.5
            claimer_shots = next(p.shots_taken for p in statuses if p.seat == claimer_seat)
            p_bluff = _archetype_bayes_bluff_prob(
                seat_specs[claimer_seat], claim.claimed_count, cap, claimer_shots
            )
        else:
            p_bluff = target_bluff_prob

        if can_truth and can_bluff:
            if force_bluff is not None:
                want_bluff = bool(force_bluff)
            else:
                want_bluff = rng.random() < _clamp(p_bluff, eps=0.01)
        elif can_bluff:
            want_bluff = True
        else:
            want_bluff = False

        if not want_bluff:
            rng.shuffle(truth_pool)
            chosen_play = truth_pool[: claim.claimed_count]
            for c in chosen_play:
                deck.remove(c)
        else:
            rng.shuffle(false_pool)
            first_false = false_pool[0]
            deck.remove(first_false)
            rng.shuffle(deck)
            rest = [deck.pop() for _ in range(claim.claimed_count - 1)]
            chosen_play = [first_false] + rest

        rng.shuffle(deck)
        claimer_rem = [deck.pop() for _ in range(claim.claimer_remaining_cards)]
        already_before = max(0, sim.hand_size - claim.claimer_remaining_cards - claim.claimed_count)
        earlier_cards = [deck.pop() for _ in range(already_before)]
        sim.hands[claimer_seat] = list(sort_cards(claimer_rem))
        sim.played_cards_this_round[claimer_seat] = earlier_cards + list(sort_cards(chosen_play))
        sim.pending_play = PendingPlayTruth(
            round_id=claim.round_id,
            step_id=claim.step_id,
            claimer_seat=claim.claimer_seat,
            claimed_rank=claim.claimed_rank,
            actual_cards=sort_cards(chosen_play),
        )

    for p in statuses:
        if not p.alive or p.seat == obs.observer_seat or p.seat == claimer_seat:
            continue
        sim.hands[p.seat] = list(sort_cards([deck.pop() for _ in range(p.hand_count)]))
        sim.played_cards_this_round[p.seat] = [deck.pop() for _ in range(sim.hand_size - p.hand_count)]

    return sim


def _clone_sim(state: LiarsBarEngine) -> LiarsBarEngine:
    sim = copy.copy(state)
    for name in (
        "alive",
        "shots_taken",
        "fatal_chamber_slot",
        "current_round_history",
        "past_rounds_history",
        "past_public_actions",
    ):
        setattr(sim, name, list(getattr(state, name)))
    sim.hands = [list(hand) for hand in state.hands]
    sim.played_cards_this_round = [list(cards) for cards in state.played_cards_this_round]
    sim.step_truth_logs = []
    return sim


def _next_active_seat(obs: PlayerObservation) -> int | None:
    by_seat = {p.seat: p for p in obs.players_public_status}
    for offset in (1, 2, 3):
        s = (obs.observer_seat + offset) % 4
        p = by_seat[s]
        if p.alive and p.hand_count > 0:
            return s
    return None


class PosteriorAdaptiveBot(BaseAgent):
    """Alive-count-coupled, opponent-adapting Bayesian bot using only public observation history."""

    def __init__(
        self,
        name: str = "v4_posterior_adaptive",
        archetypes: Sequence[ArchetypeSpec] = V4_TRAIN_ARCHETYPES,
        seed: int = 42,
        recency_decay: float = 0.90,
        belief_fn: Callable[[PlayerObservation], float] | None = None,
        mix_play_style: bool = True,
    ) -> None:
        super().__init__(name=name, style_tag="posterior_adaptive")
        self.archetypes = tuple(archetypes)
        self.seed = seed
        self.recency_decay = recency_decay
        self.belief_fn = belief_fn
        self.mix_play_style = mix_play_style
        self._spec_by_id = {s.archetype_id: s for s in self.archetypes}

    def predict_bluff_prob(self, obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if self.belief_fn is not None:
            return float(self.belief_fn(obs))
        return posterior_bluff_probability(obs, archetypes=self.archetypes, recency_decay=self.recency_decay)

    def select_action(self, obs: PlayerObservation) -> Tuple[CandidateAction, AgentDecisionRecord]:
        rng = random.Random(_derive_seed(self.seed, obs.round_id, obs.step_id, obs.observer_seat))
        bluff_prob = self.predict_bluff_prob(obs)
        challenge_actions = [a for a in obs.legal_actions if a.action_type == "CHALLENGE"]
        truthful, pure_bluff, mixed_bluff = split_play_actions(obs)
        all_bluffs = pure_bluff + mixed_bluff

        num_alive = sum(1 for p in obs.players_public_status if p.alive)
        other_active = sum(
            1 for p in obs.players_public_status if p.alive and p.hand_count > 0 and p.seat != obs.observer_seat
        )
        own_lethal = obs.own_next_shot_lethal_prob
        posteriors = infer_opponent_posteriors(obs, archetypes=self.archetypes, recency_decay=self.recency_decay)
        prof = extract_count_conditioned_profile(obs)

        # Estimate next active opponent's count-conditioned voluntary challenge tendencies
        # combining Bayesian archetype posterior + direct Beta-Binomial shrinkage on public events.
        next_seat = _next_active_seat(obs)
        next_single_ch = 0.22
        next_multi_ch = 0.30
        if next_seat is not None:
            npost = posteriors[next_seat]
            prior_s = sum(npost[aid] * self._spec_by_id[aid].single_challenge_base for aid in npost)
            prior_m = sum(npost[aid] * self._spec_by_id[aid].multi_challenge_base for aid in npost)
            nprof = prof[str(next_seat)]
            s_opp, s_ch = nprof["single_challenge_opps"], nprof["single_challenges"]
            m_opp, m_ch = nprof["multi_challenge_opps"], nprof["multi_challenges"]
            next_single_ch = (s_ch + 2.0 * prior_s) / (s_opp + 2.0)
            next_multi_ch = (m_ch + 2.0 * prior_m) / (m_opp + 2.0)

        # Playing a bluff that empties our hand while <=1 other player holds cards triggers
        # a 100% forced challenge (0% survival); exclude such bluffs whenever CHALLENGE is legal.
        non_suicidal_bluffs = [
            a for a in all_bluffs
            if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
        ]

        if challenge_actions:
            if len(obs.legal_actions) == 1 or (not truthful and not non_suicidal_bluffs):
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

            # Alive-count-coupled challenge discipline:
            # - In 3-4p games, challenging while holding truth cards is a public good (bystanders free-ride);
            #   only challenge with truth cards when bluff certainty is overwhelming or claimer emptied hand.
            # - In 2p heads-up (zero-sum) or with 0 truth cards, exploit inferred tells sharply.
            claimer_empty = (obs.last_claim is not None and obs.last_claim.claimer_remaining_cards == 0)
            if truthful:
                if num_alive >= 4:
                    cutoff = 0.92 if not claimer_empty else 0.80
                elif num_alive == 3:
                    cutoff = 0.86 if not claimer_empty else 0.72
                else:
                    base_cut = 0.58 if len(truthful) == 1 else 0.68
                    cutoff = base_cut + 0.14 * max(0.0, own_lethal - 1.0 / 6.0)
                    if claimer_empty:
                        cutoff -= 0.08
            else:
                bluff_risk = min(next_single_ch, next_multi_ch)
                cutoff = 0.45 - 0.45 * (bluff_risk - 0.20)
                if num_alive == 2:
                    cutoff -= 0.08
            cutoff = min(0.97, max(0.18, cutoff))
            if bluff_prob is not None and bluff_prob >= cutoff:
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

        # Opponent-aware play selection:
        # - When playing truthful: bait whichever count-bucket the next seat hunts MORE!
        # - When forced to bluff: hide in whichever count-bucket the next seat hunts LESS!
        if truthful:
            single_t = [a for a in truthful if len(a.cards) == 1]
            multi_t = [a for a in truthful if len(a.cards) >= 2]
            if single_t and multi_t:
                if next_multi_ch > next_single_ch + 0.08:
                    chosen = rng.choice(multi_t)
                elif next_single_ch > next_multi_ch + 0.08:
                    chosen = rng.choice(single_t)
                elif own_lethal >= 0.40:
                    chosen = rng.choice(multi_t) if rng.random() < 0.70 else rng.choice(single_t)
                elif self.mix_play_style:
                    p_multi = 0.50 + max(-0.35, min(0.35, 1.8 * (next_multi_ch - next_single_ch)))
                    chosen = rng.choice(multi_t) if rng.random() < p_multi else rng.choice(single_t)
                else:
                    chosen = truthful[0]
            else:
                chosen = rng.choice(truthful)
            return chosen, self._record(obs, bluff_prob, chosen)

        bluff_pool = non_suicidal_bluffs or all_bluffs
        single_b = [a for a in bluff_pool if len(a.cards) == 1]
        multi_b = [a for a in bluff_pool if len(a.cards) >= 2]
        if single_b and multi_b:
            chosen = rng.choice(multi_b) if next_multi_ch + 0.04 < next_single_ch else rng.choice(single_b)
        else:
            chosen = rng.choice(bluff_pool) if bluff_pool else obs.legal_actions[0]
        return chosen, self._record(obs, bluff_prob, chosen)

    def _record(
        self, obs: PlayerObservation, belief: float | None, action: CandidateAction
    ) -> AgentDecisionRecord:
        return AgentDecisionRecord(
            belief_bluff_prob=belief,
            belief_source="bayesian_posterior" if obs.last_claim else "none",
            estimated_opponent_style="unknown",
            rationale=describe_action(obs, action),
            rationale_source="action_description",
            opponent_profile=public_opponent_profile(obs),
        )


def evaluate_posterior_teacher_values(
    obs: PlayerObservation,
    archetypes: Sequence[ArchetypeSpec] = V4_TRAIN_ARCHETYPES,
    num_rollouts: int = 16,
    rollout_seed: int = 1000,
    recency_decay: float = 0.90,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    candidate_actions: Sequence[CandidateAction] | None = None,
) -> dict[str, float]:
    """v4 Calibrated History-Posterior Rollout Teacher (strictly observation-only)."""
    posteriors = infer_opponent_posteriors(obs, archetypes=archetypes, recency_decay=recency_decay)
    target_bluff_prob = None
    if obs.last_claim is not None:
        target_bluff_prob = (
            float(belief_fn(obs))
            if belief_fn is not None
            else posterior_bluff_probability(obs, archetypes=archetypes, recency_decay=recency_decay)
        )
    candidates = list(obs.legal_actions if candidate_actions is None else candidate_actions)
    legal = {a.action_id: a for a in obs.legal_actions}
    if not candidates or any(legal.get(a.action_id) != a for a in candidates) or len({a.action_id for a in candidates}) != len(candidates):
        raise ValueError("Candidates must be distinct legal actions from this observation.")
    totals: dict[str, float] = {a.action_id: 0.0 for a in candidates}

    for idx in range(num_rollouts):
        traj_seed = _derive_seed(rollout_seed, "v4_traj", idx)
        pick_rng = random.Random(_derive_seed(traj_seed, "pick_archetypes"))
        seat_specs: dict[int, ArchetypeSpec] = {}
        agents: list[BaseAgent] = []
        for seat in range(4):
            if seat == obs.observer_seat:
                agents.append(
                    PosteriorAdaptiveBot(
                        name="v4_teacher_actor",
                        archetypes=archetypes,
                        seed=_derive_seed(traj_seed, "actor", seat),
                        recency_decay=recency_decay,
                        belief_fn=belief_fn,
                    )
                )
            else:
                spec = _sample_from_posterior(posteriors[seat], archetypes, pick_rng)
                seat_specs[seat] = spec
                agents.append(
                    ParameterizedArchetypeBot(spec, seed=_derive_seed(traj_seed, "opp", seat))
                )

        base_state = sample_posterior_rollout_state(
            obs, seat_specs, _derive_seed(traj_seed, "world"), target_bluff_prob=target_bluff_prob
        )
        for action in candidates:
            sim = _clone_sim(base_state)
            sim_agents = copy.deepcopy(agents)
            res = sim.step(action)
            penalized = None if res is None else (res.penalized_seat == obs.observer_seat)
            while not sim.is_game_over():
                turn = sim.current_turn_seat
                turn_obs = sim.get_observation(turn)
                act, rec = sim_agents[turn].select_action(turn_obs)
                res = sim.step(act, rec)
                if penalized is None and res is not None:
                    penalized = (res.penalized_seat == obs.observer_seat)
            reward = 0.65 * (sim.winner_seat == obs.observer_seat) + 0.35 * (not penalized)
            totals[action.action_id] += reward / num_rollouts

    return totals


def generate_adaptive_v4_replays(
    num_games: int,
    base_seed: int,
    archetypes: Sequence[ArchetypeSpec] = V4_TRAIN_ARCHETYPES,
    prefix: str = "train_v4",
) -> list[GameReplayBundle]:
    """Generate deterministic full replays from the symmetric v4 archetype pool."""
    if num_games < 1:
        raise ValueError("num_games must be positive.")
    replays: list[GameReplayBundle] = []
    for index in range(num_games):
        game_id = f"{prefix}_{base_seed}_game_{index:05d}"
        env_seed = _derive_seed(base_seed, "v4_env", index)
        lineup_rng = random.Random(_derive_seed(base_seed, "v4_lineup", index))
        agents = [
            ParameterizedArchetypeBot(
                lineup_rng.choice(archetypes),
                seed=_derive_seed(base_seed, "v4_policy", index, seat),
            )
            for seat in range(4)
        ]
        engine = LiarsBarEngine(game_id=game_id, game_seed=env_seed)
        while not engine.is_game_over():
            obs = engine.get_observation()
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)
        replay = GameReplayBundle.from_engine(engine, [a.name for a in agents])
        verify_replay_determinism(replay, raise_on_error=True)
        replays.append(replay)
    return replays


def make_v4_action_sample(
    obs: PlayerObservation,
    action: CandidateAction,
    game_id: str,
    *,
    rollout_candidate_values: dict[str, float] | None = None,
    action_supervision_policy: dict[str, Any] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    """Build a contract-verified adaptive_v4 action training sample."""
    from liars_agent.training.action_supervision import make_action_supervision

    completion = json.dumps({"chosen_action_id": action.action_id}, ensure_ascii=False)
    validate_action_decision(obs, completion)
    sample: dict[str, Any] = {
        "task": "action",
        "sample_id": f"{game_id}_r{obs.round_id}_s{obs.step_id}_action",
        "game_id": game_id,
        "round_id": obs.round_id,
        "step_id": obs.step_id,
        "actor_seat": obs.observer_seat,
        "ablation_mode": obs.ablation_mode,
        "observation": obs.to_dict(),
        "system": SYSTEM_PROMPT_V4,
        "prompt": build_user_prompt(obs, include_count_profile=True),
        "completion": completion,
        "contract": current_contract("adaptive_v4"),
        **metadata,
    }
    if rollout_candidate_values is not None:
        sample["rollout_candidate_values"] = rollout_candidate_values
        sample["action_supervision"] = make_action_supervision(
            sample,
            rollout_candidate_values,
            action_supervision_policy,
            source=str(metadata.get("source", "calibrated_posterior_teacher_v4")),
        )
    return sample


def extract_v4_belief_samples(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_samples: int,
    seed: int = 42,
    actor_seat: int | None = None,
) -> list[dict[str, Any]]:
    """Extract true engine-labelled binary belief samples with v4 count-conditioned prompts."""
    bundles = [r.to_dict() if isinstance(r, GameReplayBundle) else r for r in replays]
    rows: list[dict[str, Any]] = []
    if not bundles:
        return rows
    queues = []
    for bundle in bundles:
        points = [
            p for p in bundle["steps"]
            if p["pending_claim_was_bluff"] is not None
            and (actor_seat is None or p["actor_seat"] == actor_seat)
        ]
        random.Random(_derive_seed(seed, "v4_belief_points", bundle["game_id"])).shuffle(points)
        queues.append((bundle["game_id"], points))
    while len(rows) < target_samples and any(points for _, points in queues):
        for game_id, points in queues:
            if not points or len(rows) == target_samples:
                continue
            point = points.pop()
            obs = PlayerObservation.from_dict(point["observation"])
            if obs.last_claim is None or obs.ablation_mode != "full":
                raise ValueError("Belief source must be a full observation with a pending claim.")
            label = point["pending_claim_was_bluff"]
            if not isinstance(label, bool):
                raise ValueError("Belief labels must be actual boolean engine truth.")
            rows.append(
                {
                    "task": "belief",
                    "sample_id": f"{game_id}_r{obs.round_id}_s{obs.step_id}_belief",
                    "game_id": game_id,
                    "round_id": obs.round_id,
                    "step_id": obs.step_id,
                    "actor_seat": obs.observer_seat,
                    "ablation_mode": "full",
                    "observation": obs.to_dict(),
                    "system": BELIEF_SYSTEM_PROMPT_V4,
                    "prompt": build_bluff_user_prompt(obs, include_count_profile=True),
                    "completion": str(int(label)),
                    "label": int(label),
                    "source": "engine_pending_claim_truth",
                    "contract": current_contract("adaptive_v4"),
                }
            )
    return rows


def _is_history_critical_point(obs: PlayerObservation) -> bool:
    """Mid/late-round decision where opponent reveal history directly impacts action value."""
    if obs.round_id < 3 or obs.last_claim is None:
        return False
    claimer = obs.last_claim.claimer_seat
    has_claimer_reveal = any(r.claimer_seat == claimer for r in obs.past_rounds_history)
    if not has_claimer_reveal:
        return False
    own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
    num_alive = sum(1 for p in obs.players_public_status if p.alive)
    return own_truth <= 1 or num_alive <= 2


def extract_v4_action_samples(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_samples: int,
    *,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    num_rollouts: int = 16,
    margin: float = 0.05,
    seed: int = 42,
    history_critical_ratio: float = 0.5,
    action_supervision_policy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract v4 action samples using the calibrated history-posterior rollout teacher."""
    bundles = [r.to_dict() if isinstance(r, GameReplayBundle) else r for r in replays]
    samples: list[dict[str, Any]] = []
    if not bundles or target_samples <= 0:
        return samples
    for index, bundle in enumerate(bundles):
        quota = target_samples // len(bundles) + (index < target_samples % len(bundles))
        if quota <= 0:
            continue
        raw_points = [p for p in bundle["steps"] if len(p["observation"]["legal_actions"]) > 1]
        rng = random.Random(_derive_seed(seed, "v4_action_points", bundle["game_id"]))
        critical_points = []
        regular_points = []
        for point in raw_points:
            obs = PlayerObservation.from_dict(point["observation"])
            if _is_history_critical_point(obs):
                critical_points.append((point, obs))
            else:
                regular_points.append((point, obs))
        rng.shuffle(critical_points)
        rng.shuffle(regular_points)

        crit_quota = min(len(critical_points), int(round(quota * max(0.0, min(1.0, history_critical_ratio)))))
        ordered = critical_points[:crit_quota] + regular_points + critical_points[crit_quota:]

        accepted = 0
        for _, obs in ordered:
            if accepted >= quota:
                break
            values = evaluate_posterior_teacher_values(
                obs,
                num_rollouts=num_rollouts,
                rollout_seed=_derive_seed(seed, "v4_teacher", bundle["game_id"], obs.round_id, obs.step_id),
                belief_fn=belief_fn,
            )
            best = max(obs.legal_actions, key=lambda a: (values[a.action_id], a.action_type, a.cards))
            advantage = values[best.action_id] - sum(values.values()) / len(values)
            if advantage < margin:
                continue
            samples.append(
                make_v4_action_sample(
                    obs,
                    best,
                    bundle["game_id"],
                    rollout_candidate_values=values,
                    action_supervision_policy=action_supervision_policy,
                    rollout_best_value=values[best.action_id],
                    rollout_advantage=advantage,
                    candidate_count=len(values),
                    teacher="calibrated_posterior_continuation_v4",
                    history_critical=_is_history_critical_point(obs),
                )
            )
            accepted += 1
    return samples


def _build_legal_actions_for_hand(
    own_hand: tuple[str, ...],
    *,
    include_challenge: bool = True,
) -> tuple[CandidateAction, ...]:
    actions: list[CandidateAction] = []
    aid = 0
    if include_challenge:
        actions.append(CandidateAction(action_id="A0", action_type="CHALLENGE"))
        aid = 1
    seen: set[tuple[str, ...]] = set()
    hand_list = list(sort_cards(own_hand))
    n = len(hand_list)
    for k in range(1, min(3, n) + 1):
        def _dfs(start: int, cur: list[str]) -> None:
            nonlocal aid
            if len(cur) == k:
                tup = tuple(cur)
                if tup not in seen:
                    seen.add(tup)
                    actions.append(CandidateAction(action_id=f"A{aid}", action_type="PLAY", cards=tup))
                    aid += 1
                return
            for i in range(start, n):
                cur.append(hand_list[i])
                _dfs(i + 1, cur)
                cur.pop()
        _dfs(0, [])
    return tuple(actions)


def build_v4_counterfactual_train_samples(
    num_pairs: int,
    *,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    seed: int = 42,
    num_rollouts: int = 16,
    action_supervision_policy: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build deterministic counterfactual history-contrast pairs strictly for the train split.

    Each pair holds the exact same current hand, target rank, and pending claim while
    flipping Seat 1's prior count-conditioned reveals between single-bluff/multi-truth
    and multi-bluff/single-truth, encouraging attention to cross-round public history.
    Returns `(samples, synthetic_train_game_ids)`.
    """
    if num_pairs <= 0:
        return [], []
    rng = random.Random(_derive_seed(seed, "v4_counterfactual_pairs"))
    samples: list[dict[str, Any]] = []
    game_ids: list[str] = []
    ranks = ("Q", "K", "A")

    for pair_idx in range(num_pairs):
        trank = ranks[pair_idx % 3]
        non_t = [r for r in ranks if r != trank]
        # Focus on critical 0-1 truth-card hands and 2-player / 3-player endgame states
        own_truth_cnt = pair_idx % 2
        hand_cards = [trank] * own_truth_cnt + [rng.choice(non_t) for _ in range(5 - own_truth_cnt)]
        own_hand = sort_cards(hand_cards)
        claimed_count = rng.choice((1, 2, 2, 3))
        num_alive = rng.choice((2, 2, 3))
        own_shots = rng.randint(0, 3)

        statuses = (
            PlayerPublicInfo(seat=0, alive=True, hand_count=5, shots_taken=own_shots),
            PlayerPublicInfo(seat=1, alive=True, hand_count=5 - claimed_count, shots_taken=rng.randint(1, 3)),
            PlayerPublicInfo(seat=2, alive=(num_alive >= 3), hand_count=5 if num_alive >= 3 else 0, shots_taken=2 if num_alive >= 3 else 6),
            PlayerPublicInfo(seat=3, alive=False, hand_count=0, shots_taken=6),
        )
        claim = ClaimEvent(
            round_id=6,
            step_id=2,
            claimer_seat=1,
            claimed_rank=trank,
            claimed_count=claimed_count,
            claimer_remaining_cards=5 - claimed_count,
        )
        cur_hist = (
            PublicEvent(6, 1, 1, "PLAY", claimed_count, trank, 5 - claimed_count),
        )
        legal = _build_legal_actions_for_hand(own_hand)
        past_actions = (
            PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
            PublicEvent(2, 1, 1, "PLAY", 2, "K", 3),
            PublicEvent(3, 1, 1, "PLAY", 3, "A", 2),
            PublicEvent(4, 1, 1, "PLAY", 1, "Q", 4),
            PublicEvent(5, 1, 1, "PLAY", 1, "A", 4),
        )
        hist_multi_truth = (
            RoundResolution(1, "Q", 1, 0, 2, ("Q", "Q"), False, False, 0, 0, 1, False),
            RoundResolution(2, "K", 1, 0, 2, ("K", "JOKER"), False, False, 0, 1, 2, False),
            RoundResolution(3, "A", 1, 0, 3, ("A", "A", "A"), False, False, 0, 2, 3, False),
            RoundResolution(4, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),
            RoundResolution(5, "A", 1, 0, 1, ("Q",), True, True, 1, 1, 2, False),
        )
        hist_multi_bluff = (
            RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
            RoundResolution(2, "K", 1, 0, 2, ("Q", "A"), True, True, 1, 1, 2, False),
            RoundResolution(3, "A", 1, 0, 3, ("Q", "K", "K"), True, True, 1, 2, 3, False),
            RoundResolution(4, "Q", 1, 0, 1, ("Q",), False, False, 0, 0, 1, False),
            RoundResolution(5, "A", 1, 0, 1, ("A",), False, False, 0, 1, 2, False),
        )

        for tag, past_res in (("mt", hist_multi_truth), ("mb", hist_multi_bluff)):
            gid = f"cf_v4_{seed}_{pair_idx:04d}_{tag}"
            game_ids.append(gid)
            obs = PlayerObservation(
                round_id=6,
                step_id=2,
                observer_seat=0,
                target_rank=trank,
                own_hand=own_hand,
                own_played_cards_this_round=(),
                players_public_status=statuses,
                last_claim=claim,
                current_round_history=cur_hist,
                past_rounds_history=past_res,
                legal_actions=legal,
                past_public_actions=past_actions,
                ablation_mode="full",
            )
            values = evaluate_posterior_teacher_values(
                obs,
                num_rollouts=num_rollouts,
                rollout_seed=_derive_seed(seed, "cf_teacher", pair_idx, tag),
                belief_fn=belief_fn,
            )
            best = max(obs.legal_actions, key=lambda a: (values[a.action_id], a.action_type, a.cards))
            advantage = values[best.action_id] - sum(values.values()) / len(values)
            samples.append(
                make_v4_action_sample(
                    obs,
                    best,
                    gid,
                    rollout_candidate_values=values,
                    action_supervision_policy=action_supervision_policy,
                    rollout_best_value=values[best.action_id],
                    rollout_advantage=advantage,
                    candidate_count=len(values),
                    teacher="calibrated_posterior_continuation_v4",
                    source="v4_counterfactual_history_pair",
                    history_critical=True,
                )
            )
    return samples, game_ids


# ---------------------------------------------------------------------------
# adaptive_v5: Belief-coupled challenge discipline, hand-clearing, and
# stratified teacher generation addressing v4's truth-card shortcut flaws.
# ---------------------------------------------------------------------------


class PosteriorAdaptiveBotV5(BaseAgent):
    """v5 Bayesian adaptive bot fixing truth-card challenge passivity, zero-truth panic, and hand clearing."""

    def __init__(
        self,
        name: str = "v5_posterior_adaptive",
        archetypes: Sequence[ArchetypeSpec] = V5_TRAIN_ARCHETYPES,
        seed: int = 42,
        recency_decay: float = 0.75,
        recency_weighted_shrinkage: bool = True,
        belief_fn: Callable[[PlayerObservation], float] | None = None,
        mix_play_style: bool = True,
    ) -> None:
        super().__init__(name=name, style_tag="posterior_adaptive_v5")
        self.archetypes = tuple(archetypes)
        self.seed = seed
        self.recency_decay = recency_decay
        self.recency_weighted_shrinkage = bool(recency_weighted_shrinkage)
        self.belief_fn = belief_fn
        self.mix_play_style = mix_play_style
        self._spec_by_id = {s.archetype_id: s for s in self.archetypes}

    def predict_bluff_prob(self, obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            return 1.0
        if self.belief_fn is not None:
            return float(self.belief_fn(obs))
        return posterior_bluff_probability(
            obs,
            archetypes=self.archetypes,
            recency_decay=self.recency_decay,
            recency_weighted_shrinkage=self.recency_weighted_shrinkage,
        )

    def select_action(self, obs: PlayerObservation) -> Tuple[CandidateAction, AgentDecisionRecord]:
        rng = random.Random(_derive_seed(self.seed, obs.round_id, obs.step_id, obs.observer_seat))
        bluff_prob = self.predict_bluff_prob(obs)
        challenge_actions = [a for a in obs.legal_actions if a.action_type == "CHALLENGE"]
        truthful, pure_bluff, mixed_bluff = split_play_actions(obs)
        all_bluffs = pure_bluff + mixed_bluff

        num_alive = sum(1 for p in obs.players_public_status if p.alive)
        other_active = sum(
            1 for p in obs.players_public_status if p.alive and p.hand_count > 0 and p.seat != obs.observer_seat
        )
        own_lethal = obs.own_next_shot_lethal_prob
        own_truth_cnt = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
        ev_decay = max(self.recency_decay, 0.90) if self.recency_weighted_shrinkage else self.recency_decay
        posteriors = infer_opponent_posteriors(
            obs, archetypes=self.archetypes, recency_decay=self.recency_decay, event_recency_decay=ev_decay
        )
        prof = extract_count_conditioned_profile(obs)

        next_seat = _next_active_seat(obs)
        next_single_ch = 0.22
        next_multi_ch = 0.28
        next_m_opp = 0
        if next_seat is not None:
            npost = posteriors[next_seat]
            prior_s = sum(npost[aid] * self._spec_by_id[aid].single_challenge_base for aid in npost)
            prior_m = sum(npost[aid] * self._spec_by_id[aid].multi_challenge_base for aid in npost)
            nprof = prof[str(next_seat)]
            s_opp, s_ch = nprof["single_challenge_opps"], nprof["single_challenges"]
            m_opp, m_ch = nprof["multi_challenge_opps"], nprof["multi_challenges"]
            next_m_opp = m_opp
            next_single_ch = (s_ch + 2.0 * prior_s) / (s_opp + 2.0)
            next_multi_ch = (m_ch + 2.0 * prior_m) / (m_opp + 2.0)

        non_suicidal_bluffs = [
            a for a in all_bluffs
            if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
        ]
        non_suicidal_pure_bluffs = [
            a for a in pure_bluff
            if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
        ]

        if challenge_actions:
            if len(obs.legal_actions) == 1 or (not truthful and not non_suicidal_bluffs):
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

            assert obs.last_claim is not None
            claimer_rem = obs.last_claim.claimer_remaining_cards
            claimer_empty = (claimer_rem == 0)
            clear_threat = claimer_empty or (claimer_rem <= 2 and obs.last_claim.claimed_count >= 2)
            lethal_excess = max(0.0, own_lethal - 1.0 / 6.0)

            if truthful:
                if num_alive >= 4:
                    base = 0.72 if claimer_empty else (0.76 if clear_threat else 0.80)
                    cutoff = base + 0.10 * lethal_excess
                elif num_alive == 3:
                    base = 0.68 if claimer_empty else (0.72 if clear_threat else 0.75)
                    cutoff = base + 0.10 * lethal_excess
                else:
                    base = 0.62 if own_truth_cnt == 1 else 0.68
                    threat_adj = 0.06 if claimer_empty else (0.04 if clear_threat else 0.0)
                    cutoff = base - threat_adj + 0.12 * lethal_excess
                cutoff = min(0.94, max(0.58, cutoff))
            else:
                # Anti-panic rationality floor: when holding 0 truth cards, challenging risks
                # (1 - p_bluff) immediately whereas bluffing risks only min(next_single_ch, next_multi_ch).
                min_hunt_prob = min(next_single_ch, next_multi_ch)
                cutoff = 0.72 - 0.65 * min_hunt_prob - (0.06 if num_alive == 2 else 0.0)
                cutoff = min(0.72, max(0.38, cutoff))

            if bluff_prob is not None and bluff_prob >= cutoff:
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

        # Priority 1: Always clear hand immediately when remaining <=3 cards are 100% truth
        if truthful:
            truth_clears = [a for a in truthful if len(a.cards) == len(obs.own_hand)]
            if truth_clears:
                chosen = truth_clears[0]
                return chosen, self._record(obs, bluff_prob, chosen)

            # Priority 2: Split 2-card vs 3-card pure-junk dump thresholds (P2-8):
            # 2-card pure-junk setups have much stronger capacity disguise than 3-card dumps.
            pure_2c_setups = [
                a for a in non_suicidal_pure_bluffs
                if len(a.cards) == 2 and (len(obs.own_hand) - 2 == own_truth_cnt) and own_truth_cnt <= 3
            ]
            pure_3c_setups = [
                a for a in non_suicidal_pure_bluffs
                if len(a.cards) == 3 and (len(obs.own_hand) - 3 == own_truth_cnt) and own_truth_cnt <= 3
            ]
            if (
                pure_2c_setups
                and (
                    (next_m_opp >= 1 and next_multi_ch <= 0.24)
                    or (next_m_opp == 0 and next_multi_ch <= 0.22)
                )
                and (own_lethal < 0.35 or num_alive == 2)
            ):
                p_dump = 0.40 if num_alive == 2 else 0.26
                if self.mix_play_style and rng.random() < p_dump:
                    chosen = min(pure_2c_setups, key=lambda a: a.action_id)
                    return chosen, self._record(obs, bluff_prob, chosen)
            elif (
                pure_3c_setups
                and next_m_opp >= 2
                and next_multi_ch <= 0.16
                and (own_lethal < 0.35 or num_alive == 2)
            ):
                p_dump = 0.35 if num_alive == 2 else 0.22
                if self.mix_play_style and rng.random() < p_dump:
                    chosen = min(pure_3c_setups, key=lambda a: a.action_id)
                    return chosen, self._record(obs, bluff_prob, chosen)

            # Priority 3: Truthful play preserving reserve truth cards (avoid self-inflicted truth=0)
            has_junk = own_truth_cnt < len(obs.own_hand)
            reserve_truth = [a for a in truthful if len(a.cards) < own_truth_cnt]
            truth_pool = (
                reserve_truth
                if (has_junk and reserve_truth and not (next_multi_ch > next_single_ch + 0.14))
                else truthful
            )
            single_t = [a for a in truth_pool if len(a.cards) == 1]
            multi_t = [a for a in truth_pool if len(a.cards) >= 2]
            if single_t and multi_t:
                if next_multi_ch > next_single_ch + 0.10:
                    chosen = rng.choice(multi_t)
                elif next_single_ch > next_multi_ch + 0.10:
                    chosen = rng.choice(single_t)
                elif self.mix_play_style:
                    p_multi = 0.42 + max(-0.28, min(0.32, 1.5 * (next_multi_ch - next_single_ch)))
                    chosen = rng.choice(multi_t) if rng.random() < p_multi else rng.choice(single_t)
                else:
                    chosen = single_t[0]
            else:
                chosen = rng.choice(truth_pool)
            return chosen, self._record(obs, bluff_prob, chosen)

        # Priority 4: Zero-truth disciplined bluffing in the safer count bucket
        bluff_pool = non_suicidal_pure_bluffs or non_suicidal_bluffs or all_bluffs
        single_b = [a for a in bluff_pool if len(a.cards) == 1]
        multi_b = [a for a in bluff_pool if len(a.cards) >= 2]
        if single_b and multi_b:
            chosen = rng.choice(multi_b) if next_multi_ch + 0.04 < next_single_ch else rng.choice(single_b)
        else:
            chosen = rng.choice(bluff_pool) if bluff_pool else obs.legal_actions[0]
        return chosen, self._record(obs, bluff_prob, chosen)

    def _record(
        self, obs: PlayerObservation, belief: float | None, action: CandidateAction
    ) -> AgentDecisionRecord:
        return AgentDecisionRecord(
            belief_bluff_prob=belief,
            belief_source="bayesian_posterior" if obs.last_claim else "none",
            estimated_opponent_style="unknown",
            rationale=describe_action(obs, action),
            rationale_source="action_description",
            opponent_profile=public_opponent_profile(obs),
        )


def evaluate_v5_posterior_teacher_values(
    obs: PlayerObservation,
    archetypes: Sequence[ArchetypeSpec] = V5_TRAIN_ARCHETYPES,
    num_rollouts: int = 24,
    rollout_seed: int = 1000,
    recency_decay: float = 0.75,
    recency_weighted_shrinkage: bool = True,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    candidate_actions: Sequence[CandidateAction] | None = None,
    win_weight: float = 0.70,
    challenge_hit_weight: float = 0.15,
) -> dict[str, float]:
    """v5 Calibrated History-Posterior Rollout Teacher with PosteriorAdaptiveBotV5 continuation.

    Mixed reward stays strictly within [0, 1]:
    - When holding >=1 truth card: `win_weight * won + surv_weight * survived_round + challenge_hit_weight * challenge_hit`
      (default 0.70 / 0.15 / 0.15), counteracting the 4-player public-good passivity bias so high-belief bluffs get challenged.
    - When holding 0 truth cards: normalized `(win_weight, surv_weight)` without subsidizing low-belief panic challenges.
    """
    if not (0.0 <= challenge_hit_weight < 1.0 and 0.0 < win_weight <= 1.0 and win_weight + challenge_hit_weight <= 1.0 + 1e-12):
        raise ValueError("win_weight and challenge_hit_weight must be valid convex weights in [0, 1].")
    ev_decay = max(recency_decay, 0.90) if recency_weighted_shrinkage else recency_decay
    posteriors = infer_opponent_posteriors(
        obs, archetypes=archetypes, recency_decay=recency_decay, event_recency_decay=ev_decay
    )
    target_bluff_prob = None
    if obs.last_claim is not None:
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            target_bluff_prob = 1.0
        else:
            target_bluff_prob = (
                float(belief_fn(obs))
                if belief_fn is not None
                else posterior_bluff_probability(
                    obs,
                    archetypes=archetypes,
                    recency_decay=recency_decay,
                    recency_weighted_shrinkage=recency_weighted_shrinkage,
                )
            )
    candidates = list(obs.legal_actions if candidate_actions is None else candidate_actions)
    legal = {a.action_id: a for a in obs.legal_actions}
    if (
        not candidates
        or any(legal.get(a.action_id) != a for a in candidates)
        or len({a.action_id for a in candidates}) != len(candidates)
    ):
        raise ValueError("Candidates must be distinct legal actions from this observation.")
    totals: dict[str, float] = {a.action_id: 0.0 for a in candidates}
    had_truth = any(is_card_truthful(c, obs.target_rank) for c in obs.own_hand)
    base_surv = max(0.0, 1.0 - float(win_weight) - float(challenge_hit_weight))
    if had_truth:
        eff_win = float(win_weight)
        eff_surv = base_surv
        eff_chal = float(challenge_hit_weight)
    else:
        denom = max(1e-12, float(win_weight) + base_surv)
        eff_win = float(win_weight) / denom
        eff_surv = base_surv / denom
        eff_chal = 0.0

    # Stratified quasi-Monte-Carlo bluff indicators eliminate binomial noise in Q(CHALLENGE)
    bluff_schedule: list[bool | None] = [None] * num_rollouts
    if target_bluff_prob is not None:
        clamped_p = _clamp(target_bluff_prob, eps=0.01)
        n_bluff = int(round(num_rollouts * clamped_p))
        n_bluff = max(0, min(num_rollouts, n_bluff))
        sched: list[bool | None] = [True] * n_bluff + [False] * (num_rollouts - n_bluff)
        random.Random(_derive_seed(rollout_seed, "v5_strat_bluff")).shuffle(sched)
        bluff_schedule = sched

    for idx in range(num_rollouts):
        traj_seed = _derive_seed(rollout_seed, "v5_traj", idx)
        pick_rng = random.Random(_derive_seed(traj_seed, "pick_archetypes"))
        seat_specs: dict[int, ArchetypeSpec] = {}
        agents: list[BaseAgent] = []
        for seat in range(4):
            if seat == obs.observer_seat:
                agents.append(
                    PosteriorAdaptiveBotV5(
                        name="v5_teacher_actor",
                        archetypes=archetypes,
                        seed=_derive_seed(traj_seed, "actor", seat),
                        recency_decay=recency_decay,
                        recency_weighted_shrinkage=recency_weighted_shrinkage,
                        belief_fn=belief_fn,
                    )
                )
            else:
                spec = _sample_from_posterior(posteriors[seat], archetypes, pick_rng)
                seat_specs[seat] = spec
                agents.append(
                    ParameterizedArchetypeBot(spec, seed=_derive_seed(traj_seed, "opp", seat))
                )

        base_state = sample_posterior_rollout_state(
            obs,
            seat_specs,
            _derive_seed(traj_seed, "world"),
            target_bluff_prob=target_bluff_prob,
            force_bluff=bluff_schedule[idx],
        )
        for action in candidates:
            sim = _clone_sim(base_state)
            sim_agents = copy.deepcopy(agents)
            res = sim.step(action)
            penalized = None if res is None else (res.penalized_seat == obs.observer_seat)
            chal_hit = bool(
                action.action_type == "CHALLENGE"
                and res is not None
                and not res.forced_challenge
                and res.challenge_succeeded
            )
            while not sim.is_game_over():
                turn = sim.current_turn_seat
                turn_obs = sim.get_observation(turn)
                act, rec = sim_agents[turn].select_action(turn_obs)
                res = sim.step(act, rec)
                if penalized is None and res is not None:
                    penalized = (res.penalized_seat == obs.observer_seat)
            reward = (
                eff_win * (sim.winner_seat == obs.observer_seat)
                + eff_surv * (not penalized)
                + eff_chal * chal_hit
            )
            totals[action.action_id] += reward / num_rollouts

    return totals


def generate_adaptive_v5_replays(
    num_games: int,
    base_seed: int,
    archetypes: Sequence[ArchetypeSpec] = V5_TRAIN_ARCHETYPES,
    prefix: str = "train_v5",
    adaptive_seat_prob: float = 0.20,
    switcher_seat_prob: float = 0.15,
) -> list[GameReplayBundle]:
    """Generate deterministic v5 replays mixing archetypes, MidGameSwitcherBot seats, and PosteriorAdaptiveBotV5 seats."""
    if num_games < 1:
        raise ValueError("num_games must be positive.")
    if adaptive_seat_prob < 0.0 or switcher_seat_prob < 0.0 or adaptive_seat_prob + switcher_seat_prob > 1.0 + 1e-12:
        raise ValueError("adaptive_seat_prob and switcher_seat_prob must be >= 0 and sum to <= 1.0.")
    if switcher_seat_prob > 0.0 and len(archetypes) < 2:
        raise ValueError("switcher_seat_prob > 0 requires at least 2 archetypes.")
    replays: list[GameReplayBundle] = []
    for index in range(num_games):
        game_id = f"{prefix}_{base_seed}_game_{index:05d}"
        env_seed = _derive_seed(base_seed, "v5_env", index)
        lineup_rng = random.Random(_derive_seed(base_seed, "v5_lineup", index))
        agents: list[BaseAgent] = []
        for seat in range(4):
            seat_seed = _derive_seed(base_seed, "v5_policy", index, seat)
            u = lineup_rng.random()
            if adaptive_seat_prob > 0.0 and u < adaptive_seat_prob:
                agents.append(
                    PosteriorAdaptiveBotV5(
                        name=f"v5_adaptive_seat{seat}",
                        archetypes=archetypes,
                        seed=seat_seed,
                    )
                )
            elif switcher_seat_prob > 0.0 and u < adaptive_seat_prob + switcher_seat_prob:
                early_spec = lineup_rng.choice(archetypes)
                distinct_late = [
                    s for s in archetypes
                    if s.archetype_id != early_spec.archetype_id
                    and (
                        abs(s.obs_p_bluff_given_single - early_spec.obs_p_bluff_given_single) >= 0.20
                        or abs(s.obs_p_bluff_given_multi - early_spec.obs_p_bluff_given_multi) >= 0.20
                        or abs(s.single_challenge_base - early_spec.single_challenge_base) >= 0.25
                        or abs(s.multi_challenge_base - early_spec.multi_challenge_base) >= 0.25
                    )
                ]
                late_pool = distinct_late or [s for s in archetypes if s.archetype_id != early_spec.archetype_id]
                late_spec = lineup_rng.choice(late_pool)
                switch_round = lineup_rng.choice((3, 4, 5))
                agents.append(
                    MidGameSwitcherBot(
                        early_spec,
                        late_spec,
                        switch_round=switch_round,
                        seed=seat_seed,
                        name=f"v5_switcher_{early_spec.archetype_id}_to_{late_spec.archetype_id}_r{switch_round}",
                    )
                )
            else:
                agents.append(
                    ParameterizedArchetypeBot(lineup_rng.choice(archetypes), seed=seat_seed)
                )
        engine = LiarsBarEngine(game_id=game_id, game_seed=env_seed)
        while not engine.is_game_over():
            obs = engine.get_observation()
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)
        replay = GameReplayBundle.from_engine(engine, [a.name for a in agents])
        verify_replay_determinism(replay, raise_on_error=True)
        replays.append(replay)
    return replays


def make_v5_action_sample(
    obs: PlayerObservation,
    action: CandidateAction,
    game_id: str,
    *,
    teacher_p_bluff: float | None = None,
    rollout_candidate_values: dict[str, float] | None = None,
    action_supervision_policy: dict[str, Any] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    """Build a contract-verified adaptive_v5 belief-coupled action training sample."""
    from liars_agent.training.action_supervision import make_action_supervision

    if obs.last_claim is None:
        quantized_p = None
    else:
        if teacher_p_bluff is None:
            raw_p = posterior_bluff_probability(
                obs,
                archetypes=V5_TRAIN_ARCHETYPES,
                recency_decay=0.75,
                recency_weighted_shrinkage=True,
            )
        else:
            raw_p = float(teacher_p_bluff)
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            raw_p = 1.0
        quantized_p = quantize_bluff_prob(raw_p)

    completion = format_action_completion(
        action.action_id, method_version="adaptive_v5", p_bluff=quantized_p
    )
    validate_action_decision(obs, completion, method_version="adaptive_v5")
    system_prompt, user_prompt = action_prompt_for_method(obs, "adaptive_v5")
    sample: dict[str, Any] = {
        "task": "action",
        "sample_id": f"{game_id}_r{obs.round_id}_s{obs.step_id}_action",
        "game_id": game_id,
        "round_id": obs.round_id,
        "step_id": obs.step_id,
        "actor_seat": obs.observer_seat,
        "ablation_mode": obs.ablation_mode,
        "observation": obs.to_dict(),
        "system": system_prompt,
        "prompt": user_prompt,
        "completion": completion,
        "teacher_p_bluff": quantized_p,
        "contract": current_contract("adaptive_v5"),
        **metadata,
    }
    if rollout_candidate_values is not None:
        sample["rollout_candidate_values"] = rollout_candidate_values
        sample["action_supervision"] = make_action_supervision(
            sample,
            rollout_candidate_values,
            action_supervision_policy,
            source=str(metadata.get("source", "calibrated_posterior_teacher_v5")),
        )
    return sample


def extract_v5_belief_samples(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_samples: int,
    seed: int = 42,
    actor_seat: int | None = None,
) -> list[dict[str, Any]]:
    """Extract true engine-labelled binary belief samples with v5 contract & count-conditioned prompts."""
    bundles = [r.to_dict() if isinstance(r, GameReplayBundle) else r for r in replays]
    rows: list[dict[str, Any]] = []
    if not bundles:
        return rows
    queues = []
    for bundle in bundles:
        points = [
            p for p in bundle["steps"]
            if p["pending_claim_was_bluff"] is not None
            and (actor_seat is None or p["actor_seat"] == actor_seat)
        ]
        random.Random(_derive_seed(seed, "v5_belief_points", bundle["game_id"])).shuffle(points)
        queues.append((bundle["game_id"], points))
    while len(rows) < target_samples and any(points for _, points in queues):
        for game_id, points in queues:
            if not points or len(rows) == target_samples:
                continue
            point = points.pop()
            obs = PlayerObservation.from_dict(point["observation"])
            if obs.last_claim is None or obs.ablation_mode != "full":
                raise ValueError("Belief source must be a full observation with a pending claim.")
            label = point["pending_claim_was_bluff"]
            if not isinstance(label, bool):
                raise ValueError("Belief labels must be actual boolean engine truth.")
            system_prompt, user_prompt = belief_prompt_for_method(obs, "adaptive_v5")
            rows.append(
                {
                    "task": "belief",
                    "sample_id": f"{game_id}_r{obs.round_id}_s{obs.step_id}_belief",
                    "game_id": game_id,
                    "round_id": obs.round_id,
                    "step_id": obs.step_id,
                    "actor_seat": obs.observer_seat,
                    "ablation_mode": "full",
                    "observation": obs.to_dict(),
                    "system": system_prompt,
                    "prompt": user_prompt,
                    "completion": str(int(label)),
                    "label": int(label),
                    "source": "engine_pending_claim_truth",
                    "contract": current_contract("adaptive_v5"),
                }
            )
    return rows


def _classify_v5_decision_regime(
    obs: PlayerObservation,
    p_bluff: float | None,
) -> str:
    """Stratify v5 candidate points across the 4 decision regimes needed to prevent shortcut collapse."""
    own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
    num_alive = sum(1 for p in obs.players_public_status if p.alive)
    is_all_truth_clear = own_truth == len(obs.own_hand) and 1 <= len(obs.own_hand) <= 3
    if obs.last_claim is not None:
        if own_truth == 0:
            return "zero_truth"
        if (
            (p_bluff is not None and p_bluff >= 0.60)
            or (num_alive == 2 and p_bluff is not None and p_bluff >= 0.48)
        ):
            return "truth_challenge_critical"
    if is_all_truth_clear:
        return "endgame_clear"
    if obs.last_claim is not None and obs.last_claim.claimer_remaining_cards <= 2:
        return "truth_challenge_critical"
    if len(obs.own_hand) <= 3 or num_alive == 2:
        return "endgame_clear"
    return "regular"


def extract_v5_action_samples(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_samples: int,
    *,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    archetypes: Sequence[ArchetypeSpec] = V5_TRAIN_ARCHETYPES,
    recency_decay: float = 0.75,
    recency_weighted_shrinkage: bool = True,
    num_rollouts: int = 24,
    margin: float = 0.04,
    seed: int = 42,
    action_supervision_policy: dict[str, Any] | None = None,
    win_weight: float = 0.70,
    challenge_hit_weight: float = 0.15,
) -> list[dict[str, Any]]:
    """Extract stratified belief-coupled v5 action samples using the v5 posterior teacher."""
    bundles = [r.to_dict() if isinstance(r, GameReplayBundle) else r for r in replays]
    samples: list[dict[str, Any]] = []
    if not bundles or target_samples <= 0:
        return samples

    def _predict_p(obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            return 1.0
        if belief_fn is not None:
            return float(belief_fn(obs))
        return posterior_bluff_probability(
            obs,
            archetypes=archetypes,
            recency_decay=recency_decay,
            recency_weighted_shrinkage=recency_weighted_shrinkage,
        )

    for index, bundle in enumerate(bundles):
        quota = target_samples // len(bundles) + (index < target_samples % len(bundles))
        if quota <= 0:
            continue
        raw_points = [p for p in bundle["steps"] if len(p["observation"]["legal_actions"]) > 1]
        rng = random.Random(_derive_seed(seed, "v5_action_points", bundle["game_id"]))
        buckets: dict[str, list[tuple[PlayerObservation, float | None]]] = {
            "truth_challenge_critical": [],
            "zero_truth": [],
            "endgame_clear": [],
            "regular": [],
        }
        for point in raw_points:
            obs = PlayerObservation.from_dict(point["observation"])
            p_bluff = _predict_p(obs)
            regime = _classify_v5_decision_regime(obs, p_bluff)
            buckets[regime].append((obs, p_bluff))
        for items in buckets.values():
            rng.shuffle(items)

        # Stratified quota prioritizing truth-card challenge decisions, zero-truth discipline, and hand clears
        desired = {
            "truth_challenge_critical": int(round(quota * 0.35)),
            "zero_truth": int(round(quota * 0.20)),
            "endgame_clear": int(round(quota * 0.20)),
            "regular": quota,
        }
        ordered: list[tuple[str, PlayerObservation, float | None]] = []
        spillover: list[tuple[str, PlayerObservation, float | None]] = []
        for regime in ("truth_challenge_critical", "zero_truth", "endgame_clear", "regular"):
            items = buckets[regime]
            take = min(len(items), desired[regime])
            ordered.extend((regime, obs, pb) for obs, pb in items[:take])
            spillover.extend((regime, obs, pb) for obs, pb in items[take:])
        ordered.extend(spillover)

        accepted = 0
        for regime, obs, p_bluff in ordered:
            if accepted >= quota:
                break
            values = evaluate_v5_posterior_teacher_values(
                obs,
                archetypes=archetypes,
                num_rollouts=num_rollouts,
                rollout_seed=_derive_seed(seed, "v5_teacher", bundle["game_id"], obs.round_id, obs.step_id),
                recency_decay=recency_decay,
                recency_weighted_shrinkage=recency_weighted_shrinkage,
                belief_fn=belief_fn,
                win_weight=win_weight,
                challenge_hit_weight=challenge_hit_weight,
            )
            best = max(obs.legal_actions, key=lambda a: (values[a.action_id], a.action_type, a.cards))
            best_val = values[best.action_id]
            worst_val = min(values.values())
            advantage = best_val - sum(values.values()) / len(values)
            spread = best_val - worst_val
            own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
            is_all_truth_clear = own_truth == len(obs.own_hand) and 1 <= len(obs.own_hand) <= 3
            if is_all_truth_clear:
                keep = spread > 1e-9
            elif regime != "regular":
                keep = (advantage >= min(margin, 0.02)) or (
                    best.action_type == "CHALLENGE" and spread >= min(margin, 0.03)
                )
            else:
                keep = advantage >= margin
            if not keep:
                continue
            samples.append(
                make_v5_action_sample(
                    obs,
                    best,
                    bundle["game_id"],
                    teacher_p_bluff=p_bluff,
                    rollout_candidate_values=values,
                    action_supervision_policy=action_supervision_policy,
                    rollout_best_value=best_val,
                    rollout_advantage=advantage,
                    candidate_count=len(values),
                    teacher="calibrated_posterior_continuation_v5",
                    decision_regime=regime,
                    history_critical=(regime in ("truth_challenge_critical", "zero_truth")),
                )
            )
            accepted += 1
    return samples


def build_v5_counterfactual_train_samples(
    num_pairs: int,
    *,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    archetypes: Sequence[ArchetypeSpec] = V5_TRAIN_ARCHETYPES,
    recency_decay: float = 0.75,
    recency_weighted_shrinkage: bool = True,
    seed: int = 42,
    num_rollouts: int = 24,
    action_supervision_policy: dict[str, Any] | None = None,
    win_weight: float = 0.70,
    challenge_hit_weight: float = 0.15,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build 5-regime counterfactual train pairs breaking static shortcuts and training non-stationary adaptation.

    Allocation by `pair_idx % 20`:
    - 40% (0..7)   `cf_truth_challenge_flip`: >=1 truth card, honest vs habitual bluffer claimer.
    - 20% (8..11)  `cf_zero_truth_antipanic`: 0 truth cards, ultra-honest (-> bluff) vs bluffer (-> challenge).
    - 15% (12..14) `cf_mirror_count_tell`: 50/50 mirror count-tell (single-bluff vs multi-bluff claimer).
    - 15% (15..17) `cf_next_seat_exploit`: lead turn (`step_id=0, last_claim=None`) flipping next-seat hunting
                   (`SingleHunter` 4/4 on 1c, 0/4 on 2~3c vs `MultiHunter` 0/4 on 1c, 4/4 on 2~3c).
    - 10% (18..19) `cf_midgame_switch`: identical 3-truth / 3-bluff total reveals with reversed chronological order
                   (R1~3 truth -> R4~6 bluff vs R1~3 bluff -> R4~6 truth).
    """
    if num_pairs <= 0:
        return [], []
    rng = random.Random(_derive_seed(seed, "v5_counterfactual_pairs"))
    samples: list[dict[str, Any]] = []
    game_ids: list[str] = []
    ranks = ("Q", "K", "A")

    def _predict_p(obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            return 1.0
        if belief_fn is not None:
            return float(belief_fn(obs))
        p = posterior_bluff_probability(
            obs,
            archetypes=archetypes,
            recency_decay=recency_decay,
            recency_weighted_shrinkage=recency_weighted_shrinkage,
        )
        return 0.5 if p is None else float(p)

    for pair_idx in range(num_pairs):
        trank = ranks[pair_idx % 3]
        non_t = [r for r in ranks if r != trank]
        mod20 = pair_idx % 20
        if mod20 < 8:
            regime = "cf_truth_challenge_flip"
        elif mod20 < 12:
            regime = "cf_zero_truth_antipanic"
        elif mod20 < 15:
            regime = "cf_mirror_count_tell"
        elif mod20 < 18:
            regime = "cf_next_seat_exploit"
        else:
            regime = "cf_midgame_switch"

        if regime == "cf_next_seat_exploit":
            # Lead turn (step_id=0, last_claim=None): flip Seat 1 next-seat count-bucket hunting
            is_zero_truth_hide = (pair_idx % 2 == 0)
            if is_zero_truth_hide:
                hand_cards = [rng.choice(non_t) for _ in range(4)]
            else:
                hand_cards = [trank, trank, trank] + [rng.choice(non_t) for _ in range(2)]
            own_hand = sort_cards(hand_cards)
            num_alive = rng.choice((2, 2, 3))
            own_shots = rng.randint(0, 2)
            statuses = (
                PlayerPublicInfo(seat=0, alive=True, hand_count=len(own_hand), shots_taken=own_shots),
                PlayerPublicInfo(seat=1, alive=True, hand_count=5, shots_taken=rng.randint(1, 3)),
                PlayerPublicInfo(seat=2, alive=(num_alive >= 3), hand_count=5 if num_alive >= 3 else 0, shots_taken=1 if num_alive >= 3 else 6),
                PlayerPublicInfo(seat=3, alive=False, hand_count=0, shots_taken=6),
            )
            legal = _build_legal_actions_for_hand(own_hand, include_challenge=False)
            actions_single_hunter = (
                PublicEvent(1, 1, 0, "PLAY", 1, "Q", 4),
                PublicEvent(1, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(2, 1, 0, "PLAY", 2, "K", 3),
                PublicEvent(2, 2, 1, "PLAY", 2, "K", 3),
                PublicEvent(3, 1, 0, "PLAY", 1, "A", 4),
                PublicEvent(3, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(4, 1, 0, "PLAY", 2, "Q", 3),
                PublicEvent(4, 2, 1, "PLAY", 2, "Q", 3),
                PublicEvent(5, 1, 0, "PLAY", 1, "K", 4),
                PublicEvent(5, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(6, 1, 0, "PLAY", 2, "A", 3),
                PublicEvent(6, 2, 1, "PLAY", 2, "A", 3),
                PublicEvent(7, 1, 0, "PLAY", 1, "Q", 4),
                PublicEvent(7, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(8, 1, 0, "PLAY", 2, "K", 3),
                PublicEvent(8, 2, 1, "PLAY", 2, "K", 3),
            )
            res_single_hunter = (
                RoundResolution(1, "Q", 0, 1, 1, ("K",), True, True, 0, 0, 1, False),
                RoundResolution(3, "A", 0, 1, 1, ("A",), False, False, 1, 0, 1, False),
                RoundResolution(5, "K", 0, 1, 1, ("Q",), True, True, 0, 1, 2, False),
                RoundResolution(7, "Q", 0, 1, 1, ("Q",), False, False, 1, 1, 2, False),
            )
            actions_multi_hunter = (
                PublicEvent(1, 1, 0, "PLAY", 1, "Q", 4),
                PublicEvent(1, 2, 1, "PLAY", 1, "Q", 4),
                PublicEvent(2, 1, 0, "PLAY", 2, "K", 3),
                PublicEvent(2, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(3, 1, 0, "PLAY", 1, "A", 4),
                PublicEvent(3, 2, 1, "PLAY", 1, "A", 4),
                PublicEvent(4, 1, 0, "PLAY", 2, "Q", 3),
                PublicEvent(4, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(5, 1, 0, "PLAY", 1, "K", 4),
                PublicEvent(5, 2, 1, "PLAY", 1, "K", 4),
                PublicEvent(6, 1, 0, "PLAY", 2, "A", 3),
                PublicEvent(6, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
                PublicEvent(7, 1, 0, "PLAY", 1, "Q", 4),
                PublicEvent(7, 2, 1, "PLAY", 1, "Q", 4),
                PublicEvent(8, 1, 0, "PLAY", 2, "K", 3),
                PublicEvent(8, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
            )
            res_multi_hunter = (
                RoundResolution(2, "K", 0, 1, 2, ("Q", "A"), True, True, 0, 0, 1, False),
                RoundResolution(4, "Q", 0, 1, 2, ("Q", "Q"), False, False, 1, 0, 1, False),
                RoundResolution(6, "A", 0, 1, 2, ("K", "Q"), True, True, 0, 1, 2, False),
                RoundResolution(8, "K", 0, 1, 2, ("K", "K"), False, False, 1, 1, 2, False),
            )
            lead_arms = (
                ("next_single_hunter", actions_single_hunter, res_single_hunter),
                ("next_multi_hunter", actions_multi_hunter, res_multi_hunter),
            )
            for tag, p_actions, p_res in lead_arms:
                gid = f"cf_v5_{seed}_{pair_idx:04d}_{tag}"
                game_ids.append(gid)
                obs = PlayerObservation(
                    round_id=9,
                    step_id=0,
                    observer_seat=0,
                    target_rank=trank,
                    own_hand=own_hand,
                    own_played_cards_this_round=(),
                    players_public_status=statuses,
                    last_claim=None,
                    current_round_history=(),
                    past_rounds_history=p_res,
                    legal_actions=legal,
                    past_public_actions=p_actions,
                    ablation_mode="full",
                )
                p_bluff = _predict_p(obs)
                values = evaluate_v5_posterior_teacher_values(
                    obs,
                    archetypes=archetypes,
                    num_rollouts=num_rollouts,
                    rollout_seed=_derive_seed(seed, "cf_v5_teacher", pair_idx, tag),
                    recency_decay=recency_decay,
                    recency_weighted_shrinkage=recency_weighted_shrinkage,
                    belief_fn=belief_fn,
                    win_weight=win_weight,
                    challenge_hit_weight=challenge_hit_weight,
                )
                best = max(obs.legal_actions, key=lambda a: (values[a.action_id], a.action_type, a.cards))
                advantage = values[best.action_id] - sum(values.values()) / len(values)
                samples.append(
                    make_v5_action_sample(
                        obs,
                        best,
                        gid,
                        teacher_p_bluff=p_bluff,
                        rollout_candidate_values=values,
                        action_supervision_policy=action_supervision_policy,
                        rollout_best_value=values[best.action_id],
                        rollout_advantage=advantage,
                        candidate_count=len(values),
                        teacher="calibrated_posterior_continuation_v5",
                        source="v5_counterfactual_history_pair",
                        decision_regime=regime,
                        history_critical=True,
                    )
                )
            continue

        if regime == "cf_truth_challenge_flip":
            own_truth_cnt = rng.choice((1, 1, 2))
            claimed_count = rng.choice((1, 2, 2, 3))
            num_alive = rng.choice((2, 2, 3))
        elif regime == "cf_zero_truth_antipanic":
            own_truth_cnt = 0
            claimed_count = rng.choice((1, 1, 2))
            num_alive = rng.choice((2, 2, 3))
        elif regime == "cf_mirror_count_tell":
            own_truth_cnt = rng.choice((0, 1, 1, 2))
            claimed_count = rng.choice((1, 2, 2, 3))
            num_alive = rng.choice((2, 2, 3))
        else:  # cf_midgame_switch
            own_truth_cnt = rng.choice((0, 1, 1, 2))
            claimed_count = rng.choice((1, 2, 2))
            num_alive = rng.choice((2, 2, 3))

        hand_len = rng.choice((4, 5, 5)) if own_truth_cnt < 3 else 5
        hand_cards = [trank] * own_truth_cnt + [rng.choice(non_t) for _ in range(max(0, hand_len - own_truth_cnt))]
        own_hand = sort_cards(hand_cards)
        # Include clear-threat remaining card counts (0 when >=3 alive, 1..2 always) while never constructing
        # a forced-challenge 2-player state (where claimer_rem == 0 leaves CHALLENGE as the sole legal action).
        min_rem = 1 if num_alive == 2 else 0
        max_rem = max(min_rem, 5 - claimed_count)
        rem_choices = tuple(r for r in (0, 1, 2, max_rem) if min_rem <= r <= max_rem)
        claimer_rem = rng.choice(rem_choices)
        own_shots = rng.randint(0, 3)

        statuses = (
            PlayerPublicInfo(seat=0, alive=True, hand_count=len(own_hand), shots_taken=own_shots),
            PlayerPublicInfo(seat=1, alive=True, hand_count=claimer_rem, shots_taken=rng.randint(0, 3)),
            PlayerPublicInfo(seat=2, alive=(num_alive >= 3), hand_count=4 if num_alive >= 3 else 0, shots_taken=1 if num_alive >= 3 else 6),
            PlayerPublicInfo(seat=3, alive=(num_alive >= 4), hand_count=5 if num_alive >= 4 else 0, shots_taken=1 if num_alive >= 4 else 6),
        )
        claim = ClaimEvent(
            round_id=7,
            step_id=2,
            claimer_seat=1,
            claimed_rank=trank,
            claimed_count=claimed_count,
            claimer_remaining_cards=claimer_rem,
        )
        cur_hist = (
            PublicEvent(7, 1, 1, "PLAY", claimed_count, trank, claimer_rem),
        )
        legal = _build_legal_actions_for_hand(own_hand)

        if regime == "cf_mirror_count_tell":
            past_actions = (
                PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
                PublicEvent(2, 1, 1, "PLAY", 2, "K", 3),
                PublicEvent(3, 1, 1, "PLAY", 3, "A", 2),
                PublicEvent(4, 1, 1, "PLAY", 1, "Q", 4),
                PublicEvent(5, 1, 1, "PLAY", 1, "K", 4),
                PublicEvent(6, 1, 1, "PLAY", 1, "A", 4),
            )
            hist_a = (
                RoundResolution(1, "Q", 1, 0, 2, ("Q", "Q"), False, False, 0, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 2, ("K", "JOKER"), False, False, 0, 1, 2, False),
                RoundResolution(3, "A", 1, 0, 3, ("A", "A", "JOKER"), False, False, 0, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),
                RoundResolution(5, "K", 1, 0, 1, ("A",), True, True, 1, 1, 2, False),
                RoundResolution(6, "A", 1, 0, 1, ("Q",), True, True, 1, 2, 3, False),
            )
            hist_b = (
                RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 2, ("Q", "A"), True, True, 1, 1, 2, False),
                RoundResolution(3, "A", 1, 0, 3, ("Q", "K", "K"), True, True, 1, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, 1, ("Q",), False, False, 0, 0, 1, False),
                RoundResolution(5, "K", 1, 0, 1, ("K",), False, False, 0, 1, 2, False),
                RoundResolution(6, "A", 1, 0, 1, ("A",), False, False, 0, 2, 3, False),
            )
            pair_defs = (("ai_style_mt", hist_a), ("human_style_mb", hist_b))
        elif regime == "cf_midgame_switch":
            c = claimed_count
            past_actions = (
                PublicEvent(1, 1, 1, "PLAY", c, "Q", max(0, 5 - c)),
                PublicEvent(2, 1, 1, "PLAY", c, "K", max(0, 5 - c)),
                PublicEvent(3, 1, 1, "PLAY", c, "A", max(0, 5 - c)),
                PublicEvent(4, 1, 1, "PLAY", c, "Q", max(0, 5 - c)),
                PublicEvent(5, 1, 1, "PLAY", c, "K", max(0, 5 - c)),
                PublicEvent(6, 1, 1, "PLAY", c, "A", max(0, 5 - c)),
            )
            hist_to_bluffer = (
                RoundResolution(1, "Q", 1, 0, c, tuple(["Q"] * c), False, False, 0, 0, 1, False),
                RoundResolution(2, "K", 1, 0, c, tuple(["K"] * c), False, False, 0, 1, 2, False),
                RoundResolution(3, "A", 1, 0, c, tuple(["A"] * c), False, False, 0, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, c, tuple(["K"] * c), True, True, 1, 0, 1, False),
                RoundResolution(5, "K", 1, 0, c, tuple(["A"] * c), True, True, 1, 1, 2, False),
                RoundResolution(6, "A", 1, 0, c, tuple(["Q"] * c), True, True, 1, 2, 3, False),
            )
            hist_to_honest = (
                RoundResolution(1, "Q", 1, 0, c, tuple(["K"] * c), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, c, tuple(["A"] * c), True, True, 1, 1, 2, False),
                RoundResolution(3, "A", 1, 0, c, tuple(["Q"] * c), True, True, 1, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, c, tuple(["Q"] * c), False, False, 0, 0, 1, False),
                RoundResolution(5, "K", 1, 0, c, tuple(["K"] * c), False, False, 0, 1, 2, False),
                RoundResolution(6, "A", 1, 0, c, tuple(["A"] * c), False, False, 0, 2, 3, False),
            )
            pair_defs = (("switched_to_bluffer", hist_to_bluffer), ("switched_to_honest", hist_to_honest))
        else:
            # Flip Seat 1 between consistently honest on claimed_count vs habitual bluffer on claimed_count
            c = claimed_count
            past_actions = (
                PublicEvent(1, 1, 1, "PLAY", c, "Q", max(0, 5 - c)),
                PublicEvent(2, 1, 1, "PLAY", c, "K", max(0, 5 - c)),
                PublicEvent(3, 1, 1, "PLAY", c, "A", max(0, 5 - c)),
                PublicEvent(4, 1, 1, "PLAY", c, "Q", max(0, 5 - c)),
                PublicEvent(5, 1, 1, "PLAY", c, "K", max(0, 5 - c)),
                PublicEvent(6, 1, 1, "PLAY", c, "A", max(0, 5 - c)),
            )
            honest_hist = (
                RoundResolution(1, "Q", 1, 0, c, tuple(["Q"] * c), False, False, 0, 0, 1, False),
                RoundResolution(2, "K", 1, 0, c, tuple(["K"] * c), False, False, 0, 1, 2, False),
                RoundResolution(3, "A", 1, 0, c, tuple(["A"] * c), False, False, 0, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, c, tuple(["Q"] * c), False, False, 0, 0, 1, False),
                RoundResolution(5, "K", 1, 0, c, tuple(["K"] * c), False, False, 0, 1, 2, False),
                RoundResolution(6, "A", 1, 0, c, tuple(["A"] * c), False, False, 0, 2, 3, False),
            )
            bluff_hist = (
                RoundResolution(1, "Q", 1, 0, c, tuple(["K"] * c), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, c, tuple(["A"] * c), True, True, 1, 1, 2, False),
                RoundResolution(3, "A", 1, 0, c, tuple(["Q"] * c), True, True, 1, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, c, tuple(["A"] * c), True, True, 1, 0, 1, False),
                RoundResolution(5, "K", 1, 0, c, tuple(["Q"] * c), True, True, 1, 1, 2, False),
                RoundResolution(6, "A", 1, 0, c, tuple(["K"] * c), True, True, 1, 2, 3, False),
            )
            pair_defs = (("honest", honest_hist), ("bluffer", bluff_hist))

        for tag, past_res in pair_defs:
            gid = f"cf_v5_{seed}_{pair_idx:04d}_{tag}"
            game_ids.append(gid)
            obs = PlayerObservation(
                round_id=7,
                step_id=2,
                observer_seat=0,
                target_rank=trank,
                own_hand=own_hand,
                own_played_cards_this_round=(),
                players_public_status=statuses,
                last_claim=claim,
                current_round_history=cur_hist,
                past_rounds_history=past_res,
                legal_actions=legal,
                past_public_actions=past_actions,
                ablation_mode="full",
            )
            p_bluff = _predict_p(obs)
            values = evaluate_v5_posterior_teacher_values(
                obs,
                archetypes=archetypes,
                num_rollouts=num_rollouts,
                rollout_seed=_derive_seed(seed, "cf_v5_teacher", pair_idx, tag),
                recency_decay=recency_decay,
                recency_weighted_shrinkage=recency_weighted_shrinkage,
                belief_fn=belief_fn,
                win_weight=win_weight,
                challenge_hit_weight=challenge_hit_weight,
            )
            best = max(obs.legal_actions, key=lambda a: (values[a.action_id], a.action_type, a.cards))
            advantage = values[best.action_id] - sum(values.values()) / len(values)
            samples.append(
                make_v5_action_sample(
                    obs,
                    best,
                    gid,
                    teacher_p_bluff=p_bluff,
                    rollout_candidate_values=values,
                    action_supervision_policy=action_supervision_policy,
                    rollout_best_value=values[best.action_id],
                    rollout_advantage=advantage,
                    candidate_count=len(values),
                    teacher="calibrated_posterior_continuation_v5",
                    source="v5_counterfactual_history_pair",
                    decision_regime=regime,
                    history_critical=True,
                )
            )
    return samples, game_ids


# ---------------------------------------------------------------------------
# adaptive_v6: Phase-split posterior, SAD floor-safe probing, canonical
# semantic actions, 4 companion personas, and 7-regime counterfactual data.
# ---------------------------------------------------------------------------


_V6_HUMAN_STYLE_SPECS: tuple[ArchetypeSpec, ...] = (
    EARLY_JUNK_TRUTH_CLOSER,
    BALANCED_HUMAN_TEMPO,
    JUNK_DUMPER_CLEARER,
    TEMPO_TRUTH_CLEARER,
)


class PosteriorAdaptiveBotV6(BaseAgent):
    """Persona-conditioned v6 Bayesian bot with phase-split inference, SAD probing & 1v1 tempo."""

    def __init__(
        self,
        name: str | None = None,
        persona_id: str = DEFAULT_V6_PERSONA_ID,
        archetypes: Sequence[ArchetypeSpec] = V6_TRAIN_ARCHETYPES,
        seed: int = 42,
        recency_decay: float = 0.75,
        recency_weighted_shrinkage: bool = True,
        phase_aware: bool = True,
        belief_fn: Callable[[PlayerObservation], float] | None = None,
        mix_play_style: bool = True,
    ) -> None:
        pid = require_v6_persona_id(persona_id)
        super().__init__(name=name or f"v6_posterior_{pid}", style_tag=f"persona:{pid}")
        self.persona_id = pid
        self.persona_spec = V6_PERSONA_BY_ID[pid]
        self.archetypes = tuple(archetypes)
        self.seed = seed
        self.recency_decay = recency_decay
        self.recency_weighted_shrinkage = bool(recency_weighted_shrinkage)
        self.phase_aware = bool(phase_aware)
        self.belief_fn = belief_fn
        self.mix_play_style = mix_play_style
        self._spec_by_id = {s.archetype_id: s for s in self.archetypes}

    def predict_bluff_prob(self, obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            return 1.0
        if self.belief_fn is not None:
            return float(self.belief_fn(obs))
        return posterior_bluff_probability(
            obs,
            archetypes=self.archetypes,
            recency_decay=self.recency_decay,
            recency_weighted_shrinkage=self.recency_weighted_shrinkage,
            phase_aware=self.phase_aware,
        )

    def select_action(self, obs: PlayerObservation) -> Tuple[CandidateAction, AgentDecisionRecord]:
        rng = random.Random(_derive_seed(self.seed, obs.round_id, obs.step_id, obs.observer_seat, self.persona_id))
        bluff_prob = self.predict_bluff_prob(obs)
        challenge_actions = [a for a in obs.legal_actions if a.action_type == "CHALLENGE"]
        truthful, pure_bluff, mixed_bluff = split_play_actions(obs)
        all_bluffs = pure_bluff + mixed_bluff

        spec = self.persona_spec
        num_alive = sum(1 for p in obs.players_public_status if p.alive)
        other_active = sum(
            1 for p in obs.players_public_status if p.alive and p.hand_count > 0 and p.seat != obs.observer_seat
        )
        own_lethal = obs.own_next_shot_lethal_prob
        own_shots = obs.own_shots_taken
        own_truth_cnt = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
        ev_decay = max(self.recency_decay, 0.90) if self.recency_weighted_shrinkage else self.recency_decay
        posteriors = infer_opponent_posteriors(
            obs,
            archetypes=self.archetypes,
            recency_decay=self.recency_decay,
            event_recency_decay=ev_decay,
            phase_aware=self.phase_aware,
        )
        prof = extract_count_conditioned_profile(obs)

        next_seat = _next_active_seat(obs)
        next_single_ch = 0.22
        next_multi_ch = 0.28
        if next_seat is not None:
            npost = posteriors[next_seat]
            prior_s = sum(npost[aid] * self._spec_by_id[aid].single_challenge_base for aid in npost)
            prior_m = sum(npost[aid] * self._spec_by_id[aid].multi_challenge_base for aid in npost)
            nprof = prof[str(next_seat)]
            s_opp, s_ch = nprof["single_challenge_opps"], nprof["single_challenges"]
            m_opp, m_ch = nprof["multi_challenge_opps"], nprof["multi_challenges"]
            next_single_ch = (s_ch + 2.0 * prior_s) / (s_opp + 2.0)
            next_multi_ch = (m_ch + 2.0 * prior_m) / (m_opp + 2.0)

        non_suicidal_bluffs = [
            a for a in all_bluffs
            if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
        ]
        non_suicidal_pure_bluffs = [
            a for a in pure_bluff
            if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
        ]

        if challenge_actions:
            if len(obs.legal_actions) == 1 or (not truthful and not non_suicidal_bluffs):
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

            assert obs.last_claim is not None
            claimer_rem = obs.last_claim.claimer_remaining_cards
            claimer_empty = (claimer_rem == 0)
            clear_threat = claimer_empty or (claimer_rem <= 2 and obs.last_claim.claimed_count >= 2)
            lethal_excess = max(0.0, own_lethal - 1.0 / 6.0)

            if truthful:
                if num_alive >= 4:
                    base = 0.72 if claimer_empty else (0.76 if clear_threat else 0.78)
                    cutoff = base + 0.10 * lethal_excess + spec.teacher_challenge_cutoff_shift
                elif num_alive == 3:
                    base = 0.67 if claimer_empty else (0.71 if clear_threat else 0.74)
                    cutoff = base + 0.10 * lethal_excess + spec.teacher_challenge_cutoff_shift
                else:
                    # 1v1 zero-sum duel: tighter threshold to punish bluffs and deny free clears
                    base = 0.58 if own_truth_cnt == 1 else 0.63
                    threat_adj = 0.05 if claimer_empty else (0.03 if clear_threat else 0.0)
                    cutoff = base - threat_adj + 0.10 * lethal_excess + spec.teacher_challenge_cutoff_shift
                cutoff = min(0.92, max(0.50, cutoff))

                # SAD Floor-Safe Probing (arXiv:2608.09954):
                # When an opponent repeatedly dumps 2-3 cards early with 0 early-multi reveals,
                # apply a bounded floor-safe probe cutoff at shots==0 (auto-disables after 1 reveal).
                if (
                    is_v6_sad_probe_eligible(obs, spec, profile=prof)
                    and spec.sad_probe_cutoff is not None
                    and bluff_prob is not None
                    and bluff_prob >= 0.48
                ):
                    cutoff = min(cutoff, spec.sad_probe_cutoff)
            else:
                min_hunt_prob = min(next_single_ch, next_multi_ch)
                cutoff = 0.72 - 0.65 * min_hunt_prob - (0.06 if num_alive == 2 else 0.0)
                cutoff = min(0.72, max(0.38, cutoff))

            if bluff_prob is not None and bluff_prob >= cutoff:
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

        # Priority 1: Always clear hand immediately when remaining <=3 cards are 100% truth
        if truthful:
            truth_clears = [a for a in truthful if len(a.cards) == len(obs.own_hand)]
            if truth_clears:
                chosen = truth_clears[0]
                return chosen, self._record(obs, bluff_prob, chosen)

            # RIDGE high-risk brake: halve risky bluff rates when shots_taken >= 3
            risk_brake = V6_RIDGE_HIGH_RISK_BRAKE if own_shots >= 3 else 1.0
            next_is_multi_hunter = next_multi_ch > next_single_ch + 0.12
            next_is_single_hunter = next_single_ch > next_multi_ch + 0.12

            # Priority 2: Persona-conditioned multi-card pure-junk dump setups (leaving all-truth clear!)
            pure_2c_setups = [
                a for a in non_suicidal_pure_bluffs
                if len(a.cards) == 2 and (len(obs.own_hand) - 2 == own_truth_cnt) and own_truth_cnt <= 3
            ]
            pure_3c_setups = [
                a for a in non_suicidal_pure_bluffs
                if len(a.cards) == 3 and (len(obs.own_hand) - 3 == own_truth_cnt) and own_truth_cnt <= 3
            ]
            # Also allow general 2c pure junk early when holding >=4 cards for tempo_clearer/mixed_bluffer
            # (strictly gated against multi-hunters and high-risk shots)
            pure_2c_early = pure_2c_setups or (
                [a for a in non_suicidal_pure_bluffs if len(a.cards) == 2]
                if (len(obs.own_hand) >= 4 and not next_is_multi_hunter and own_shots <= 2)
                else []
            )
            hunter_damp = 0.12 if next_is_multi_hunter else (1.15 if next_is_single_hunter else 1.0)
            duel_boost = 1.20 if num_alive == 2 else 1.0

            if pure_2c_early and self.mix_play_style:
                p_dump2 = min(0.80, spec.teacher_pure_junk_2c_prob * risk_brake * hunter_damp * duel_boost)
                if next_multi_ch <= 0.36 and rng.random() < p_dump2:
                    chosen = min(pure_2c_early, key=lambda a: a.action_id)
                    return chosen, self._record(obs, bluff_prob, chosen)
            if pure_3c_setups and self.mix_play_style:
                p_dump3 = min(0.70, spec.teacher_pure_junk_3c_prob * risk_brake * hunter_damp * duel_boost)
                if next_multi_ch <= 0.32 and rng.random() < p_dump3:
                    chosen = min(pure_3c_setups, key=lambda a: a.action_id)
                    return chosen, self._record(obs, bluff_prob, chosen)

            # Priority 3: Voluntary single-card / mixed bluffing for mixed_bluffer (or vs multi-hunter)
            single_bluffs = [a for a in non_suicidal_pure_bluffs if len(a.cards) == 1]
            if single_bluffs and self.mix_play_style:
                p_sb = spec.teacher_vol_single_bluff_prob * risk_brake
                if next_is_multi_hunter:
                    p_sb = max(p_sb, 0.28 * risk_brake)
                elif next_is_single_hunter:
                    p_sb *= 0.25
                if next_single_ch <= 0.40 and rng.random() < min(0.65, p_sb):
                    chosen = rng.choice(single_bluffs)
                    return chosen, self._record(obs, bluff_prob, chosen)

            mixed_23 = [a for a in mixed_bluff if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)]
            if mixed_23 and self.mix_play_style and not next_is_multi_hunter:
                p_mb = spec.teacher_mixed_bluff_prob * risk_brake
                if next_multi_ch <= 0.35 and rng.random() < p_mb:
                    chosen = rng.choice(mixed_23)
                    return chosen, self._record(obs, bluff_prob, chosen)

            # Priority 4: Persona-conditioned truthful play (maintains 45-55% multi-truth/bluff ratio!)
            single_t = [a for a in truthful if len(a.cards) == 1]
            multi_t = [a for a in truthful if len(a.cards) >= 2]
            if single_t and multi_t:
                if next_is_multi_hunter:
                    # Safe exploitation: trap multi-hunter with multi-truth while keeping slight single mix
                    chosen = rng.choice(multi_t) if rng.random() < 0.85 else rng.choice(single_t)
                elif next_is_single_hunter:
                    chosen = rng.choice(single_t) if rng.random() < 0.80 else rng.choice(multi_t)
                elif self.mix_play_style:
                    p_mt = spec.teacher_multi_truth_prob + (0.10 if num_alive == 2 else 0.0)
                    p_mt = min(0.90, max(0.15, p_mt))
                    chosen = rng.choice(multi_t) if rng.random() < p_mt else rng.choice(single_t)
                else:
                    chosen = multi_t[0] if spec.teacher_multi_truth_prob >= 0.5 else single_t[0]
            else:
                chosen = rng.choice(truthful)
            return chosen, self._record(obs, bluff_prob, chosen)

        # Priority 5: Zero-truth disciplined bluffing in the safer count bucket
        bluff_pool = non_suicidal_pure_bluffs or non_suicidal_bluffs or all_bluffs
        single_b = [a for a in bluff_pool if len(a.cards) == 1]
        multi_b = [a for a in bluff_pool if len(a.cards) >= 2]
        if single_b and multi_b:
            if next_multi_ch + 0.04 < next_single_ch:
                chosen = rng.choice(multi_b)
            elif self.persona_id == "tempo_clearer" and next_multi_ch <= 0.32 and rng.random() < 0.55:
                chosen = rng.choice(multi_b)
            else:
                chosen = rng.choice(single_b)
        else:
            chosen = rng.choice(bluff_pool) if bluff_pool else obs.legal_actions[0]
        return chosen, self._record(obs, bluff_prob, chosen)

    def _record(
        self, obs: PlayerObservation, belief: float | None, action: CandidateAction
    ) -> AgentDecisionRecord:
        return AgentDecisionRecord(
            belief_bluff_prob=belief,
            belief_source="bayesian_posterior" if obs.last_claim else "none",
            estimated_opponent_style=f"persona:{self.persona_id}",
            rationale=describe_action(obs, action),
            rationale_source="action_description",
            opponent_profile=public_opponent_profile(obs),
        )


def evaluate_v6_posterior_teacher_values(
    obs: PlayerObservation,
    *,
    persona_id: str = DEFAULT_V6_PERSONA_ID,
    archetypes: Sequence[ArchetypeSpec] = V6_TRAIN_ARCHETYPES,
    num_rollouts: int = 24,
    rollout_seed: int = 1000,
    recency_decay: float = 0.75,
    recency_weighted_shrinkage: bool = True,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
) -> dict[str, float]:
    """v6 Persona-Conditioned Canonical Posterior Rollout Teacher.

    Evaluates ONLY the <=9 lossless canonical semantic action classes (`canonical_legal_actions(obs)`),
    sharing the exact `compute_v6_persona_process_delta` & `gamma=0.90` RL reward source of truth
    affine-mapped with zero clipping into `[0.0, 1.0]`:
        `raw_r = V6_DEFAULT_WIN_WEIGHT * gamma^(end_round - cur_round) * won + V6_DEFAULT_ROUND_SURVIVAL_WEIGHT * survived + delta`
        `value = clamp((raw_r + V6_TEACHER_AFFINE_OFFSET) / V6_TEACHER_AFFINE_SCALE, 0.0, 1.0)`
    """
    pid = require_v6_persona_id(persona_id)
    spec = V6_PERSONA_BY_ID[pid]
    ev_decay = max(recency_decay, 0.90) if recency_weighted_shrinkage else recency_decay
    posteriors = infer_opponent_posteriors(
        obs,
        archetypes=archetypes,
        recency_decay=recency_decay,
        event_recency_decay=ev_decay,
        phase_aware=True,
    )
    target_bluff_prob = None
    if obs.last_claim is not None:
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            target_bluff_prob = 1.0
        else:
            target_bluff_prob = (
                float(belief_fn(obs))
                if belief_fn is not None
                else posterior_bluff_probability(
                    obs,
                    archetypes=archetypes,
                    recency_decay=recency_decay,
                    recency_weighted_shrinkage=recency_weighted_shrinkage,
                    phase_aware=True,
                )
            )

    canon_candidates = canonical_legal_actions(obs)
    if not canon_candidates:
        raise ValueError("Observation has no legal actions.")
    totals: dict[str, float] = {c.semantic_id: 0.0 for c in canon_candidates}

    had_truth = any(is_card_truthful(c, obs.target_rank) for c in obs.own_hand)
    num_alive_now = sum(1 for p in obs.players_public_status if p.alive)
    own_shots_now = obs.own_shots_taken
    prof = extract_count_conditioned_profile(obs)
    sad_probe_eligible = is_v6_sad_probe_eligible(obs, spec, profile=prof)

    bluff_schedule: list[bool | None] = [None] * num_rollouts
    if target_bluff_prob is not None:
        clamped_p = _clamp(target_bluff_prob, eps=0.01)
        n_bluff = max(0, min(num_rollouts, int(round(num_rollouts * clamped_p))))
        sched: list[bool | None] = [True] * n_bluff + [False] * (num_rollouts - n_bluff)
        random.Random(_derive_seed(rollout_seed, "v6_strat_bluff", pid)).shuffle(sched)
        bluff_schedule = sched

    for idx in range(num_rollouts):
        traj_seed = _derive_seed(rollout_seed, "v6_traj", pid, idx)
        pick_rng = random.Random(_derive_seed(traj_seed, "pick_archetypes"))
        seat_specs: dict[int, ArchetypeSpec] = {}
        agents: list[BaseAgent] = []
        for seat in range(4):
            if seat == obs.observer_seat:
                agents.append(
                    PosteriorAdaptiveBotV6(
                        name=f"v6_teacher_actor_{pid}",
                        persona_id=pid,
                        archetypes=archetypes,
                        seed=_derive_seed(traj_seed, "actor", seat),
                        recency_decay=recency_decay,
                        recency_weighted_shrinkage=recency_weighted_shrinkage,
                        phase_aware=True,
                        belief_fn=belief_fn,
                    )
                )
            else:
                sp = _sample_from_posterior(posteriors[seat], archetypes, pick_rng)
                seat_specs[seat] = sp
                agents.append(ParameterizedArchetypeBot(sp, seed=_derive_seed(traj_seed, "opp", seat)))

        base_state = sample_posterior_rollout_state(
            obs,
            seat_specs,
            _derive_seed(traj_seed, "world"),
            target_bluff_prob=target_bluff_prob,
            force_bluff=bluff_schedule[idx],
        )
        for canon in canon_candidates:
            action = canon.representative
            sim = _clone_sim(base_state)
            sim_agents = copy.deepcopy(agents)
            res = sim.step(action)
            penalized = None if res is None else (res.penalized_seat == obs.observer_seat)
            chal_hit = bool(
                canon.action_type == "CHALLENGE"
                and res is not None
                and not res.forced_challenge
                and res.challenge_succeeded
            )
            chal_miss = bool(
                canon.action_type == "CHALLENGE"
                and res is not None
                and not res.forced_challenge
                and not res.challenge_succeeded
            )
            bluff_passed = False
            caught_our_play = False
            forced_trap_hit = False
            first_after_our_play = (canon.action_type == "PLAY" and res is None)
            while not sim.is_game_over():
                turn = sim.current_turn_seat
                turn_obs = sim.get_observation(turn)
                act, rec = sim_agents[turn].select_action(turn_obs)
                was_first = first_after_our_play
                if first_after_our_play:
                    if act.action_type == "PLAY":
                        bluff_passed = canon.is_bluff
                    first_after_our_play = False
                res = sim.step(act, rec)
                if was_first and act.action_type == "CHALLENGE" and res is not None and res.challenge_succeeded:
                    caught_our_play = canon.is_bluff
                if penalized is None and res is not None:
                    penalized = (res.penalized_seat == obs.observer_seat)
                    if (
                        canon.is_hand_clear
                        and res.claimer_seat == obs.observer_seat
                        and res.forced_challenge
                        and not res.challenge_succeeded
                    ):
                        forced_trap_hit = True

            disc = V6_DEFAULT_GAMMA ** max(0, sim.round_id - obs.round_id)
            delta, _ = compute_v6_persona_process_delta(
                spec,
                action_type=canon.action_type,
                was_fallback=False,
                challenge_succeeded=(True if chal_hit else (False if chal_miss else None)),
                caught_bluff_this_round=caught_our_play,
                was_bluff_play=canon.is_bluff,
                had_truth_card=had_truth,
                low_belief_panic_miss=bool(
                    chal_miss and not had_truth and target_bluff_prob is not None and target_bluff_prob < 0.35
                ),
                is_hand_clear=canon.is_hand_clear,
                is_truth_play=canon.is_truth_play,
                is_pure_junk_bluff=canon.is_pure_junk_bluff,
                is_mixed_bluff=bool(
                    canon.action_type == "PLAY" and not canon.is_truth_play and not canon.is_pure_junk_bluff
                ),
                claim_count=canon.claim_count,
                bluff_passed=bluff_passed,
                forced_trap_succeeded=forced_trap_hit,
                own_hand_size=len(obs.own_hand),
                own_shots_taken=own_shots_now,
                num_alive=num_alive_now,
                sad_probe_eligible=sad_probe_eligible,
                causal_shot_penalty=V6_DEFAULT_CAUSAL_SHOT_PENALTY,
                challenge_miss_penalty=V6_DEFAULT_CHALLENGE_MISS_PENALTY,
                low_belief_panic_miss_penalty=V6_DEFAULT_LOW_BELIEF_PANIC_PENALTY,
            )
            raw_r = (
                V6_DEFAULT_WIN_WEIGHT * disc * (1.0 if sim.winner_seat == obs.observer_seat else 0.0)
                + V6_DEFAULT_ROUND_SURVIVAL_WEIGHT * (0.0 if penalized else 1.0)
                + delta
            )
            reward = min(1.0, max(0.0, (raw_r + V6_TEACHER_AFFINE_OFFSET) / V6_TEACHER_AFFINE_SCALE))
            totals[canon.semantic_id] += reward / num_rollouts

    return totals


def generate_adaptive_v6_replays(
    num_games: int,
    base_seed: int,
    archetypes: Sequence[ArchetypeSpec] = V6_TRAIN_ARCHETYPES,
    prefix: str = "train_v6",
    human_style_seat_prob: float = 0.35,
    adaptive_seat_prob: float = 0.20,
    switcher_seat_prob: float = 0.15,
) -> list[GameReplayBundle]:
    """Generate deterministic v6 replays mixing >=35% human-style phase-split archetypes, 4-persona bots & switchers."""
    if num_games < 1:
        raise ValueError("num_games must be positive.")
    total_p = human_style_seat_prob + adaptive_seat_prob + switcher_seat_prob
    if min(human_style_seat_prob, adaptive_seat_prob, switcher_seat_prob) < 0.0 or total_p > 1.0 + 1e-12:
        raise ValueError("Seat probabilities must be non-negative and sum to <= 1.0.")
    if switcher_seat_prob > 0.0 and len(archetypes) < 2:
        raise ValueError("switcher_seat_prob > 0 requires at least 2 archetypes.")

    human_pool = tuple(s for s in _V6_HUMAN_STYLE_SPECS if s in archetypes) or tuple(archetypes)
    replays: list[GameReplayBundle] = []
    for index in range(num_games):
        game_id = f"{prefix}_{base_seed}_game_{index:05d}"
        env_seed = _derive_seed(base_seed, "v6_env", index)
        lineup_rng = random.Random(_derive_seed(base_seed, "v6_lineup", index))
        agents: list[BaseAgent] = []
        for seat in range(4):
            seat_seed = _derive_seed(base_seed, "v6_policy", index, seat)
            u = lineup_rng.random()
            c1 = human_style_seat_prob
            c2 = c1 + adaptive_seat_prob
            c3 = c2 + switcher_seat_prob
            if human_style_seat_prob > 0.0 and u < c1:
                agents.append(ParameterizedArchetypeBot(lineup_rng.choice(human_pool), seed=seat_seed))
            elif adaptive_seat_prob > 0.0 and u < c2:
                pid = V6_PERSONA_IDS[(index + seat) % len(V6_PERSONA_IDS)]
                agents.append(
                    PosteriorAdaptiveBotV6(
                        name=f"v6_adaptive_{pid}_seat{seat}",
                        persona_id=pid,
                        archetypes=archetypes,
                        seed=seat_seed,
                    )
                )
            elif switcher_seat_prob > 0.0 and u < c3:
                early_spec = lineup_rng.choice(archetypes)
                late_pool = [s for s in archetypes if s.archetype_id != early_spec.archetype_id]
                late_spec = lineup_rng.choice(late_pool)
                switch_round = lineup_rng.choice((3, 4, 5))
                agents.append(
                    MidGameSwitcherBot(
                        early_spec,
                        late_spec,
                        switch_round=switch_round,
                        seed=seat_seed,
                        name=f"v6_switcher_{early_spec.archetype_id}_to_{late_spec.archetype_id}_r{switch_round}",
                    )
                )
            else:
                agents.append(ParameterizedArchetypeBot(lineup_rng.choice(archetypes), seed=seat_seed))
        engine = LiarsBarEngine(game_id=game_id, game_seed=env_seed)
        while not engine.is_game_over():
            obs = engine.get_observation()
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)
        replay = GameReplayBundle.from_engine(engine, [a.name for a in agents])
        verify_replay_determinism(replay, raise_on_error=True)
        replays.append(replay)
    return replays


def make_v6_action_sample(
    obs: PlayerObservation,
    semantic_action_id: str,
    game_id: str,
    *,
    persona_id: str = DEFAULT_V6_PERSONA_ID,
    teacher_p_bluff: float | None = None,
    rollout_candidate_values: dict[str, float] | None = None,
    action_supervision_policy: dict[str, Any] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    """Build a contract-verified adaptive_v6 canonical, persona-conditioned action sample."""
    from liars_agent.training.action_supervision import (
        V6_ACTION_SUPERVISION_POLICY,
        make_action_supervision,
    )

    pid = require_v6_persona_id(persona_id)
    if obs.last_claim is None:
        quantized_p = None
    else:
        if teacher_p_bluff is None:
            raw_p = posterior_bluff_probability(
                obs,
                archetypes=V6_TRAIN_ARCHETYPES,
                recency_decay=0.75,
                recency_weighted_shrinkage=True,
                phase_aware=True,
            )
        else:
            raw_p = float(teacher_p_bluff)
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            raw_p = 1.0
        quantized_p = quantize_bluff_prob(raw_p)

    completion = format_action_completion(
        semantic_action_id, method_version="adaptive_v6", p_bluff=quantized_p
    )
    validate_action_decision(obs, completion, method_version="adaptive_v6")
    system_prompt, user_prompt = action_prompt_for_method(obs, "adaptive_v6", persona_id=pid)
    policy = V6_ACTION_SUPERVISION_POLICY if action_supervision_policy is None else action_supervision_policy
    sample: dict[str, Any] = {
        "task": "action",
        "sample_id": f"{game_id}_r{obs.round_id}_s{obs.step_id}_{pid}_action",
        "game_id": game_id,
        "round_id": obs.round_id,
        "step_id": obs.step_id,
        "actor_seat": obs.observer_seat,
        "ablation_mode": obs.ablation_mode,
        "persona_id": pid,
        "observation": obs.to_dict(),
        "system": system_prompt,
        "prompt": user_prompt,
        "completion": completion,
        "teacher_p_bluff": quantized_p,
        "contract": current_contract("adaptive_v6"),
        **metadata,
    }
    if rollout_candidate_values is not None:
        sample["rollout_candidate_values"] = rollout_candidate_values
        sample["action_supervision"] = make_action_supervision(
            sample,
            rollout_candidate_values,
            policy,
            source=str(metadata.get("source", "calibrated_persona_posterior_teacher_v6")),
        )
    return sample


def extract_v6_belief_samples(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_samples: int,
    seed: int = 42,
    actor_seat: int | None = None,
) -> list[dict[str, Any]]:
    """Extract true engine-labelled binary belief samples with v6 contract, dual capacity & 4-round window."""
    bundles = [r.to_dict() if isinstance(r, GameReplayBundle) else r for r in replays]
    rows: list[dict[str, Any]] = []
    if not bundles:
        return rows
    queues = []
    for bundle in bundles:
        points = [
            p for p in bundle["steps"]
            if p["pending_claim_was_bluff"] is not None
            and (actor_seat is None or p["actor_seat"] == actor_seat)
        ]
        random.Random(_derive_seed(seed, "v6_belief_points", bundle["game_id"])).shuffle(points)
        queues.append((bundle["game_id"], points))
    while len(rows) < target_samples and any(points for _, points in queues):
        for game_id, points in queues:
            if not points or len(rows) == target_samples:
                continue
            point = points.pop()
            obs = PlayerObservation.from_dict(point["observation"])
            if obs.last_claim is None or obs.ablation_mode != "full":
                raise ValueError("Belief source must be a full observation with a pending claim.")
            label = point["pending_claim_was_bluff"]
            if not isinstance(label, bool):
                raise ValueError("Belief labels must be actual boolean engine truth.")
            system_prompt, user_prompt = belief_prompt_for_method(obs, "adaptive_v6")
            rows.append(
                {
                    "task": "belief",
                    "sample_id": f"{game_id}_r{obs.round_id}_s{obs.step_id}_belief",
                    "game_id": game_id,
                    "round_id": obs.round_id,
                    "step_id": obs.step_id,
                    "actor_seat": obs.observer_seat,
                    "ablation_mode": "full",
                    "observation": obs.to_dict(),
                    "system": system_prompt,
                    "prompt": user_prompt,
                    "completion": str(int(label)),
                    "label": int(label),
                    "source": "engine_pending_claim_truth",
                    "contract": current_contract("adaptive_v6"),
                }
            )
    return rows


def _classify_v6_decision_regime(
    obs: PlayerObservation,
    p_bluff: float | None,
) -> str:
    """5-regime stratification giving dedicated 20% quota to 1v1 duels alongside clears & discipline."""
    own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
    num_alive = sum(1 for p in obs.players_public_status if p.alive)
    is_all_truth_clear = own_truth == len(obs.own_hand) and 1 <= len(obs.own_hand) <= 3
    if obs.last_claim is not None and own_truth == 0:
        return "zero_truth"
    if num_alive == 2:
        return "duel_1v1"
    if obs.last_claim is not None and (
        (p_bluff is not None and p_bluff >= 0.58)
        or obs.last_claim.claimer_remaining_cards == 0
        or (
            obs.last_claim.claimer_remaining_cards <= 2
            and obs.last_claim.claimed_count >= 2
        )
    ):
        return "truth_challenge_critical"
    if is_all_truth_clear or len(obs.own_hand) <= 3:
        return "endgame_clear"
    return "regular"


def extract_v6_action_samples(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_samples: int,
    *,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    archetypes: Sequence[ArchetypeSpec] = V6_TRAIN_ARCHETYPES,
    recency_decay: float = 0.75,
    recency_weighted_shrinkage: bool = True,
    num_rollouts: int = 24,
    margin: float = 0.03,
    seed: int = 42,
    action_supervision_policy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract 5-regime stratified, 4-persona balanced canonical v6 action samples."""
    bundles = [r.to_dict() if isinstance(r, GameReplayBundle) else r for r in replays]
    samples: list[dict[str, Any]] = []
    if not bundles or target_samples <= 0:
        return samples

    def _predict_p(obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            return 1.0
        if belief_fn is not None:
            return float(belief_fn(obs))
        return posterior_bluff_probability(
            obs,
            archetypes=archetypes,
            recency_decay=recency_decay,
            recency_weighted_shrinkage=recency_weighted_shrinkage,
            phase_aware=True,
        )

    persona_cursor = 0
    for index, bundle in enumerate(bundles):
        quota = target_samples // len(bundles) + (index < target_samples % len(bundles))
        if quota <= 0:
            continue
        raw_points = [p for p in bundle["steps"] if len(p["observation"]["legal_actions"]) > 1]
        rng = random.Random(_derive_seed(seed, "v6_action_points", bundle["game_id"]))
        buckets: dict[str, list[tuple[PlayerObservation, float | None]]] = {
            "truth_challenge_critical": [],
            "zero_truth": [],
            "duel_1v1": [],
            "endgame_clear": [],
            "regular": [],
        }
        for point in raw_points:
            obs = PlayerObservation.from_dict(point["observation"])
            p_bluff = _predict_p(obs)
            regime = _classify_v6_decision_regime(obs, p_bluff)
            buckets[regime].append((obs, p_bluff))
        for items in buckets.values():
            rng.shuffle(items)

        desired = {
            "truth_challenge_critical": int(round(quota * 0.25)),
            "zero_truth": int(round(quota * 0.15)),
            "duel_1v1": int(round(quota * 0.20)),
            "endgame_clear": int(round(quota * 0.20)),
            "regular": quota,
        }
        ordered: list[tuple[str, PlayerObservation, float | None]] = []
        spillover: list[tuple[str, PlayerObservation, float | None]] = []
        for regime in ("truth_challenge_critical", "zero_truth", "duel_1v1", "endgame_clear", "regular"):
            items = buckets[regime]
            take = min(len(items), desired[regime])
            ordered.extend((regime, obs, pb) for obs, pb in items[:take])
            spillover.extend((regime, obs, pb) for obs, pb in items[take:])
        ordered.extend(spillover)

        accepted = 0
        for regime, obs, p_bluff in ordered:
            if accepted >= quota:
                break
            pid = V6_PERSONA_IDS[persona_cursor % len(V6_PERSONA_IDS)]
            # 15% mid-game persona switch simulation on later rounds so model adapts to mid-game shifts
            midgame_switched = False
            if obs.round_id >= 4 and rng.random() < 0.15:
                alt_ids = [p for p in V6_PERSONA_IDS if p != pid]
                pid = rng.choice(alt_ids)
                midgame_switched = True

            values = evaluate_v6_posterior_teacher_values(
                obs,
                persona_id=pid,
                archetypes=archetypes,
                num_rollouts=num_rollouts,
                rollout_seed=_derive_seed(seed, "v6_teacher", bundle["game_id"], obs.round_id, obs.step_id, pid),
                recency_decay=recency_decay,
                recency_weighted_shrinkage=recency_weighted_shrinkage,
                belief_fn=belief_fn,
            )
            best_sid = max(values.keys(), key=lambda sid: (values[sid], sid))
            best_val = values[best_sid]
            worst_val = min(values.values())
            advantage = best_val - sum(values.values()) / len(values)
            spread = best_val - worst_val
            own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
            is_all_truth_clear = own_truth == len(obs.own_hand) and 1 <= len(obs.own_hand) <= 3
            if is_all_truth_clear or regime in ("duel_1v1", "endgame_clear"):
                keep = spread > 1e-9
            elif regime != "regular":
                keep = advantage >= min(margin, 0.015)
            else:
                keep = advantage >= margin
            if not keep:
                continue
            samples.append(
                make_v6_action_sample(
                    obs,
                    best_sid,
                    bundle["game_id"],
                    persona_id=pid,
                    teacher_p_bluff=p_bluff,
                    rollout_candidate_values=values,
                    action_supervision_policy=action_supervision_policy,
                    rollout_best_value=best_val,
                    rollout_advantage=advantage,
                    candidate_count=len(values),
                    teacher="calibrated_persona_posterior_continuation_v6",
                    decision_regime=regime,
                    midgame_persona_switched=midgame_switched,
                    history_critical=(regime in ("truth_challenge_critical", "zero_truth", "duel_1v1")),
                )
            )
            persona_cursor += 1
            accepted += 1
    return samples


def build_v6_counterfactual_train_samples(
    num_pairs: int,
    *,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    archetypes: Sequence[ArchetypeSpec] = V6_TRAIN_ARCHETYPES,
    recency_decay: float = 0.75,
    recency_weighted_shrinkage: bool = True,
    seed: int = 42,
    num_rollouts: int = 24,
    action_supervision_policy: dict[str, Any] | None = None,
    pair_start: int = 0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build 7-regime counterfactual train pairs for adaptive_v6 (canonical IDs + persona conditioning).

    Allocation by `pair_idx % 20`:
    - 25% (0..4)   `cf_truth_challenge_flip`
    - 20% (5..8)   `cf_early_bluff_late_truth` (NEW: early rem>=2 dump vs late rem=0 clear with identical history)
    - 15% (9..11)  `cf_persona_flip` (NEW: identical hand/state flipping `tempo_clearer` vs `adaptive_hunter`/`mixed_bluffer`)
    - 15% (12..14) `cf_zero_truth_antipanic`
    - 10% (15..16) `cf_next_seat_exploit`
    - 10% (17..18) `cf_mirror_count_tell`
    -  5% (19)     `cf_midgame_switch`
    """
    if num_pairs <= 0:
        return [], []
    if pair_start < 0:
        raise ValueError("pair_start must be non-negative.")
    samples: list[dict[str, Any]] = []
    game_ids: list[str] = []
    ranks = ("Q", "K", "A")

    def _predict_p(obs: PlayerObservation) -> float | None:
        if obs.last_claim is None:
            return None
        if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
            return 1.0
        if belief_fn is not None:
            return float(belief_fn(obs))
        p = posterior_bluff_probability(
            obs,
            archetypes=archetypes,
            recency_decay=recency_decay,
            recency_weighted_shrinkage=recency_weighted_shrinkage,
            phase_aware=True,
        )
        return 0.5 if p is None else float(p)

    for pair_idx in range(pair_start, pair_start + num_pairs):
        rng = random.Random(_derive_seed(seed, "v6_counterfactual_pair", pair_idx))
        slot = pair_idx % 20
        if slot < 5:
            regime = "cf_truth_challenge_flip"
        elif slot < 9:
            regime = "cf_early_bluff_late_truth"
        elif slot < 12:
            regime = "cf_persona_flip"
        elif slot < 15:
            regime = "cf_zero_truth_antipanic"
        elif slot < 17:
            regime = "cf_next_seat_exploit"
        elif slot < 19:
            regime = "cf_mirror_count_tell"
        else:
            regime = "cf_midgame_switch"

        trank = ranks[pair_idx % len(ranks)]
        non_t = [r for r in ranks if r != trank]
        s0_shots = rng.choice((0, 0, 1))
        s1_shots = rng.choice((0, 1, 2))
        s2_shots = rng.choice((0, 1, 2))
        s3_shots = rng.choice((0, 1, 2))

        if regime == "cf_persona_flip":
            # Identical 5-card hand (2 truth + 3 junk) on lead turn: flip tempo_clearer vs adaptive_hunter / mixed_bluffer
            own_hand = sort_cards([trank, trank, non_t[0], non_t[1], non_t[0]])
            legal = _build_legal_actions_for_hand(own_hand, include_challenge=False)
            statuses = (
                PlayerPublicInfo(0, True, len(own_hand), s0_shots),
                PlayerPublicInfo(1, True, 5, s1_shots),
                PlayerPublicInfo(2, True, 5, s2_shots),
                PlayerPublicInfo(3, True, 5, s3_shots),
            )
            past_actions = (
                PublicEvent(1, 1, 1, "PLAY", 1, "Q", 4),
                PublicEvent(1, 2, 2, "PLAY", 2, "Q", 3),
                PublicEvent(2, 1, 2, "PLAY", 1, "K", 4),
                PublicEvent(2, 2, 3, "PLAY", 1, "K", 4),
            )
            past_res = (
                RoundResolution(1, "Q", 2, 3, 2, ("Q", "Q"), False, False, 3, 0, 1, False),
                RoundResolution(2, "K", 3, 0, 1, ("A",), True, True, 3, 1, 2, False),
            )
            alt_persona = "adaptive_hunter" if ((pair_idx // 20 + slot) % 2 == 0) else "mixed_bluffer"
            for tag, pid in (("tempo_clearer", "tempo_clearer"), (alt_persona, alt_persona)):
                gid = f"cf_v6_{seed}_{pair_idx:04d}_{tag}"
                game_ids.append(gid)
                obs = PlayerObservation(
                    round_id=3,
                    step_id=1,
                    observer_seat=0,
                    target_rank=trank,
                    own_hand=own_hand,
                    own_played_cards_this_round=(),
                    players_public_status=statuses,
                    last_claim=None,
                    current_round_history=(),
                    past_rounds_history=past_res,
                    legal_actions=legal,
                    past_public_actions=past_actions,
                    ablation_mode="full",
                )
                values = evaluate_v6_posterior_teacher_values(
                    obs,
                    persona_id=pid,
                    archetypes=archetypes,
                    num_rollouts=num_rollouts,
                    rollout_seed=_derive_seed(seed, "cf_v6_teacher", pair_idx, tag),
                    recency_decay=recency_decay,
                    recency_weighted_shrinkage=recency_weighted_shrinkage,
                    belief_fn=belief_fn,
                )
                best_sid = max(values.keys(), key=lambda sid: (values[sid], sid))
                advantage = values[best_sid] - sum(values.values()) / len(values)
                samples.append(
                    make_v6_action_sample(
                        obs,
                        best_sid,
                        gid,
                        persona_id=pid,
                        teacher_p_bluff=None,
                        rollout_candidate_values=values,
                        action_supervision_policy=action_supervision_policy,
                        rollout_best_value=values[best_sid],
                        rollout_advantage=advantage,
                        candidate_count=len(values),
                        teacher="calibrated_persona_posterior_continuation_v6",
                        source="v6_counterfactual_persona_pair",
                        decision_regime=regime,
                        history_critical=True,
                    )
                )
            continue

        if regime == "cf_early_bluff_late_truth":
            # Seat 1 has identical phase-split history (early rem>=2 always bluff, late rem<=1 always truth).
            # Variant A: Seat 1 makes an early 2c/3c dump (rem=2..3) -> high p_bluff / CHALLENGE.
            # Variant B: Seat 1 makes a late 2c/3c hand clear (rem=0) -> low p_bluff / PLAY.
            claimed_count = rng.choice((2, 3))
            own_hand = sort_cards([trank, non_t[0], non_t[1], non_t[0], non_t[1]])
            legal = _build_legal_actions_for_hand(own_hand, include_challenge=True)
            past_actions = (
                PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
                PublicEvent(2, 1, 1, "PLAY", 3, "K", 2),
                PublicEvent(3, 1, 1, "PLAY", 2, "A", 3),
                PublicEvent(4, 1, 1, "PLAY", 3, "Q", 2),
                PublicEvent(4, 2, 2, "PLAY", 1, "Q", 4),
                PublicEvent(4, 3, 1, "PLAY", 2, "Q", 0),
                PublicEvent(5, 1, 1, "PLAY", 2, "K", 3),
                PublicEvent(5, 2, 2, "PLAY", 1, "K", 4),
                PublicEvent(5, 3, 1, "PLAY", 3, "K", 0),
                PublicEvent(6, 1, 1, "PLAY", 3, "A", 2),
                PublicEvent(6, 2, 2, "PLAY", 1, "A", 4),
                PublicEvent(6, 3, 1, "PLAY", 2, "A", 0),
            )
            past_res = (
                RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 3, ("Q", "Q", "A"), True, True, 1, 1, 2, False),
                RoundResolution(3, "A", 1, 0, 2, ("Q", "K"), True, True, 1, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, 2, ("Q", "Q"), False, False, 0, 0, 1, False),
                RoundResolution(5, "K", 1, 0, 3, ("K", "K", "JOKER"), False, False, 0, 1, 2, False),
                RoundResolution(6, "A", 1, 0, 2, ("A", "A"), False, False, 0, 2, 3, False),
            )
            pid = V6_PERSONA_IDS[pair_idx % len(V6_PERSONA_IDS)]
            for tag, rem_cards in (("early_dump", 5 - claimed_count), ("late_clear", 0)):
                gid = f"cf_v6_{seed}_{pair_idx:04d}_{tag}"
                game_ids.append(gid)
                statuses = (
                    PlayerPublicInfo(0, True, len(own_hand), s0_shots),
                    PlayerPublicInfo(1, True, rem_cards, s1_shots),
                    PlayerPublicInfo(2, True, 5, s2_shots),
                    PlayerPublicInfo(3, True, 5, s3_shots),
                )
                claim = ClaimEvent(7, 2 if rem_cards > 0 else 4, 1, trank, claimed_count, rem_cards)
                if rem_cards > 0:
                    cur_hist = (PublicEvent(7, 1, 1, "PLAY", claimed_count, trank, rem_cards),)
                else:
                    first_dump = 5 - claimed_count
                    cur_hist = (
                        PublicEvent(7, 1, 1, "PLAY", first_dump, trank, claimed_count),
                        PublicEvent(7, 2, 2, "PLAY", 1, trank, 4),
                        PublicEvent(7, 3, 1, "PLAY", claimed_count, trank, 0),
                    )
                obs = PlayerObservation(
                    round_id=7,
                    step_id=2 if rem_cards > 0 else 4,
                    observer_seat=0,
                    target_rank=trank,
                    own_hand=own_hand,
                    own_played_cards_this_round=(),
                    players_public_status=statuses,
                    last_claim=claim,
                    current_round_history=cur_hist,
                    past_rounds_history=past_res,
                    legal_actions=legal,
                    past_public_actions=past_actions,
                    ablation_mode="full",
                )
                p_bluff = _predict_p(obs)
                values = evaluate_v6_posterior_teacher_values(
                    obs,
                    persona_id=pid,
                    archetypes=archetypes,
                    num_rollouts=num_rollouts,
                    rollout_seed=_derive_seed(seed, "cf_v6_teacher", pair_idx, tag),
                    recency_decay=recency_decay,
                    recency_weighted_shrinkage=recency_weighted_shrinkage,
                    belief_fn=belief_fn,
                )
                best_sid = max(values.keys(), key=lambda sid: (values[sid], sid))
                advantage = values[best_sid] - sum(values.values()) / len(values)
                samples.append(
                    make_v6_action_sample(
                        obs,
                        best_sid,
                        gid,
                        persona_id=pid,
                        teacher_p_bluff=p_bluff,
                        rollout_candidate_values=values,
                        action_supervision_policy=action_supervision_policy,
                        rollout_best_value=values[best_sid],
                        rollout_advantage=advantage,
                        candidate_count=len(values),
                        teacher="calibrated_persona_posterior_continuation_v6",
                        source="v6_counterfactual_phase_pair",
                        decision_regime=regime,
                        history_critical=True,
                    )
                )
            continue

        if regime == "cf_next_seat_exploit":
            own_hand = sort_cards([trank, trank, non_t[0], non_t[1], non_t[0]])
            legal = _build_legal_actions_for_hand(own_hand, include_challenge=False)
            statuses = (
                PlayerPublicInfo(0, True, len(own_hand), s0_shots),
                PlayerPublicInfo(1, True, 5, s1_shots),
                PlayerPublicInfo(2, True, 5, s2_shots),
                PlayerPublicInfo(3, True, 5, s3_shots),
            )
            pa_single_hunter = (
                PublicEvent(1, 1, 0, "PLAY", 1, "Q", 4),
                PublicEvent(1, 2, 1, "CHALLENGE", 0, "", 5, False),
                PublicEvent(2, 1, 0, "PLAY", 1, "K", 4),
                PublicEvent(2, 2, 1, "CHALLENGE", 0, "", 5, False),
                PublicEvent(3, 1, 0, "PLAY", 2, "A", 3),
                PublicEvent(3, 2, 1, "PLAY", 1, "A", 4),
                PublicEvent(4, 1, 0, "PLAY", 2, "Q", 3),
                PublicEvent(4, 2, 1, "PLAY", 1, "Q", 4),
            )
            pa_multi_hunter = (
                PublicEvent(1, 1, 0, "PLAY", 2, "Q", 3),
                PublicEvent(1, 2, 1, "CHALLENGE", 0, "", 5, False),
                PublicEvent(2, 1, 0, "PLAY", 2, "K", 3),
                PublicEvent(2, 2, 1, "CHALLENGE", 0, "", 5, False),
                PublicEvent(3, 1, 0, "PLAY", 1, "A", 4),
                PublicEvent(3, 2, 1, "PLAY", 1, "A", 4),
                PublicEvent(4, 1, 0, "PLAY", 1, "Q", 4),
                PublicEvent(4, 2, 1, "PLAY", 1, "Q", 4),
            )
            res_sh = (
                RoundResolution(1, "Q", 0, 1, 1, ("K",), True, True, 0, 0, 1, False),
                RoundResolution(2, "K", 0, 1, 1, ("K",), False, False, 1, 0, 1, False),
            )
            res_mh = (
                RoundResolution(1, "Q", 0, 1, 2, ("K", "A"), True, True, 0, 0, 1, False),
                RoundResolution(2, "K", 0, 1, 2, ("K", "K"), False, False, 1, 0, 1, False),
            )
            pid = "tempo_clearer" if pair_idx % 2 == 0 else "mixed_bluffer"
            for tag, pa_h, pr_h in (("single_hunter", pa_single_hunter, res_sh), ("multi_hunter", pa_multi_hunter, res_mh)):
                gid = f"cf_v6_{seed}_{pair_idx:04d}_{tag}"
                game_ids.append(gid)
                obs = PlayerObservation(
                    round_id=5,
                    step_id=1,
                    observer_seat=0,
                    target_rank=trank,
                    own_hand=own_hand,
                    own_played_cards_this_round=(),
                    players_public_status=statuses,
                    last_claim=None,
                    current_round_history=(),
                    past_rounds_history=pr_h,
                    legal_actions=legal,
                    past_public_actions=pa_h,
                    ablation_mode="full",
                )
                values = evaluate_v6_posterior_teacher_values(
                    obs,
                    persona_id=pid,
                    archetypes=archetypes,
                    num_rollouts=num_rollouts,
                    rollout_seed=_derive_seed(seed, "cf_v6_teacher", pair_idx, tag),
                    recency_decay=recency_decay,
                    recency_weighted_shrinkage=recency_weighted_shrinkage,
                    belief_fn=belief_fn,
                )
                best_sid = max(values.keys(), key=lambda sid: (values[sid], sid))
                advantage = values[best_sid] - sum(values.values()) / len(values)
                samples.append(
                    make_v6_action_sample(
                        obs,
                        best_sid,
                        gid,
                        persona_id=pid,
                        teacher_p_bluff=None,
                        rollout_candidate_values=values,
                        action_supervision_policy=action_supervision_policy,
                        rollout_best_value=values[best_sid],
                        rollout_advantage=advantage,
                        candidate_count=len(values),
                        teacher="calibrated_persona_posterior_continuation_v6",
                        source="v6_counterfactual_next_seat_pair",
                        decision_regime=regime,
                        history_critical=True,
                    )
                )
            continue

        # Remaining 4 regimes share the pending-claim counterfactual skeleton
        if regime == "cf_zero_truth_antipanic":
            own_hand = sort_cards([non_t[0], non_t[1], non_t[0], non_t[1]])
            claimed_count = rng.choice((1, 2))
        else:
            own_hand = sort_cards([trank, non_t[0], non_t[1], non_t[0]])
            claimed_count = rng.choice((1, 2, 3))
        legal = _build_legal_actions_for_hand(own_hand, include_challenge=True)
        if regime in ("cf_truth_challenge_flip", "cf_zero_truth_antipanic") and claimed_count == 1:
            claimer_rem = rng.choice((4, 2, 2, 1))
        else:
            claimer_rem = max(0, 5 - claimed_count)
        if claimed_count == 1 and claimer_rem < 4:
            first_dump = 5 - (claimer_rem + 1)
            s2_hand = 4
            claim_step_id = 3
            obs_step_id = 4
            cur_hist = (
                PublicEvent(7, 1, 1, "PLAY", first_dump, trank, claimer_rem + 1),
                PublicEvent(7, 2, 2, "PLAY", 1, trank, 4),
                PublicEvent(7, 3, 1, "PLAY", 1, trank, claimer_rem),
            )
        else:
            s2_hand = 5
            claim_step_id = 2
            obs_step_id = 2
            cur_hist = (PublicEvent(7, 1, 1, "PLAY", claimed_count, trank, claimer_rem),)
        statuses = (
            PlayerPublicInfo(0, True, len(own_hand), s0_shots),
            PlayerPublicInfo(1, True, claimer_rem, s1_shots),
            PlayerPublicInfo(2, True, s2_hand, s2_shots),
            PlayerPublicInfo(3, True, 5, s3_shots),
        )
        claim = ClaimEvent(7, claim_step_id, 1, trank, claimed_count, claimer_rem)
        c = claimed_count
        if regime == "cf_mirror_count_tell":
            past_actions = (
                PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
                PublicEvent(2, 1, 1, "PLAY", 2, "K", 3),
                PublicEvent(3, 1, 1, "PLAY", 3, "A", 2),
                PublicEvent(4, 1, 1, "PLAY", 1, "Q", 4),
                PublicEvent(5, 1, 1, "PLAY", 1, "K", 4),
                PublicEvent(6, 1, 1, "PLAY", 1, "A", 4),
            )
            hist_a = (
                RoundResolution(1, "Q", 1, 0, 2, ("Q", "Q"), False, False, 0, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 2, ("K", "JOKER"), False, False, 0, 1, 2, False),
                RoundResolution(3, "A", 1, 0, 3, ("A", "A", "JOKER"), False, False, 0, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),
                RoundResolution(5, "K", 1, 0, 1, ("A",), True, True, 1, 1, 2, False),
                RoundResolution(6, "A", 1, 0, 1, ("Q",), True, True, 1, 2, 3, False),
            )
            hist_b = (
                RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 2, ("Q", "A"), True, True, 1, 1, 2, False),
                RoundResolution(3, "A", 1, 0, 3, ("Q", "K", "K"), True, True, 1, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, 1, ("Q",), False, False, 0, 0, 1, False),
                RoundResolution(5, "K", 1, 0, 1, ("K",), False, False, 0, 1, 2, False),
                RoundResolution(6, "A", 1, 0, 1, ("A",), False, False, 0, 2, 3, False),
            )
            pair_defs = (("ai_style_mt", hist_a), ("human_style_mb", hist_b))
        elif regime == "cf_midgame_switch":
            past_actions = tuple(PublicEvent(r, 1, 1, "PLAY", c, ranks[(r - 1) % 3], max(0, 5 - c)) for r in range(1, 7))
            hist_to_bluffer = (
                RoundResolution(1, "Q", 1, 0, c, tuple(["Q"] * c), False, False, 0, 0, 1, False),
                RoundResolution(2, "K", 1, 0, c, tuple(["K"] * c), False, False, 0, 1, 2, False),
                RoundResolution(3, "A", 1, 0, c, tuple(["A"] * c), False, False, 0, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, c, tuple(["K"] * c), True, True, 1, 0, 1, False),
                RoundResolution(5, "K", 1, 0, c, tuple(["A"] * c), True, True, 1, 1, 2, False),
                RoundResolution(6, "A", 1, 0, c, tuple(["Q"] * c), True, True, 1, 2, 3, False),
            )
            hist_to_honest = (
                RoundResolution(1, "Q", 1, 0, c, tuple(["K"] * c), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, c, tuple(["A"] * c), True, True, 1, 1, 2, False),
                RoundResolution(3, "A", 1, 0, c, tuple(["Q"] * c), True, True, 1, 2, 3, False),
                RoundResolution(4, "Q", 1, 0, c, tuple(["Q"] * c), False, False, 0, 0, 1, False),
                RoundResolution(5, "K", 1, 0, c, tuple(["K"] * c), False, False, 0, 1, 2, False),
                RoundResolution(6, "A", 1, 0, c, tuple(["A"] * c), False, False, 0, 2, 3, False),
            )
            pair_defs = (("switched_to_bluffer", hist_to_bluffer), ("switched_to_honest", hist_to_honest))
        else:
            past_actions = tuple(PublicEvent(r, 1, 1, "PLAY", c, ranks[(r - 1) % 3], max(0, 5 - c)) for r in range(1, 7))
            honest_hist = tuple(
                RoundResolution(r, ranks[(r - 1) % 3], 1, 0, c, tuple([ranks[(r - 1) % 3]] * c), False, False, 0, (r - 1) % 3, (r - 1) % 3 + 1, False)
                for r in range(1, 7)
            )
            bluff_hist = tuple(
                RoundResolution(r, ranks[(r - 1) % 3], 1, 0, c, tuple([ranks[r % 3]] * c), True, True, 1, (r - 1) % 3, (r - 1) % 3 + 1, False)
                for r in range(1, 7)
            )
            pair_defs = (("honest", honest_hist), ("bluffer", bluff_hist))

        pid = V6_PERSONA_IDS[pair_idx % len(V6_PERSONA_IDS)]
        for tag, past_res in pair_defs:
            gid = f"cf_v6_{seed}_{pair_idx:04d}_{tag}"
            game_ids.append(gid)
            obs = PlayerObservation(
                round_id=7,
                step_id=obs_step_id,
                observer_seat=0,
                target_rank=trank,
                own_hand=own_hand,
                own_played_cards_this_round=(),
                players_public_status=statuses,
                last_claim=claim,
                current_round_history=cur_hist,
                past_rounds_history=past_res,
                legal_actions=legal,
                past_public_actions=past_actions,
                ablation_mode="full",
            )
            p_bluff = _predict_p(obs)
            values = evaluate_v6_posterior_teacher_values(
                obs,
                persona_id=pid,
                archetypes=archetypes,
                num_rollouts=num_rollouts,
                rollout_seed=_derive_seed(seed, "cf_v6_teacher", pair_idx, tag),
                recency_decay=recency_decay,
                recency_weighted_shrinkage=recency_weighted_shrinkage,
                belief_fn=belief_fn,
            )
            best_sid = max(values.keys(), key=lambda sid: (values[sid], sid))
            advantage = values[best_sid] - sum(values.values()) / len(values)
            samples.append(
                make_v6_action_sample(
                    obs,
                    best_sid,
                    gid,
                    persona_id=pid,
                    teacher_p_bluff=p_bluff,
                    rollout_candidate_values=values,
                    action_supervision_policy=action_supervision_policy,
                    rollout_best_value=values[best_sid],
                    rollout_advantage=advantage,
                    candidate_count=len(values),
                    teacher="calibrated_persona_posterior_continuation_v6",
                    source="v6_counterfactual_history_pair",
                    decision_regime=regime,
                    history_critical=True,
                )
            )
    return samples, game_ids
