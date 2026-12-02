#!/usr/bin/env python3
"""100% Pure-Synthetic Zero-API 6-Point Quantitative Validation for adaptive_v6.

Strictly pure synthetic development validation (zero Tinker API calls, zero archived
replay access). Frozen read-only regression on historical replays lives strictly in
the physically separate `scripts/audit_v6_human_regression.py`.

Runs 6 local pure-synthetic checks:
  [1/6] Action-space dedup (~8.6 -> ~5.7), fake-tie reduction, and mixed_play coverage.
  [2/6] Multi-persona controllability (num_pairs=160; exact 12:12 tempo_vs_hunter and
        tempo_vs_mixed splits), tempo_clearer truth/bluff mix, and hunter counter-shift.
  [3/6] Phase-split counterfactuals (n=32 cf_early_bluff_late_truth) and SAD floor-safe
        probing trigger & post-reveal / shots>=1 shutoff.
  [4/6] Exact 3-scope chamber-aware AIVAT variance reduction aligned 1:1 with tinker_rl.py:
        (a) cross-seed single-game (n=768),
        (b) shared-env_seed GRPO within-group (n=200 groups = 800 games; both undiscounted
            episode and real gamma=0.90 discounted R1 step-level aivat_fut),
        (c) independent 4-seat Latin-square paired blocks (n=192 -> theoretical 32-game std).
  [5/6] 200-game local high-pressure arenas (human-style phase-split + unseen v6 pool):
        all 4 v6 personas vs v5 teacher (total win, AIVAT win, 1v1 win, multi ratio, spread).
  [6/6] 26-dim weight health audit (asserting 18 masked weights == 0.0) + independent-seed
        pure-synthetic held-out belief benchmark (120 games syn_human + 120 games syn_ai/nsb)
        comparing v5_cal vs v6_pure_bayes vs v6_cal + local Qwen3.5-9B MRTPO BPE boundary check.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liars_agent.agents.base import BaseAgent
from liars_agent.agents.canonical_actions import CANONICAL_ACTION_IDS, canonical_legal_actions
from liars_agent.agents.prompt_builder import format_action_completion
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import (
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
    ParameterizedArchetypeBot,
    TEMPO_TRUTH_CLEARER,
    UNSEEN_ADAPTIVE_CLEARER,
    UNSEEN_HUMAN_BAITER,
    UNSEEN_MIRROR_SINGLE_BLUFFER,
    V4_TRAIN_ARCHETYPES,
    V5_TRAIN_ARCHETYPES,
    V6_TRAIN_ARCHETYPES,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBotV5,
    PosteriorAdaptiveBotV6,
    V6_ACTIVE_BELIEF_WEIGHT_INDICES,
    V6_BELIEF_FEATURE_NAMES,
    build_v6_counterfactual_train_samples,
    extract_v5_action_samples,
    extract_v6_action_samples,
    extract_v6_belief_samples,
    generate_adaptive_v5_replays,
    generate_adaptive_v6_replays,
    posterior_bluff_probability,
)
from liars_agent.training.tinker_rl import (
    compute_v6_aux_weight_scales,
    find_action_token_start,
    find_p_bluff_value_span,
)
from liars_agent.training.v6_personas import V6_DEFAULT_GAMMA, V6_PERSONA_IDS

V5_POSTERIOR_PATH = ROOT / "results/adaptive_v5_20261130/models/v5_calibrated_posterior.json"


def _logloss(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    if not preds:
        return None
    eps = 1e-6
    return sum(
        -(y * math.log(min(1 - eps, max(eps, p))) + (1 - y) * math.log(min(1 - eps, max(eps, 1 - p))))
        for p, y in zip(preds, labels)
    ) / len(preds)


def _brier(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    if not preds:
        return None
    return sum((p - y) ** 2 for p, y in zip(preds, labels)) / len(preds)


def _auc(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    pos = [p for p, y in zip(preds, labels) if y == 1]
    neg = [p for p, y in zip(preds, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _fit_v6_posterior(
    num_games: int = 180, seed: int = 20261202
) -> tuple[CalibratedPosteriorBelief, float, int, float]:
    """Fit v6 26-weight (8 active orthogonal) posterior strictly on synthetic V6_TRAIN_ARCHETYPES."""
    replays = generate_adaptive_v6_replays(
        num_games,
        base_seed=seed,
        archetypes=V6_TRAIN_ARCHETYPES,
        human_style_seat_prob=0.35,
        adaptive_seat_prob=0.20,
        switcher_seat_prob=0.15,
    )
    belief_rows = extract_v6_belief_samples(replays, target_samples=num_games * 16, seed=seed)
    pairs = [(PlayerObservation.from_dict(r["observation"]), int(r["label"])) for r in belief_rows]
    non_forced_pairs = [(o, y) for o, y in pairs if len(o.legal_actions) > 1]
    eval_pairs = non_forced_pairs if non_forced_pairs else pairs
    train_bluff_rate = sum(y for _, y in eval_pairs) / max(1, len(eval_pairs))
    cal = CalibratedPosteriorBelief(
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        feature_version="v6",
        phase_aware_shrinkage=True,
    )
    cal.fit(pairs, monotonic_reveals=True)
    train_mean_p = sum(cal.predict(o) for o, _ in eval_pairs) / max(1, len(eval_pairs))
    return cal, train_bluff_rate, len(eval_pairs), train_mean_p


def _v5_teacher_worker(args: tuple[int, int, int, int, list[float]]) -> list[dict[str, Any]]:
    idx, games, target, rollouts, weights = args
    cal = CalibratedPosteriorBelief(
        archetypes=V5_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
    )
    cal.weights = list(weights)
    replays = generate_adaptive_v5_replays(games, base_seed=5000 + idx * 97, switcher_seat_prob=0.15)
    return extract_v5_action_samples(
        replays,
        target_samples=target,
        belief_fn=cal.predict,
        archetypes=V5_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        num_rollouts=rollouts,
        margin=0.04,
        seed=500 + idx,
    )


def _v6_teacher_worker(args: tuple[int, int, int, int, list[float]]) -> list[dict[str, Any]]:
    idx, games, target, rollouts, weights = args
    cal = CalibratedPosteriorBelief(
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        feature_version="v6",
        phase_aware_shrinkage=True,
    )
    cal.weights = list(weights)
    replays = generate_adaptive_v6_replays(games, base_seed=6000 + idx * 97)
    return extract_v6_action_samples(
        replays,
        target_samples=target,
        belief_fn=cal.predict,
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        num_rollouts=rollouts,
        margin=0.03,
        seed=600 + idx,
    )


def _v6_cf_chunk_worker(args: tuple[int, int, int, int, list[float]]) -> list[dict[str, Any]]:
    pair_start, chunk_pairs, rollouts, seed, weights = args
    cal = CalibratedPosteriorBelief(
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        feature_version="v6",
        phase_aware_shrinkage=True,
    )
    cal.weights = list(weights)
    rows, _ = build_v6_counterfactual_train_samples(
        chunk_pairs,
        belief_fn=cal.predict,
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=cal.recency_decay,
        recency_weighted_shrinkage=cal.recency_weighted_shrinkage,
        seed=seed,
        num_rollouts=rollouts,
        pair_start=pair_start,
    )
    return rows


def _audit_check1_action_space(
    v5_rows: list[dict[str, Any]],
    v6_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_counts = []
    canon_counts = []
    for r in v6_rows:
        obs = PlayerObservation.from_dict(r["observation"])
        raw_counts.append(len(obs.legal_actions))
        canon_counts.append(len(canonical_legal_actions(obs)))

    v5_groups = Counter(r["action_supervision"]["group"] for r in v5_rows)
    v6_groups = Counter(r["action_supervision"]["group"] for r in v6_rows)
    v5_tie_rate = v5_groups["tied"] / max(1, len(v5_rows))
    v6_tie_rate = v6_groups["tied"] / max(1, len(v6_rows))
    tie_reduction = (v5_tie_rate - v6_tie_rate) / max(1e-9, v5_tie_rate) if v5_tie_rate > 0 else 1.0
    v6_mixed_rate = v6_groups["mixed_play"] / max(1, len(v6_rows))

    return {
        "v5_n": len(v5_rows),
        "v6_n": len(v6_rows),
        "mean_raw_legal_candidates": round(sum(raw_counts) / max(1, len(raw_counts)), 2),
        "mean_canonical_candidates": round(sum(canon_counts) / max(1, len(canon_counts)), 2),
        "v5_groups": dict(v5_groups),
        "v6_groups": dict(v6_groups),
        "v6_regimes": dict(Counter(r.get("decision_regime") for r in v6_rows)),
        "v6_personas": dict(Counter(r.get("persona_id") for r in v6_rows)),
        "v5_exact_tie_rate": round(v5_tie_rate, 4),
        "v6_exact_tie_rate": round(v6_tie_rate, 4),
        "fake_tie_reduction_pct": round(tie_reduction * 100.0, 2),
        "v6_mixed_play_coverage_rate": round(v6_mixed_rate, 4),
    }


def _audit_check2_and_3_cf_and_sad(
    v6_cal: CalibratedPosteriorBelief,
    *,
    num_pairs: int = 160,
    rollouts: int = 24,
    workers: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chunk_size = 20
    tasks: list[tuple[int, int, int, int, list[float]]] = []
    for start in range(0, num_pairs, chunk_size):
        cnt = min(chunk_size, num_pairs - start)
        tasks.append((start, cnt, rollouts, 20261202, list(v6_cal.weights)))

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            chunks = list(pool.map(_v6_cf_chunk_worker, tasks))
        cf_rows = [r for ch in chunks for r in ch]
    else:
        cf_rows = [r for t in tasks for r in _v6_cf_chunk_worker(t)]

    pf_total = pf_flips = 0
    pf_th_total = pf_th_flips = 0
    pf_tm_total = pf_tm_flips = 0
    pf_th_actions: Counter[str] = Counter()
    pf_tm_actions: Counter[str] = Counter()
    eb_total = eb_flips = 0
    eb_dps: list[float] = []
    ns_total = ns_flips = 0
    tr_total = tr_flips = 0
    zt_total = zt_flips = 0
    rem2_c1_total = rem2_c1_flips = 0
    mc_total = mc_flips = 0
    ms_total = ms_flips = 0

    for i in range(0, len(cf_rows), 2):
        r0, r1 = cf_rows[i], cf_rows[i + 1]
        reg = r0.get("decision_regime")
        a0 = json.loads(r0["completion"])["chosen_action_id"]
        a1 = json.loads(r1["completion"])["chosen_action_id"]
        lc0 = r0.get("observation", {}).get("last_claim")
        is_rem2_c1 = (
            isinstance(lc0, dict)
            and lc0.get("claimer_remaining_cards") == 2
            and lc0.get("claimed_count") == 1
        )
        if reg == "cf_persona_flip":
            pf_total += 1
            if a0 != a1:
                pf_flips += 1
            alt_pid = r1.get("persona_id")
            if alt_pid == "adaptive_hunter":
                pf_th_total += 1
                pf_th_actions[f"{a0} -> {a1}"] += 1
                if a0 != a1:
                    pf_th_flips += 1
            elif alt_pid == "mixed_bluffer":
                pf_tm_total += 1
                pf_tm_actions[f"{a0} -> {a1}"] += 1
                if a0 != a1:
                    pf_tm_flips += 1
        elif reg == "cf_early_bluff_late_truth":
            eb_total += 1
            if r0.get("teacher_p_bluff") is not None and r1.get("teacher_p_bluff") is not None:
                eb_dps.append(float(r0["teacher_p_bluff"]) - float(r1["teacher_p_bluff"]))
            if a0 == "CHALLENGE" and a1 != "CHALLENGE":
                eb_flips += 1
        elif reg == "cf_next_seat_exploit":
            ns_total += 1
            if a0 != a1:
                ns_flips += 1
        elif reg == "cf_truth_challenge_flip":
            tr_total += 1
            if a0 != "CHALLENGE" and a1 == "CHALLENGE":
                tr_flips += 1
            if is_rem2_c1:
                rem2_c1_total += 1
                if a0 != "CHALLENGE" and a1 == "CHALLENGE":
                    rem2_c1_flips += 1
        elif reg == "cf_zero_truth_antipanic":
            zt_total += 1
            if a0 != "CHALLENGE" and a1 == "CHALLENGE":
                zt_flips += 1
            if is_rem2_c1:
                rem2_c1_total += 1
                if a0 != "CHALLENGE" and a1 == "CHALLENGE":
                    rem2_c1_flips += 1
        elif reg == "cf_mirror_count_tell":
            mc_total += 1
            if a0 != a1:
                mc_flips += 1
        elif reg == "cf_midgame_switch":
            ms_total += 1
            if a0 == "CHALLENGE" and a1 != "CHALLENGE":
                ms_flips += 1

    # Check tempo_clearer hunter counter-shift (vs multi_hunter vs single_hunter) over 80 states
    tempo_bot = PosteriorAdaptiveBotV6(persona_id="tempo_clearer", seed=42, belief_fn=v6_cal.predict)
    mh_multi_truth = mh_multi_bluff = sh_multi_truth = sh_multi_bluff = 0
    ranks = ("Q", "K", "A")
    pa_mh = (
        PublicEvent(1, 1, 0, "PLAY", 2, "Q", 3),
        PublicEvent(1, 2, 1, "CHALLENGE", 0, "", 5, False),
        PublicEvent(2, 1, 0, "PLAY", 2, "K", 3),
        PublicEvent(2, 2, 1, "CHALLENGE", 0, "", 5, False),
        PublicEvent(3, 1, 0, "PLAY", 1, "A", 4),
        PublicEvent(3, 2, 1, "PLAY", 1, "A", 4),
    )
    pa_sh = (
        PublicEvent(1, 1, 0, "PLAY", 1, "Q", 4),
        PublicEvent(1, 2, 1, "CHALLENGE", 0, "", 5, False),
        PublicEvent(2, 1, 0, "PLAY", 1, "K", 4),
        PublicEvent(2, 2, 1, "CHALLENGE", 0, "", 5, False),
        PublicEvent(3, 1, 0, "PLAY", 2, "A", 3),
        PublicEvent(3, 2, 1, "PLAY", 1, "A", 4),
    )
    for k in range(80):
        tr = ranks[k % 3]
        non_t = [r for r in ranks if r != tr]
        hand = sort_cards([tr, tr, non_t[0], non_t[1], non_t[0]])
        eng = LiarsBarEngine(game_id=f"hc_{k}", game_seed=1000 + k)
        eng.hands[0] = list(hand)
        eng.target_rank = tr
        eng.current_turn_seat = 0
        eng.pending_play = None
        base_obs = eng.get_observation(0)
        for is_mh, pa in ((True, pa_mh), (False, pa_sh)):
            obs_k = PlayerObservation.from_dict({
                **base_obs.to_dict(),
                "round_id": 4 + k,
                "past_public_actions": [e.to_dict() for e in pa],
            })
            act, _ = tempo_bot.select_action(obs_k)
            if act.action_type == "PLAY" and len(act.cards) >= 2:
                is_bluff = any(not is_card_truthful(c, tr) for c in act.cards)
                if is_mh:
                    if is_bluff:
                        mh_multi_bluff += 1
                    else:
                        mh_multi_truth += 1
                else:
                    if is_bluff:
                        sh_multi_bluff += 1
                    else:
                        sh_multi_truth += 1

    # Check SAD floor-safe probing trigger on censored shots==0 vs post-reveal shutoff vs shots>=1 shutoff
    hunter_bot = PosteriorAdaptiveBotV6(persona_id="adaptive_hunter", seed=42, belief_fn=lambda _o: 0.56)
    sad_elig_triggers = sad_post_reveal_triggers = sad_shot1_triggers = 0
    sad_n = 40
    pa_censored = (
        PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
        PublicEvent(1, 2, 2, "PLAY", 1, "Q", 4),
        PublicEvent(2, 1, 1, "PLAY", 3, "K", 2),
        PublicEvent(2, 2, 2, "PLAY", 1, "K", 4),
    )
    for k in range(sad_n):
        tr = ranks[k % 3]
        non_t = [r for r in ranks if r != tr]
        hand = sort_cards([tr, non_t[0], non_t[1], non_t[0], non_t[1]])
        eng = LiarsBarEngine(game_id=f"sad_{k}", game_seed=2000 + k)
        eng.hands[0] = list(hand)
        eng.target_rank = tr
        eng.current_turn_seat = 0
        base = eng.get_observation(0)
        legal = [
            {"action_id": "A0", "action_type": "CHALLENGE", "cards": []},
            *[a.to_dict() for a in base.legal_actions],
        ]
        for idx_a, a in enumerate(legal):
            a["action_id"] = f"A{idx_a}"
        statuses_0 = [
            PlayerPublicInfo(0, True, 5, 0).to_dict(),
            PlayerPublicInfo(1, True, 3, 0).to_dict(),
            PlayerPublicInfo(2, True, 5, 0).to_dict(),
            PlayerPublicInfo(3, True, 5, 0).to_dict(),
        ]
        statuses_1 = [
            PlayerPublicInfo(0, True, 5, 1).to_dict(),
            PlayerPublicInfo(1, True, 3, 0).to_dict(),
            PlayerPublicInfo(2, True, 5, 0).to_dict(),
            PlayerPublicInfo(3, True, 5, 0).to_dict(),
        ]
        claim_d = ClaimEvent(4, 2, 1, tr, 2, 3).to_dict()
        cur_d = [PublicEvent(4, 1, 1, "PLAY", 2, tr, 3).to_dict()]

        obs_elig = PlayerObservation.from_dict({
            **base.to_dict(),
            "round_id": 4,
            "step_id": 2,
            "players_public_status": statuses_0,
            "last_claim": claim_d,
            "current_round_history": cur_d,
            "past_public_actions": [e.to_dict() for e in pa_censored],
            "past_rounds_history": [],
            "legal_actions": legal,
        })
        if hunter_bot.select_action(obs_elig)[0].action_type == "CHALLENGE":
            sad_elig_triggers += 1

        obs_post_rev = PlayerObservation.from_dict({
            **obs_elig.to_dict(),
            "past_public_actions": [e.to_dict() for e in (*pa_censored, PublicEvent(3, 1, 1, "PLAY", 2, tr, 3))],
            "past_rounds_history": [
                RoundResolution(3, tr, 1, 0, 2, (non_t[0], non_t[1]), True, True, 1, 0, 1, False).to_dict()
            ],
        })
        if hunter_bot.select_action(obs_post_rev)[0].action_type == "CHALLENGE":
            sad_post_reveal_triggers += 1

        obs_shot1 = PlayerObservation.from_dict({
            **obs_elig.to_dict(),
            "players_public_status": statuses_1,
        })
        if hunter_bot.select_action(obs_shot1)[0].action_type == "CHALLENGE":
            sad_shot1_triggers += 1

    check2 = {
        "num_cf_pairs": num_pairs,
        "cf_persona_flip": f"{pf_flips}/{pf_total}",
        "cf_persona_flip_rate": round(pf_flips / max(1, pf_total), 4),
        "cf_persona_flip_tempo_vs_hunter": f"{pf_th_flips}/{pf_th_total}",
        "cf_persona_flip_tempo_vs_hunter_rate": round(pf_th_flips / max(1, pf_th_total), 4),
        "cf_persona_flip_tempo_vs_hunter_actions": dict(pf_th_actions),
        "cf_persona_flip_tempo_vs_mixed": f"{pf_tm_flips}/{pf_tm_total}",
        "cf_persona_flip_tempo_vs_mixed_rate": round(pf_tm_flips / max(1, pf_tm_total), 4),
        "cf_persona_flip_tempo_vs_mixed_actions": dict(pf_tm_actions),
        "cf_next_seat_exploit_flips": f"{ns_flips}/{ns_total}",
        "cf_truth_challenge_flips": f"{tr_flips}/{tr_total}",
        "cf_truth_challenge_flip_rate": round(tr_flips / max(1, tr_total), 4),
        "cf_zero_truth_antipanic_flips": f"{zt_flips}/{zt_total}",
        "cf_rem2_c1_flips": f"{rem2_c1_flips}/{rem2_c1_total}",
        "cf_rem2_c1_flip_rate": round(rem2_c1_flips / max(1, rem2_c1_total), 4) if rem2_c1_total else None,
        "cf_mirror_count_tell_flips": f"{mc_flips}/{mc_total}",
        "cf_midgame_switch_flips": f"{ms_flips}/{ms_total}",
        "tempo_clearer_vs_multi_hunter_multi_bluff_share": round(
            mh_multi_bluff / max(1, mh_multi_bluff + mh_multi_truth), 4
        ),
        "tempo_clearer_vs_single_hunter_multi_bluff_share": round(
            sh_multi_bluff / max(1, sh_multi_bluff + sh_multi_truth), 4
        ),
    }
    check3 = {
        "cf_early_bluff_late_truth_flips": f"{eb_flips}/{eb_total}",
        "cf_early_bluff_late_truth_flip_rate": round(eb_flips / max(1, eb_total), 4),
        "cf_early_bluff_late_truth_mean_dp": round(sum(eb_dps) / max(1, len(eb_dps)), 4),
        "cf_early_bluff_late_truth_min_dp": round(min(eb_dps), 4) if eb_dps else None,
        "sad_probe_censored_shots0_trigger_rate": round(sad_elig_triggers / sad_n, 4),
        "sad_probe_after_reveal_trigger_rate": round(sad_post_reveal_triggers / sad_n, 4),
        "sad_probe_shots1_trigger_rate": round(sad_shot1_triggers / sad_n, 4),
    }
    return check2, check3


def _chamber_aivat_kr(
    rem_before: list[int],
    seat: int,
    penalized_seat: int,
    shots_taken_before: int,
    lethal_shot: bool,
) -> float:
    """Exact unbiased chamber-aware AIVAT chance-node control variate V_i = rem_i / sum(rem_j)."""
    p_lethal = 1.0 / max(1, 6 - int(shots_taken_before))
    rem_surv = list(rem_before)
    rem_surv[penalized_seat] = max(0, rem_surv[penalized_seat] - 1)
    rem_die = list(rem_before)
    rem_die[penalized_seat] = 0
    sum_surv = sum(rem_surv)
    sum_die = sum(rem_die)
    v_surv = (rem_surv[seat] / sum_surv) if sum_surv > 0 else 0.0
    v_die = (rem_die[seat] / sum_die) if sum_die > 0 else 0.0
    v_exp = p_lethal * v_die + (1.0 - p_lethal) * v_surv
    v_act = v_die if lethal_shot else v_surv
    return v_exp - v_act


def _run_arena_with_aivat(
    agent_factory: Callable[[int], BaseAgent],
    opp_factories: Sequence[Callable[[int], BaseAgent]],
    num_blocks: int,
    base_seed: int,
) -> tuple[dict[str, Any], list[float], list[float]]:
    wins = games = duel_games = duel_wins = 0
    tr_ch_opps = tr_ch = tr_ch_hits = 0
    z_lo_opps = z_lo_ch = 0
    hand_clears = multi_bluffs = multi_plays = all_plays = multi_opp_plays = forced_traps = 0
    raw_win_list: list[float] = []
    aivat_win_list: list[float] = []
    phase_buckets: dict[str, dict[str, int]] = {
        name: {
            "opps": 0,
            "true_bluffs": 0,
            "truth_opps": 0,
            "challenges": 0,
            "challenge_hits": 0,
            "truth_false_challenges": 0,
        }
        for name in ("rem0_all", "rem0_c3", "rem2_c1", "rem2_c3")
    }

    for b in range(num_blocks):
        env_seed = _derive_seed(base_seed, "arena_env", b)
        for seat in range(4):
            games += 1
            lineup: list[BaseAgent | None] = [None] * 4
            lineup[seat] = agent_factory(_derive_seed(base_seed, "hero", b, seat))
            for idx, fac in enumerate(opp_factories):
                opp_seat = (seat + 1 + idx) % 4
                lineup[opp_seat] = fac(_derive_seed(base_seed, "opp", b, seat, opp_seat))
            engine = LiarsBarEngine(game_id=f"arena_b{b}_s{seat}", game_seed=env_seed)
            reached_1v1 = False
            aivat_delta_sum = 0.0
            while not engine.is_game_over():
                obs = engine.get_observation()
                alive_before = sum(1 for p in obs.players_public_status if p.alive)
                rem_before = [max(0, 6 - p.shots_taken) if p.alive else 0 for p in obs.players_public_status]
                if alive_before == 2 and obs.players_public_status[seat].alive:
                    reached_1v1 = True
                turn = obs.observer_seat
                act, rec = lineup[turn].select_action(obs)  # type: ignore[union-attr]
                pending_bluff = engine.pending_play.is_bluff if engine.pending_play is not None else None
                if turn == seat and len(obs.legal_actions) > 1:
                    own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
                    if obs.last_claim is not None:
                        if isinstance(pending_bluff, bool):
                            p_rem = obs.last_claim.claimer_remaining_cards
                            p_cnt = obs.last_claim.claimed_count
                            matched_p: list[str] = []
                            if p_rem == 0:
                                matched_p.append("rem0_all")
                                if p_cnt == 3:
                                    matched_p.append("rem0_c3")
                            elif p_rem == 2 and p_cnt == 1:
                                matched_p.append("rem2_c1")
                            elif p_rem == 2 and p_cnt == 3:
                                matched_p.append("rem2_c3")
                            for bk in matched_p:
                                st_b = phase_buckets[bk]
                                st_b["opps"] += 1
                                if pending_bluff:
                                    st_b["true_bluffs"] += 1
                                else:
                                    st_b["truth_opps"] += 1
                                if act.action_type == "CHALLENGE":
                                    st_b["challenges"] += 1
                                    if pending_bluff:
                                        st_b["challenge_hits"] += 1
                                    else:
                                        st_b["truth_false_challenges"] += 1
                        if own_truth >= 1:
                            tr_ch_opps += 1
                            if act.action_type == "CHALLENGE":
                                tr_ch += 1
                                if pending_bluff:
                                    tr_ch_hits += 1
                        else:
                            if rec.belief_bluff_prob is not None and rec.belief_bluff_prob < 0.35:
                                z_lo_opps += 1
                                if act.action_type == "CHALLENGE":
                                    z_lo_ch += 1
                    if act.action_type == "PLAY":
                        all_plays += 1
                        if any(a.action_type == "PLAY" and len(a.cards) >= 2 for a in obs.legal_actions):
                            multi_opp_plays += 1
                        if len(act.cards) == len(obs.own_hand):
                            hand_clears += 1
                        if len(act.cards) >= 2:
                            multi_plays += 1
                            if any(not is_card_truthful(c, obs.target_rank) for c in act.cards):
                                multi_bluffs += 1
                res = engine.step(act, rec)
                if res is not None:
                    if (engine.alive[seat] or res.penalized_seat == seat) and alive_before >= 2:
                        aivat_delta_sum += _chamber_aivat_kr(
                            rem_before, seat, res.penalized_seat, res.shots_taken_before, res.lethal_shot
                        )
                    if res.forced_challenge and not res.challenge_succeeded and res.claimer_seat == seat:
                        forced_traps += 1
            won = engine.winner_seat == seat
            if reached_1v1:
                duel_games += 1
                if won:
                    duel_wins += 1
            if won:
                wins += 1
            raw_w = 1.0 if won else 0.0
            raw_win_list.append(raw_w)
            aivat_win_list.append(raw_w + aivat_delta_sum)

    summary = {
        "games": games,
        "wins": wins,
        "win_rate": round(wins / max(1, games), 4),
        "aivat_win_rate": round(sum(aivat_win_list) / max(1, len(aivat_win_list)), 4),
        "duel_1v1_win_rate": round(duel_wins / max(1, duel_games), 4) if duel_games else None,
        "duel_1v1_n": duel_games,
        "multi_play_ratio_over_multi_opp": round(multi_plays / max(1, multi_opp_plays), 4),
        "multi_play_ratio_all_plays": round(multi_plays / max(1, all_plays), 4),
        "multi_bluff_share_of_multi_plays": round(multi_bluffs / max(1, multi_plays), 4),
        "multi_bluffs": f"{multi_bluffs}/{multi_plays}",
        "hand_clears": hand_clears,
        "forced_traps": forced_traps,
        "truth_ge1_chal_rate": round(tr_ch / max(1, tr_ch_opps), 4),
        "truth_ge1_chal_hit_rate": round(tr_ch_hits / tr_ch, 4) if tr_ch else None,
        "zero_truth_lo35_panic_chal": f"{z_lo_ch}/{z_lo_opps}",
        "phase_challenge_diagnostics": {
            bk: {
                **st_b,
                "true_bluff_rate": round(st_b["true_bluffs"] / st_b["opps"], 4) if st_b["opps"] else None,
                "challenge_rate": round(st_b["challenges"] / st_b["opps"], 4) if st_b["opps"] else None,
                "challenge_precision": (
                    round(st_b["challenge_hits"] / st_b["challenges"], 4) if st_b["challenges"] else None
                ),
                "truth_false_challenge_rate": (
                    round(st_b["truth_false_challenges"] / st_b["truth_opps"], 4)
                    if st_b["truth_opps"]
                    else None
                ),
            }
            for bk, st_b in phase_buckets.items()
        },
    }
    return summary, raw_win_list, aivat_win_list


def _aivat_paired_blocks_worker(args: tuple[int, int, list[float]]) -> list[tuple[list[float], list[float]]]:
    start_b, end_b, weights = args
    cal = CalibratedPosteriorBelief(
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        feature_version="v6",
        phase_aware_shrinkage=True,
    )
    cal.weights = list(weights)
    opps = [
        lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
        lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
        lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
    ]
    out: list[tuple[list[float], list[float]]] = []
    for b in range(start_b, end_b):
        block_seed = _derive_seed(9000, "aivat_val_block", b)
        env_seed = _derive_seed(block_seed, "env")
        b_raw: list[float] = []
        b_aivat: list[float] = []
        for seat in range(4):
            pid = V6_PERSONA_IDS[(b + seat) % len(V6_PERSONA_IDS)]
            g_seed = _derive_seed(9000, "aivat_val_game", b, seat)
            lineup: list[BaseAgent | None] = [None] * 4
            lineup[seat] = PosteriorAdaptiveBotV6(
                persona_id=pid,
                archetypes=V6_TRAIN_ARCHETYPES,
                seed=_derive_seed(g_seed, "actor"),
                belief_fn=cal.predict,
            )
            opp_idx = 0
            for s in range(4):
                if s != seat:
                    lineup[s] = opps[opp_idx](_derive_seed(g_seed, "opp", s))
                    opp_idx += 1
            engine = LiarsBarEngine(game_id=f"aiv_b{b:03d}_s{seat}", game_seed=env_seed)
            aivat_delta_sum = 0.0
            while not engine.is_game_over():
                obs = engine.get_observation()
                alive_before = sum(1 for p in obs.players_public_status if p.alive)
                rem_before = [max(0, 6 - p.shots_taken) if p.alive else 0 for p in obs.players_public_status]
                act, rec = lineup[obs.observer_seat].select_action(obs)  # type: ignore[union-attr]
                res = engine.step(act, rec)
                if res is not None and (engine.alive[seat] or res.penalized_seat == seat) and alive_before >= 2:
                    aivat_delta_sum += _chamber_aivat_kr(
                        rem_before, seat, res.penalized_seat, res.shots_taken_before, res.lethal_shot
                    )
            raw_w = 1.0 if engine.winner_seat == seat else 0.0
            b_raw.append(raw_w)
            b_aivat.append(raw_w + aivat_delta_sum)
        out.append((b_raw, b_aivat))
    return out


def _aivat_grpo_groups_worker(
    args: tuple[int, int, int, list[float]]
) -> list[tuple[list[float], list[float], list[float], list[float]]]:
    start_g, end_g, group_size, weights = args
    cal = CalibratedPosteriorBelief(
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        feature_version="v6",
        phase_aware_shrinkage=True,
    )
    cal.weights = list(weights)
    opps = [
        lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
        lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
        lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
    ]
    gamma = V6_DEFAULT_GAMMA
    out: list[tuple[list[float], list[float], list[float], list[float]]] = []
    for g in range(start_g, end_g):
        group_seed = _derive_seed(19000, "grpo_group", g)
        env_seed = _derive_seed(group_seed, "env")
        seat = g % 4
        pid = V6_PERSONA_IDS[g % len(V6_PERSONA_IDS)]

        g_raw: list[float] = []
        g_aivat: list[float] = []
        g_max_rounds: list[int] = []
        g_terms: list[list[tuple[int, int, float]]] = []
        for sample_idx in range(group_size):
            lineup: list[BaseAgent | None] = [None] * 4
            lineup[seat] = PosteriorAdaptiveBotV6(
                persona_id=pid,
                archetypes=V6_TRAIN_ARCHETYPES,
                seed=_derive_seed(group_seed, "actor", sample_idx),
                belief_fn=cal.predict,
            )
            opp_idx = 0
            for s in range(4):
                if s != seat:
                    lineup[s] = opps[opp_idx](_derive_seed(group_seed, "opp", s))
                    opp_idx += 1
            engine = LiarsBarEngine(game_id=f"grpo_g{g:03d}_m{sample_idx}", game_seed=env_seed)
            terms: list[tuple[int, int, float]] = []
            while not engine.is_game_over():
                obs = engine.get_observation()
                alive_before = sum(1 for p in obs.players_public_status if p.alive)
                rem_before = [max(0, 6 - p.shots_taken) if p.alive else 0 for p in obs.players_public_status]
                act, rec = lineup[obs.observer_seat].select_action(obs)  # type: ignore[union-attr]
                res = engine.step(act, rec)
                if res is not None and (engine.alive[seat] or res.penalized_seat == seat) and alive_before >= 2:
                    k_r = _chamber_aivat_kr(
                        rem_before, seat, res.penalized_seat, res.shots_taken_before, res.lethal_shot
                    )
                    terms.append((res.round_id, alive_before, float(k_r)))
            raw_w = 1.0 if engine.winner_seat == seat else 0.0
            g_raw.append(raw_w)
            g_aivat.append(raw_w + sum(k for _, _, k in terms))
            g_max_rounds.append(int(engine.round_id))
            g_terms.append(terms)

        # Real gamma=0.90 discounted R1 step-level win advantage (exact match to tinker_rl.py:574-603)
        mean_win = sum(g_raw) / len(g_raw)
        r1_raw_adv = [
            (gamma ** max(0, max_r - 1)) * (w - mean_win)
            for w, max_r in zip(g_raw, g_max_rounds)
        ]
        r1_futs = [
            sum(
                (gamma ** (max(0, r - 1) + 2.0 * max(0, n_r - 1))) * k_r
                for r, n_r, k_r in terms
                if r >= 1
            )
            for terms in g_terms
        ]
        mean_fut = sum(r1_futs) / len(r1_futs)
        r1_aivat_adv = [ra + (f - mean_fut) for ra, f in zip(r1_raw_adv, r1_futs)]
        out.append((g_raw, g_aivat, r1_raw_adv, r1_aivat_adv))
    return out


def _audit_check4_aivat_variance(
    v6_cal: CalibratedPosteriorBelief,
    *,
    num_4seat_blocks: int = 192,
    num_grpo_groups: int = 200,
    group_size: int = 4,
    workers: int = 8,
) -> dict[str, Any]:
    """3-scope exact AIVAT variance audit aligned 1:1 with tinker_rl.py:
    1) Cross-seed single-game (n = 4 * num_4seat_blocks = 768)
    2) Shared-env_seed GRPO within-group (n = 200 groups x 4 = 800; episode + real gamma=0.90 R1 aivat_fut)
    3) Independent 4-seat Latin-square paired blocks (n = 192 -> theoretical 32-game std = sqrt(Var(b4)/8))
    """
    # Part 1 & 3: 192 independent 4-seat Latin-square paired blocks (shared env_seed per block)
    b_tasks = []
    b_chunk = max(1, math.ceil(num_4seat_blocks / max(1, workers)))
    for s in range(0, num_4seat_blocks, b_chunk):
        b_tasks.append((s, min(num_4seat_blocks, s + b_chunk), list(v6_cal.weights)))
    if workers > 1 and len(b_tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(b_tasks))) as pool:
            b_chunks = list(pool.map(_aivat_paired_blocks_worker, b_tasks))
        block_results = [item for ch in b_chunks for item in ch]
    else:
        block_results = [item for t in b_tasks for item in _aivat_paired_blocks_worker(t)]

    all_raw = [x for br, _ in block_results for x in br]
    all_aivat = [x for _, ba in block_results for x in ba]
    b4_raw_means = [sum(br) / len(br) for br, _ in block_results]
    b4_aivat_means = [sum(ba) / len(ba) for _, ba in block_results]

    var_single_raw = statistics.pvariance(all_raw)
    var_single_aivat = statistics.pvariance(all_aivat)
    var_b4_raw = statistics.variance(b4_raw_means)
    var_b4_aivat = statistics.variance(b4_aivat_means)
    theo_32g_std_raw = math.sqrt(var_b4_raw / 8.0)
    theo_32g_std_aivat = math.sqrt(var_b4_aivat / 8.0)

    # Part 2: 200 independent shared-env_seed GRPO groups (group_size=4)
    g_tasks = []
    g_chunk = max(1, math.ceil(num_grpo_groups / max(1, workers)))
    for s in range(0, num_grpo_groups, g_chunk):
        g_tasks.append((s, min(num_grpo_groups, s + g_chunk), group_size, list(v6_cal.weights)))
    if workers > 1 and len(g_tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(g_tasks))) as pool:
            g_chunks = list(pool.map(_aivat_grpo_groups_worker, g_tasks))
        grpo_results = [item for ch in g_chunks for item in ch]
    else:
        grpo_results = [item for t in g_tasks for item in _aivat_grpo_groups_worker(t)]

    wg_ep_vars_raw = [statistics.variance(gr) for gr, _, _, _ in grpo_results]
    wg_ep_vars_aivat = [statistics.variance(ga) for _, ga, _, _ in grpo_results]
    wg_r1_vars_raw = [statistics.variance(rr) for _, _, rr, _ in grpo_results]
    wg_r1_vars_aivat = [statistics.variance(ra) for _, _, _, ra in grpo_results]
    grpo_all_raw = [x for gr, _, _, _ in grpo_results for x in gr]
    grpo_all_aivat = [x for _, ga, _, _ in grpo_results for x in ga]

    mean_wg_ep_raw = sum(wg_ep_vars_raw) / len(wg_ep_vars_raw)
    mean_wg_ep_aivat = sum(wg_ep_vars_aivat) / len(wg_ep_vars_aivat)
    mean_wg_r1_raw = sum(wg_r1_vars_raw) / len(wg_r1_vars_raw)
    mean_wg_r1_aivat = sum(wg_r1_vars_aivat) / len(wg_r1_vars_aivat)

    return {
        "scope1_cross_seed_single_game": {
            "n_games": len(all_raw),
            "mean_raw_win_rate": round(sum(all_raw) / len(all_raw), 4),
            "mean_aivat_win_rate": round(sum(all_aivat) / len(all_aivat), 4),
            "bias_diff": round(sum(all_aivat) / len(all_aivat) - sum(all_raw) / len(all_raw), 4),
            "var_raw": round(var_single_raw, 4),
            "var_aivat": round(var_single_aivat, 4),
            "var_reduction_pct": round((1.0 - var_single_aivat / max(1e-9, var_single_raw)) * 100.0, 2),
        },
        "scope2_shared_env_seed_grpo_within_group": {
            "n_groups": len(grpo_results),
            "group_size": group_size,
            "n_games": len(grpo_all_raw),
            "mean_raw_win_rate": round(sum(grpo_all_raw) / len(grpo_all_raw), 4),
            "mean_aivat_win_rate": round(sum(grpo_all_aivat) / len(grpo_all_aivat), 4),
            "bias_diff": round(sum(grpo_all_aivat) / len(grpo_all_aivat) - sum(grpo_all_raw) / len(grpo_all_raw), 4),
            "undiscounted_within_group_var_raw": round(mean_wg_ep_raw, 4),
            "undiscounted_within_group_var_aivat": round(mean_wg_ep_aivat, 4),
            "undiscounted_var_reduction_pct": round(
                (1.0 - mean_wg_ep_aivat / max(1e-9, mean_wg_ep_raw)) * 100.0, 2
            ),
            "gamma": V6_DEFAULT_GAMMA,
            "r1_discounted_step_aivat_fut_var_raw": round(mean_wg_r1_raw, 5),
            "r1_discounted_step_aivat_fut_var_aivat": round(mean_wg_r1_aivat, 5),
            "r1_discounted_step_aivat_fut_var_reduction_pct": round(
                (1.0 - mean_wg_r1_aivat / max(1e-9, mean_wg_r1_raw)) * 100.0, 2
            ),
        },
        "scope3_paired_4seat_latin_square_blocks": {
            "n_blocks": len(block_results),
            "block4_var_raw": round(var_b4_raw, 5),
            "block4_var_aivat": round(var_b4_aivat, 5),
            "block4_var_reduction_pct": round((1.0 - var_b4_aivat / max(1e-9, var_b4_raw)) * 100.0, 2),
            "theoretical_32g_val_std_raw": round(theo_32g_std_raw, 4),
            "theoretical_32g_val_std_aivat": round(theo_32g_std_aivat, 4),
        },
    }


def _audit_check6_synthetic_belief_and_weights(
    v5_cal: CalibratedPosteriorBelief,
    v6_cal: CalibratedPosteriorBelief,
    *,
    synth_train_bluff_rate: float,
    synth_train_mean_p: float,
    num_train_belief_samples: int,
    heldout_games_per_pool: int = 120,
) -> dict[str, Any]:
    """26-dim weight health audit + independent-seed pure-synthetic held-out belief calibration."""
    assert len(v6_cal.weights) == len(V6_BELIEF_FEATURE_NAMES) == 26
    active_set = set(V6_ACTIVE_BELIEF_WEIGHT_INDICES)
    active_weights = {
        f"[{i:02d}] {V6_BELIEF_FEATURE_NAMES[i]}": round(float(v6_cal.weights[i]), 6)
        for i in V6_ACTIVE_BELIEF_WEIGHT_INDICES
    }
    masked_abs = [abs(float(v6_cal.weights[i])) for i in range(26) if i not in active_set]
    masked_max_abs = max(masked_abs) if masked_abs else 0.0
    if masked_max_abs != 0.0:
        raise AssertionError(f"Masked v6 belief weights must be strictly 0.0; got max_abs={masked_max_abs}")
    train_mean_p_abs_err = abs(float(synth_train_mean_p) - float(synth_train_bluff_rate))
    if v6_cal.weights[8] > 0.0:
        raise AssertionError(f"w[8] (claimer_empty_rem0) must be <= 0.0; got {v6_cal.weights[8]}")
    if v6_cal.weights[23] < 0.0:
        raise AssertionError(f"w[23] (early_unchallenged_multi_signal) must be >= 0.0; got {v6_cal.weights[23]}")
    if train_mean_p_abs_err > 0.01:
        raise AssertionError(
            f"Non-forced train mean_p drift too large: |{synth_train_mean_p:.4f} - {synth_train_bluff_rate:.4f}| = {train_mean_p_abs_err:.4f}"
        )

    aux_scaling_checks: dict[str, dict[str, float]] = {}
    for n_rl, mass in ((64, 200.0), (250, 800.0), (400, 1280.0)):
        pb_w, pa_w = compute_v6_aux_weight_scales(
            num_rl_datums=n_rl,
            rl_action_grad_mass=mass,
            belief_aux_count=8,
            action_aux_count=8,
            belief_aux_weight=0.25,
            action_aux_weight=0.15,
        )
        total_act = pa_w * 8.0
        aux_scaling_checks[f"n_rl_{n_rl}"] = {
            "rl_action_grad_mass": mass,
            "per_belief_weight": round(pb_w, 4),
            "per_action_state_weight": round(pa_w, 4),
            "total_action_aux_weight": round(total_act, 4),
            "aux_to_rl_action_ratio": round(total_act / mass, 4),
        }

    weight_audit = {
        "total_dims": len(v6_cal.weights),
        "active_dims": len(V6_ACTIVE_BELIEF_WEIGHT_INDICES),
        "masked_dims": 26 - len(V6_ACTIVE_BELIEF_WEIGHT_INDICES),
        "masked_max_abs_weight": masked_max_abs,
        "w_claimer_empty_nonpos": bool(v6_cal.weights[8] <= 0.0),
        "w_logit_bayes_ge_0_90": bool(v6_cal.weights[24] >= 0.90),
        "w_recent_bluff_nonneg": bool(v6_cal.weights[13] >= 0.0),
        "w_phase_matched_nonneg": bool(v6_cal.weights[19] >= 0.0),
        "w_early_unchallenged_nonneg": bool(v6_cal.weights[23] >= 0.0),
        "train_non_forced_mean_p": round(float(synth_train_mean_p), 4),
        "train_non_forced_mean_p_abs_err": round(train_mean_p_abs_err, 6),
        "train_mean_p_abs_err_le_0_01": bool(train_mean_p_abs_err <= 0.01),
        "active_8_weights": active_weights,
        "rl_aux_scaling_invariance": aux_scaling_checks,
    }

    # Independent-seed pure-synthetic held-out pools (zero overlap with training seed 20261202)
    human_pool_specs = (
        EARLY_JUNK_TRUTH_CLOSER,
        BALANCED_HUMAN_TEMPO,
        JUNK_DUMPER_CLEARER,
        TEMPO_TRUTH_CLEARER,
    )
    ai_pool_specs = tuple(V4_TRAIN_ARCHETYPES) + (UNSEEN_MIRROR_SINGLE_BLUFFER, UNSEEN_ADAPTIVE_CLEARER)

    bucket_names = (
        "syn_human_all",
        "syn_human_early_ge2",
        "syn_human_rem1",
        "syn_human_rem0",
        "syn_human_multi",
        "syn_ai_all",
        "syn_ai_nsb",
    )
    buckets: dict[str, dict[str, list[Any]]] = {
        k: {"y": [], "v5_cal": [], "v6_pure_bayes": [], "v6_cal": []} for k in bucket_names
    }

    def _pure_v6_bayes(obs: PlayerObservation) -> float:
        p = posterior_bluff_probability(
            obs,
            archetypes=V6_TRAIN_ARCHETYPES,
            recency_decay=0.75,
            recency_weighted_shrinkage=True,
            phase_aware=True,
        )
        return 0.5 if p is None else float(p)

    # Pool 1: 120 held-out synthetic human-style phase-split games
    for g_idx in range(heldout_games_per_pool):
        env_seed = _derive_seed(20269901, "heldout_syn_hum_env", g_idx)
        l_rng = random.Random(_derive_seed(20269901, "heldout_syn_hum_lineup", g_idx))
        specs = [l_rng.choice(human_pool_specs) for _ in range(4)]
        agents = [
            ParameterizedArchetypeBot(sp, seed=_derive_seed(20269901, "heldout_syn_hum_pol", g_idx, s))
            for s, sp in enumerate(specs)
        ]
        eng = LiarsBarEngine(game_id=f"ho_syn_hum_{g_idx:04d}", game_seed=env_seed)
        while not eng.is_game_over():
            obs = eng.get_observation()
            if obs.last_claim is not None and eng.pending_play is not None and len(obs.legal_actions) > 1:
                y = int(bool(eng.pending_play.is_bluff))
                p5 = float(v5_cal.predict(obs))
                pb = _pure_v6_bayes(obs)
                p6 = float(v6_cal.predict(obs))
                rem = obs.last_claim.claimer_remaining_cards
                keys = ["syn_human_all"]
                if rem >= 2:
                    keys.append("syn_human_early_ge2")
                elif rem == 1:
                    keys.append("syn_human_rem1")
                else:
                    keys.append("syn_human_rem0")
                if obs.last_claim.claimed_count >= 2:
                    keys.append("syn_human_multi")
                for k in keys:
                    buckets[k]["y"].append(y)
                    buckets[k]["v5_cal"].append(p5)
                    buckets[k]["v6_pure_bayes"].append(pb)
                    buckets[k]["v6_cal"].append(p6)
            act, rec = agents[obs.observer_seat].select_action(obs)
            eng.step(act, rec)

    # Pool 2: 120 held-out synthetic AI-style / unseen-mirror games
    for g_idx in range(heldout_games_per_pool):
        env_seed = _derive_seed(20269902, "heldout_syn_ai_env", g_idx)
        l_rng = random.Random(_derive_seed(20269902, "heldout_syn_ai_lineup", g_idx))
        specs = [l_rng.choice(ai_pool_specs) for _ in range(4)]
        agents = [
            ParameterizedArchetypeBot(sp, seed=_derive_seed(20269902, "heldout_syn_ai_pol", g_idx, s))
            for s, sp in enumerate(specs)
        ]
        eng = LiarsBarEngine(game_id=f"ho_syn_ai_{g_idx:04d}", game_seed=env_seed)
        while not eng.is_game_over():
            obs = eng.get_observation()
            if obs.last_claim is not None and eng.pending_play is not None and len(obs.legal_actions) > 1:
                y = int(bool(eng.pending_play.is_bluff))
                p5 = float(v5_cal.predict(obs))
                pb = _pure_v6_bayes(obs)
                p6 = float(v6_cal.predict(obs))
                claimer_spec = specs[obs.last_claim.claimer_seat]
                keys = ["syn_ai_all"]
                if claimer_spec.archetype_id != UNSEEN_MIRROR_SINGLE_BLUFFER.archetype_id:
                    keys.append("syn_ai_nsb")
                for k in keys:
                    buckets[k]["y"].append(y)
                    buckets[k]["v5_cal"].append(p5)
                    buckets[k]["v6_pure_bayes"].append(pb)
                    buckets[k]["v6_cal"].append(p6)
            act, rec = agents[obs.observer_seat].select_action(obs)
            eng.step(act, rec)

    heldout_report: dict[str, Any] = {}
    for k, vals in buckets.items():
        y = vals["y"]
        n = len(y)
        rate = sum(y) / max(1, n)
        non_oracle_brier = _brier([synth_train_bluff_rate] * n, y) if n else None
        oracle_brier = rate * (1.0 - rate) if n else None
        row: dict[str, Any] = {
            "n": n,
            "actual_bluff_rate": round(rate, 4),
            "non_oracle_synth_const_brier": round(non_oracle_brier, 4) if non_oracle_brier is not None else None,
            "oracle_const_brier": round(oracle_brier, 4) if oracle_brier is not None else None,
        }
        for m in ("v5_cal", "v6_pure_bayes", "v6_cal"):
            auc_v = _auc(vals[m], y)
            brier_v = _brier(vals[m], y)
            ll_v = _logloss(vals[m], y)
            row[m] = {
                "auc": round(auc_v, 4) if auc_v is not None else None,
                "brier": round(brier_v, 4) if brier_v is not None else None,
                "ll": round(ll_v, 4) if ll_v is not None else None,
                "mean_p": round(sum(vals[m]) / max(1, n), 4),
            }
        heldout_report[k] = row

    return {
        "synth_train_belief_n": num_train_belief_samples,
        "synth_train_empirical_bluff_rate": round(synth_train_bluff_rate, 4),
        "heldout_games_per_pool": heldout_games_per_pool,
        "decision_filter": "obs.last_claim is not None and len(obs.legal_actions) > 1",
        "weight_health_audit": weight_audit,
        "heldout_pure_synthetic_belief": heldout_report,
    }


def _check_qwen_local_tokenizer_boundaries() -> dict[str, Any]:
    """Zero-network check of MRTPO token spans across all 10 canonical IDs x 21 p_bluff values if cached."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", local_files_only=True, trust_remote_code=True)
    except Exception as exc:
        return {"available_locally": False, "reason": f"{type(exc).__name__}: {exc}"}

    p_vals: list[float | None] = [None] + [round(i * 0.05, 2) for i in range(21)]
    checked = 0
    action_span_lens: dict[str, set[int]] = {}
    val_span_lens: set[int] = set()
    failures: list[str] = []
    eos_id = getattr(tok, "eos_token_id", None)
    for sid in CANONICAL_ACTION_IDS:
        action_span_lens[sid] = set()
        for pv in p_vals:
            txt = format_action_completion(sid, method_version="adaptive_v6", p_bluff=pv)
            ids = tok.encode(txt, add_special_tokens=False)
            if isinstance(eos_id, int):
                ids = [*ids, eos_id]
            checked += 1
            a_start = find_action_token_start(ids, tok)
            if not (0 < a_start < len(ids)):
                failures.append(f"bad action_start={a_start} for {txt}")
                continue
            action_span_lens[sid].add(len(ids) - a_start)
            v_span = find_p_bluff_value_span(ids, tok)
            if pv is None:
                if v_span is not None:
                    failures.append(f"expected None v_span for null in {txt}, got {v_span}")
            else:
                if v_span is None:
                    failures.append(f"None v_span for {txt}")
                else:
                    vs, ve = v_span
                    if not (0 < vs < ve <= a_start):
                        failures.append(f"out-of-bounds v_span={v_span} vs a_start={a_start} for {txt}")
                    else:
                        val_span_lens.add(ve - vs)
    return {
        "available_locally": True,
        "checked_combinations": checked,
        "num_failures": len(failures),
        "sample_failures": failures[:5],
        "action_span_token_lengths": {k: sorted(v) for k, v in action_span_lens.items()},
        "p_bluff_value_token_lengths": sorted(val_span_lens),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arena-blocks", type=int, default=50, help="50 blocks x 4 seats = 200 games per bot")
    parser.add_argument("--cf-pairs", type=int, default=160, help="Counterfactual pairs (multiple of 20; default 160)")
    parser.add_argument("--aivat-blocks", type=int, default=192, help="Independent 4-seat paired blocks (default 192 = 768 games)")
    parser.add_argument("--aivat-grpo-groups", type=int, default=200, help="Independent shared-env_seed GRPO groups (default 200)")
    parser.add_argument("--heldout-games", type=int, default=120, help="Pure-synthetic held-out games per pool (default 120)")
    parser.add_argument("--rollouts", type=int, default=12)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Fitting v6 8-active orthogonal posterior strictly on synthetic V6_TRAIN_ARCHETYPES...", flush=True)
    v5_cal = CalibratedPosteriorBelief.load(V5_POSTERIOR_PATH, method_version="adaptive_v5")
    v6_cal, synth_train_rate, synth_train_n, synth_train_mean_p = _fit_v6_posterior(num_games=180, seed=20261202)

    print("[1/6] Auditing canonical action-space dedup, fake-tie reduction & mixed_play coverage...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        v5_chunks = list(pool.map(_v5_teacher_worker, [(i, 3, 12, args.rollouts, v5_cal.weights) for i in range(args.workers)]))
        v6_chunks = list(pool.map(_v6_teacher_worker, [(i, 3, 12, args.rollouts, v6_cal.weights) for i in range(args.workers)]))
    v5_reg = [r for ch in v5_chunks for r in ch]
    v6_reg = [r for ch in v6_chunks for r in ch]
    check1 = _audit_check1_action_space(v5_reg, v6_reg)

    print(f"[2/6 & 3/6] Auditing {args.cf_pairs} counterfactual pairs (persona flip 12:12, phase-split, SAD)...", flush=True)
    check2, check3 = _audit_check2_and_3_cf_and_sad(
        v6_cal, num_pairs=args.cf_pairs, rollouts=max(24, args.rollouts), workers=args.workers
    )

    print(
        f"[4/6] Auditing 3-scope AIVAT variance ({args.aivat_blocks} paired 4-seat blocks + "
        f"{args.aivat_grpo_groups} GRPO groups)...",
        flush=True,
    )
    check4 = _audit_check4_aivat_variance(
        v6_cal,
        num_4seat_blocks=args.aivat_blocks,
        num_grpo_groups=args.aivat_grpo_groups,
        workers=args.workers,
    )

    print(f"[5/6] Running {args.arena_blocks * 4}-game local high-pressure arenas (v5 vs 4 v6 personas)...", flush=True)
    human_phase_opps = [
        lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
        lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
        lambda s: ParameterizedArchetypeBot(JUNK_DUMPER_CLEARER, seed=s),
    ]
    unseen_v6_opps = [
        lambda s: ParameterizedArchetypeBot(UNSEEN_HUMAN_BAITER, seed=s),
        lambda s: ParameterizedArchetypeBot(UNSEEN_ADAPTIVE_CLEARER, seed=s),
        lambda s: ParameterizedArchetypeBot(UNSEEN_MIRROR_SINGLE_BLUFFER, seed=s),
    ]
    v5_fac = lambda s: PosteriorAdaptiveBotV5(archetypes=V5_TRAIN_ARCHETYPES, seed=s, belief_fn=v5_cal.predict)
    arena_human_phase: dict[str, Any] = {}
    arena_unseen_v6: dict[str, Any] = {}
    arena_human_phase["v5_teacher"], _, _ = _run_arena_with_aivat(v5_fac, human_phase_opps, args.arena_blocks, 3101)
    arena_unseen_v6["v5_teacher"], _, _ = _run_arena_with_aivat(v5_fac, unseen_v6_opps, args.arena_blocks, 5101)
    persona_mp_human: list[float] = []
    persona_mp_unseen: list[float] = []
    for pid in V6_PERSONA_IDS:
        fac = lambda s, p=pid: PosteriorAdaptiveBotV6(
            persona_id=p, archetypes=V6_TRAIN_ARCHETYPES, seed=s, belief_fn=v6_cal.predict
        )
        res_h, _, _ = _run_arena_with_aivat(fac, human_phase_opps, args.arena_blocks, 3101)
        res_u, _, _ = _run_arena_with_aivat(fac, unseen_v6_opps, args.arena_blocks, 5101)
        arena_human_phase[pid] = res_h
        arena_unseen_v6[pid] = res_u
        persona_mp_human.append(res_h["multi_play_ratio_over_multi_opp"])
        persona_mp_unseen.append(res_u["multi_play_ratio_over_multi_opp"])
    check5 = {
        "arena_human_phase_pressure": arena_human_phase,
        "arena_unseen_v6_pressure": arena_unseen_v6,
        "persona_multi_play_spread_human_phase": round(max(persona_mp_human) - min(persona_mp_human), 4),
        "persona_multi_play_spread_unseen_v6": round(max(persona_mp_unseen) - min(persona_mp_unseen), 4),
    }

    print(
        f"[6/6] Running 26-dim weight audit + {args.heldout_games}x2 pure-synthetic held-out belief "
        f"benchmark (+ Qwen3.5-9B local tokenizer)...",
        flush=True,
    )
    check6 = _audit_check6_synthetic_belief_and_weights(
        v5_cal,
        v6_cal,
        synth_train_bluff_rate=synth_train_rate,
        synth_train_mean_p=synth_train_mean_p,
        num_train_belief_samples=synth_train_n,
        heldout_games_per_pool=args.heldout_games,
    )
    qwen_tok_check = _check_qwen_local_tokenizer_boundaries()

    report = {
        "validation_scope": "100_percent_pure_synthetic_zero_api",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "check1_action_space_and_mixed_supervision": check1,
        "check2_persona_controllability_and_hunter_shift": check2,
        "check3_phase_split_cf_and_sad_probe": check3,
        "check4_aivat_3scope_variance_reduction": check4,
        "check5_200game_high_pressure_arenas": check5,
        "check6_synthetic_belief_and_weight_audit": check6,
        "bonus_qwen35_9b_local_tokenizer_mrtpo_check": qwen_tok_check,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
