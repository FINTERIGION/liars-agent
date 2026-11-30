#!/usr/bin/env python3
"""Zero-API quantitative validation for adaptive_v5 fixes vs adaptive_v4.

Runs 4 strictly local checks (zero Tinker API calls, zero leakage from human replays):
  [1/4] Teacher target distribution (v4 vs v5): truth>=1 challenges, truth=0 anti-panic, multi-junk & hand-clear.
  [2/4] Counterfactual truth>=1 flip audit: identical truth-holding hands under honest vs bluffer histories.
  [3/4] Head-to-head arena: PosteriorAdaptiveBot (v4) vs PosteriorAdaptiveBotV5 (v5) against human-style clearers
        and the v5 unseen pool.
  [4/4] Read-only regression audit on the archived 15 human-vs-v4 playtest games (belief calibration &
        decisions on real playtest states, strictly read-only with zero training exposure).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liars_agent.agents.base import BaseAgent
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import is_card_truthful
from liars_agent.training.adaptive_opponents import (
    JUNK_DUMPER_CLEARER,
    NEURAL_SINGLE_BLUFFER,
    ParameterizedArchetypeBot,
    TEMPO_TRUTH_CLEARER,
    UNSEEN_ADAPTIVE_CLEARER,
    UNSEEN_MIRROR_MULTI_BLUFFER,
    UNSEEN_MIRROR_SINGLE_BLUFFER,
    V4_TRAIN_ARCHETYPES,
    V5_TRAIN_ARCHETYPES,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBot,
    PosteriorAdaptiveBotV5,
    build_v4_counterfactual_train_samples,
    build_v5_counterfactual_train_samples,
    extract_v4_action_samples,
    extract_v5_action_samples,
    extract_v5_belief_samples,
    generate_adaptive_v4_replays,
    generate_adaptive_v5_replays,
)

V4_POSTERIOR_PATH = ROOT / "results/adaptive_v4_20261124/models/v4_calibrated_posterior.json"
HUMAN_REPLAY_PATH = ROOT / "results/adaptive_v4_20261124/human_eval/collaborator_demo_20261129.jsonl.gz"


def _logloss(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    if not preds:
        return None
    eps = 1e-6
    return sum(-(y * math.log(min(1 - eps, max(eps, p))) + (1 - y) * math.log(min(1 - eps, max(eps, 1 - p)))) for p, y in zip(preds, labels)) / len(preds)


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


def _fit_v5_posterior(num_games: int = 120, seed: int = 20261130) -> CalibratedPosteriorBelief:
    replays = generate_adaptive_v5_replays(
        num_games, base_seed=seed, archetypes=V5_TRAIN_ARCHETYPES, switcher_seat_prob=0.15
    )
    belief_rows = extract_v5_belief_samples(replays, target_samples=num_games * 15, seed=seed)
    pairs = [(PlayerObservation.from_dict(r["observation"]), int(r["label"])) for r in belief_rows]
    cal = CalibratedPosteriorBelief(
        archetypes=V5_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
    )
    cal.fit(pairs, monotonic_reveals=True)
    return cal


def _v4_teacher_worker(args: tuple[int, int, int, int]) -> list[dict[str, Any]]:
    idx, games, target, rollouts = args
    cal = CalibratedPosteriorBelief.load(V4_POSTERIOR_PATH, method_version="adaptive_v4")
    replays = generate_adaptive_v4_replays(games, base_seed=1000 + idx * 97)
    return extract_v4_action_samples(
        replays, target_samples=target, belief_fn=cal.predict, num_rollouts=rollouts, margin=0.05, seed=100 + idx
    )


def _v5_teacher_worker(args: tuple[int, int, int, int, list[float]]) -> list[dict[str, Any]]:
    idx, games, target, rollouts, weights = args
    cal = CalibratedPosteriorBelief(
        archetypes=V5_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
    )
    cal.weights = list(weights)
    replays = generate_adaptive_v5_replays(games, base_seed=2000 + idx * 97, switcher_seat_prob=0.15)
    return extract_v5_action_samples(
        replays,
        target_samples=target,
        belief_fn=cal.predict,
        archetypes=V5_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        num_rollouts=rollouts,
        margin=0.04,
        seed=200 + idx,
    )


def _summarize_teacher_rows(rows: list[dict[str, Any]], belief_fn: Callable[[PlayerObservation], float]) -> dict[str, Any]:
    c = Counter()
    p_t_ch, p_nt_ch = [], []
    for row in rows:
        obs = PlayerObservation.from_dict(row["observation"])
        tcnt = sum(1 for card in obs.own_hand if is_card_truthful(card, obs.target_rank))
        has_claim = obs.last_claim is not None
        p_bluff = float(belief_fn(obs)) if has_claim else None
        targets = row["action_supervision"]["target_action_ids"]
        legal = {a.action_id: a for a in obs.legal_actions}
        chal_in = any(legal[tid].action_type == "CHALLENGE" for tid in targets)
        chal_sole = all(legal[tid].action_type == "CHALLENGE" for tid in targets)

        if has_claim:
            assert p_bluff is not None
            key = "truth_ge1" if tcnt >= 1 else "truth_0"
            c[f"{key}_total"] += 1
            if chal_in:
                c[f"{key}_chal_in_targets"] += 1
                (p_t_ch if tcnt >= 1 else p_nt_ch).append(p_bluff)
            if chal_sole:
                c[f"{key}_chal_sole_best"] += 1
            if tcnt >= 1 and p_bluff >= 0.70:
                c["truth_ge1_hi70_total"] += 1
                if chal_in:
                    c["truth_ge1_hi70_chal"] += 1
            if tcnt == 0 and p_bluff < 0.35:
                c["truth_0_lo35_total"] += 1
                if chal_in:
                    c["truth_0_lo35_chal"] += 1
                alive_cnt = sum(1 for p in obs.players_public_status if p.alive)
                if alive_cnt >= 3:
                    c["truth_0_lo35_3p4p_total"] += 1
                    if chal_in:
                        c["truth_0_lo35_3p4p_chal"] += 1

        # Play properties of canonical target
        canon_id = json.loads(row["completion"])["chosen_action_id"]
        canon = legal[canon_id]
        if canon.action_type == "PLAY":
            bluff = any(not is_card_truthful(card, obs.target_rank) for card in canon.cards)
            c["play_total"] += 1
            if len(canon.cards) >= 2:
                c["multi_play"] += 1
                if bluff:
                    c["multi_bluff"] += 1
            if len(obs.own_hand) - len(canon.cards) == 0:
                c["hand_clear"] += 1

    return {
        "n": len(rows),
        "truth_ge1_total": c["truth_ge1_total"],
        "truth_ge1_chal_in_targets": c["truth_ge1_chal_in_targets"],
        "truth_ge1_chal_sole_best": c["truth_ge1_chal_sole_best"],
        "truth_ge1_chal_rate": round(c["truth_ge1_chal_in_targets"] / max(1, c["truth_ge1_total"]), 4),
        "truth_ge1_hi70_chal_rate": round(c["truth_ge1_hi70_chal"] / max(1, c["truth_ge1_hi70_total"]), 4) if c["truth_ge1_hi70_total"] else None,
        "truth_ge1_hi70_n": c["truth_ge1_hi70_total"],
        "truth_0_total": c["truth_0_total"],
        "truth_0_chal_rate": round(c["truth_0_chal_in_targets"] / max(1, c["truth_0_total"]), 4) if c["truth_0_total"] else None,
        "truth_0_lo35_panic_chal_rate": round(c["truth_0_lo35_chal"] / max(1, c["truth_0_lo35_total"]), 4) if c["truth_0_lo35_total"] else None,
        "truth_0_lo35_n": c["truth_0_lo35_total"],
        "truth_0_lo35_3p4p_panic_rate": round(c["truth_0_lo35_3p4p_chal"] / max(1, c["truth_0_lo35_3p4p_total"]), 4) if c["truth_0_lo35_3p4p_total"] else None,
        "truth_0_lo35_3p4p_n": c["truth_0_lo35_3p4p_total"],
        "mean_p_when_truth_ge1_chal": round(sum(p_t_ch) / len(p_t_ch), 3) if p_t_ch else None,
        "mean_p_when_truth_0_chal": round(sum(p_nt_ch) / len(p_nt_ch), 3) if p_nt_ch else None,
        "multi_bluff_count": c["multi_bluff"],
        "hand_clear_count": c["hand_clear"],
    }


def _run_arena(
    agent_factory: Callable[[int], BaseAgent],
    opp_factories: Sequence[Callable[[int], BaseAgent]],
    num_blocks: int,
    base_seed: int,
) -> dict[str, Any]:
    wins = games = duel_games = duel_wins = 0
    tr_ch_opps = tr_ch = tr_ch_hits = 0
    z_lo_opps = z_lo_ch = 0
    hand_clears = multi_bluffs = multi_plays = forced_traps = 0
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
            while not engine.is_game_over():
                obs = engine.get_observation()
                alive_cnt = sum(1 for p in obs.players_public_status if p.alive)
                if alive_cnt == 2 and obs.players_public_status[seat].alive:
                    reached_1v1 = True
                turn = obs.observer_seat
                act, rec = lineup[turn].select_action(obs)  # type: ignore[union-attr]
                pending_bluff = engine.pending_play.is_bluff if engine.pending_play is not None else None
                if turn == seat and len(obs.legal_actions) > 1:
                    own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
                    if obs.last_claim is not None:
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
                        if len(act.cards) == len(obs.own_hand):
                            hand_clears += 1
                        if len(act.cards) >= 2:
                            multi_plays += 1
                            if any(not is_card_truthful(c, obs.target_rank) for c in act.cards):
                                multi_bluffs += 1
                res = engine.step(act, rec)
                if res is not None and res.forced_challenge and not res.challenge_succeeded and res.claimer_seat == seat:
                    forced_traps += 1
            if reached_1v1:
                duel_games += 1
                if engine.winner_seat == seat:
                    duel_wins += 1
            if engine.winner_seat == seat:
                wins += 1
    return {
        "games": games,
        "wins": wins,
        "win_rate": round(wins / max(1, games), 4),
        "duel_1v1_win_rate": round(duel_wins / max(1, duel_games), 4) if duel_games else None,
        "duel_1v1_n": duel_games,
        "truth_ge1_chal": f"{tr_ch}/{tr_ch_opps}",
        "truth_ge1_chal_rate": round(tr_ch / max(1, tr_ch_opps), 4),
        "truth_ge1_chal_hit_rate": round(tr_ch_hits / tr_ch, 4) if tr_ch else None,
        "zero_truth_lo35_panic_chal": f"{z_lo_ch}/{z_lo_opps}",
        "multi_bluffs": f"{multi_bluffs}/{multi_plays}",
        "hand_clears": hand_clears,
        "forced_traps": forced_traps,
    }


def _audit_human_replays_readonly(
    v4_cal: CalibratedPosteriorBelief,
    v5_cal: CalibratedPosteriorBelief,
) -> dict[str, Any]:
    """Strictly read-only regression audit on the 15 archived human-vs-v4 playtest games."""
    with gzip.open(HUMAN_REPLAY_PATH, "rt", encoding="utf-8") as stream:
        games = [json.loads(line) for line in stream]

    v4_bot = PosteriorAdaptiveBot(archetypes=V4_TRAIN_ARCHETYPES, seed=42, belief_fn=v4_cal.predict)
    v5_bot = PosteriorAdaptiveBotV5(archetypes=V5_TRAIN_ARCHETYPES, seed=42, belief_fn=v5_cal.predict)

    belief_buckets: dict[str, dict[str, list[Any]]] = {
        k: {"y": [], "v4_p": [], "v5_p": []}
        for k in ("all", "vs_human", "vs_ai", "vs_human_multi", "vs_ai_multi")
    }
    dec_stats = {
        "v4": Counter(),
        "v5": Counter(),
    }

    for g in games:
        rep = g["replay"]
        seats = rep["seat_agent_names"]
        for st in rep["steps"]:
            actor = seats[st["actor_seat"]]
            if actor in ("human_player", "honest_conservative"):
                continue
            obs = PlayerObservation.from_dict(st["observation"])
            if len(obs.legal_actions) <= 1:
                continue
            own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
            if obs.last_claim is not None and st["pending_claim_was_bluff"] is not None:
                claimer = seats[obs.last_claim.claimer_seat]
                y = int(bool(st["pending_claim_was_bluff"]))
                p4 = float(v4_cal.predict(obs))
                p5 = float(v5_cal.predict(obs))
                keys = ["all", "vs_human" if claimer == "human_player" else "vs_ai"]
                if obs.last_claim.claimed_count >= 2:
                    keys.append("vs_human_multi" if claimer == "human_player" else "vs_ai_multi")
                for k in keys:
                    belief_buckets[k]["y"].append(y)
                    belief_buckets[k]["v4_p"].append(p4)
                    belief_buckets[k]["v5_p"].append(p5)

                for tag, bot, p_val in (("v4", v4_bot, p4), ("v5", v5_bot, p5)):
                    act, _ = bot.select_action(obs)
                    cs = dec_stats[tag]
                    if own_truth >= 1:
                        cs["truth_ge1_opps"] += 1
                        if act.action_type == "CHALLENGE":
                            cs["truth_ge1_chals"] += 1
                            if y == 1:
                                cs["truth_ge1_chal_hits"] += 1
                            if claimer == "human_player":
                                cs["truth_ge1_chals_vs_human"] += 1
                                if y == 1:
                                    cs["truth_ge1_chal_hits_vs_human"] += 1
                    else:
                        cs["truth_0_opps"] += 1
                        if p_val < 0.35:
                            cs["truth_0_lo35_opps"] += 1
                            if act.action_type == "CHALLENGE":
                                cs["truth_0_lo35_chals"] += 1
            # Check missed pure-truth hand clears
            if len(obs.own_hand) <= 3 and own_truth == len(obs.own_hand):
                for tag, bot in (("v4", v4_bot), ("v5", v5_bot)):
                    act, _ = bot.select_action(obs)
                    dec_stats[tag]["pure_truth_le3_opps"] += 1
                    if act.action_type == "PLAY" and len(act.cards) == len(obs.own_hand):
                        dec_stats[tag]["pure_truth_le3_clears"] += 1

    belief_report = {}
    for k, vals in belief_buckets.items():
        y = vals["y"]
        belief_report[k] = {
            "n": len(y),
            "actual_bluff_rate": round(sum(y) / max(1, len(y)), 4),
            "v4_ll": round(_logloss(vals["v4_p"], y) or 0.0, 4),
            "v5_ll": round(_logloss(vals["v5_p"], y) or 0.0, 4),
            "v4_auc": round(_auc(vals["v4_p"], y), 4) if _auc(vals["v4_p"], y) is not None else None,
            "v5_auc": round(_auc(vals["v5_p"], y), 4) if _auc(vals["v5_p"], y) is not None else None,
            "v4_mean_p": round(sum(vals["v4_p"]) / max(1, len(y)), 4),
            "v5_mean_p": round(sum(vals["v5_p"]) / max(1, len(y)), 4),
        }

    decision_report = {}
    for tag, cs in dec_stats.items():
        decision_report[tag] = {
            "truth_ge1_chals": f"{cs['truth_ge1_chals']}/{cs['truth_ge1_opps']}",
            "truth_ge1_chal_precision": round(cs["truth_ge1_chal_hits"] / cs["truth_ge1_chals"], 4) if cs["truth_ge1_chals"] else None,
            "truth_ge1_vs_human": f"{cs['truth_ge1_chal_hits_vs_human']}/{cs['truth_ge1_chals_vs_human']}",
            "truth_0_lo35_panic_chals": f"{cs['truth_0_lo35_chals']}/{cs['truth_0_lo35_opps']}",
            "pure_truth_le3_clears": f"{cs['pure_truth_le3_clears']}/{cs['pure_truth_le3_opps']}",
        }

    return {"belief_calibration": belief_report, "decision_regression": decision_report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arena-blocks", type=int, default=20)
    parser.add_argument("--rollouts", type=int, default=12)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Fitting v5 calibrated posterior strictly on synthetic v5 bot games (zero human data)...", flush=True)
    v4_cal = CalibratedPosteriorBelief.load(V4_POSTERIOR_PATH, method_version="adaptive_v4")
    v5_cal = _fit_v5_posterior(num_games=120, seed=20261130)

    print("[1/4] Auditing v4 vs v5 regular teacher target distributions...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        v4_chunks = list(pool.map(_v4_teacher_worker, [(i, 3, 12, args.rollouts) for i in range(args.workers)]))
        v5_chunks = list(pool.map(_v5_teacher_worker, [(i, 3, 12, args.rollouts, v5_cal.weights) for i in range(args.workers)]))
    v4_reg = [r for ch in v4_chunks for r in ch]
    v5_reg = [r for ch in v5_chunks for r in ch]

    print("[2/4] Auditing v4 vs v5 counterfactual flip behavior...", flush=True)
    v4_cf, _ = build_v4_counterfactual_train_samples(16, belief_fn=v4_cal.predict, seed=42, num_rollouts=args.rollouts)
    v5_cf, _ = build_v5_counterfactual_train_samples(
        40,
        belief_fn=v5_cal.predict,
        archetypes=V5_TRAIN_ARCHETYPES,
        recency_decay=v5_cal.recency_decay,
        recency_weighted_shrinkage=v5_cal.recency_weighted_shrinkage,
        seed=42,
        num_rollouts=args.rollouts,
    )
    # Count exact pair action flips on truth>=1, midgame_switch delta_p, and next_seat flips in v5
    cf_truth_pairs = cf_truth_flips = 0
    cf_switch_dps: list[float] = []
    cf_next_pairs = cf_next_flips = 0
    for i in range(0, len(v5_cf), 2):
        r0, r1 = v5_cf[i], v5_cf[i + 1]
        reg = r0.get("decision_regime")
        a0 = json.loads(r0["completion"])["chosen_action_id"]
        a1 = json.loads(r1["completion"])["chosen_action_id"]
        if reg == "cf_truth_challenge_flip":
            cf_truth_pairs += 1
            if a0 != "A0" and a1 == "A0":
                cf_truth_flips += 1
        elif reg == "cf_midgame_switch":
            if r0.get("teacher_p_bluff") is not None and r1.get("teacher_p_bluff") is not None:
                cf_switch_dps.append(float(r0["teacher_p_bluff"]) - float(r1["teacher_p_bluff"]))
        elif reg == "cf_next_seat_exploit":
            cf_next_pairs += 1
            if a0 != a1:
                cf_next_flips += 1

    print("[3/4] Running zero-API head-to-head arenas (human-style pressure & v5 unseen pool)...", flush=True)
    human_pressure_opps = [
        lambda s: ParameterizedArchetypeBot(JUNK_DUMPER_CLEARER, seed=s),
        lambda s: ParameterizedArchetypeBot(TEMPO_TRUTH_CLEARER, seed=s),
        lambda s: ParameterizedArchetypeBot(NEURAL_SINGLE_BLUFFER, seed=s),
    ]
    unseen_v5_opps = [
        lambda s: ParameterizedArchetypeBot(UNSEEN_ADAPTIVE_CLEARER, seed=s),
        lambda s: ParameterizedArchetypeBot(UNSEEN_MIRROR_SINGLE_BLUFFER, seed=s),
        lambda s: ParameterizedArchetypeBot(UNSEEN_MIRROR_MULTI_BLUFFER, seed=s),
    ]
    v4_fac = lambda s: PosteriorAdaptiveBot(archetypes=V4_TRAIN_ARCHETYPES, seed=s, belief_fn=v4_cal.predict)
    v5_fac = lambda s: PosteriorAdaptiveBotV5(archetypes=V5_TRAIN_ARCHETYPES, seed=s, belief_fn=v5_cal.predict)

    arena_human_v4 = _run_arena(v4_fac, human_pressure_opps, args.arena_blocks, base_seed=3001)
    arena_human_v5 = _run_arena(v5_fac, human_pressure_opps, args.arena_blocks, base_seed=3001)
    arena_unseen_v4 = _run_arena(v4_fac, unseen_v5_opps, args.arena_blocks, base_seed=5001)
    arena_unseen_v5 = _run_arena(v5_fac, unseen_v5_opps, args.arena_blocks, base_seed=5001)

    print("[4/4] Running strictly read-only regression audit on the 15 archived human games...", flush=True)
    human_audit = _audit_human_replays_readonly(v4_cal, v5_cal)

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "teacher_regular": {
            "v4": _summarize_teacher_rows(v4_reg, v4_cal.predict),
            "v5": _summarize_teacher_rows(v5_reg, v5_cal.predict),
        },
        "teacher_counterfactual": {
            "v4": _summarize_teacher_rows(v4_cf, v4_cal.predict),
            "v5": _summarize_teacher_rows(v5_cf, v5_cal.predict),
            "v5_truth_ge1_pair_flips": f"{cf_truth_flips}/{cf_truth_pairs}",
            "v5_midgame_switch_mean_dp": round(sum(cf_switch_dps) / len(cf_switch_dps), 4) if cf_switch_dps else None,
            "v5_next_seat_pair_flips": f"{cf_next_flips}/{cf_next_pairs}",
        },
        "arena_human_style_pressure": {"v4": arena_human_v4, "v5": arena_human_v5},
        "arena_unseen_v5_pool": {"v4": arena_unseen_v4, "v5": arena_unseen_v5},
        "readonly_15_human_games_audit": human_audit,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
