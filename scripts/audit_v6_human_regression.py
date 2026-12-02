#!/usr/bin/env python3
"""Standalone Read-Only Regression Benchmark on 26 Archived Human Games (Degraded Dev Regression Set).

IMPORTANT GOVERNANCE NOTICE (AGENTS.md Rules 3 & 6):
- The 26 archived real human games (13 from adaptive_v4 + 13 from adaptive_v5, plus 2 v4 spectate
  AI-vs-AI games) were inspected more than once during earlier v6 diagnostics and are therefore
  honestly classified as a **DEGRADED DEVELOPMENT REGRESSION BENCHMARK** ("已降级开发回归对照集"),
  NOT a clean final blind holdout test set.
- These replays are STRICTLY OFF-LIMITS for training, fitting, or hyperparameter tuning.
- Run this script ONLY ONCE in read-only mode AFTER all code, weights, and pure-synthetic checks
  are frozen. Final clean blind evaluation requires collecting brand-new human games.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liars_agent.engine.observation import PlayerObservation
from liars_agent.training.adaptive_opponents import V5_TRAIN_ARCHETYPES, V6_TRAIN_ARCHETYPES
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBotV5,
    PosteriorAdaptiveBotV6,
    V6_ACTIVE_BELIEF_WEIGHT_INDICES,
    V6_BELIEF_FEATURE_NAMES,
    extract_v6_belief_samples,
    generate_adaptive_v6_replays,
    posterior_bluff_probability,
)

V4_POSTERIOR_PATH = ROOT / "results/adaptive_v4_20261124/models/v4_calibrated_posterior.json"
V5_POSTERIOR_PATH = ROOT / "results/adaptive_v5_20261130/models/v5_calibrated_posterior.json"
HUMAN_V4_REPLAY_PATH = ROOT / "results/adaptive_v4_20261124/human_eval/collaborator_demo_20261129.jsonl.gz"
HUMAN_V5_REPLAY_PATH = ROOT / "results/adaptive_v5_20261130/human_eval/adaptive_v5_demo_20261201.jsonl.gz"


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


def _fit_frozen_v6_synthetic_posterior(
    num_games: int = 180, seed: int = 20261202
) -> tuple[CalibratedPosteriorBelief, float, int]:
    """Fit the exact frozen synthetic v6 posterior (zero human data) & return synthetic train bluff rate."""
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
    train_bluff_rate = sum(y for _, y in pairs) / max(1, len(pairs))
    cal = CalibratedPosteriorBelief(
        archetypes=V6_TRAIN_ARCHETYPES,
        recency_decay=0.75,
        recency_weighted_shrinkage=True,
        feature_version="v6",
        phase_aware_shrinkage=True,
    )
    cal.fit(pairs, monotonic_reveals=True)
    return cal, train_bluff_rate, len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v6-posterior",
        type=Path,
        default=None,
        help="Optional frozen v6 calibrated posterior JSON path; if omitted, fits from pure-synthetic seed 20261202.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    v4_cal = CalibratedPosteriorBelief.load(V4_POSTERIOR_PATH, method_version="adaptive_v4")
    v5_cal = CalibratedPosteriorBelief.load(V5_POSTERIOR_PATH, method_version="adaptive_v5")
    fitted_v6, synth_train_rate, synth_train_n = _fit_frozen_v6_synthetic_posterior(num_games=180, seed=20261202)
    v6_cal = (
        CalibratedPosteriorBelief.load(args.v6_posterior, method_version="adaptive_v6")
        if args.v6_posterior is not None
        else fitted_v6
    )

    active_set = set(V6_ACTIVE_BELIEF_WEIGHT_INDICES)
    masked_max_abs = max(abs(float(v6_cal.weights[i])) for i in range(26) if i not in active_set)
    active_weights = {
        f"[{i:02d}] {V6_BELIEF_FEATURE_NAMES[i]}": round(float(v6_cal.weights[i]), 6)
        for i in V6_ACTIVE_BELIEF_WEIGHT_INDICES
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

    all_human_games: list[dict[str, Any]] = []
    spectate_games: list[dict[str, Any]] = []
    source_counts: dict[str, dict[str, int]] = {}
    for tag, path in (("v4_demo", HUMAN_V4_REPLAY_PATH), ("v5_demo", HUMAN_V5_REPLAY_PATH)):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        h_recs = [r for r in records if r.get("human_seat") is not None]
        s_recs = [r for r in records if r.get("human_seat") is None]
        source_counts[tag] = {"human_games": len(h_recs), "spectate_games": len(s_recs)}
        all_human_games.extend(h_recs)
        spectate_games.extend(s_recs)

    v5_bot = PosteriorAdaptiveBotV5(archetypes=V5_TRAIN_ARCHETYPES, seed=42, belief_fn=v5_cal.predict)
    v6_pb_bal = PosteriorAdaptiveBotV6(
        persona_id="balanced_companion", archetypes=V6_TRAIN_ARCHETYPES, seed=42, belief_fn=_pure_v6_bayes
    )
    v6_cal_bal = PosteriorAdaptiveBotV6(
        persona_id="balanced_companion", archetypes=V6_TRAIN_ARCHETYPES, seed=42, belief_fn=v6_cal.predict
    )
    v6_cal_hunt = PosteriorAdaptiveBotV6(
        persona_id="adaptive_hunter", archetypes=V6_TRAIN_ARCHETYPES, seed=42, belief_fn=v6_cal.predict
    )

    bucket_names = (
        "vs_human",
        "vs_human_early_ge2",
        "vs_human_rem1",
        "vs_human_rem0",
        "vs_human_multi",
        "vs_ai_in_human_games",
        "spectate_2_games_ai_vs_ai",
    )
    buckets: dict[str, dict[str, list[Any]]] = {
        k: {"y": [], "v4_cal": [], "v5_cal": [], "v6_pure_bayes": [], "v6_cal": []}
        for k in bucket_names
    }
    dec_stats = {
        "v5_cal": Counter(),
        "v6_pure_bayes_balanced": Counter(),
        "v6_cal_balanced": Counter(),
        "v6_cal_hunter": Counter(),
    }

    def _eval_game_list(game_list: list[dict[str, Any]], is_spectate: bool) -> None:
        for g in game_list:
            rep = g["replay"]
            seats = rep["seat_agent_names"]
            for st in rep["steps"]:
                actor = seats[st["actor_seat"]]
                if actor in ("human_player", "honest_conservative"):
                    continue
                obs = PlayerObservation.from_dict(st["observation"])
                # Exclude forced-challenge turns where len(legal_actions) == 1 (no strategic choice)
                if len(obs.legal_actions) <= 1:
                    continue
                if obs.last_claim is None or st["pending_claim_was_bluff"] is None:
                    continue
                claimer = seats[obs.last_claim.claimer_seat]
                y = int(bool(st["pending_claim_was_bluff"]))
                p4 = float(v4_cal.predict(obs))
                p5 = float(v5_cal.predict(obs))
                pb = _pure_v6_bayes(obs)
                p6 = float(v6_cal.predict(obs))
                rem = obs.last_claim.claimer_remaining_cards

                if is_spectate:
                    keys = ["spectate_2_games_ai_vs_ai"]
                else:
                    if claimer == "human_player":
                        keys = ["vs_human"]
                        if rem >= 2:
                            keys.append("vs_human_early_ge2")
                        elif rem == 1:
                            keys.append("vs_human_rem1")
                        else:
                            keys.append("vs_human_rem0")
                        if obs.last_claim.claimed_count >= 2:
                            keys.append("vs_human_multi")
                    else:
                        keys = ["vs_ai_in_human_games"]
                for k in keys:
                    buckets[k]["y"].append(y)
                    buckets[k]["v4_cal"].append(p4)
                    buckets[k]["v5_cal"].append(p5)
                    buckets[k]["v6_pure_bayes"].append(pb)
                    buckets[k]["v6_cal"].append(p6)

                if not is_spectate and claimer == "human_player":
                    for tag, bot in (
                        ("v5_cal", v5_bot),
                        ("v6_pure_bayes_balanced", v6_pb_bal),
                        ("v6_cal_balanced", v6_cal_bal),
                        ("v6_cal_hunter", v6_cal_hunt),
                    ):
                        act, _ = bot.select_action(obs)
                        cs = dec_stats[tag]
                        if rem == 0 and y == 0:
                            cs["rem0_truth_opps"] += 1
                            if act.action_type == "CHALLENGE":
                                cs["rem0_truth_false_chals"] += 1
                        if rem >= 2 and obs.last_claim.claimed_count >= 2 and y == 1:
                            cs["early_multi_bluff_opps"] += 1
                            if act.action_type == "CHALLENGE":
                                cs["early_multi_bluff_caught"] += 1
                        if act.action_type == "CHALLENGE":
                            cs["vs_human_chals"] += 1
                            if y == 1:
                                cs["vs_human_chal_hits"] += 1

    _eval_game_list(all_human_games, is_spectate=False)
    _eval_game_list(spectate_games, is_spectate=True)

    belief_report: dict[str, Any] = {}
    for k, vals in buckets.items():
        y = vals["y"]
        n = len(y)
        rate = sum(y) / max(1, n)
        non_oracle_brier = _brier([synth_train_rate] * n, y) if n else None
        oracle_brier = rate * (1.0 - rate) if n else None
        row: dict[str, Any] = {
            "n": n,
            "actual_bluff_rate": round(rate, 4),
            "non_oracle_synth_const_brier": round(non_oracle_brier, 4) if non_oracle_brier is not None else None,
            "oracle_holdout_const_brier": round(oracle_brier, 4) if oracle_brier is not None else None,
        }
        for m in ("v4_cal", "v5_cal", "v6_pure_bayes", "v6_cal"):
            auc_v = _auc(vals[m], y)
            brier_v = _brier(vals[m], y)
            ll_v = _logloss(vals[m], y)
            row[m] = {
                "auc": round(auc_v, 4) if auc_v is not None else None,
                "brier": round(brier_v, 4) if brier_v is not None else None,
                "ll": round(ll_v, 4) if ll_v is not None else None,
                "mean_p": round(sum(vals[m]) / max(1, n), 4),
            }
        belief_report[k] = row

    decision_report: dict[str, Any] = {}
    for tag, cs in dec_stats.items():
        decision_report[tag] = {
            "rem0_truth_false_chals": f"{cs['rem0_truth_false_chals']}/{cs['rem0_truth_opps']}",
            "rem0_truth_false_chal_rate": round(cs["rem0_truth_false_chals"] / max(1, cs["rem0_truth_opps"]), 4),
            "early_multi_bluff_caught": f"{cs['early_multi_bluff_caught']}/{cs['early_multi_bluff_opps']}",
            "early_multi_bluff_catch_rate": round(
                cs["early_multi_bluff_caught"] / max(1, cs["early_multi_bluff_opps"]), 4
            ),
            "vs_human_chal_precision": (
                round(cs["vs_human_chal_hits"] / cs["vs_human_chals"], 4) if cs["vs_human_chals"] else None
            ),
            "vs_human_chals": f"{cs['vs_human_chal_hits']}/{cs['vs_human_chals']}",
        }

    report = {
        "benchmark_status": "DEGRADED_DEV_REGRESSION_ONLY",
        "disclaimer": (
            "已降级开发回归对照集（非最终干净盲测集）：26 局历史真人回放严禁用于训练、拟合或调参，"
            "仅在冻结方案后做单次只读回归核查；最终无污染盲测需收集全新真人对局。"
        ),
        "decision_filter": "actor not in ('human_player', 'honest_conservative') and len(obs.legal_actions) > 1 (excludes forced challenges)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "synth_train_belief_n": synth_train_n,
        "synth_train_empirical_bluff_rate_non_oracle_baseline": round(synth_train_rate, 4),
        "v6_cal_masked_max_abs_weight": masked_max_abs,
        "v6_cal_active_8_weights": active_weights,
        "sources": source_counts,
        "total_human_games_readonly": len(all_human_games),
        "total_spectate_games_control": len(spectate_games),
        "belief_calibration": belief_report,
        "decision_regression_vs_human": decision_report,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
