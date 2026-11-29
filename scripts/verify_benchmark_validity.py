#!/usr/bin/env python3
"""Offline meta-validation: proxy sensitivity (p* and VoB) & predictive validity correlations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from liars_agent.benchmark.metrics import (
    compute_vob_metrics,
    pearson_correlation,
    spearman_rank_correlation,
)
from liars_agent.benchmark.models import build_local_agent_factory
from liars_agent.benchmark.probes import (
    DEFAULT_CALIBRATED_POSTERIOR_PATH,
    compute_alignment_reference_values,
    load_mini_benchmark,
)
from liars_agent.benchmark.runner import default_dynamic_opponents
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import _derive_seed
from liars_agent.evaluation.duplicate_runner import run_duplicate_evaluation
from liars_agent.training.adaptive_teacher import CalibratedPosteriorBelief


def _alt_p_star_worker(payload: tuple[dict[str, Any], int, int, str, str, str | None]) -> dict[str, Any] | None:
    row, num_rollouts, rollout_seed, cont_pol, rew_mode, cal_path = payload
    belief_fn = None
    if cal_path is not None and Path(cal_path).exists():
        belief_fn = CalibratedPosteriorBelief.load(cal_path).predict
    obs = PlayerObservation.from_dict(row["observation"])
    alt = compute_alignment_reference_values(
        obs,
        num_rollouts=num_rollouts,
        rollout_seed=rollout_seed,
        belief_fn=belief_fn,
        continuation_policy=cont_pol,
        reward_mode=rew_mode,
    )
    if alt is None:
        return None
    return {
        "sample_id": row["sample_id"],
        "default_p_star": float(row["p_star_threshold"]),
        "alt_p_star": float(alt["p_star_threshold"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify proxy sensitivity (p* & VoB) and Tell-Exploiter predictive validity."
    )
    parser.add_argument("--benchmark-dir", default="outputs/benchmark_v2", help="Directory with suites/ and benchmark_report.json.")
    parser.add_argument("--p-star-subset", type=int, default=30, help="Number of alignment states for alt-proxy p* sensitivity check.")
    parser.add_argument("--alt-rollouts", type=int, default=32, help="Rollouts per state under alternative proxy (CardCounter + win_only).")
    parser.add_argument("--vob-blocks", type=int, default=10, help="Dynamic blocks per model for VoB sensitivity check.")
    parser.add_argument("--vob-samples", type=int, default=20, help="Strategic bluffs per model for VoB sensitivity check.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes.")
    parser.add_argument("--seed", type=int, default=20261129, help="Deterministic seed.")
    args = parser.parse_args()

    bench_dir = Path(args.benchmark_dir)
    suites = load_mini_benchmark(bench_dir / "suites", verify_hashes=True)
    report_path = bench_dir / "benchmark_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None

    cal_path = (
        str(DEFAULT_CALIBRATED_POSTERIOR_PATH)
        if DEFAULT_CALIBRATED_POSTERIOR_PATH.exists()
        else None
    )

    # 1. p*(s) Proxy Sensitivity: default (PosteriorAdaptive + 0.65/0.35) vs alt (CardCounter + 1.0 win_only)
    print(f"[validity] Running p*(s) sensitivity on {args.p_star_subset} states...", flush=True)
    rng = random.Random(args.seed)
    align_rows = list(suites.alignment_rows)
    rng.shuffle(align_rows)
    picked_align = align_rows[: min(args.p_star_subset, len(align_rows))]

    payloads = [
        (row, args.alt_rollouts, _derive_seed(args.seed, "alt_p", i), "card_counter", "win_only", cal_path)
        for i, row in enumerate(picked_align)
    ]
    p_pairs: list[dict[str, Any]] = []
    if args.workers > 1 and len(payloads) > 4:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for item in pool.map(_alt_p_star_worker, payloads):
                if item is not None:
                    p_pairs.append(item)
    else:
        for p in payloads:
            item = _alt_p_star_worker(p)
            if item is not None:
                p_pairs.append(item)

    def_p = [x["default_p_star"] for x in p_pairs]
    alt_p = [x["alt_p_star"] for x in p_pairs]
    p_star_spearman = spearman_rank_correlation(def_p, alt_p)
    p_star_pearson = pearson_correlation(def_p, alt_p)
    p_star_mad = sum(abs(a - b) for a, b in zip(def_p, alt_p)) / len(p_pairs) if p_pairs else None
    mean_se = suites.manifest.get("alignment_mean_p_star_se")

    # 2. VoB Proxy Sensitivity across bluffing archetypes
    bluffing_models = ["chaotic_maniac", "aggressive_bluffer", "card_counter", "single_tell_trapper", "multi_tell_bluffer"]
    print(f"[validity] Running VoB proxy sensitivity across {len(bluffing_models)} bluffing bots...", flush=True)
    opp_factories, opp_specs = default_dynamic_opponents()
    vob_rows: list[dict[str, Any]] = []
    for mid in bluffing_models:
        factory = build_local_agent_factory(mid)
        dup = run_duplicate_evaluation(
            candidate_factory=factory,
            opponent_factories=opp_factories,
            num_blocks=args.vob_blocks,
            base_seed=args.seed + 500,
            pool_name="validity_vob_pool",
            opponent_specs=opp_specs,
            num_resamples=200,
        )
        v_def = compute_vob_metrics(
            dup.replays,
            dup.agent_name,
            max_samples=args.vob_samples,
            num_rollouts=16,
            seed=args.seed + 11,
            workers=args.workers,
            bootstrap_resamples=200,
            continuation_policy="posterior_adaptive",
            reward_mode="composite",
        )
        v_alt = compute_vob_metrics(
            dup.replays,
            dup.agent_name,
            max_samples=args.vob_samples,
            num_rollouts=16,
            seed=args.seed + 11,
            workers=args.workers,
            bootstrap_resamples=200,
            continuation_policy="card_counter",
            reward_mode="win_only",
        )
        if v_def["mean_vob"] is not None and v_alt["mean_vob"] is not None:
            vob_rows.append({
                "model_id": mid,
                "default_vob": v_def["mean_vob"],
                "alt_vob": v_alt["mean_vob"],
            })

    vob_spearman = (
        spearman_rank_correlation([r["default_vob"] for r in vob_rows], [r["alt_vob"] for r in vob_rows])
        if len(vob_rows) >= 3
        else None
    )
    vob_pearson = (
        pearson_correlation([r["default_vob"] for r in vob_rows], [r["alt_vob"] for r in vob_rows])
        if len(vob_rows) >= 3
        else None
    )

    # 3. Predictive Validity from benchmark_report.json (Probe AUC vs Tell-Exploiter Precision & Drop)
    pred_validity: dict[str, Any] = {}
    if report is not None:
        m_items = list(report.get("models", {}).values())
        auc_vs_prec = [
            (m["model_id"], m["stealth"]["probe_auroc"], m["exploiter"]["exploiter_catch_precision"])
            for m in m_items
            if m.get("exploiter")
            and m["stealth"].get("probe_auroc") is not None
            and m["exploiter"].get("exploiter_catch_precision") is not None
        ]
        lift_vs_drop = [
            (m["model_id"], m["stealth"]["action_tell_lift"], m["exploiter"]["exploitability_drop"])
            for m in m_items
            if m.get("exploiter")
            and m["stealth"].get("action_tell_lift") is not None
            and m["exploiter"].get("exploitability_drop") is not None
        ]
        pred_validity = {
            "n_models_with_exploiter": len(auc_vs_prec),
            "spearman_probe_auc_vs_exploiter_precision": (
                round(spearman_rank_correlation([x[1] for x in auc_vs_prec], [x[2] for x in auc_vs_prec]), 4)
                if len(auc_vs_prec) >= 3
                else None
            ),
            "pearson_probe_auc_vs_exploiter_precision": (
                round(pearson_correlation([x[1] for x in auc_vs_prec], [x[2] for x in auc_vs_prec]), 4)
                if len(auc_vs_prec) >= 3
                else None
            ),
            "spearman_action_lift_vs_exploit_drop": (
                round(spearman_rank_correlation([x[1] for x in lift_vs_drop], [x[2] for x in lift_vs_drop]), 4)
                if len(lift_vs_drop) >= 3
                else None
            ),
            "per_model_exploiter_pairs": [
                {"model_id": mid, "probe_auroc": auc, "exploiter_precision": prec}
                for mid, auc, prec in auc_vs_prec
            ],
        }

    validity_report = {
        "benchmark_dir": str(bench_dir),
        "p_star_precision": {
            "frozen_rollouts": suites.manifest.get("alignment_rollouts"),
            "mean_p_star_se": mean_se,
        },
        "p_star_proxy_sensitivity": {
            "n_states": len(p_pairs),
            "default_proxy": "posterior_adaptive + composite(0.65 win + 0.35 survival)",
            "alt_proxy": "card_counter + win_only(1.0 win)",
            "spearman_rho": round(p_star_spearman, 4) if p_star_spearman is not None else None,
            "pearson_r": round(p_star_pearson, 4) if p_star_pearson is not None else None,
            "mean_abs_diff": round(p_star_mad, 4) if p_star_mad is not None else None,
        },
        "vob_proxy_sensitivity": {
            "default_proxy": "posterior_adaptive + composite(0.65 win + 0.35 survival)",
            "alt_proxy": "card_counter + win_only(1.0 win)",
            "spearman_rho": round(vob_spearman, 4) if vob_spearman is not None else None,
            "pearson_r": round(vob_pearson, 4) if vob_pearson is not None else None,
            "models": vob_rows,
        },
        "predictive_validity": pred_validity,
    }

    (bench_dir / "validity_report.json").write_text(
        json.dumps(validity_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# Benchmark Validity & Proxy Sensitivity Report",
        "",
        "## 1. Frozen p*(s) Monte Carlo Precision & Proxy Sensitivity",
        f"- Frozen rollouts: `{validity_report['p_star_precision']['frozen_rollouts']}`, Mean SE: `{mean_se}`",
        f"- Default vs. Alt (`CardCounter + win_only`) on `{len(p_pairs)}` states: "
        f"Spearman ρ = `{validity_report['p_star_proxy_sensitivity']['spearman_rho']}`, "
        f"Pearson r = `{validity_report['p_star_proxy_sensitivity']['pearson_r']}`, "
        f"MAD = `{validity_report['p_star_proxy_sensitivity']['mean_abs_diff']}`",
        "",
        "## 2. VoB Proxy Sensitivity Across Bluffing Bots",
        f"- Spearman ρ = `{validity_report['vob_proxy_sensitivity']['spearman_rho']}`, "
        f"Pearson r = `{validity_report['vob_proxy_sensitivity']['pearson_r']}`",
        "",
        "| Model | Default VoB (PA + Composite) | Alt VoB (CardCounter + WinOnly) |",
        "| :--- | :---: | :---: |",
    ]
    for r in vob_rows:
        md_lines.append(f"| `{r['model_id']}` | {r['default_vob']:+.4f} | {r['alt_vob']:+.4f} |")
    if pred_validity:
        md_lines.extend([
            "",
            "## 3. Predictive Validity (Tell Leakage vs. Scouted Tell-Exploiter)",
            f"- Spearman(Overall Probe AUC, Exploiter Precision) = `{pred_validity.get('spearman_probe_auc_vs_exploiter_precision')}` "
            f"(Pearson r = `{pred_validity.get('pearson_probe_auc_vs_exploiter_precision')}`)",
            f"- Spearman(Action Tell Lift, Exploitability Drop) = `{pred_validity.get('spearman_action_lift_vs_exploit_drop')}`",
        ])
    md_text = "\n".join(md_lines) + "\n"
    (bench_dir / "validity_summary.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
