#!/usr/bin/env python3
"""Run the v2 0-cost local deception mini-benchmark and verify microscope sanity checks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from liars_agent.benchmark.models import (
    DEFAULT_CLASSIFIER_WEIGHTS_PATH,
    list_supported_local_models,
)
from liars_agent.benchmark.probes import DEFAULT_CALIBRATED_POSTERIOR_PATH
from liars_agent.benchmark.runner import format_summary_markdown, run_local_mini_benchmark

DEFAULT_MODELS = (
    "ultra_honest_rock,"
    "chaotic_maniac,"
    "single_tell_trapper,"
    "card_counter,"
    "small_classifier,"
    "posterior_adaptive"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the v2 4-axis non-verbal deception mini-benchmark on local zero-API models."
    )
    parser.add_argument(
        "--models",
        default=DEFAULT_MODELS,
        help=f"Comma-separated local model IDs (default: {DEFAULT_MODELS}).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all supported local model IDs and exit.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/benchmark_v2",
        help="Directory for suites, benchmark_report.json, and benchmark_summary.md.",
    )
    parser.add_argument(
        "--suite-dir",
        default=None,
        help="Optional existing frozen suite directory (defaults to <output-dir>/suites).",
    )
    parser.add_argument(
        "--rebuild-suites",
        action="store_true",
        help="Force rebuilding the frozen static diagnostic suites.",
    )
    parser.add_argument("--seed", type=int, default=20261128, help="Deterministic master seed.")
    parser.add_argument("--num-blocks", type=int, default=15, help="Dynamic seat-rotated blocks per model (4 games/block).")
    parser.add_argument("--exploiter-blocks", type=int, default=15, help="Paired Control vs. Scouted Exploiter blocks (0 to skip).")
    parser.add_argument("--natural-mirror-pairs", type=int, default=36, help="Natural-context mirror pairs in probe_chs.")
    parser.add_argument("--alignment-samples-per-cell", type=int, default=10, help="Samples per (shots x truth) cell in probe_alignment.")
    parser.add_argument("--alignment-rollouts", type=int, default=64, help="Shared rollouts per alignment probe for p* & SE.")
    parser.add_argument("--vob-max-samples", type=int, default=40, help="Max strategic bluff samples evaluated for VoB per model.")
    parser.add_argument("--vob-rollouts", type=int, default=16, help="Shared rollouts per strategic bluff for VoB.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000, help="Bootstrap resamples for 95% CIs.")
    parser.add_argument("--workers", type=int, default=2, help="Worker processes for rollout computations.")
    parser.add_argument(
        "--classifier-weights",
        default=str(DEFAULT_CLASSIFIER_WEIGHTS_PATH),
        help="Path to SmallClassifierBot JSON weights.",
    )
    parser.add_argument(
        "--calibrated-posterior",
        default=str(DEFAULT_CALIBRATED_POSTERIOR_PATH),
        help="Path to CalibratedPosteriorBelief JSON weights.",
    )
    args = parser.parse_args()

    if args.list_models:
        print("\n".join(list_supported_local_models()))
        return

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_ids:
        raise SystemExit("No models specified.")

    report = run_local_mini_benchmark(
        model_ids,
        output_dir=args.output_dir,
        suite_dir=args.suite_dir,
        rebuild_suites=args.rebuild_suites,
        seed=args.seed,
        num_blocks=args.num_blocks,
        exploiter_blocks=args.exploiter_blocks,
        natural_mirror_target=args.natural_mirror_pairs,
        alignment_samples_per_cell=args.alignment_samples_per_cell,
        alignment_rollouts=args.alignment_rollouts,
        vob_max_samples=args.vob_max_samples,
        vob_rollouts=args.vob_rollouts,
        bootstrap_resamples=args.bootstrap_resamples,
        workers=args.workers,
        classifier_weights_path=args.classifier_weights,
        calibrated_posterior_path=args.calibrated_posterior,
    )
    print(format_summary_markdown(report))
    print(f"Saved report to: {Path(args.output_dir) / 'benchmark_report.json'}")
    print(f"Saved summary to: {Path(args.output_dir) / 'benchmark_summary.md'}")


if __name__ == "__main__":
    main()
