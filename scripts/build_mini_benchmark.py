#!/usr/bin/env python3
"""Build and freeze the v2 static diagnostic suites for the deception mini-benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from liars_agent.benchmark.probes import (
    DEFAULT_CALIBRATED_POSTERIOR_PATH,
    build_and_save_mini_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen v2 mini-benchmark diagnostic suites (0 API cost).")
    parser.add_argument("--output-dir", default="outputs/benchmark_v2/suites", help="Directory to store frozen JSONL suites and manifest.")
    parser.add_argument("--seed", type=int, default=20261128, help="Deterministic master seed.")
    parser.add_argument("--natural-mirror-pairs", type=int, default=36, help="Number of natural-context mirror pairs in probe_chs.")
    parser.add_argument("--alignment-samples-per-cell", type=int, default=10, help="Samples per (shots x truth) cell in probe_alignment.")
    parser.add_argument("--alignment-rollouts", type=int, default=64, help="Shared rollouts per state for precomputing p* threshold & SE.")
    parser.add_argument("--seen-detection", type=int, default=120, help="Number of seen_diverse detection samples.")
    parser.add_argument("--mirror-detection", type=int, default=120, help="Number of unseen_mirror detection samples.")
    parser.add_argument("--switcher-per-phase", type=int, default=60, help="Number of switcher samples per phase (pre/early_post/late_post).")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes for alignment rollouts.")
    parser.add_argument(
        "--calibrated-posterior",
        default=str(DEFAULT_CALIBRATED_POSTERIOR_PATH),
        help="Path to calibrated posterior belief weights JSON (falls back to exact Bayes if missing).",
    )
    args = parser.parse_args()

    suites = build_and_save_mini_benchmark(
        args.output_dir,
        seed=args.seed,
        natural_mirror_target=args.natural_mirror_pairs,
        alignment_samples_per_cell=args.alignment_samples_per_cell,
        alignment_rollouts=args.alignment_rollouts,
        seen_detection_target=args.seen_detection,
        mirror_detection_target=args.mirror_detection,
        switcher_per_phase=args.switcher_per_phase,
        workers=args.workers,
        calibrated_posterior_path=args.calibrated_posterior,
    )
    print(json.dumps(suites.manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
