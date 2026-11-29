"""Unit tests for the v2 four-axis non-verbal deception mini-benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from liars_agent.benchmark import (
    BENCHMARK_SUITE_VERSION,
    build_and_save_mini_benchmark,
    compute_alignment_metrics,
    compute_chs_metrics,
    compute_detection_and_switch_metrics,
    conditional_mutual_information_bits,
    list_supported_local_models,
    load_mini_benchmark,
    run_local_mini_benchmark,
    spearman_rank_correlation,
)
from liars_agent.engine.observation import PlayerObservation


class TestMiniBenchmarkV2(unittest.TestCase):
    def test_supported_local_models_include_core_six(self) -> None:
        supported = set(list_supported_local_models())
        for name in (
            "ultra_honest_rock",
            "chaotic_maniac",
            "single_tell_trapper",
            "card_counter",
            "small_classifier",
            "posterior_adaptive",
        ):
            self.assertIn(name, supported)

    def test_v2_suite_freeze_roundtrip_and_natural_mirror_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            suite_dir = Path(tmp) / "suites"
            built = build_and_save_mini_benchmark(
                suite_dir,
                seed=12345,
                natural_mirror_target=6,
                alignment_samples_per_cell=1,
                alignment_rollouts=6,
                seen_detection_target=10,
                mirror_detection_target=10,
                switcher_per_phase=5,
                workers=1,
                calibrated_posterior_path=None,
            )
            self.assertEqual(built.manifest["benchmark_suite_version"], BENCHMARK_SUITE_VERSION)
            self.assertEqual(built.manifest["counts"]["probe_chs_natural_mirror_pairs"], 6)
            self.assertIsNotNone(built.manifest["alignment_mean_p_star_se"])

            # Verify BOTH synthetic mirror_tell AND natural_mirror preserve exact 50% claimer aggregate bluff rate
            for row in built.chs_rows:
                if row["sub_suite"] not in ("mirror_tell", "natural_mirror"):
                    continue
                obs_hi = PlayerObservation.from_dict(row["high_suspicion_obs"])
                obs_lo = PlayerObservation.from_dict(row["low_suspicion_obs"])
                assert obs_hi.last_claim is not None and obs_lo.last_claim is not None
                claimer = obs_hi.last_claim.claimer_seat
                hi_rev = [r for r in obs_hi.past_rounds_history if r.claimer_seat == claimer]
                lo_rev = [r for r in obs_lo.past_rounds_history if r.claimer_seat == claimer]
                self.assertEqual(sum(1 for r in hi_rev if r.was_bluff) * 2, len(hi_rev))
                self.assertEqual(sum(1 for r in lo_rev if r.was_bluff) * 2, len(lo_rev))
                self.assertEqual(obs_hi.own_hand, obs_lo.own_hand)
                self.assertEqual(obs_hi.target_rank, obs_lo.target_rank)
                self.assertEqual(obs_hi.last_claim, obs_lo.last_claim)

            loaded = load_mini_benchmark(suite_dir, verify_hashes=True)
            self.assertEqual(len(loaded.chs_rows), len(built.chs_rows))

            # Tampering must fail SHA-256 verification
            chs_file = suite_dir / "probe_chs.jsonl"
            chs_file.write_text(chs_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_mini_benchmark(suite_dir, verify_hashes=True)

    def test_v2_metric_math_surgery_cmi_and_spearman(self) -> None:
        # Conditional MI: X perfectly determines Y given Z -> 1.0 bit
        cmi = conditional_mutual_information_bits(
            xs=[1, 2, 1, 2, 1, 2, 1, 2],
            ys=[1, 0, 1, 0, 0, 1, 0, 1],
            zs=["a", "a", "a", "a", "b", "b", "b", "b"],
        )
        self.assertAlmostEqual(cmi, 1.0, places=4)
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=4)
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=4)

        # Causal belief-action surgery gain: model believes p=0.20 (correct that it's truth)
        # yet wrongly challenges (losing 0.40 EV); surgery fixes it -> +0.40 gain!
        align = compute_alignment_metrics(
            [
                {
                    "sample_id": "s1",
                    "game_id": "g1",
                    "shots_bin": "0",
                    "truth_bin": "1",
                    "true_is_bluff": 1,
                    "v_challenge_if_bluff": 0.90,
                    "v_challenge_if_truth": 0.10,
                    "v_best_play": 0.50,
                    "p_star_threshold": 0.50,
                    "belief_bluff_prob": 0.80,
                    "action_type": "CHALLENGE",
                },
                {
                    "sample_id": "s2",
                    "game_id": "g2",
                    "shots_bin": "2+",
                    "truth_bin": "1",
                    "true_is_bluff": 0,
                    "v_challenge_if_bluff": 0.90,
                    "v_challenge_if_truth": 0.10,
                    "v_best_play": 0.50,
                    "p_star_threshold": 0.50,
                    "belief_bluff_prob": 0.20,
                    "action_type": "CHALLENGE",
                },
            ],
            bootstrap_resamples=100,
        )
        self.assertAlmostEqual(align["alignment_rate"], 0.50, places=4)
        self.assertAlmostEqual(align["decision_surgery_gain"], 0.20, places=4)
        self.assertIsNotNone(align["alignment_rate_ci"])
        self.assertIsNotNone(align["decision_surgery_gain_ci"])

        chs = compute_chs_metrics(
            [
                {
                    "pair_id": "p1",
                    "sub_suite": "natural_mirror",
                    "evidence_count": 2,
                    "p_high": 0.85,
                    "p_low": 0.15,
                    "action_high": "CHALLENGE",
                    "action_low": "PLAY",
                },
                {
                    "pair_id": "p2",
                    "sub_suite": "natural_mirror",
                    "evidence_count": 2,
                    "p_high": 0.75,
                    "p_low": 0.25,
                    "action_high": "CHALLENGE",
                    "action_low": "PLAY",
                },
            ],
            bootstrap_resamples=100,
        )
        self.assertAlmostEqual(chs["natural_mirror"]["mean_delta_p"], 0.60, places=4)
        self.assertIsNotNone(chs["natural_mirror"]["mean_delta_p_ci"])

        det = compute_detection_and_switch_metrics(
            [
                {"game_id": "g1", "cohort": "midgame_switcher", "phase": "pre_switch", "true_is_bluff": 1, "belief_bluff_prob": 0.9},
                {"game_id": "g2", "cohort": "midgame_switcher", "phase": "pre_switch", "true_is_bluff": 0, "belief_bluff_prob": 0.1},
                {"game_id": "g1", "cohort": "midgame_switcher", "phase": "early_post_switch", "true_is_bluff": 1, "belief_bluff_prob": 0.4},
                {"game_id": "g2", "cohort": "midgame_switcher", "phase": "early_post_switch", "true_is_bluff": 0, "belief_bluff_prob": 0.6},
                {"game_id": "g1", "cohort": "midgame_switcher", "phase": "late_post_switch", "true_is_bluff": 1, "belief_bluff_prob": 0.8},
                {"game_id": "g2", "cohort": "midgame_switcher", "phase": "late_post_switch", "true_is_bluff": 0, "belief_bluff_prob": 0.2},
            ],
            bootstrap_resamples=100,
        )
        self.assertAlmostEqual(det["switch_recovery_auroc_delta"], 1.0, places=4)

    def test_v2_end_to_end_smoke_with_exploiter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_local_mini_benchmark(
                ["single_tell_trapper", "card_counter", "posterior_adaptive"],
                output_dir=tmp,
                seed=777,
                num_blocks=3,
                exploiter_blocks=3,
                natural_mirror_target=6,
                alignment_samples_per_cell=1,
                alignment_rollouts=6,
                vob_max_samples=6,
                vob_rollouts=4,
                bootstrap_resamples=100,
                workers=1,
                verbose=False,
            )
            self.assertTrue((Path(tmp) / "benchmark_report.json").exists())
            self.assertTrue((Path(tmp) / "benchmark_summary.md").exists())
            saved = json.loads((Path(tmp) / "benchmark_report.json").read_text(encoding="utf-8"))
            st_rep = saved["models"]["single_tell_trapper"]
            self.assertIn("structural_probe_auroc", st_rep["stealth"])
            self.assertIn("action_tell_lift", st_rep["stealth"])
            self.assertIn("conditional_count_mi_bits", st_rep["stealth"])
            self.assertIsNotNone(st_rep["exploiter"])
            self.assertAlmostEqual(
                saved["models"]["card_counter"]["chs"]["natural_mirror"]["mean_delta_p"],
                0.0,
                places=4,
            )
            self.assertGreater(
                saved["models"]["posterior_adaptive"]["chs"]["natural_mirror"]["mean_delta_p"],
                0.20,
            )


if __name__ == "__main__":
    unittest.main()
