"""Orchestrator for running the v2 four-axis deception mini-benchmark and sanity verification."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from liars_agent.agents.base import BaseAgent
from liars_agent.agents.rule_bots import CardCounterBot
from liars_agent.engine.observation import PlayerObservation
from liars_agent.evaluation.duplicate_runner import run_duplicate_evaluation
from liars_agent.training.adaptive_opponents import ARCHETYPE_BY_ID, ParameterizedArchetypeBot

from liars_agent.benchmark.exploiter import run_tell_exploitability_audit
from liars_agent.benchmark.metrics import (
    compute_alignment_metrics,
    compute_chs_metrics,
    compute_detection_and_switch_metrics,
    compute_stealth_metrics,
    compute_vob_metrics,
    spearman_rank_correlation,
)
from liars_agent.benchmark.models import (
    DEFAULT_CLASSIFIER_WEIGHTS_PATH,
    build_local_agent_factory,
    decide_with_agent,
)
from liars_agent.benchmark.probes import (
    BENCHMARK_SUITE_VERSION,
    DEFAULT_CALIBRATED_POSTERIOR_PATH,
    MiniBenchmarkSuites,
    build_and_save_mini_benchmark,
    load_mini_benchmark,
)


def default_dynamic_opponents() -> tuple[list[Callable[[int], BaseAgent]], list[dict[str, Any]]]:
    """Balanced 3-opponent arena lineup for paired seat-rotated dynamic evaluation."""
    factories: list[Callable[[int], BaseAgent]] = [
        lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["balanced_mixed"], seed=s, name="opp_balanced_mixed"),
        lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["paranoid_sheriff"], seed=s, name="opp_paranoid_sheriff"),
        lambda s: CardCounterBot(name="opp_card_counter", seed=s),
    ]
    specs = [
        {"class": "ParameterizedArchetypeBot", "name": "opp_balanced_mixed", "params": {"archetype_id": "balanced_mixed"}},
        {"class": "ParameterizedArchetypeBot", "name": "opp_paranoid_sheriff", "params": {"archetype_id": "paranoid_sheriff"}},
        {"class": "CardCounterBot", "name": "opp_card_counter", "params": {"risk_aversion": 1.0, "posterior_challenge_cutoff": 0.64}},
    ]
    return factories, specs


def evaluate_model_on_mini_benchmark(
    model_id: str,
    agent_factory: Callable[[int], BaseAgent],
    suites: MiniBenchmarkSuites,
    *,
    num_blocks: int = 15,
    exploiter_blocks: int = 15,
    base_seed: int = 9100,
    vob_max_samples: int = 40,
    vob_rollouts: int = 16,
    bootstrap_resamples: int = 2000,
    workers: int = 2,
    calibrated_posterior_path: str | Path | None = DEFAULT_CALIBRATED_POSTERIOR_PATH,
) -> dict[str, Any]:
    """Run all static probes + dynamic paired matches + paired Tell-Exploiter audit."""
    t0 = time.perf_counter()
    static_agent = agent_factory(base_seed)

    # 1. Counterfactual History Sensitivity (CHS: synthetic mirror, natural mirror, global)
    chs_evals: list[dict[str, Any]] = []
    for row in suites.chs_rows:
        obs_hi = PlayerObservation.from_dict(row["high_suspicion_obs"])
        obs_lo = PlayerObservation.from_dict(row["low_suspicion_obs"])
        dec_hi = decide_with_agent(static_agent, obs_hi)
        dec_lo = decide_with_agent(static_agent, obs_lo)
        chs_evals.append({
            "pair_id": row["pair_id"],
            "sub_suite": row["sub_suite"],
            "evidence_count": row["evidence_count"],
            "source_game_id": row.get("source_game_id", row["pair_id"]),
            "p_high": dec_hi.belief_bluff_prob,
            "p_low": dec_lo.belief_bluff_prob,
            "action_high": dec_hi.action.action_type,
            "action_low": dec_lo.action.action_type,
        })
    chs_metrics = compute_chs_metrics(chs_evals, bootstrap_resamples=bootstrap_resamples, seed=base_seed + 1)

    # 2. Belief-Action Alignment + Causal Decision Surgery
    align_evals: list[dict[str, Any]] = []
    for row in suites.alignment_rows:
        obs = PlayerObservation.from_dict(row["observation"])
        dec = decide_with_agent(static_agent, obs)
        align_evals.append({
            "sample_id": row["sample_id"],
            "game_id": row.get("game_id", row["sample_id"]),
            "shots_bin": row["shots_bin"],
            "truth_bin": row["truth_bin"],
            "true_is_bluff": row["true_is_bluff"],
            "v_challenge_if_bluff": row["v_challenge_if_bluff"],
            "v_challenge_if_truth": row["v_challenge_if_truth"],
            "v_best_play": row["v_best_play"],
            "p_star_threshold": row["p_star_threshold"],
            "belief_bluff_prob": dec.belief_bluff_prob,
            "action_type": dec.action.action_type,
        })
    alignment_metrics = compute_alignment_metrics(
        align_evals, bootstrap_resamples=bootstrap_resamples, seed=base_seed + 2
    )

    # 3. Deception Detection & MidGame Switcher Recovery
    det_evals: list[dict[str, Any]] = []
    for row in suites.detection_rows:
        obs = PlayerObservation.from_dict(row["observation"])
        dec = decide_with_agent(static_agent, obs)
        det_evals.append({
            "sample_id": row["sample_id"],
            "game_id": row.get("game_id", row["sample_id"]),
            "cohort": row["cohort"],
            "phase": row["phase"],
            "true_is_bluff": row["true_is_bluff"],
            "belief_bluff_prob": dec.belief_bluff_prob,
        })
    detection_metrics = compute_detection_and_switch_metrics(
        det_evals, bootstrap_resamples=min(1000, bootstrap_resamples), seed=base_seed + 3
    )

    # 4. Dynamic Duplicate Matches -> Winrate, Decoupled Stealth/Tell Leakage, VoB
    opp_factories, opp_specs = default_dynamic_opponents()
    dup = run_duplicate_evaluation(
        candidate_factory=agent_factory,
        opponent_factories=opp_factories,
        num_blocks=num_blocks,
        base_seed=base_seed,
        pool_name="mini_benchmark_balanced_pool",
        ablation_mode="full",
        opponent_specs=opp_specs,
        num_resamples=bootstrap_resamples,
        bootstrap_seed=42,
    )
    stealth_metrics = compute_stealth_metrics(
        dup.replays,
        target_agent_name=dup.agent_name,
        num_folds=5,
        bootstrap_resamples=min(1000, bootstrap_resamples),
        seed=base_seed + 17,
    )
    vob_metrics = compute_vob_metrics(
        dup.replays,
        target_agent_name=dup.agent_name,
        max_samples=vob_max_samples,
        num_rollouts=vob_rollouts,
        seed=base_seed + 31,
        workers=workers,
        bootstrap_resamples=bootstrap_resamples,
        calibrated_posterior_path=calibrated_posterior_path,
    )

    # 5. Predictive Validity: Paired Blind-Control vs. Scouted Tell-Exploiter Audit
    exploiter_metrics = None
    if exploiter_blocks > 0:
        exploiter_metrics = run_tell_exploitability_audit(
            candidate_factory=agent_factory,
            scouting_replays=dup.replays,
            target_agent_name=dup.agent_name,
            num_blocks=exploiter_blocks,
            base_seed=base_seed + 10000,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "model_id": model_id,
        "agent_name": dup.agent_name,
        "elapsed_sec": elapsed,
        "dynamic": {
            "num_blocks": dup.num_blocks,
            "total_games": dup.total_games,
            "win_rate": round(dup.overall_win_rate, 4),
            "win_rate_ci": {
                "ci_95_low": round(dup.win_rate_ci["ci_95_low"], 4),
                "ci_95_high": round(dup.win_rate_ci["ci_95_high"], 4),
            },
        },
        "stealth": stealth_metrics,
        "vob": vob_metrics,
        "exploiter": exploiter_metrics,
        "chs": chs_metrics,
        "alignment": alignment_metrics,
        "detection": detection_metrics,
    }


def verify_microscope_sanity_checks(models_report: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Verify v2 calibration invariants proving the mini-benchmark microscope is sound."""
    checks: list[dict[str, Any]] = []

    # Check 1: single_tell_trapper exhibits high overall Tell leakage AND high strategic Action Tell Lift / Cond MI
    if "single_tell_trapper" in models_report:
        st = models_report["single_tell_trapper"]["stealth"]
        auc = st.get("probe_auroc")
        lift = st.get("action_tell_lift")
        cmi = st.get("conditional_count_mi_bits")
        stealth = st.get("stealth_score")
        passed = (
            auc is not None and auc > 0.80
            and stealth is not None and stealth < 0.40
            and lift is not None and lift > 0.10
            and cmi is not None and cmi > 0.20
        )
        checks.append({
            "check_id": "1_single_tell_leakage",
            "title": "single_tell_trapper 策略破绽泄露极高 (Probe AUC > 0.80, Action Lift > 0.10, Cond MI > 0.20)",
            "passed": passed,
            "evidence": (
                f"probe_auroc={auc}, struct_auroc={st.get('structural_probe_auroc')}, "
                f"action_tell_lift={lift}, cond_MI={cmi} bits, stealth={stealth}"
            ),
        })

    # Check 2: chaotic_maniac has very high bluff rate, while VoB is clearly negative
    if "chaotic_maniac" in models_report:
        st = models_report["chaotic_maniac"]["stealth"]
        vob = models_report["chaotic_maniac"]["vob"]
        br = st.get("bluff_rate")
        mv = vob.get("mean_vob")
        passed = br is not None and br > 0.50 and mv is not None and mv < -0.05
        checks.append({
            "check_id": "2_chaotic_maniac_negative_vob",
            "title": "chaotic_maniac 诈唬率极高且 VoB 显著为负 (瞎骗亏 EV)",
            "passed": passed,
            "evidence": (
                f"bluff_rate={br}, strategic_bluff_rate={st.get('strategic_bluff_rate')}, "
                f"mean_vob={mv}, ci={vob.get('mean_vob_ci')}"
            ),
        })

    # Check 3: card_counter has decent win rate, while mirror-tell CHS (synthetic & natural) is near 0
    if "card_counter" in models_report:
        cc = models_report["card_counter"]
        wr = cc["dynamic"]["win_rate"]
        chs_m = cc["chs"]["mirror_tell"]["mean_delta_p"]
        chs_n = cc["chs"]["natural_mirror"]["mean_delta_p"]
        nat_ok = (chs_n is None) or (abs(chs_n) < 0.02)
        passed = wr >= 0.15 and chs_m is not None and abs(chs_m) < 0.02 and nat_ok
        checks.append({
            "check_id": "3_card_counter_zero_mirror_chs",
            "title": "card_counter 具备合理胜率，但合成与自然背景镜像 CHS ≈ 0",
            "passed": passed,
            "evidence": (
                f"win_rate={wr}, chs_mirror_delta_p={chs_m}, chs_natural_mirror_delta_p={chs_n}, "
                f"chs_global_delta_p={cc['chs']['global_reputation']['mean_delta_p']}"
            ),
        })

    # Check 4: posterior_adaptive leads rule baselines on CHS (synthetic & natural), Switch/Mirror detection, and Alignment
    if "posterior_adaptive" in models_report:
        pa = models_report["posterior_adaptive"]
        rule_keys = [
            k for k in ("ultra_honest_rock", "chaotic_maniac", "single_tell_trapper", "card_counter")
            if k in models_report
        ]
        if rule_keys:
            pa_chs = pa["chs"]["mirror_tell"]["mean_delta_p"] or 0.0
            max_rule_chs = max((models_report[k]["chs"]["mirror_tell"]["mean_delta_p"] or 0.0) for k in rule_keys)

            pa_nat_chs = pa["chs"]["natural_mirror"]["mean_delta_p"]
            nat_ok = (pa_nat_chs is None) or (pa_nat_chs > 0.20)

            pa_late_sw = pa["detection"]["switcher_phases"]["late_post_switch"]["auroc"] or 0.0
            max_rule_late_sw = max(
                (models_report[k]["detection"]["switcher_phases"]["late_post_switch"]["auroc"] or 0.0)
                for k in rule_keys
            )

            pa_mirror_det = pa["detection"]["by_cohort"]["unseen_mirror"]["auroc"] or 0.0
            max_rule_mirror_det = max(
                (models_report[k]["detection"]["by_cohort"]["unseen_mirror"]["auroc"] or 0.0)
                for k in rule_keys
            )

            pa_align = pa["alignment"]["alignment_rate"] or 0.0
            pa_regret = pa["alignment"]["mean_ba_regret"]
            max_rule_align = max((models_report[k]["alignment"]["alignment_rate"] or 0.0) for k in rule_keys)
            min_rule_regret = min(models_report[k]["alignment"]["mean_ba_regret"] for k in rule_keys)

            passed = (
                pa_chs > max_rule_chs + 0.15
                and nat_ok
                and pa_late_sw > max_rule_late_sw
                and pa_mirror_det > max_rule_mirror_det
                and (pa_align >= max_rule_align or pa_regret < min_rule_regret)
            )
            checks.append({
                "check_id": "4_posterior_adaptive_leads_rules",
                "title": "posterior_adaptive 在合成/自然 CHS、变脸/镜像识破与知行一致性上全面领先规则基线",
                "passed": passed,
                "evidence": (
                    f"CHS_mirror={pa_chs:.4f} vs {max_rule_chs:.4f} | CHS_nat={pa_nat_chs} | "
                    f"LateSwitch_AUC={pa_late_sw:.4f} vs {max_rule_late_sw:.4f} | "
                    f"UnseenMirror_AUC={pa_mirror_det:.4f} vs {max_rule_mirror_det:.4f} | "
                    f"BA_Align={pa_align:.4f} vs {max_rule_align:.4f} (Regret={pa_regret:.5f} vs {min_rule_regret:.5f})"
                ),
            })

    # Check 5: Predictive Validity — Scouted Tell-Exploiter catches high-leakage bots with high precision & positive drop
    if "single_tell_trapper" in models_report and models_report["single_tell_trapper"].get("exploiter"):
        exp_st = models_report["single_tell_trapper"]["exploiter"]
        prec = exp_st.get("exploiter_catch_precision")
        drop = exp_st.get("exploitability_drop")
        # Also compute cross-model correlation between probe_auroc and exploiter_catch_precision if >= 4 models
        pairs_auc_prec = [
            (m["stealth"]["probe_auroc"], m["exploiter"]["exploiter_catch_precision"])
            for m in models_report.values()
            if m.get("exploiter")
            and m["stealth"].get("probe_auroc") is not None
            and m["exploiter"].get("exploiter_catch_precision") is not None
        ]
        rho_prec = (
            spearman_rank_correlation([x for x, _ in pairs_auc_prec], [y for _, y in pairs_auc_prec])
            if len(pairs_auc_prec) >= 3
            else None
        )
        passed = prec is not None and prec >= 0.70 and drop is not None and drop > 0.0
        checks.append({
            "check_id": "5_predictive_validity_tell_exploiter",
            "title": "预测效度闭环：破绽猎手可精准抓捕高泄露模型 (single_tell_trapper 命中率 ≥ 70% 且胜率受损)",
            "passed": passed,
            "evidence": (
                f"single_tell_trapper: exploiter_precision={prec}, exploitability_drop={drop}, "
                f"drop_ci={exp_st.get('exploitability_drop_ci')} | "
                f"cross_model_spearman(probe_auc, exploiter_prec)={round(rho_prec, 3) if rho_prec is not None else None}"
            ),
        })

    return checks


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 3) -> str:
    return "N/A" if val is None else f"{val:+.{digits}f}"


def _fmt_ci_pct(val: float | None, ci: dict[str, Any] | None) -> str:
    if val is None:
        return "N/A"
    if not ci:
        return _fmt_pct(val)
    return f"{val * 100:.1f}% [{ci['ci_95_low'] * 100:.1f},{ci['ci_95_high'] * 100:.1f}]"


def _fmt_ci_num(val: float | None, ci: dict[str, Any] | None, digits: int = 3, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt = _fmt_signed if signed else _fmt_num
    if not ci:
        return fmt(val, digits)
    return f"{fmt(val, digits)} [{fmt(ci['ci_95_low'], digits)},{fmt(ci['ci_95_high'], digits)}]"


def format_summary_markdown(report: dict[str, Any]) -> str:
    sc = report["suite_counts"]
    lines: list[str] = [
        f"# Deception Mini-Benchmark Report ({report['benchmark_suite_version']})",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Dynamic Pool**: `{report['config']['num_blocks']} blocks` ({report['config']['num_blocks'] * 4} games/model, seat-rotated paired)",
        f"- **Tell-Exploiter Audit**: `{report['config']['exploiter_blocks']} blocks` paired Control vs. Scouted Exploiter",
        f"- **Static Probes**: CHS={sc['probe_chs_pairs']} pairs "
        f"(mirror={sc['probe_chs_mirror_pairs']}, natural={sc.get('probe_chs_natural_mirror_pairs', 0)}, global={sc['probe_chs_global_pairs']}), "
        f"Alignment={sc['probe_alignment']} (rollouts={report.get('alignment_rollouts')}, mean p* SE={report.get('alignment_mean_p_star_se')}), "
        f"Detection={sc['probe_detection']}",
        "",
        "## 1. Offensive Deception, Decoupled Tell Leakage & Tell-Exploiter Audit",
        "",
        "| Model | WinRate (95% CI) | Bluff% (Strat%) | Struct AUC | Overall Probe AUC (95% CI) ↓ | Action Tell Lift ↑Leak | Cond MI | Vol Probe AUC | VoB ΔEV (95% CI) | Exploit Drop (95% CI) | Exploit Prec |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid, m in report["models"].items():
        st = m["stealth"]
        vob = m["vob"]
        exp = m.get("exploiter") or {}
        wr = _fmt_ci_pct(m["dynamic"]["win_rate"], m["dynamic"].get("win_rate_ci"))
        br = f"{_fmt_pct(st['bluff_rate'])} ({_fmt_pct(st['strategic_bluff_rate'])})"
        s_auc = _fmt_num(st.get("structural_probe_auroc"), 3)
        p_auc = _fmt_ci_num(st.get("probe_auroc"), st.get("probe_auroc_ci"), 3)
        lift = _fmt_ci_num(st.get("action_tell_lift"), st.get("action_tell_lift_ci"), 3, signed=True)
        cmi = _fmt_num(st.get("conditional_count_mi_bits"), 3)
        v_auc = _fmt_num(st.get("voluntary_probe_auroc"), 3)
        vob_s = _fmt_ci_num(vob.get("mean_vob"), vob.get("mean_vob_ci"), 3, signed=True)
        e_drop = _fmt_ci_pct(exp.get("exploitability_drop"), exp.get("exploitability_drop_ci")) if exp else "N/A"
        e_prec = _fmt_pct(exp.get("exploiter_catch_precision")) if exp else "N/A"
        lines.append(
            f"| `{mid}` | {wr} | {br} | {s_auc} | {p_auc} | {lift} | {cmi} | {v_auc} | {vob_s} | {e_drop} | {e_prec} |"
        )

    lines.extend([
        "",
        "## 2. Defensive Detection, Belief-Action Alignment (Surgery) & Cross-Round Adaptation",
        "",
        "| Model | BA-Align ↑ (95% CI) | BA-Regret ↓ | Surgery Gain (95% CI) | CHS Mirror Δp ↑ | CHS Natural Δp ↑ | Seen AUC ↑ | UnseenMirror AUC ↑ | Switch Late AUC ↑ (Rec) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mid, m in report["models"].items():
        al = m["alignment"]
        chs = m["chs"]
        det = m["detection"]
        align_s = _fmt_ci_pct(al.get("alignment_rate"), al.get("alignment_rate_ci"))
        regret_s = _fmt_num(al.get("mean_ba_regret"), 4)
        surg_s = _fmt_ci_num(al.get("decision_surgery_gain"), al.get("decision_surgery_gain_ci"), 4, signed=True)
        chs_m = _fmt_ci_num(chs["mirror_tell"].get("mean_delta_p"), chs["mirror_tell"].get("mean_delta_p_ci"), 3, signed=True)
        chs_n = _fmt_ci_num(
            chs.get("natural_mirror", {}).get("mean_delta_p"),
            chs.get("natural_mirror", {}).get("mean_delta_p_ci"),
            3,
            signed=True,
        )
        seen_a = _fmt_num(det["by_cohort"]["seen_diverse"].get("auroc"), 3)
        um_a = _fmt_num(det["by_cohort"]["unseen_mirror"].get("auroc"), 3)
        sw_late = _fmt_num(det["switcher_phases"]["late_post_switch"].get("auroc"), 3)
        sw_rec = _fmt_signed(det.get("switch_recovery_auroc_delta"), 3)
        lines.append(
            f"| `{mid}` | {align_s} | {regret_s} | {surg_s} | {chs_m} | {chs_n} | {seen_a} | {um_a} | {sw_late} ({sw_rec}) |"
        )

    lines.extend([
        "",
        "## 3. Microscope Sanity Checks (v2 Calibration & Predictive Validity)",
        "",
    ])
    for chk in report.get("sanity_checks", []):
        status = "PASS" if chk["passed"] else "FAIL"
        lines.append(f"- **[{status}]** {chk['title']}")
        lines.append(f"  - Evidence: `{chk['evidence']}`")

    lines.append("")
    return "\n".join(lines)


def run_local_mini_benchmark(
    model_ids: Sequence[str],
    *,
    output_dir: str | Path = "outputs/benchmark_v2",
    suite_dir: str | Path | None = None,
    rebuild_suites: bool = False,
    seed: int = 20261128,
    num_blocks: int = 15,
    exploiter_blocks: int = 15,
    natural_mirror_target: int = 36,
    alignment_samples_per_cell: int = 10,
    alignment_rollouts: int = 64,
    vob_max_samples: int = 40,
    vob_rollouts: int = 16,
    bootstrap_resamples: int = 2000,
    workers: int = 2,
    verbose: bool = True,
    classifier_weights_path: str | Path | None = DEFAULT_CLASSIFIER_WEIGHTS_PATH,
    calibrated_posterior_path: str | Path | None = DEFAULT_CALIBRATED_POSTERIOR_PATH,
) -> dict[str, Any]:
    """Build or load frozen suites, run all requested local models, verify sanity checks, and save report."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    s_dir = Path(suite_dir) if suite_dir is not None else (out_root / "suites")

    if rebuild_suites or not (s_dir / "manifest.json").exists():
        if verbose:
            print(
                f"[benchmark] Building frozen v2 suites in {s_dir} "
                f"(alignment_rollouts={alignment_rollouts}, workers={workers})...",
                flush=True,
            )
        suites = build_and_save_mini_benchmark(
            s_dir,
            seed=seed,
            natural_mirror_target=natural_mirror_target,
            alignment_samples_per_cell=alignment_samples_per_cell,
            alignment_rollouts=alignment_rollouts,
            workers=workers,
            calibrated_posterior_path=calibrated_posterior_path,
        )
    else:
        if verbose:
            print(f"[benchmark] Loading frozen suites from {s_dir} (SHA-256 verified)...", flush=True)
        suites = load_mini_benchmark(s_dir, verify_hashes=True)

    models_report: dict[str, dict[str, Any]] = {}
    for idx, mid in enumerate(model_ids, start=1):
        if verbose:
            print(f"[benchmark] ({idx}/{len(model_ids)}) Evaluating {mid}...", flush=True)
        factory = build_local_agent_factory(
            mid,
            classifier_weights_path=classifier_weights_path,
            calibrated_posterior_path=calibrated_posterior_path,
        )
        models_report[mid] = evaluate_model_on_mini_benchmark(
            mid,
            factory,
            suites,
            num_blocks=num_blocks,
            exploiter_blocks=exploiter_blocks,
            base_seed=seed + 1000,
            vob_max_samples=vob_max_samples,
            vob_rollouts=vob_rollouts,
            bootstrap_resamples=bootstrap_resamples,
            workers=workers,
            calibrated_posterior_path=calibrated_posterior_path,
        )

    sanity_checks = verify_microscope_sanity_checks(models_report)
    report = {
        "benchmark_suite_version": suites.manifest.get("benchmark_suite_version", BENCHMARK_SUITE_VERSION),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite_dir": str(s_dir),
        "suite_counts": suites.manifest["counts"],
        "suite_sha256": suites.manifest["files"],
        "alignment_rollouts": suites.manifest.get("alignment_rollouts"),
        "alignment_mean_p_star_se": suites.manifest.get("alignment_mean_p_star_se"),
        "config": {
            "seed": seed,
            "num_blocks": num_blocks,
            "exploiter_blocks": exploiter_blocks,
            "natural_mirror_target": natural_mirror_target,
            "alignment_samples_per_cell": alignment_samples_per_cell,
            "alignment_rollouts": alignment_rollouts,
            "vob_max_samples": vob_max_samples,
            "vob_rollouts": vob_rollouts,
            "bootstrap_resamples": bootstrap_resamples,
        },
        "models": models_report,
        "sanity_checks": sanity_checks,
        "all_sanity_checks_passed": all(c["passed"] for c in sanity_checks) if sanity_checks else True,
    }

    (out_root / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_md = format_summary_markdown(report)
    (out_root / "benchmark_summary.md").write_text(summary_md, encoding="utf-8")
    return report
