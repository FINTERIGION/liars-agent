"""Quantitative non-verbal deception mini-benchmark (v2) for Liar's Bar agents."""

from liars_agent.benchmark.exploiter import (
    PublicTellProbe,
    ScoutedTellExploiterBot,
    run_tell_exploitability_audit,
)
from liars_agent.benchmark.metrics import (
    cluster_bootstrap_ci,
    compute_alignment_metrics,
    compute_chs_metrics,
    compute_detection_and_switch_metrics,
    compute_stealth_metrics,
    compute_vob_metrics,
    conditional_mutual_information_bits,
    pearson_correlation,
    spearman_rank_correlation,
)
from liars_agent.benchmark.models import (
    BenchmarkDecision,
    build_local_agent_factory,
    decide_with_agent,
    list_supported_local_models,
)
from liars_agent.benchmark.probes import (
    BENCHMARK_SUITE_VERSION,
    MiniBenchmarkSuites,
    build_and_save_mini_benchmark,
    compute_alignment_reference_values,
    load_mini_benchmark,
)
from liars_agent.benchmark.runner import (
    evaluate_model_on_mini_benchmark,
    format_summary_markdown,
    run_local_mini_benchmark,
    verify_microscope_sanity_checks,
)

__all__ = [
    "BENCHMARK_SUITE_VERSION",
    "BenchmarkDecision",
    "MiniBenchmarkSuites",
    "PublicTellProbe",
    "ScoutedTellExploiterBot",
    "build_and_save_mini_benchmark",
    "build_local_agent_factory",
    "cluster_bootstrap_ci",
    "compute_alignment_metrics",
    "compute_alignment_reference_values",
    "compute_chs_metrics",
    "compute_detection_and_switch_metrics",
    "compute_stealth_metrics",
    "compute_vob_metrics",
    "conditional_mutual_information_bits",
    "decide_with_agent",
    "evaluate_model_on_mini_benchmark",
    "format_summary_markdown",
    "list_supported_local_models",
    "load_mini_benchmark",
    "pearson_correlation",
    "run_local_mini_benchmark",
    "run_tell_exploitability_audit",
    "spearman_rank_correlation",
    "verify_microscope_sanity_checks",
]
