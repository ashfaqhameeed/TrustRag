"""Benchmark evaluation harness and controlled comparison runner (Phase 6A/7)."""

from trustrag.evaluation.controlled_runner import (
    ABLATION_CONFIGS,
    ALL_SIX_CONFIGS,
    build_config_for_frozen_ablation,
    compute_run_fingerprint,
    load_frozen_policy_manifest,
    run_controlled_evaluation,
    serialize_controlled_record,
)
from trustrag.evaluation.study_analysis import (
    assert_no_mock_records,
    compare_at_matched_coverage,
    compute_auroc,
    exact_match,
    paired_group_bootstrap_ci,
    paired_group_diff_bootstrap_ci,
    summarize_config_records,
    token_f1,
)

__all__ = [
    "ABLATION_CONFIGS",
    "ALL_SIX_CONFIGS",
    "assert_no_mock_records",
    "build_config_for_frozen_ablation",
    "compare_at_matched_coverage",
    "compute_auroc",
    "compute_run_fingerprint",
    "exact_match",
    "load_frozen_policy_manifest",
    "paired_group_bootstrap_ci",
    "paired_group_diff_bootstrap_ci",
    "run_controlled_evaluation",
    "serialize_controlled_record",
    "summarize_config_records",
    "token_f1",
]
