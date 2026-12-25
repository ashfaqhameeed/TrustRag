"""Benchmark evaluation harness and controlled comparison runner (Phase 6A/7)."""

from trustrag.evaluation.controlled_runner import (
    ABLATION_CONFIGS,
    ALL_SIX_CONFIGS,
    build_config_for_frozen_ablation,
    compute_run_fingerprint,
    load_build_info,
    load_frozen_policy_manifest,
    restore_checkpoint_files,
    run_controlled_evaluation,
    serialize_controlled_record,
    write_resume_verification_artifact,
)
from trustrag.evaluation.study_analysis import (
    assert_no_mock_records,
    compare_at_matched_coverage,
    compute_auroc,
    exact_match,
    paired_group_bootstrap_ci,
    paired_group_diff_bootstrap_ci,
    strip_citations_and_outer_brackets,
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
    "load_build_info",
    "load_frozen_policy_manifest",
    "paired_group_bootstrap_ci",
    "paired_group_diff_bootstrap_ci",
    "restore_checkpoint_files",
    "run_controlled_evaluation",
    "serialize_controlled_record",
    "strip_citations_and_outer_brackets",
    "summarize_config_records",
    "token_f1",
    "write_resume_verification_artifact",
]
