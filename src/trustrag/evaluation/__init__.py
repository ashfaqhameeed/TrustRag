"""Retrieval, QA, and benchmark validation evaluation utilities."""

from trustrag.evaluation.benchmark_validator import (
    DEFAULT_ARTIFICIAL_CUE_PHRASES,
    REQUIRED_CONDITIONS,
    build_retrieval_corpus_from_examples,
    load_benchmark_jsonl,
    make_unique_corpus_chunk_id,
    save_benchmark_jsonl,
    save_validation_report,
    validate_paired_benchmarks,
    validate_retrieval_corpus,
)
from trustrag.evaluation.calibration_metrics import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_qa_metrics,
)
from trustrag.evaluation.metrics import (
    evaluate_retrieval_run,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
)
from trustrag.evaluation.phase4c_diagnostics import (
    check_opaque_id_leakage,
    evaluate_sufficiency_on_dev,
    inspect_citation_format,
)
from trustrag.evaluation.review_metrics import (
    compute_appropriate_abstention,
    compute_justified_refusal_hit,
    format_served_answer,
)

__all__ = [
    "DEFAULT_ARTIFICIAL_CUE_PHRASES",
    "REQUIRED_CONDITIONS",
    "build_retrieval_corpus_from_examples",
    "check_opaque_id_leakage",
    "compute_appropriate_abstention",
    "compute_aurc",
    "compute_brier_score",
    "compute_ece",
    "compute_justified_refusal_hit",
    "compute_risk_coverage_curve",
    "compute_selective_qa_metrics",
    "evaluate_retrieval_run",
    "evaluate_sufficiency_on_dev",
    "format_served_answer",
    "inspect_citation_format",
    "load_benchmark_jsonl",
    "make_unique_corpus_chunk_id",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "save_benchmark_jsonl",
    "save_validation_report",
    "summarize_latencies",
    "validate_paired_benchmarks",
    "validate_retrieval_corpus",
]
