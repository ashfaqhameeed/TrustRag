"""Regression tests for Phase 11A post-hoc statistical addendum and release artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_phase11a_release import compute_always_refuse_baseline  # noqa: E402

ADDENDUM_PATH = REPO_ROOT / "experiments/artifacts/phase11a_posthoc_statistical_addendum.json"


def test_always_refuse_baseline_exact() -> None:
    ar = compute_always_refuse_baseline()
    assert ar["coverage"] == 0.0
    assert ar["refusal_precision"] == pytest.approx(0.75, abs=1e-6)
    assert ar["refusal_recall"] == pytest.approx(1.0, abs=1e-6)
    assert ar["refusal_f1"] == pytest.approx(6.0 / 7.0, abs=1e-5)
    assert ar["false_refusal_rate"] == pytest.approx(1.0, abs=1e-6)
    assert ar["balanced_decision_accuracy"] == pytest.approx(0.5, abs=1e-6)
    assert ar["selective_accuracy"] is None


def test_phase11a_addendum_metrics_and_tradeoffs() -> None:
    data = json.loads(ADDENDUM_PATH.read_text(encoding="utf-8"))
    assert data["human_verified"] is False
    assert data["confirmatory"] is False

    m = data["metrics_by_config"]
    assert m["C1_conventional_rag"]["balanced_decision_accuracy"] == pytest.approx(0.5, abs=1e-4)
    assert m["C2_prompt_abstention_rag"]["balanced_decision_accuracy"] == pytest.approx(0.533333, abs=1e-4)
    assert m["C3_trustrag_full"]["balanced_decision_accuracy"] == pytest.approx(0.803333, abs=1e-4)
    assert m["C4_no_evidence_sufficiency"]["balanced_decision_accuracy"] == pytest.approx(0.743333, abs=1e-4)
    assert m["C5_no_claim_verification"]["balanced_decision_accuracy"] == pytest.approx(0.69, abs=1e-4)
    assert m["C6_no_contradiction_detection"]["balanced_decision_accuracy"] == pytest.approx(0.67, abs=1e-4)

    # Exact absolute served proxy counts
    assert m["C2_prompt_abstention_rag"]["served_ev_supported_proxy_count"] == 50
    assert m["C2_prompt_abstention_rag"]["served_answers_total"] == 190
    assert m["C3_trustrag_full"]["served_ev_supported_proxy_count"] == 44
    assert m["C3_trustrag_full"]["served_answers_total"] == 85

    # Case-level vs passage-pair-level Conflict F1
    assert m["C3_trustrag_full"]["conflict_f1_case_level"]["f1"] == pytest.approx(0.969697, abs=1e-4)
    assert m["C3_trustrag_full"]["conflict_f1_pair_level"]["f1"] == pytest.approx(0.950495, abs=1e-4)
    assert m["C3_trustrag_full"]["conflict_f1_pair_level"]["cases_with_conflict_pairs_field"] == 200

    # Counterfactual native-abstention audit in matched coverage
    mc = data["matched_coverage_native_abstention_audit"]
    for cid in m:
        for cov_k in ("0.250", "0.350", "0.425", "0.500"):
            assert mc[cid][cov_k]["includes_counterfactual_native_abstentions"] is False
    assert mc["C5_no_claim_verification"]["0.750"]["native_abstentions_in_sorted_top_k"] == 6
    assert mc["C3_trustrag_full"]["1.000"]["includes_counterfactual_native_abstentions"] is True


def test_release_governance_files_present() -> None:
    for rel in (
        "README.md",
        "CITATION.cff",
        "CHANGELOG.md",
        "THIRD_PARTY_NOTICES.md",
        "LICENSE_PROPOSAL.md",
        "docs/research/TrustRAG_Research_Report.pdf",
        "docs/research/TrustRAG_Research_Report.md",
        "docs/research/Executive_Summary.md",
        "docs/research/REPRODUCIBILITY.md",
        "docs/research/references.bib",
    ):
        p = REPO_ROOT / rel
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty: {rel}"
