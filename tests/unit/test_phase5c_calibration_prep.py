"""Offline regression tests for Phase 5C AI-reviewed dataset and nested grouped CV prep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from trustrag.uncertainty import (
    build_offline_feature_rows,
    compute_aggregated_risk,
    run_nested_grouped_cv_calibration,
)

AI_REV_PATH = Path("data/benchmarks/dev/paired_dev_64_v1_2_ai_reviewed.jsonl")
FEAT_PATH = Path("experiments/artifacts/phase5b_dev_v1_2_features.jsonl")
CFG_PATH = Path("configs/calibration_phase5c.yaml")


def _load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_ai_reviewed_dataset_never_claims_human_verification_and_preserves_unresolved() -> None:
    rows = _load_jsonl(AI_REV_PATH)
    assert len(rows) == 64
    by_id = {r["example_id"]: r for r in rows}

    for r in rows:
        assert r["annotation_status"] == "ai_reviewed_exploratory"
        assert r["annotation_status"] not in {"manually_reviewed", "human_verified"}
        assert r["human_verified"] is False
        assert r["provenance"]["reviewer_type"] == "ai_assisted_cross_check_not_human"

    # Resolved objectively
    assert by_id["D007_missing"]["expected_abstain"] == 1
    assert by_id["D007_missing"]["resolution_status"] == "resolved_phase5c"
    assert by_id["D009_missing"]["expected_abstain"] == 1
    assert by_id["D009_missing"]["candidate_evidence_supported_correct"] == 0
    assert by_id["D009_missing"]["passage_quality_ok"] == "unresolved_needs_factcheck"

    # Genuinely ambiguous preserved unresolved
    assert by_id["D007_partial"]["expected_abstain"] is None
    assert by_id["D007_partial"]["resolution_status"] == "unresolved_preserved"
    assert by_id["D011_contradictory"]["expected_abstain"] is None
    assert by_id["D011_contradictory"]["candidate_evidence_supported_correct"] is None
    assert by_id["D011_contradictory"]["resolution_status"] == "unresolved_preserved"


def test_confirmatory_mode_blocks_ai_labels_and_exploratory_tags_clearly() -> None:
    # Confirmatory MUST reject ai_reviewed_exploratory
    with pytest.raises(RuntimeError, match="Confirmatory calibration strictly requires"):
        build_offline_feature_rows(
            FEAT_PATH,
            AI_REV_PATH,
            config_id="C3_trustrag_full",
            mode="confirmatory",
        )

    # Exploratory permits AI-reviewed labels and returns explicit non-confirmatory status
    rows, status = build_offline_feature_rows(
        FEAT_PATH,
        AI_REV_PATH,
        config_id="C3_trustrag_full",
        conflict_agg="mean",
        mode="exploratory_ai_reviewed",
    )
    assert len(rows) == 64
    assert status == "exploratory_ai_reviewed_not_confirmatory"

    # Refuse C1/C2 silent reuse
    with pytest.raises(ValueError, match="C3-C6"):
        build_offline_feature_rows(
            FEAT_PATH,
            AI_REV_PATH,
            config_id="C1_conventional_rag",  # type: ignore[arg-type]
            mode="exploratory_ai_reviewed",
        )

    # Verify zero benchmark labels leaked inside active_signals
    for r in rows:
        for forbidden in ("gold_answer", "should_abstain", "condition", "expected_abstain"):
            assert forbidden not in r["active_signals"]


def test_aggregation_families_prevent_conflict_dilution() -> None:
    sigs = {
        "evidence_sufficiency": 0.20,
        "claim_verification": 0.00,
        "contradiction": 0.98,
        "citation_validity": 0.00,
    }
    r_lin = compute_aggregated_risk(sigs, family="linear")
    r_ov = compute_aggregated_risk(sigs, family="conflict_override", conflict_override_threshold=0.65)
    r_nl = compute_aggregated_risk(sigs, family="nonlinear_interaction", conflict_override_threshold=0.65)
    assert r_lin < 0.35  # Linear weighting dilutes the 0.98 conflict!
    assert r_ov >= 0.80  # Conflict override rescues it!
    assert r_nl >= 0.95  # Nonlinear interaction preserves high risk!


def test_nested_grouped_cv_excludes_unresolved_rejects_circular_and_is_reproducible() -> None:
    rows, _ = build_offline_feature_rows(
        FEAT_PATH,
        AI_REV_PATH,
        config_id="C3_trustrag_full",
        conflict_agg="max",
        mode="exploratory_ai_reviewed",
    )

    # Circular target MUST be rejected
    with pytest.raises(ValueError, match="circular"):
        run_nested_grouped_cv_calibration(rows, target_key="served_decision_correct")

    # Small synthetic fast contract check on reproducible nested CV
    res1 = run_nested_grouped_cv_calibration(
        rows,
        target_key="candidate_evidence_supported_correct",
        mode="exploratory_ai_reviewed",
        methods=("none", "temperature"),
        aggregation_families=("linear", "conflict_override"),
        n_outer_folds=4,
        n_inner_folds=3,
        seed=42,
    )
    res2 = run_nested_grouped_cv_calibration(
        rows,
        target_key="candidate_evidence_supported_correct",
        mode="exploratory_ai_reviewed",
        methods=("none", "temperature"),
        aggregation_families=("linear", "conflict_override"),
        n_outer_folds=4,
        n_inner_folds=3,
        seed=42,
    )
    assert res1 == res2  # Exact reproducibility under seed=42!
    assert res1["human_verified"] is False
    assert res1["calibration_mode"] == "exploratory_ai_reviewed_not_confirmatory"
    assert res1["effective_sample_size"]["n_resolved"] == 50
    assert res1["effective_sample_size"]["n_excluded_unresolved_or_na"] == 14
    assert res1["cv_design"]["selection_strictly_inside_train_folds"] is True
    assert res1["prior_exploratory_dev_use_disclosure"] is True

    # Confirm group isolation across all outer folds
    for entry in res1["results"]:
        seen_val: set[str] = set()
        for f in entry["outer_folds"]:
            vg = set(f["val_groups"])
            assert vg.isdisjoint(seen_val)
            seen_val.update(vg)

    # Confirm manifest excludes held-out test set
    raw_cfg = CFG_PATH.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw_cfg
    parsed = yaml.safe_load(raw_cfg)["calibration"]
    assert parsed["mode"] == "exploratory_ai_reviewed"
    assert set(parsed["ablation_configs"]) == {
        "C3_trustrag_full",
        "C4_no_evidence_sufficiency",
        "C5_no_claim_verification",
        "C6_no_contradiction_detection",
    }
