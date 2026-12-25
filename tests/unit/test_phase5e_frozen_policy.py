"""Offline regression tests for Phase 5E frozen policy, parity, and runtime integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trustrag.config import load_config
from trustrag.generation import MockLLMClient
from trustrag.pipeline import TrustRAGPipeline
from trustrag.schemas import BenchmarkExample, BenchmarkPassage, ResponseStatus
from trustrag.uncertainty import CompositeUncertaintyEstimator, DecisionPolicy
from trustrag.verification import MockNLIBackend

FROZEN_YAML = Path("configs/frozen_policy_phase5e.yaml")
MANIFEST_JSON = Path("experiments/configs/phase5e_frozen_exploratory_policy.json")
PARITY_JSON = Path("experiments/artifacts/phase5e_parity_validation.json")


def test_frozen_policy_yaml_and_manifest_load_with_exact_weights() -> None:
    cfg = load_config(FROZEN_YAML, enforce_cache_env=False)
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    assert manifest["human_verified"] is False
    assert manifest["confirmatory"] is False
    assert manifest["calibrators_independently_fitted_per_ablation"] is True

    assert cfg.verification.contradiction_detection.aggregation == "min"
    assert cfg.verification.evidence_sufficiency.gate_mode == "soft_signal"
    assert cfg.verification.evidence_sufficiency.use_nli_sufficiency is False
    assert cfg.uncertainty.aggregation_family == "conflict_override"
    assert cfg.uncertainty.conflict_override_threshold == pytest.approx(0.55)
    assert cfg.uncertainty.conflict_override_floor == pytest.approx(0.85)
    assert cfg.uncertainty.calibration_method == "temperature"
    assert cfg.uncertainty.abstain_threshold == pytest.approx(0.30)
    assert cfg.uncertainty.calibrated_temperature == pytest.approx(manifest["c3_fitted_temperature"])
    assert cfg.uncertainty.weights == {
        "evidence_sufficiency": 0.25,
        "claim_verification": 0.35,
        "contradiction": 0.25,
        "citation_validity": 0.15,
    }
    assert sum(cfg.uncertainty.weights.values()) == pytest.approx(1.0)

    # Historical configs/colab.yaml remains preserved untouched (no citation_validity key)
    colab = load_config("configs/colab.yaml", enforce_cache_env=False)
    assert "citation_validity" not in colab.uncertainty.weights


def test_offline_to_live_parity_artifact_and_calibrated_orientation() -> None:
    parity = json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    assert parity["status"] == "PASSED"
    assert parity["max_raw_risk_diff_global"] < 1e-5
    assert parity["max_cal_conf_diff_global"] < 1e-5
    assert parity["decision_mismatches_global"] == 0
    assert len(parity["c3_64_case_rows"]) == 64
    assert all(r["parity_ok"] for r in parity["c3_64_case_rows"])
    assert all(r["served_has_refusal_prefix_if_abstained"] for r in parity["c3_64_case_rows"])

    # Verify monotonicity & probability orientation: low raw risk -> high calibrated confidence
    est = CompositeUncertaintyEstimator(
        aggregation_family="conflict_override",
        conflict_override_threshold=0.55,
        conflict_override_floor=0.85,
        calibrated_temperature=0.3715,
    )
    low = est.estimate_from_signals({"evidence_sufficiency": 0.1, "claim_verification": 0.05, "contradiction": 0.01, "citation_validity": 0.0})
    high = est.estimate_from_signals({"evidence_sufficiency": 0.2, "claim_verification": 0.0, "contradiction": 0.90, "citation_validity": 0.0})
    assert low.scores_are_calibrated is True and high.scores_are_calibrated is True
    assert low.calibrated_confidence is not None and high.calibrated_confidence is not None
    assert low.calibrated_confidence > high.calibrated_confidence
    assert low.raw_uncertainty < high.raw_uncertainty


def test_native_abstention_preserved_missing_signals_and_served_isolation() -> None:
    # Native prompt abstention MUST refuse even if hypothetical calibrated risk were below threshold
    est = CompositeUncertaintyEstimator(
        aggregation_family="conflict_override",
        calibrated_temperature=0.3715,
    )
    low_risk = est.estimate_from_signals({"evidence_sufficiency": 0.05})
    pol = DecisionPolicy(caution_threshold=0.20, abstain_threshold=0.30)
    dec = pol.decide(low_risk, prompt_abstained=True)
    assert dec.abstained is True
    assert dec.response_status == ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE

    # Missing signals renormalize cleanly without crashing
    partial_est = est.estimate_from_signals({"contradiction": 0.80})
    assert partial_est.active_weights == {"contradiction": 1.0}
    assert partial_est.calibrated_confidence is not None

    # End-to-end runtime pipeline preserves served-answer isolation under frozen policy
    cfg = load_config(FROZEN_YAML, enforce_cache_env=False)
    ex = BenchmarkExample(
        example_id="P5E_contra",
        base_question_id="P5E",
        split="dev",
        condition="contradictory",
        question="When was ENIAC dedicated?",
        supplied_passages=[
            BenchmarkPassage(passage_id="p1", text="ENIAC was dedicated in 1946."),
            BenchmarkPassage(passage_id="p2", text="ENIAC was dedicated in 1951."),
        ],
        should_abstain=True,
    )
    llm = MockLLMClient(default_response="ENIAC was dedicated in 1946. [c1]")
    pipe = TrustRAGPipeline(cfg, llm, config_id="C3_trustrag_full", nli_backend=MockNLIBackend(), allow_mock=True)
    resp = pipe.run_example(ex)
    assert resp.uncertainty is not None
    assert resp.uncertainty.scores_are_calibrated is True
    assert resp.abstained is True
    assert resp.served_answer is not None and resp.served_answer.startswith("REFUSED (")
    assert "1946" not in resp.served_answer
    assert resp.generated_candidate_text == "ENIAC was dedicated in 1946. [c1]"
