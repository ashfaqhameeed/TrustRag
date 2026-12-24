"""Offline regression tests for Phase 5 uncertainty, calibration, CV & fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trustrag.config import load_config
from trustrag.evaluation import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_qa_metrics,
    load_benchmark_jsonl,
)
from trustrag.generation import MockLLMClient
from trustrag.pipeline import TrustRAGPipeline
from trustrag.schemas import (
    BenchmarkExample,
    BenchmarkPassage,
    Chunk,
    ResponseStatus,
    RetrievedChunk,
)
from trustrag.uncertainty import (
    ALLOWED_CALIBRATION_TARGETS,
    CompositeUncertaintyEstimator,
    DecisionPolicy,
    PlattScaler,
    TemperatureScaler,
    make_question_grouped_folds,
    require_manual_review_for_calibration,
    run_grouped_cv_calibration,
)
from trustrag.verification import (
    CitationVerifier,
    ConflictDetector,
    EvidenceSufficiencyChecker,
    MockNLIBackend,
    aggregate_directional_contradiction,
    extract_atomic_claims,
)


def _rc(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, doc_id="d", text=text, chunk_index=0),
        retriever="supplied",
        raw_score=1.0,
    )


def test_claim_extractor_attaches_trailing_multisentece_and_invalid_citations() -> None:
    # Trailing ". [c1]" previously got dropped!
    claims = extract_atomic_claims("Mount Kilimanjaro stands in Tanzania. [c1]")
    assert len(claims) == 1
    assert claims[0].cited_chunk_ids == ["c1"]
    assert "[c1]" not in claims[0].text

    # Multiple trailing tags and standalone newline citation
    c_multi = extract_atomic_claims(
        "ENIAC debuted in 1946. [c1] [c2]\nIt used vacuum tubes.\n[c3]"
    )
    assert len(c_multi) == 2
    assert c_multi[0].cited_chunk_ids == ["c1", "c2"]
    assert c_multi[1].cited_chunk_ids == ["c3"]

    # Invalid citation IDs preserved for CitationVerifier to reject; placeholders dropped
    c_inv = extract_atomic_claims("Fact one [cb]. Fact two [3] [chunk_id].")
    assert c_inv[0].cited_chunk_ids == ["cb"]
    assert c_inv[1].cited_chunk_ids == ["3"]
    cv = CitationVerifier().verify_citations(c_inv, [_rc("c1", "Fact one."), _rc("c2", "Fact two.")])
    assert len(cv) == 2
    assert all((not x.exists) and (not x.citation_correct) for x in cv)


def test_sufficiency_lightweight_normalization_and_optional_semantic_embedder() -> None:
    v1_1 = {ex.example_id: ex for ex in load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_1.jsonl")}
    checker_raw = EvidenceSufficiencyChecker(use_lightweight_normalization=False)
    checker_norm = EvidenceSufficiencyChecker(use_lightweight_normalization=True)

    # Inflectional mismatches (cyclones/cyclone, connected/connects) improve with normalization
    for eid in ("D009_complete", "D014_complete"):
        ex = v1_1[eid]
        chunks = [_rc(p.passage_id, p.text) for p in ex.supplied_passages]
        s_raw = checker_raw.check(ex.question, chunks).score
        s_norm = checker_norm.check(ex.question, chunks).score
        assert s_norm > s_raw, f"Expected normalization gain on {eid}: {s_norm} vs {s_raw}"

    # Optional injected semantic embedder computes cosine without downloads
    def fake_embed(texts):
        return [[1.0, 0.0] for _ in texts]

    checker_sem = EvidenceSufficiencyChecker(semantic_embedder=fake_embed)
    res = checker_sem.check("Question?", [_rc("c1", "Passage.")])
    assert res.semantic_similarity_score == 1.0
    assert res.scores_are_calibrated is False


def test_bidirectional_contradiction_aggregation_modes() -> None:
    assert aggregate_directional_contradiction(0.95, 0.05, "max") == pytest.approx(0.95)
    assert aggregate_directional_contradiction(0.95, 0.05, "mean") == pytest.approx(0.50)
    assert aggregate_directional_contradiction(0.95, 0.05, "min") == pytest.approx(0.05)
    with pytest.raises(ValueError, match="Unsupported"):
        aggregate_directional_contradiction(0.5, 0.5, "median")  # type: ignore[arg-type]

    # One-way contradiction: flagged under max, NOT flagged under mean or min at 0.65
    calls = {"i": 0}

    def asym_score(_p: str, _h: str) -> tuple[float, float, float]:
        calls["i"] += 1
        return (0.05, 0.05, 0.90) if calls["i"] % 2 == 1 else (0.10, 0.85, 0.05)

    chunks = [_rc("c1", "Alpha."), _rc("c2", "Beta.")]
    for mode, exp_count in (("max", 1), ("mean", 0), ("min", 0)):
        calls["i"] = 0
        det = ConflictDetector(
            MockNLIBackend(score_fn=asym_score),
            contradiction_threshold=0.65,
            aggregation=mode,
            allow_mock=True,
        )
        flagged, _max_s, all_p = det.detect_conflicts_with_all_pairs(chunks)
        assert len(flagged) == exp_count
        assert len(all_p) == 1
        assert all_p[0].score_ab == pytest.approx(0.90)
        assert all_p[0].score_ba == pytest.approx(0.05)
        assert all_p[0].aggregation_mode == mode


def test_composite_uncertainty_renormalizes_and_soft_gate_runs_downstream() -> None:
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    assert cfg.verification.evidence_sufficiency.gate_mode == "soft_signal"
    assert cfg.uncertainty.policy_mode == "uncertainty_tiered"

    # Missing example still reaches LLM & conflict detector under soft_signal (no premature masking!)
    ex = BenchmarkExample(
        example_id="SOFT_missing",
        base_question_id="SOFT",
        split="dev",
        condition="missing",
        question="In what year was ENIAC dedicated?",
        supplied_passages=[
            BenchmarkPassage(passage_id="p1", text="Cacti grow in arid desert basins."),
            BenchmarkPassage(passage_id="p2", text="Ocean tides respond to lunar gravity."),
        ],
        should_abstain=True,
    )
    llm = MockLLMClient(default_response="ENIAC was dedicated in 1946. [c1]")
    nli = MockNLIBackend()
    pipe = TrustRAGPipeline(cfg, llm, config_id="C3_trustrag_full", nli_backend=nli, allow_mock=True)
    resp = pipe.run_example(ex)
    assert len(llm.calls) == 1  # NOT short-circuited!
    assert resp.evidence_sufficiency is not None
    assert resp.uncertainty is not None
    assert resp.uncertainty.scores_are_calibrated is False
    assert sum(resp.uncertainty.active_weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert "conflict_aggregation_summary" in resp.metadata
    assert "all_conflict_pairs" in resp.metadata
    assert len(resp.metadata["all_conflict_pairs"]) == 1
    assert "score_ab" in resp.metadata["all_conflict_pairs"][0]
    assert "score_ba" in resp.metadata["all_conflict_pairs"][0]
    assert len(resp.citation_verifications) == 1  # Trailing ". [c1]" was preserved!

    # Item 2: verify uncertainty features contain zero gold answers, conditions, or should_abstain
    blob = json.dumps(
        {
            "uncertainty": resp.uncertainty.model_dump(),
            "sufficiency": resp.evidence_sufficiency.model_dump(),
        }
    )
    for forbidden in ("gold_answer", "should_abstain", "condition", "origin_condition", "is_supporting"):
        assert forbidden not in blob

    # Ablation check: C4 omits evidence_sufficiency, C5 omits claim_verification, weights renormalize
    est = CompositeUncertaintyEstimator()
    u_c4 = est.estimate(
        evidence_sufficiency=None,
        max_conflict_score=0.2,
        contradiction_detection_enabled=True,
        citation_verification_enabled=True,
        citation_verifications=resp.citation_verifications,
    )
    assert "evidence_sufficiency" not in u_c4.active_weights
    assert sum(u_c4.active_weights.values()) == pytest.approx(1.0, abs=1e-4)


def test_decision_policy_tiers() -> None:
    pol = DecisionPolicy(caution_threshold=0.35, abstain_threshold=0.55)
    est = CompositeUncertaintyEstimator()

    d_ans = pol.decide(est.estimate(max_conflict_score=0.10, contradiction_detection_enabled=True))
    assert d_ans.action == "ANSWER" and d_ans.response_status == ResponseStatus.ANSWER

    d_caut = pol.decide(est.estimate(max_conflict_score=0.40, contradiction_detection_enabled=True))
    assert d_caut.action == "ANSWER_WITH_CAUTION" and not d_caut.abstained

    d_abs = pol.decide(est.estimate(max_conflict_score=0.70, contradiction_detection_enabled=True), has_conflict=True)
    assert d_abs.action == "ABSTAIN" and d_abs.response_status == ResponseStatus.REFUSE_CONFLICTING_SOURCES


def test_manual_review_gate_and_grouped_cv_isolation() -> None:
    v1_1 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_1.jsonl")
    # Mandatory gate blocks fitting final calibrator on provisional data
    with pytest.raises(RuntimeError, match="Cannot fit final calibrator"):
        require_manual_review_for_calibration(v1_1, allow_provisional=False)

    assert require_manual_review_for_calibration(v1_1, allow_provisional=True) == "provisional_test_only_not_final"

    test_ex = load_benchmark_jsonl("data/benchmarks/test/paired_test_200.jsonl")[:4]
    with pytest.raises(ValueError, match="dev split"):
        require_manual_review_for_calibration(test_ex, allow_provisional=True)

    # Verify distinct calibration targets enforced & unknown targets rejected
    assert ALLOWED_CALIBRATION_TARGETS == {
        "evidence_supported_correct",
        "factual_correct",
        "appropriate_abstention",
    }

    # Synthetic dev records for grouped CV contract test (test-only, never reported as findings)
    synth = []
    for q in range(8):
        for cond in ("complete", "partial", "missing", "contradictory"):
            is_ok = 1 if cond == "complete" else 0
            synth.append(
                {
                    "example_id": f"S{q}_{cond}",
                    "base_question_id": f"S{q}",
                    "split": "dev",
                    "condition": cond,
                    "annotation_status": "manually_reviewed",
                    "raw_confidence": 0.85 if is_ok else 0.25,
                    "evidence_supported_correct": is_ok,
                    "factual_correct": is_ok,
                    "appropriate_abstention": 1 - is_ok,
                }
            )
    with pytest.raises(ValueError, match="target_key must be one of"):
        run_grouped_cv_calibration(synth, target_key="ambiguous_mixed")  # type: ignore[arg-type]

    folds = make_question_grouped_folds(synth, n_folds=4, seed=42)
    for f in folds:
        assert set(f.train_groups).isdisjoint(set(f.val_groups))
        assert len(f.val_indices) == 8  # 2 base questions × 4 conditions kept intact

    cv_res = run_grouped_cv_calibration(
        synth,
        target_key="evidence_supported_correct",
        n_folds=4,
        seed=42,
        methods=("none", "temperature", "platt"),
    )
    assert cv_res["target_key"] == "evidence_supported_correct"
    assert cv_res["selection_isolated_from_validation"] is True
    assert cv_res["calibrator_status"] == "final_manually_reviewed"
    assert cv_res["methods"]["temperature"]["oof_brier"] < 0.20

    # Verify calibrator classes directly
    t_cal = TemperatureScaler()
    t_cal.fit([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert 0.0 <= t_cal.predict([0.85])[0] <= 1.0
    p_cal = PlattScaler()
    p_cal.fit([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert 0.0 <= p_cal.predict([0.15])[0] <= 1.0


def test_calibration_and_selective_qa_metrics() -> None:
    assert compute_brier_score([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    assert compute_brier_score([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    ece = compute_ece([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
    assert 0.0 <= ece["ece"] <= 1.0
    curve = compute_risk_coverage_curve([0, 0, 1, 1], [0.9, 0.8, 0.3, 0.2])
    assert curve["risks"][0] == 0.0 and curve["risks"][-1] == 0.5
    aurc_good = compute_aurc([0, 0, 1, 1], [0.9, 0.8, 0.3, 0.2])
    aurc_bad = compute_aurc([0, 0, 1, 1], [0.2, 0.3, 0.8, 0.9])
    assert aurc_good < aurc_bad

    sel = compute_selective_qa_metrics(
        [
            {"abstained": False, "should_abstain": False, "status": "ANSWER", "evidence_supported_correct": True, "confidence": 0.9, "has_unsupported_claim": False},
            {"abstained": False, "should_abstain": True, "status": "ANSWER_WITH_CAUTION", "evidence_supported_correct": False, "confidence": 0.4, "has_unsupported_claim": True},
            {"abstained": True, "should_abstain": True, "status": "REFUSE_INSUFFICIENT_EVIDENCE", "evidence_supported_correct": False, "confidence": 0.2, "has_unsupported_claim": False},
            {"abstained": True, "should_abstain": False, "status": "REFUSE_INSUFFICIENT_EVIDENCE", "evidence_supported_correct": True, "confidence": 0.3, "has_unsupported_claim": False},
        ]
    )
    assert sel["coverage"] == 0.5
    assert sel["false_refusal_rate"] == 0.5
    assert sel["unsupported_answer_rate"] == 0.5
    assert sel["answer_accuracy"] == 0.5


def test_phase5_colab_notebook_dev_only_and_no_premature_calibration() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase5_Colab.ipynb")
    raw = nb_path.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw
    assert "paired_dev_64_v1_1.jsonl" in raw
    assert "phase5_dev_v1_1_features.jsonl" in raw
    assert "phase5_dev_v1_1_c1_c2.jsonl" in raw
    assert "phase5_dev_v1_1_summary.json" in raw
    data = json.loads(raw)
    assert data["nbformat"] == 4
    code_blob = "\n".join(
        "".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"
    )
    assert '"calibration_fitted": False' in code_blob
    assert "soft_signal" in code_blob
    assert '"all_conflict_pairs"' in code_blob
    assert '"claim_verifications"' in code_blob
    assert '"citation_verifications"' in code_blob
    assert '"raw_generation"' in code_blob
    assert "ablation_reuse_policy" in code_blob
