"""Offline unit tests for Phase 4 verification modules (zero model downloads)."""

from __future__ import annotations

import pytest

from trustrag.schemas import Chunk, ClaimStatus, RetrievedChunk
from trustrag.verification import (
    CitationVerifier,
    ConflictDetector,
    EvidenceSufficiencyChecker,
    EvidenceVerifier,
    HuggingFaceNLIBackend,
    MockNLIBackend,
    assert_no_mock_nli_for_experiment,
    extract_atomic_claims,
    sanitize_chunks_for_model,
)
from trustrag.verification.nli_backend import _resolve_nli_label_indices


def _rc(cid: str, text: str, **meta) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, doc_id="d", text=text, chunk_index=0, metadata=meta),
        retriever="supplied",
        raw_score=1.0,
    )


def test_sanitize_chunks_strips_all_metadata_and_mock_nli_guard() -> None:
    chunks = [
        _rc("p1", "Ada was published in 1980.", is_supporting=True, origin_condition="complete", gold_answer="1980")
    ]
    sanitized = sanitize_chunks_for_model(chunks)
    assert sanitized == [("p1", "Ada was published in 1980.")]

    mock = MockNLIBackend()
    with pytest.raises(RuntimeError, match="strictly restricted to offline software tests"):
        assert_no_mock_nli_for_experiment(mock, allow_mock=False)
    assert_no_mock_nli_for_experiment(mock, allow_mock=True)


def test_nli_label_index_resolution_handles_different_model_orders() -> None:
    deberta_order = {0: "contradiction", 1: "entailment", 2: "neutral"}
    assert _resolve_nli_label_indices(deberta_order) == {
        "contradiction": 0,
        "entailment": 1,
        "neutral": 2,
    }
    mnli_order = {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
    assert _resolve_nli_label_indices(mnli_order) == {
        "entailment": 0,
        "neutral": 1,
        "contradiction": 2,
    }
    with pytest.raises(ValueError, match="Could not resolve"):
        _resolve_nli_label_indices({0: "LABEL_0", 1: "LABEL_1"})

    # Verify HF backend does not load weights on init
    hf = HuggingFaceNLIBackend()
    assert hf._model is None
    assert hf.is_mock is False


def test_evidence_sufficiency_checker_complete_vs_missing_vs_empty() -> None:
    mock = MockNLIBackend()
    checker = EvidenceSufficiencyChecker(
        nli_backend=mock,
        sufficiency_threshold=0.50,
        allow_mock=True,
    )
    q = "In what year was ENIAC publicly dedicated?"

    empty = checker.check(q, [])
    assert empty.is_sufficient is False
    assert empty.score == 0.0
    assert empty.scores_are_calibrated is False

    complete = checker.check(
        q,
        [_rc("p1", "ENIAC was publicly dedicated in 1946 at the University of Pennsylvania.")],
    )
    assert complete.is_sufficient is True
    assert complete.scores_are_calibrated is False
    assert complete.answer_span_score == 1.0

    missing = checker.check(
        q,
        [_rc("p1", "Bananas grow well across humid tropical agricultural regions.")],
    )
    assert missing.is_sufficient is False
    assert missing.score < 0.50


def test_atomic_claim_extractor_protects_decimals_abbrevs_and_keeps_citations() -> None:
    text = (
        "Pure water has a refractive index of 1.33 near room temperature [p1]. "
        "J. J. Thomson studied cathode rays in 1897, and E.g. Dr. Smith verified it [p2]; "
        "the experiment measured charge-to-mass ratio accurately [p3]."
    )
    claims = extract_atomic_claims(text)
    assert len(claims) >= 3
    assert "1.33" in claims[0].text
    assert claims[0].cited_chunk_ids == ["p1"]
    assert any("Thomson" in c.text for c in claims)
    assert any(c.cited_chunk_ids == ["p3"] for c in claims)

    # Abstention outputs produce zero answer claims
    assert extract_atomic_claims("INSUFFICIENT_EVIDENCE: Missing date [p1].") == []


def test_evidence_verifier_distinguishes_evidence_support_from_factual_truth() -> None:
    mock = MockNLIBackend()
    verifier = EvidenceVerifier(
        mock,
        entailment_threshold=0.60,
        contradiction_threshold=0.65,
        allow_mock=True,
    )
    # Factually false passage (1985), yet it directly entails the claim "published in 1985"!
    false_passage = [_rc("p_wrong", "The Ada standard MIL-STD-1815 was published in 1985.")]
    claims = extract_atomic_claims(
        "The Ada standard MIL-STD-1815 was published in 1985 [p_wrong]. "
        "The Ada standard MIL-STD-1815 was published in 1980 [p_wrong]. "
        "Mars has seventeen blue rings orbiting its equator."
    )
    verdicts = verifier.verify_claims(claims, false_passage)
    assert verdicts[0].status == ClaimStatus.SUPPORTED  # Entailed by supplied passage!
    assert verdicts[0].hallucination_risk_label == "LOW_EVIDENCE_RISK"
    assert verdicts[0].scores_are_calibrated is False
    assert "not guaranteed real-world truth" in verdicts[0].explanation

    assert verdicts[1].status == ClaimStatus.CONTRADICTED
    assert verdicts[1].hallucination_risk_label == "CONTRADICTED_BY_EVIDENCE"
    assert verdicts[1].unsupported_flag is True

    assert verdicts[2].status == ClaimStatus.UNSUPPORTED
    assert verdicts[2].hallucination_risk_label == "UNSUPPORTED_CLAIM"
    assert verdicts[2].unsupported_flag is True


def test_conflict_detector_symmetric_and_citation_verifier() -> None:
    mock = MockNLIBackend()
    detector = ConflictDetector(mock, contradiction_threshold=0.65, allow_mock=True)
    chunks = [
        _rc("p1", "ENIAC was formally dedicated in 1946 at Pennsylvania."),
        _rc("p2", "ENIAC was formally dedicated in 1951 at Pennsylvania."),
        _rc("p3", "Tropical orchids prefer warm humid greenhouses."),
    ]
    conflicts, max_score = detector.detect_conflicts(chunks)
    assert len(conflicts) == 1
    assert {conflicts[0].chunk_a_id, conflicts[0].chunk_b_id} == {"p1", "p2"}
    assert conflicts[0].scores_are_calibrated is False
    assert max_score >= 0.65

    # Citation verification: valid & supporting, mis-cited, and nonexistent ID
    cite_verifier = CitationVerifier(
        nli_backend=mock,
        entailment_threshold=0.60,
        allow_mock=True,
    )
    claims = extract_atomic_claims(
        "ENIAC was formally dedicated in 1946 at Pennsylvania [p1]. "
        "ENIAC was formally dedicated in 1946 at Pennsylvania [p3]. "
        "ENIAC was formally dedicated in 1946 at Pennsylvania [p999]."
    )
    c_res = cite_verifier.verify_citations(claims, chunks)
    assert len(c_res) == 3
    assert c_res[0].exists is True and c_res[0].is_supported_by_cited is True and c_res[0].citation_correct is True
    assert c_res[1].exists is True and c_res[1].is_supported_by_cited is False and c_res[1].citation_correct is False
    assert c_res[2].exists is False and c_res[2].citation_correct is False

    # No-NLI mode checks existence & lexical relevance only
    lex_only = CitationVerifier(nli_backend=None, relevance_threshold=0.30)
    lex_res = lex_only.verify_citations(claims[:1], chunks)
    assert lex_res[0].nli_entailment_score is None
    assert lex_res[0].exists is True


def test_evidence_verifier_flags_simultaneous_support_and_contradiction() -> None:
    """Regression: strong entailment (0.90) must NOT mask strong contradiction (0.85)."""

    def asymmetric_score(premise: str, _hyp: str) -> tuple[float, float, float]:
        if "1980" in premise:
            return (0.90, 0.05, 0.05)  # Entails claim MORE strongly than contradiction!
        return (0.05, 0.10, 0.85)  # Contradicts claim above threshold 0.65

    mock = MockNLIBackend(score_fn=asymmetric_score)
    verifier = EvidenceVerifier(
        mock,
        entailment_threshold=0.60,
        contradiction_threshold=0.65,
        allow_mock=True,
    )
    chunks = [
        _rc("c1", "The standard was published in 1980."),
        _rc("c2", "The standard was published in 1985."),
    ]
    claims = extract_atomic_claims("The standard was published in 1980 [c1].")
    verdicts = verifier.verify_claims(claims, chunks)
    v = verdicts[0]
    assert v.is_conflicted is True
    assert v.hallucination_risk_label == "CONFLICTING_EVIDENCE"
    assert v.status == ClaimStatus.CONTRADICTED
    assert v.unsupported_flag is True
    assert v.supporting_chunk_ids == ["c1"]
    assert v.contradicting_chunk_ids == ["c2"]
    assert "simultaneously supported" in v.explanation
