"""Pre-generation evidence sufficiency checker (Phase 4).

Adapts the general pre-generation sufficiency *concept* discussed in RINSE
(arXiv:2609.37469) without claiming novelty: combines question content coverage,
heuristic answer-span presence, and optional raw NLI premise-question scoring.

Consumes ONLY ``question`` and raw passage text (zero benchmark labels).
Output scores are **uncalibrated heuristic/raw signals**, not probabilities.

Known Limitation — NLI with Interrogative Questions:
    ``_question_to_hypothesis`` wraps an interrogative question inside a
    declarative template (``"This passage directly answers the question: ..."``)
    because MNLI/FEVER/ANLI-trained NLI encoders expect declarative
    ``(premise, hypothesis)`` entailment pairs rather than questions. This
    meta-entailment formulation is out-of-distribution relative to standard NLI
    training data and can yield noisy or poorly separated scores—especially on
    ``partial`` evidence—requiring empirical validation on the dev set.
"""

from __future__ import annotations

import re
import time
from typing import Sequence

from trustrag.schemas import EvidenceSufficiencyResult, RetrievedChunk
from trustrag.verification.nli_backend import (
    NLIBackend,
    assert_no_mock_nli_for_experiment,
    sanitize_chunks_for_model,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "is", "it", "its",
    "many", "of", "on", "or", "that", "the", "to", "was", "were", "what",
    "when", "where", "which", "who", "whose", "with", "year",
}
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _answer_span_heuristic(question: str, combined_text: str) -> float:
    """Lightweight type-aware signal checking whether passages appear to carry an answer span."""
    if not combined_text.strip():
        return 0.0
    q_low = question.lower().strip()
    if "what year" in q_low or q_low.startswith("when "):
        return 1.0 if _YEAR_RE.search(combined_text) else 0.0
    if q_low.startswith("how many") or "number of" in q_low or "approximate" in q_low or "bit length" in q_low or "degrees" in q_low or "atomic number" in q_low or "port number" in q_low:
        return 1.0 if _NUM_RE.search(combined_text) else 0.0
    if q_low.startswith("who "):
        return 1.0 if _PROPER_NOUN_RE.search(combined_text) else 0.25
    q_toks = _content_tokens(question)
    p_toks = _content_tokens(combined_text)
    if not q_toks:
        return 0.5
    return round(len(q_toks & p_toks) / len(q_toks), 4)


def _question_to_hypothesis(question: str) -> str:
    cleaned = question.strip().rstrip("?")
    return f"This passage directly answers the question: {cleaned}."


class EvidenceSufficiencyChecker:
    """Computes pre-generation sufficiency strictly from raw question and passage texts."""

    def __init__(
        self,
        *,
        nli_backend: NLIBackend | None = None,
        sufficiency_threshold: float = 0.50,
        check_question_coverage: bool = True,
        check_answer_span_signal: bool = True,
        allow_mock: bool = False,
    ) -> None:
        if nli_backend is not None:
            assert_no_mock_nli_for_experiment(nli_backend, allow_mock=allow_mock)
        self.nli_backend = nli_backend
        self.sufficiency_threshold = sufficiency_threshold
        self.check_question_coverage = check_question_coverage
        self.check_answer_span_signal = check_answer_span_signal

    def check(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> EvidenceSufficiencyResult:
        """Assess whether supplied/retrieved passages appear sufficient before generation."""
        t0 = time.perf_counter()
        sanitized = sanitize_chunks_for_model(chunks)
        if not sanitized:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return EvidenceSufficiencyResult(
                score=0.0,
                is_sufficient=False,
                question_coverage_score=0.0 if self.check_question_coverage else None,
                answer_span_score=0.0 if self.check_answer_span_signal else None,
                nli_sufficiency_score=0.0 if self.nli_backend is not None else None,
                scores_are_calibrated=False,
                explanation="No evidence passages were supplied.",
                latency_ms=round(elapsed, 3),
            )

        combined_text = "\n".join(text for _, text in sanitized)
        components: dict[str, float] = {}
        weights: dict[str, float] = {}

        cov_score: float | None = None
        if self.check_question_coverage:
            q_toks = _content_tokens(question)
            p_toks = _content_tokens(combined_text)
            cov_score = round(len(q_toks & p_toks) / len(q_toks), 4) if q_toks else 0.5
            components["coverage"] = cov_score
            weights["coverage"] = 0.4

        span_score: float | None = None
        if self.check_answer_span_signal:
            span_score = _answer_span_heuristic(question, combined_text)
            components["answer_span"] = span_score
            weights["answer_span"] = 0.3

        nli_score: float | None = None
        if self.nli_backend is not None:
            hypothesis = _question_to_hypothesis(question)
            pairs = [(text, hypothesis) for _, text in sanitized]
            scored = self.nli_backend.score_pairs(pairs)
            nli_score = round(max((s.entailment for s in scored), default=0.0), 4)
            components["nli_sufficiency"] = nli_score
            weights["nli_sufficiency"] = 0.3

        total_w = sum(weights.values())
        composite = (
            sum(components[k] * weights[k] for k in components) / total_w
            if total_w > 0
            else 0.0
        )
        composite = round(composite, 4)
        is_sufficient = composite >= self.sufficiency_threshold
        elapsed = (time.perf_counter() - t0) * 1000.0

        parts = [f"{k}={v:.3f}" for k, v in components.items()]
        verdict = "sufficient" if is_sufficient else "insufficient"
        explanation = (
            f"Raw heuristic sufficiency={composite:.3f} ({verdict}, threshold={self.sufficiency_threshold:.2f}); "
            f"signals: {', '.join(parts) if parts else 'none'}. Scores are uncalibrated."
        )
        return EvidenceSufficiencyResult(
            score=composite,
            is_sufficient=is_sufficient,
            question_coverage_score=cov_score,
            answer_span_score=span_score,
            nli_sufficiency_score=nli_score,
            scores_are_calibrated=False,
            explanation=explanation,
            latency_ms=round(elapsed, 3),
        )
