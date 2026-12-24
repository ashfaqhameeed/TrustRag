"""Pre-generation evidence sufficiency checker (Phase 4B/5 updated).

Adapts the general pre-generation sufficiency *concept* discussed in RINSE
(arXiv:2609.37469) without claiming novelty.

Phase 5 updates:
- **Lightweight linguistic normalization** (``use_lightweight_normalization=True``):
  deterministic inflection/plural normalization (e.g., ``cyclones``→``cyclone``,
  ``categories``→``category``, ``connected``→``connect``) reduces lexical
  brittleness observed in Phase 4C (``D009``, ``D011``, ``D014``) without
  downloading external NLP corpora.
- **Optional semantic similarity signal** (``semantic_embedder`` callable):
  accepts any offline or real embedder returning vectors and computes max
  cosine similarity between the question and supplied passages. Never downloads
  models unless the caller explicitly injects a loaded embedder.
- **Interrogative NLI remains isolated/disabled by default**
  (``use_nli_sufficiency=False``).

Consumes ONLY ``question`` and raw passage text (zero benchmark labels).
Output scores are **uncalibrated continuous signals**, not probabilities.
"""

from __future__ import annotations

import math
import re
import time
from typing import Callable, Sequence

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
_CATALOG_REF_RE = re.compile(r"\b(?:no\.?|iso|rfc|sts-|mil-std-)\s*\d+\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_PERSON_NAME_RE = re.compile(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b")
_NON_PERSON_LEADERS = frozenset(
    {
        "the", "this", "that", "in", "on", "at", "for", "from", "new", "old",
        "modern", "early", "late", "standard", "international", "united",
        "mount", "lake", "ocean", "sea", "river", "east", "west", "north", "south",
    }
)


def _normalize_token(tok: str) -> str:
    """Lightweight deterministic English inflection/plural normalizer (zero downloads)."""
    if len(tok) <= 3 or tok.isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in "sxzho":
        return tok[:-2]
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 4:
        base = tok[:-2]
        if base.endswith("i"):
            return base[:-1] + "y"
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ly") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def _content_tokens(text: str, *, normalize: bool = True) -> set[str]:
    raw = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]
    if normalize:
        return {_normalize_token(t) for t in raw}
    return set(raw)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _has_plausible_person_name(text: str) -> bool:
    """Return True if text contains a two-word capitalized span unlikely to be a title/place."""
    for match in _PERSON_NAME_RE.finditer(text):
        first, second = match.group(1), match.group(2)
        if first.lower() in _NON_PERSON_LEADERS or second.lower() in _NON_PERSON_LEADERS:
            continue
        prefix = text[max(0, match.start() - 4) : match.start()].lower()
        if prefix.endswith("the "):
            continue
        return True
    return False


def _has_non_catalog_number(text: str) -> bool:
    """Return True if text contains a numeric value not part of a catalog/standard identifier."""
    scrubbed = _CATALOG_REF_RE.sub(" ", text)
    return bool(_NUM_RE.search(scrubbed))


def _answer_span_heuristic(
    question: str,
    combined_text: str,
    *,
    normalize_tokens: bool = True,
) -> float:
    """Tightened type-aware heuristic checking whether passages appear to carry an answer span."""
    if not combined_text.strip():
        return 0.0
    q_low = question.lower().strip()
    if "what year" in q_low or q_low.startswith("when "):
        return 1.0 if _YEAR_RE.search(combined_text) else 0.0
    if (
        q_low.startswith("how many")
        or "number of" in q_low
        or "approximate" in q_low
        or "bit length" in q_low
        or "degrees" in q_low
        or "atomic number" in q_low
        or "port number" in q_low
    ):
        return 1.0 if _has_non_catalog_number(combined_text) else 0.0
    if q_low.startswith("who "):
        return 1.0 if _has_plausible_person_name(combined_text) else 0.0
    q_toks = _content_tokens(question, normalize=normalize_tokens)
    p_toks = _content_tokens(combined_text, normalize=normalize_tokens)
    if not q_toks:
        return 0.5
    return round(len(q_toks & p_toks) / len(q_toks), 4)


def _question_to_hypothesis(question: str) -> str:
    cleaned = question.strip().rstrip("?")
    return f"This passage directly answers the question: {cleaned}."


class EvidenceSufficiencyChecker:
    """Computes continuous pre-generation sufficiency strictly from raw question and passage texts."""

    def __init__(
        self,
        *,
        nli_backend: NLIBackend | None = None,
        semantic_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
        sufficiency_threshold: float = 0.50,
        check_question_coverage: bool = True,
        check_answer_span_signal: bool = True,
        use_nli_sufficiency: bool = False,
        use_lightweight_normalization: bool = True,
        allow_mock: bool = False,
    ) -> None:
        if use_nli_sufficiency and nli_backend is not None:
            assert_no_mock_nli_for_experiment(nli_backend, allow_mock=allow_mock)
        self.nli_backend = nli_backend
        self.semantic_embedder = semantic_embedder
        self.sufficiency_threshold = sufficiency_threshold
        self.check_question_coverage = check_question_coverage
        self.check_answer_span_signal = check_answer_span_signal
        self.use_nli_sufficiency = use_nli_sufficiency
        self.use_lightweight_normalization = use_lightweight_normalization

    def check(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> EvidenceSufficiencyResult:
        """Assess whether supplied/retrieved passages appear sufficient before generation."""
        t0 = time.perf_counter()
        sanitized = sanitize_chunks_for_model(chunks)
        nli_active = bool(self.use_nli_sufficiency and self.nli_backend is not None)
        sem_active = self.semantic_embedder is not None
        if not sanitized:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return EvidenceSufficiencyResult(
                score=0.0,
                is_sufficient=False,
                question_coverage_score=0.0 if self.check_question_coverage else None,
                answer_span_score=0.0 if self.check_answer_span_signal else None,
                nli_sufficiency_score=0.0 if nli_active else None,
                semantic_similarity_score=0.0 if sem_active else None,
                scores_are_calibrated=False,
                explanation="No evidence passages were supplied.",
                latency_ms=round(elapsed, 3),
            )

        combined_text = "\n".join(text for _, text in sanitized)
        components: dict[str, float] = {}
        weights: dict[str, float] = {}

        cov_score: float | None = None
        if self.check_question_coverage:
            q_toks = _content_tokens(question, normalize=self.use_lightweight_normalization)
            p_toks = _content_tokens(combined_text, normalize=self.use_lightweight_normalization)
            cov_score = round(len(q_toks & p_toks) / len(q_toks), 4) if q_toks else 0.5
            components["coverage"] = cov_score
            weights["coverage"] = 0.35 if sem_active else (0.40 if nli_active else 0.55)

        span_score: float | None = None
        if self.check_answer_span_signal:
            span_score = _answer_span_heuristic(
                question,
                combined_text,
                normalize_tokens=self.use_lightweight_normalization,
            )
            components["answer_span"] = span_score
            weights["answer_span"] = 0.25 if sem_active else (0.30 if nli_active else 0.45)

        sem_score: float | None = None
        if sem_active and self.semantic_embedder is not None:
            vecs = self.semantic_embedder([question, *[t for _, t in sanitized]])
            q_vec = vecs[0]
            p_vecs = vecs[1:]
            sem_score = round(max((_cosine_similarity(q_vec, pv) for pv in p_vecs), default=0.0), 4)
            components["semantic_similarity"] = sem_score
            weights["semantic_similarity"] = 0.40

        nli_score: float | None = None
        if nli_active and self.nli_backend is not None:
            hypothesis = _question_to_hypothesis(question)
            pairs = [(text, hypothesis) for _, text in sanitized]
            scored = self.nli_backend.score_pairs(pairs)
            nli_score = round(max((s.entailment for s in scored), default=0.0), 4)
            components["nli_sufficiency"] = nli_score
            weights["nli_sufficiency"] = 0.30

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
        norm_note = "norm=ON" if self.use_lightweight_normalization else "norm=OFF"
        nli_note = "interrogative_nli=ON" if nli_active else "interrogative_nli=OFF"
        explanation = (
            f"Raw heuristic sufficiency={composite:.3f} ({verdict}, threshold={self.sufficiency_threshold:.2f}, {norm_note}, {nli_note}); "
            f"signals: {', '.join(parts) if parts else 'none'}. Scores are uncalibrated."
        )
        return EvidenceSufficiencyResult(
            score=composite,
            is_sufficient=is_sufficient,
            question_coverage_score=cov_score,
            answer_span_score=span_score,
            nli_sufficiency_score=nli_score,
            semantic_similarity_score=sem_score,
            scores_are_calibrated=False,
            explanation=explanation,
            latency_ms=round(elapsed, 3),
        )
