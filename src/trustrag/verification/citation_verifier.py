"""Citation existence, lexical relevance, and claim-support verification (Phase 4)."""

from __future__ import annotations

import re
from typing import Sequence

from trustrag.schemas import CitationVerification, Claim, RetrievedChunk
from trustrag.verification.nli_backend import (
    NLIBackend,
    assert_no_mock_nli_for_experiment,
    sanitize_chunks_for_model,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "with",
}


def _lexical_relevance(claim_text: str, chunk_text: str) -> float:
    c_toks = {t for t in _TOKEN_RE.findall(claim_text.lower()) if t not in _STOPWORDS and len(t) > 1}
    p_toks = {t for t in _TOKEN_RE.findall(chunk_text.lower()) if t not in _STOPWORDS and len(t) > 1}
    if not c_toks:
        return 0.0
    return round(len(c_toks & p_toks) / len(c_toks), 4)


class CitationVerifier:
    """Validates inline citations for existence, topical relevance, and NLI entailment."""

    def __init__(
        self,
        *,
        nli_backend: NLIBackend | None = None,
        entailment_threshold: float = 0.60,
        relevance_threshold: float = 0.30,
        allow_mock: bool = False,
    ) -> None:
        if nli_backend is not None:
            assert_no_mock_nli_for_experiment(nli_backend, allow_mock=allow_mock)
        self.nli_backend = nli_backend
        self.entailment_threshold = entailment_threshold
        self.relevance_threshold = relevance_threshold

    def verify_citations(
        self,
        claims: Sequence[Claim],
        chunks: Sequence[RetrievedChunk],
    ) -> list[CitationVerification]:
        """Verify every citation attached to each extracted :class:`Claim`."""
        chunk_map = dict(sanitize_chunks_for_model(chunks))
        pending_nli_indices: list[int] = []
        pending_pairs: list[tuple[str, str]] = []
        records: list[CitationVerification] = []

        for claim in claims:
            for cid in claim.cited_chunk_ids:
                exists = cid in chunk_map
                if not exists:
                    records.append(
                        CitationVerification(
                            claim_id=claim.claim_id,
                            cited_chunk_id=cid,
                            exists=False,
                            lexical_relevance=0.0,
                            nli_entailment_score=None,
                            is_supported_by_cited=False,
                            citation_correct=False,
                            scores_are_calibrated=False,
                            explanation=f"Invalid citation [{cid}]: ID not present in supplied evidence.",
                        )
                    )
                    continue

                chunk_text = chunk_map[cid]
                rel_score = _lexical_relevance(claim.text, chunk_text)
                rec = CitationVerification(
                    claim_id=claim.claim_id,
                    cited_chunk_id=cid,
                    exists=True,
                    lexical_relevance=rel_score,
                    nli_entailment_score=None,
                    is_supported_by_cited=None,
                    citation_correct=(rel_score >= self.relevance_threshold),
                    scores_are_calibrated=False,
                    explanation=(
                        f"Citation [{cid}] exists (lexical_relevance={rel_score:.3f}, "
                        f"threshold={self.relevance_threshold:.2f})."
                    ),
                )
                if self.nli_backend is not None:
                    pending_nli_indices.append(len(records))
                    pending_pairs.append((chunk_text, claim.text))
                records.append(rec)

        if pending_pairs and self.nli_backend is not None:
            scores = self.nli_backend.score_pairs(pending_pairs)
            for rec_idx, sc in zip(pending_nli_indices, scores):
                rec = records[rec_idx]
                ent = round(sc.entailment, 4)
                supported = ent >= self.entailment_threshold
                rec.nli_entailment_score = ent
                rec.is_supported_by_cited = supported
                rec.citation_correct = rec.exists and supported
                verdict = "entails" if supported else "does not entail"
                rec.explanation = (
                    f"Citation [{rec.cited_chunk_id}] exists (lexical_relevance={rec.lexical_relevance:.3f}) "
                    f"and {verdict} claim (raw NLI entailment={ent:.3f}, "
                    f"threshold={self.entailment_threshold:.2f}). Uncalibrated score."
                )

        return records
