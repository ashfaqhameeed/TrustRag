"""Deterministic atomic claim extraction preserving inline citation mappings (Phase 4)."""

from __future__ import annotations

import re

from trustrag.generation.generator import ABSTENTION_MARKER, extract_citations
from trustrag.schemas import Claim

_CITATION_TAG_RE = re.compile(r"\s*\[[^\[\]\s]+\]")
_ABBREV_PLACEHOLDER = "<DOT>"
_ABBREVIATIONS = ("e.g.", "i.e.", "U.S.", "U.K.", "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "No.", "vs.", "St.")
_CLAUSE_SPLIT_RE = re.compile(r";\s+|,\s+(?:and|while|whereas)\s+", re.IGNORECASE)
_VERB_HINT_RE = re.compile(
    r"\b(is|are|was|were|be|been|has|have|had|published|created|designed|located|measures|contains|stands|connects|wrote|completed|empties|states|indicates|discovered|formulated|signed|gifted|developed|causes|produces|lowers|orbits|boils|flows|uses|encodes|released|patented)\b",
    re.IGNORECASE,
)


def _protect_dots(text: str) -> str:
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", _ABBREV_PLACEHOLDER))
    # Protect decimal numbers (e.g., 1.33, 299,792.458)
    protected = re.sub(r"(\d)\.(\d)", rf"\1{_ABBREV_PLACEHOLDER}\2", protected)
    # Protect single-letter initials (e.g., J. J. Thomson)
    protected = re.sub(r"\b([A-Z])\.\s+(?=[A-Z])", rf"\1{_ABBREV_PLACEHOLDER} ", protected)
    return protected


def _restore_dots(text: str) -> str:
    return text.replace(_ABBREV_PLACEHOLDER, ".")


def _strip_citations(text: str) -> str:
    cleaned = _CITATION_TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _split_sentences(text: str) -> list[str]:
    protected = _protect_dots(text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|\n+", protected)
    return [_restore_dots(p).strip() for p in parts if p.strip()]


def _split_atomic_clauses(sentence: str) -> list[str]:
    """Split compound sentence into clauses only if each side looks like a factual claim."""
    raw_clauses = _CLAUSE_SPLIT_RE.split(sentence)
    if len(raw_clauses) == 1:
        return [sentence]
    cleaned = [c.strip(" ,;") for c in raw_clauses if c.strip(" ,;")]
    if len(cleaned) >= 2 and all(
        len(c.split()) >= 4 and (_VERB_HINT_RE.search(c) or re.search(r"\d", c))
        for c in cleaned
    ):
        return cleaned
    return [sentence]


def extract_atomic_claims(
    answer_text: str,
    *,
    split_compound_clauses: bool = True,
) -> list[Claim]:
    """Decompose a generated answer into atomic :class:`Claim` records with citations.

    Inline citations appearing inside a sentence attach to claims extracted from
    that sentence unless an atomic clause explicitly carries its own citations.
    """
    stripped = answer_text.strip()
    if not stripped:
        return []
    if stripped.upper().startswith(ABSTENTION_MARKER):
        # Do not extract answer claims from structured abstention markers
        return []

    sentences = _split_sentences(stripped)
    claims: list[Claim] = []
    claim_idx = 0

    for sent_idx, sentence in enumerate(sentences):
        sent_citations = extract_citations(sentence)
        clause_candidates = (
            _split_atomic_clauses(sentence)
            if split_compound_clauses
            else [sentence]
        )
        for clause in clause_candidates:
            clause_citations = extract_citations(clause) or sent_citations
            clean_text = _strip_citations(clause).strip()
            if not clean_text or len(clean_text) < 3:
                continue
            claims.append(
                Claim(
                    claim_id=f"cl{claim_idx:03d}",
                    text=clean_text,
                    source_sentence_index=sent_idx,
                    cited_chunk_ids=clause_citations,
                )
            )
            claim_idx += 1

    return claims
