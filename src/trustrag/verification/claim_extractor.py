"""Deterministic atomic claim extraction preserving inline citation mappings (Phase 4/5).

Phase 5 fix:
- Trailing citations after terminal punctuation (e.g., ``"Fact. [c1]"`` or
  ``"Fact. [c1] [c2]"``) now stay attached to the sentence preceding them instead
  of being stranded and dropped before ``CitationVerifier``.
- Standalone citation-only lines/fragments (e.g., ``"Fact.\n[c1]"``) attach
  back to the immediately preceding sentence when present.
- Invalid citation IDs (e.g., ``[cb]``, ``[3]``, ``[c9]``) are preserved on
  ``claim.cited_chunk_ids`` so ``CitationVerifier`` can explicitly flag them as
  ``exists=False, citation_correct=False``; literal placeholders (``[chunk_id]``)
  remain rejected by :func:`extract_citations`.
"""

from __future__ import annotations

import re

from trustrag.generation.generator import ABSTENTION_MARKER, extract_citations
from trustrag.schemas import Claim

_CITATION_TAG_RE = re.compile(r"\s*\[[^\[\]\s]+\]")
_ABBREV_PLACEHOLDER = "<DOT>"
_ABBREVIATIONS = (
    "e.g.", "i.e.", "U.S.", "U.K.", "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "No.", "vs.", "St.",
)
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


def _is_citation_only(text: str) -> bool:
    """Return True if ``text`` contains bracketed tags and no substantive words."""
    return bool(_CITATION_TAG_RE.search(text)) and not _strip_citations(text).strip(" .;,:")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences while keeping trailing and standalone ``[tag]`` citations attached."""
    protected = _protect_dots(text.strip())
    # Split on sentence-ending punctuation followed by a new sentence starting with
    # uppercase letter or digit — NOT '[' so trailing ". [c1]" stays attached!
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", protected)
    merged: list[str] = []
    for raw in raw_parts:
        part = _restore_dots(raw).strip()
        if not part:
            continue
        # Attach standalone citation-only lines/fragments to the preceding sentence
        if _is_citation_only(part) and merged:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _split_atomic_clauses(sentence: str) -> list[str]:
    """Split compound sentence into clauses only if each side looks like a factual claim."""
    raw_clauses = _CLAUSE_SPLIT_RE.split(sentence)
    if len(raw_clauses) == 1:
        return [sentence]
    cleaned = [c.strip(" ,;") for c in raw_clauses if c.strip(" ,;")]
    if len(cleaned) >= 2 and all(
        len(_strip_citations(c).split()) >= 4
        and (_VERB_HINT_RE.search(c) or re.search(r"\d", c))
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

    Inline citations appearing inside or immediately after a sentence attach to
    all claims extracted from that sentence unless a clause explicitly carries
    its own inline citation tags. Invalid citation IDs (e.g., ``[cb]``, ``[3]``)
    are retained so ``CitationVerifier`` marks them invalid; literal placeholders
    (e.g., ``[chunk_id]``) are dropped by :func:`extract_citations`.
    """
    stripped = answer_text.strip()
    if not stripped:
        return []
    if stripped.upper().startswith(ABSTENTION_MARKER):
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
            clause_citations = extract_citations(clause) or list(sent_citations)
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

    # Fallback: if a sentence carried a trailing multi-sentence citation block not yet
    # attached to any clause (e.g., leading citation-only line), propagate safely.
    if not claims and _is_citation_only(stripped):
        return []

    # Attach citations from any trailing standalone sentence that produced no claim
    # (already handled in _split_sentences, kept strictly clean).
    return claims
