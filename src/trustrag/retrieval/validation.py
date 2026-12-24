"""Fail-fast integrity helpers shared across dense, sparse, hybrid, and reranking modules."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from trustrag.schemas import Chunk, RetrievedChunk


def assert_unique_chunk_ids(chunks: Sequence[Chunk], *, context: str = "retrieval") -> None:
    """Raise ``ValueError`` if ``chunks`` contains duplicate ``chunk_id`` values."""
    counts = Counter(c.chunk_id for c in chunks)
    dups = sorted(cid for cid, cnt in counts.items() if cnt > 1)
    if dups:
        sample = ", ".join(dups[:8])
        raise ValueError(
            f"[{context}] Duplicate chunk_id(s) detected ({len(dups)} duplicated): {sample}"
        )


def assert_unique_retrieved_chunk_ids(
    hits: Sequence[RetrievedChunk],
    *,
    context: str = "retrieval",
) -> None:
    """Raise ``ValueError`` if ``hits`` contains duplicate ``chunk.chunk_id`` values."""
    counts = Counter(h.chunk.chunk_id for h in hits)
    dups = sorted(cid for cid, cnt in counts.items() if cnt > 1)
    if dups:
        sample = ", ".join(dups[:8])
        raise ValueError(
            f"[{context}] Duplicate retrieved chunk_id(s) detected ({len(dups)} duplicated): {sample}"
        )
