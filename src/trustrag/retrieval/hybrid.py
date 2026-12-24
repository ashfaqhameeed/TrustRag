"""Hybrid dense + sparse retrieval using Reciprocal Rank Fusion (RRF) or weighted fusion."""

from __future__ import annotations

import time
from typing import Literal, Sequence

from trustrag.retrieval.dense import DenseRetriever
from trustrag.retrieval.sparse import BM25Retriever
from trustrag.retrieval.validation import (
    assert_unique_chunk_ids,
    assert_unique_retrieved_chunk_ids,
)
from trustrag.schemas import Chunk, RetrievedChunk


def _minmax_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: 1.0 if v > 0 else 0.0 for k, v in scores.items()}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    """Combines :class:`DenseRetriever` and :class:`BM25Retriever` via RRF or weighted fusion.

    Preserves original ``dense_score``, ``dense_rank``, ``sparse_score``,
    ``sparse_rank``, ``fused_score``, final ``rank``, and source provenance.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        *,
        fusion_method: Literal["rrf", "weighted"] = "rrf",
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        if fusion_method not in {"rrf", "weighted"}:
            raise ValueError(f"Unsupported fusion_method: {fusion_method!r}")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.fusion_method = fusion_method
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def build_index(self, chunks: Sequence[Chunk]) -> None:
        """Build both dense and sparse indices over the identical chunk sequence."""
        assert_unique_chunk_ids(chunks, context="HybridRetriever.build_index")
        self.dense.build_index(chunks)
        self.sparse.build_index(chunks)

    def search_with_telemetry(
        self,
        query: str,
        *,
        top_k_dense: int = 10,
        top_k_sparse: int = 10,
        top_k_fused: int = 8,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Run hybrid retrieval and return fused results plus stage timings (ms)."""
        t0 = time.perf_counter()
        dense_hits = self.dense.search(query, top_k=top_k_dense)
        dense_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        sparse_hits = self.sparse.search(query, top_k=top_k_sparse)
        sparse_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        assert_unique_retrieved_chunk_ids(
            dense_hits, context="HybridRetriever.search(dense_hits)"
        )
        assert_unique_retrieved_chunk_ids(
            sparse_hits, context="HybridRetriever.search(sparse_hits)"
        )
        dense_map: dict[str, RetrievedChunk] = {h.chunk.chunk_id: h for h in dense_hits}
        sparse_map: dict[str, RetrievedChunk] = {h.chunk.chunk_id: h for h in sparse_hits}
        all_ids = sorted(set(dense_map) | set(sparse_map))

        fused_scores: dict[str, float] = {}
        if self.fusion_method == "rrf":
            for cid in all_ids:
                score = 0.0
                if cid in dense_map and dense_map[cid].dense_rank is not None:
                    score += self.dense_weight / (self.rrf_k + dense_map[cid].dense_rank)
                if cid in sparse_map and sparse_map[cid].sparse_rank is not None:
                    score += self.sparse_weight / (self.rrf_k + sparse_map[cid].sparse_rank)
                fused_scores[cid] = score
        else:
            d_norm = _minmax_normalize(
                {cid: float(h.dense_score or 0.0) for cid, h in dense_map.items()}
            )
            s_norm = _minmax_normalize(
                {cid: float(h.sparse_score or 0.0) for cid, h in sparse_map.items()}
            )
            denom = self.dense_weight + self.sparse_weight
            denom = denom if denom > 0 else 1.0
            for cid in all_ids:
                fused_scores[cid] = (
                    self.dense_weight * d_norm.get(cid, 0.0)
                    + self.sparse_weight * s_norm.get(cid, 0.0)
                ) / denom

        # Deterministic tie-breaking by chunk_id
        ranked_ids = sorted(all_ids, key=lambda cid: (-fused_scores[cid], cid))
        if top_k_fused > 0:
            ranked_ids = ranked_ids[:top_k_fused]

        results: list[RetrievedChunk] = []
        for rank_pos, cid in enumerate(ranked_ids, start=1):
            d_hit = dense_map.get(cid)
            s_hit = sparse_map.get(cid)
            base_chunk = d_hit.chunk if d_hit is not None else s_hit.chunk  # type: ignore[union-attr]

            provenance: dict[str, object] = {
                "mode": "end_to_end_retrieval",
                "source_id": base_chunk.metadata.get("source_id", base_chunk.doc_id),
                "source": base_chunk.metadata.get("source", base_chunk.doc_id),
                "retrievers": [
                    name
                    for name, present in (("dense", d_hit is not None), ("sparse", s_hit is not None))
                    if present
                ],
                "fusion_method": self.fusion_method,
            }
            if self.fusion_method == "rrf":
                provenance["rrf_k"] = self.rrf_k
            if d_hit is not None:
                provenance["embedding_model"] = d_hit.provenance.get("embedding_model")
                provenance["dense_backend"] = d_hit.provenance.get("dense_backend")
            if s_hit is not None:
                provenance["sparse_model"] = s_hit.provenance.get("sparse_model")

            score = float(fused_scores[cid])
            results.append(
                RetrievedChunk(
                    chunk=base_chunk,
                    retriever="hybrid",
                    raw_score=score,
                    rank=rank_pos,
                    dense_score=d_hit.dense_score if d_hit is not None else None,
                    dense_rank=d_hit.dense_rank if d_hit is not None else None,
                    sparse_score=s_hit.sparse_score if s_hit is not None else None,
                    sparse_rank=s_hit.sparse_rank if s_hit is not None else None,
                    fused_score=score,
                    provenance=provenance,
                )
            )

        fusion_ms = (time.perf_counter() - t2) * 1000.0
        timings = {
            "dense_retrieval_ms": round(dense_ms, 3),
            "sparse_retrieval_ms": round(sparse_ms, 3),
            "fusion_ms": round(fusion_ms, 3),
            "total_retrieval_ms": round(dense_ms + sparse_ms + fusion_ms, 3),
        }
        return results, timings

    def search(
        self,
        query: str,
        *,
        top_k_dense: int = 10,
        top_k_sparse: int = 10,
        top_k_fused: int = 8,
    ) -> list[RetrievedChunk]:
        """Convenience wrapper returning fused :class:`RetrievedChunk` list."""
        hits, _ = self.search_with_telemetry(
            query,
            top_k_dense=top_k_dense,
            top_k_sparse=top_k_sparse,
            top_k_fused=top_k_fused,
        )
        return hits

    def unload_dense(self) -> None:
        """Release dense embedding model memory for sequential execution."""
        self.dense.unload_embedder()
