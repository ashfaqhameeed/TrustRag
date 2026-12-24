"""Unit tests for BM25 sparse retrieval, Hybrid RRF/weighted fusion, and CrossEncoderReranker."""

from __future__ import annotations

from pathlib import Path

import pytest

from trustrag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)
from trustrag.schemas import Chunk


class FakeRerankerBackend:
    """Offline deterministic reranker backend strictly for unit tests."""

    model_name = "fake-reranker-test-only"

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.unloaded = False

    def score_pairs(self, pairs):
        out = []
        for _query, text in pairs:
            matched = 0.0
            for key, val in self._scores.items():
                if key in text:
                    matched = val
                    break
            out.append(matched)
        return out

    def unload(self) -> None:
        self.unloaded = True


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            text="Ada MIL-STD-1815 standard was published in 1980.",
            chunk_index=0,
            metadata={"source_id": "src_ada"},
        ),
        Chunk(
            chunk_id="c2",
            doc_id="d2",
            text="Python programming language emphasizes clean indentation.",
            chunk_index=0,
            metadata={"source_id": "src_py"},
        ),
        Chunk(
            chunk_id="c3",
            doc_id="d3",
            text="Brier score and Expected Calibration Error quantify calibration.",
            chunk_index=0,
            metadata={"source_id": "src_cal"},
        ),
    ]


def test_bm25_build_search_and_json_persistence(tmp_path: Path) -> None:
    bm25 = BM25Retriever()
    bm25.build_index(_chunks())
    hits = bm25.search("MIL-STD-1815 1980", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].retriever == "sparse"
    assert hits[0].sparse_rank == 1
    assert hits[0].sparse_score == hits[0].raw_score
    assert hits[0].provenance["source_id"] == "src_ada"

    save_dir = tmp_path / "bm25_idx"
    bm25.save(save_dir)
    reloaded = BM25Retriever.load(save_dir)
    hits2 = reloaded.search("MIL-STD-1815 1980", top_k=1)
    assert hits2[0].chunk.chunk_id == "c1"


def test_hybrid_rrf_and_weighted_preserve_upstream_scores(test_embedder) -> None:
    dense = DenseRetriever(test_embedder, prefer_faiss=False)
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(dense, bm25, fusion_method="rrf", rrf_k=60)
    hybrid.build_index(_chunks())

    hits, tel = hybrid.search_with_telemetry(
        "Expected Calibration Error Brier", top_k_dense=3, top_k_sparse=3, top_k_fused=3
    )
    assert len(hits) == 3
    assert hits[0].chunk.chunk_id == "c3"
    assert hits[0].retriever == "hybrid"
    assert hits[0].dense_rank == 1
    assert hits[0].sparse_rank == 1
    assert hits[0].dense_score is not None
    assert hits[0].sparse_score is not None
    assert hits[0].fused_score == pytest.approx((1.0 / 61.0) + (1.0 / 61.0))
    assert hits[0].provenance["fusion_method"] == "rrf"
    assert hits[0].provenance["retrievers"] == ["dense", "sparse"]
    assert "total_retrieval_ms" in tel

    weighted = HybridRetriever(dense, bm25, fusion_method="weighted", dense_weight=0.7, sparse_weight=0.3)
    w_hits = weighted.search("Expected Calibration Error Brier", top_k_dense=3, top_k_sparse=3, top_k_fused=2)
    assert len(w_hits) == 2
    assert w_hits[0].chunk.chunk_id == "c3"
    assert w_hits[0].provenance["fusion_method"] == "weighted"


def test_cross_encoder_reranker_preserves_provenance_and_supports_disable(test_embedder) -> None:
    dense = DenseRetriever(test_embedder, prefer_faiss=False)
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(dense, bm25, fusion_method="rrf", rrf_k=60)
    hybrid.build_index(_chunks())
    cands = hybrid.search("Ada MIL-STD-1815", top_k_dense=3, top_k_sparse=3, top_k_fused=3)

    backend = FakeRerankerBackend({"1980": 0.99, "Python": 0.1, "Brier": 0.8})
    reranker = CrossEncoderReranker(enabled=True, backend=backend)
    reranked, tel = reranker.rerank_with_telemetry("Ada MIL-STD-1815", cands, top_k=2)
    assert len(reranked) == 2
    assert reranked[0].chunk.chunk_id == "c1"
    assert reranked[0].reranker_score == pytest.approx(0.99)
    assert reranked[0].rank == 1
    assert reranked[0].dense_rank is not None
    assert reranked[0].sparse_rank is not None
    assert reranked[0].fused_score is not None
    assert reranked[0].provenance["reranker_model"] == "fake-reranker-test-only"
    assert "pre_rerank_rank" in reranked[0].provenance
    assert "rerank_ms" in tel

    reranker.unload()
    assert backend.unloaded is True

    # Disabled reranker passes candidates through untouched in order
    disabled = CrossEncoderReranker(enabled=False, backend=backend)
    pass_through = disabled.rerank("Ada MIL-STD-1815", cands, top_k=2)
    assert [h.chunk.chunk_id for h in pass_through] == [c.chunk.chunk_id for c in cands[:2]]
