"""Regression tests for Phase 3D unique chunk IDs, fail-fast checks, and reranking provenance."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from trustrag.evaluation import (
    build_retrieval_corpus_from_examples,
    load_benchmark_jsonl,
    validate_retrieval_corpus,
)
from trustrag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)
from trustrag.schemas import BenchmarkExample, BenchmarkPassage, Chunk, RetrievedChunk


class _StubRerankerBackend:
    model_name = "stub-reranker-3d"

    def __init__(self) -> None:
        self.loaded = False
        self.unloaded = False

    def load(self) -> None:
        self.loaded = True

    def score_pairs(self, pairs):
        return [float(len(t)) for _q, t in pairs]

    def unload(self) -> None:
        self.unloaded = True


def test_rebuilt_dev_retrieval_corpus_has_zero_collisions_and_valid_mappings() -> None:
    chunks = [
        Chunk.model_validate_json(line)
        for line in Path("data/benchmarks/dev/dev_retrieval_corpus.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    queries = [
        json.loads(line)
        for line in Path("data/benchmarks/dev/dev_retrieval_queries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    report = validate_retrieval_corpus(chunks, queries)
    assert report["valid"] is True, report["errors"]
    assert report["num_chunks"] == 96
    assert report["num_unique_chunk_ids"] == 96
    assert report["duplicate_chunk_ids"] == []
    assert report["num_queries"] == 16
    assert report["verified_relevant_mappings"] == 16


def test_corpus_builder_disambiguates_same_slot_ids_across_conditions() -> None:
    q = "What is the boiling point of water?"
    examples = [
        BenchmarkExample(
            example_id="Q1_complete",
            base_question_id="Q1",
            split="dev",
            condition="complete",
            question=q,
            supplied_passages=[
                BenchmarkPassage(passage_id="p1", text="Water boils at 100 C.", source_id="s1", is_supporting=True),
            ],
            gold_answer="100 C",
            evidence_supported_answer="100 C",
            should_abstain=False,
        ),
        BenchmarkExample(
            example_id="Q1_missing",
            base_question_id="Q1",
            split="dev",
            condition="missing",
            question=q,
            supplied_passages=[
                BenchmarkPassage(passage_id="p1", text="Water covers Earth's oceans.", source_id="s2", is_supporting=False),
            ],
            should_abstain=True,
        ),
    ]
    chunks, queries = build_retrieval_corpus_from_examples(examples)
    report = validate_retrieval_corpus(chunks, queries)
    assert report["valid"] is True
    assert len(chunks) == 2
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert chunks[0].metadata["origin_condition"] == "complete"
    assert chunks[0].metadata["is_supporting"] is True
    assert chunks[1].metadata["origin_condition"] == "missing"
    assert chunks[1].metadata["is_supporting"] is False
    assert queries[0]["relevant_ids"] == [chunks[0].chunk_id]


def test_retrieval_modules_fail_fast_on_duplicate_chunk_ids(test_embedder) -> None:
    dup_chunks = [
        Chunk(chunk_id="dup_1", doc_id="d1", text="First text.", chunk_index=0),
        Chunk(chunk_id="dup_1", doc_id="d2", text="Different text sharing ID.", chunk_index=1),
    ]

    dense = DenseRetriever(test_embedder, prefer_faiss=False)
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        dense.build_index(dup_chunks)

    bm25 = BM25Retriever()
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        bm25.build_index(dup_chunks)

    hybrid = HybridRetriever(dense, bm25)
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        hybrid.build_index(dup_chunks)

    dup_hits = [
        RetrievedChunk(chunk=dup_chunks[0], retriever="dense", raw_score=0.9, dense_score=0.9, dense_rank=1),
        RetrievedChunk(chunk=dup_chunks[1], retriever="dense", raw_score=0.5, dense_score=0.5, dense_rank=2),
    ]
    reranker = CrossEncoderReranker(enabled=True, backend=_StubRerankerBackend())
    with pytest.raises(ValueError, match="Duplicate retrieved chunk_id"):
        reranker.rerank("query", dup_hits, top_k=2)


def test_hybrid_search_rejects_duplicate_upstream_hits(test_embedder) -> None:
    good_chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="Alpha beta.", chunk_index=0),
    ]
    dense = DenseRetriever(test_embedder, prefer_faiss=False)
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(dense, bm25)
    hybrid.build_index(good_chunks)

    # Simulate a buggy upstream retriever emitting duplicate chunk_ids
    dup_hit = RetrievedChunk(chunk=good_chunks[0], retriever="dense", raw_score=1.0, dense_score=1.0, dense_rank=1)
    dense.search = lambda *_args, **_kwargs: [dup_hit, dup_hit]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Duplicate retrieved chunk_id"):
        hybrid.search("alpha", top_k_dense=2, top_k_sparse=1, top_k_fused=2)


def test_reranker_explicit_load_and_full_provenance_preserved(test_embedder) -> None:
    dev = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64.jsonl")
    chunks, queries = build_retrieval_corpus_from_examples(dev)
    dense = DenseRetriever(test_embedder, prefer_faiss=False)
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(dense, bm25, fusion_method="rrf", rrf_k=60)
    hybrid.build_index(chunks)

    cands = hybrid.search(queries[0]["question"], top_k_dense=10, top_k_sparse=10, top_k_fused=8)
    stub = _StubRerankerBackend()
    reranker = CrossEncoderReranker(enabled=True, backend=stub)
    reranker.load()
    assert stub.loaded is True

    reranked = reranker.rerank(queries[0]["question"], cands, top_k=5)
    assert len(reranked) == 5
    for hit in reranked:
        assert hit.reranker_score is not None
        assert "pre_rerank_rank" in hit.provenance
        assert hit.provenance["reranker_model"] == "stub-reranker-3d"
        assert "origin_condition" in hit.chunk.metadata
        assert "source_id" in hit.chunk.metadata


def test_phase3d_colab_notebook_safe_new_filenames_and_dev_only() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase3D_Colab.ipynb")
    raw_text = nb_path.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw_text
    assert "phase3d_dev_retrieval_summary.json" in raw_text
    assert "phase3d_dev_retrieval_raw.json" in raw_text
    assert "phase3d_dev_retrieval_provenance.jsonl" in raw_text
    assert "torch.cuda.synchronize" in raw_text
    assert "phase3_dev_retrieval_summary.json" not in raw_text

    data = json.loads(raw_text)
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        ast.parse("\n".join(src_lines), filename=f"phase3d_colab_cell_{idx}.py")
