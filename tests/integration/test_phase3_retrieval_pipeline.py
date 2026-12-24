"""Integration tests for Phase 3 retrieval pipeline, provenance separation, and notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from trustrag.baselines import passages_to_retrieved_chunks
from trustrag.evaluation import evaluate_retrieval_run, load_benchmark_jsonl
from trustrag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)
from trustrag.schemas import Chunk


class _KeywordFakeReranker:
    model_name = "test-keyword-reranker"

    def score_pairs(self, pairs):
        return [
            float(len(set(q.lower().split()) & set(t.lower().split())))
            for q, t in pairs
        ]

    def unload(self) -> None:
        return None


def test_end_to_end_retrieval_separate_from_supplied_evidence(test_embedder) -> None:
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
    assert len(chunks) == 96
    assert len(queries) == 16

    dense = DenseRetriever(test_embedder, prefer_faiss=True)
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(dense, bm25, fusion_method="rrf", rrf_k=60)
    hybrid.build_index(chunks)
    reranker = CrossEncoderReranker(enabled=True, backend=_KeywordFakeReranker())

    records = []
    for q in queries:
        cands, h_tel = hybrid.search_with_telemetry(
            q["question"], top_k_dense=10, top_k_sparse=10, top_k_fused=8
        )
        hits, r_tel = reranker.rerank_with_telemetry(q["question"], cands, top_k=5)
        assert hits[0].provenance["mode"] == "end_to_end_retrieval"
        assert hits[0].provenance["fusion_method"] == "rrf"
        assert hits[0].provenance["reranker_model"] == "test-keyword-reranker"
        assert hits[0].fused_score is not None
        assert hits[0].reranker_score is not None
        records.append(
            {
                "retrieved_ids": [h.chunk.chunk_id for h in hits],
                "relevant_ids": q["relevant_ids"],
                "latency_ms": h_tel["total_retrieval_ms"] + r_tel["rerank_ms"],
            }
        )

    metrics = evaluate_retrieval_run(records, ks=(1, 3, 5))
    assert metrics["num_queries"] == 16
    assert 0.0 <= metrics["mrr"] <= 1.0

    # Verify supplied-evidence mode remains clearly separated
    dev_examples = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64.jsonl")
    supplied_chunks = passages_to_retrieved_chunks(dev_examples[0])
    assert supplied_chunks[0].retriever == "supplied"
    assert supplied_chunks[0].provenance["mode"] == "controlled_supplied_evidence"


def test_phase3_colab_notebook_json_and_python_syntax_valid() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase3_Colab.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7

    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        ast.parse("\n".join(src_lines), filename=f"phase3_colab_cell_{idx}.py")
