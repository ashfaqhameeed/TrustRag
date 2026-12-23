"""Unit tests for dense retrieval using FAISS (if installed) and NumPy fallback."""

from __future__ import annotations

from pathlib import Path

from trustrag.retrieval.dense import DenseRetriever
from trustrag.schemas import Chunk


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="c0",
            doc_id="d0",
            text="Python programming language supports modular software engineering.",
            chunk_index=0,
        ),
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            text="Ada Lovelace wrote notes for the Analytical Engine.",
            chunk_index=0,
        ),
        Chunk(
            chunk_id="c2",
            doc_id="d2",
            text="Uncertainty calibration uses Brier score and Expected Calibration Error.",
            chunk_index=0,
        ),
    ]


def test_numpy_fallback_build_search_and_roundtrip(tmp_path: Path, test_embedder) -> None:
    chunks = _sample_chunks()
    retriever = DenseRetriever(test_embedder, prefer_faiss=False)
    retriever.build_index(chunks)
    assert retriever.backend_used == "numpy"

    hits = retriever.search("Brier score calibration", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "c2"

    save_dir = tmp_path / "np_idx"
    retriever.save(save_dir)
    reloaded = DenseRetriever.load(save_dir, test_embedder, prefer_faiss=False)
    assert reloaded.num_chunks == 3
    hits2 = reloaded.search("Analytical Engine Lovelace", top_k=1)
    assert hits2[0].chunk.chunk_id == "c1"

    reloaded.unload_embedder()
    assert test_embedder.unloaded is True


def test_default_backend_roundtrip_matches_numpy(tmp_path: Path, test_embedder) -> None:
    chunks = _sample_chunks()
    r_np = DenseRetriever(test_embedder, prefer_faiss=False)
    r_np.build_index(chunks)

    r_default = DenseRetriever(test_embedder, prefer_faiss=True)
    r_default.build_index(chunks)
    assert r_default.backend_used in {"faiss", "numpy"}

    query = "Expected Calibration Error"
    hits_np = r_np.search(query, top_k=3)
    hits_def = r_default.search(query, top_k=3)
    assert [h.chunk.chunk_id for h in hits_def] == [h.chunk.chunk_id for h in hits_np]

    save_dir = tmp_path / "default_idx"
    r_default.save(save_dir)
    reloaded = DenseRetriever.load(save_dir, test_embedder, prefer_faiss=True)
    hits_reload = reloaded.search(query, top_k=1)
    assert hits_reload[0].chunk.chunk_id == "c2"
