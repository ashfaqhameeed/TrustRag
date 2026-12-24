"""Dense embedding retrieval backed by local FAISS with exact NumPy fallback.

Models are loaded lazily and can be explicitly unloaded via :meth:`unload` to
support sequential model loading on an 8 GB CPU-only host.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from trustrag.retrieval.validation import assert_unique_chunk_ids
from trustrag.schemas import Chunk, RetrievedChunk
from trustrag.utils.env import bootstrap_cache_env
from trustrag.utils.profiling import release_model_memory

logger = logging.getLogger("trustrag.retrieval.dense")


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol implemented by real and test-only embedding backends."""

    model_name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape ``(len(texts), dim)``."""
        ...

    def unload(self) -> None:
        """Release model memory when finished with the retrieval stage."""
        ...


class SentenceTransformerEmbedder:
    """Lazy CPU-aware wrapper around ``sentence_transformers.SentenceTransformer``."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        device: str = "cpu",
        batch_size: int = 16,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self._model = None

    def load(self) -> None:
        """Explicitly load embedding model weights (separating cold-start timing)."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        bootstrap_cache_env(create_dirs=True)
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s on %s", self.model_name, self.device)
        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
            local_files_only=self.local_files_only,
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        self._ensure_loaded()
        vectors = self._model.encode(  # type: ignore[union-attr]
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            release_model_memory()


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def _try_import_faiss():
    try:
        import faiss  # type: ignore[import-untyped]

        return faiss
    except ImportError:
        return None


class DenseRetriever:
    """Dense inner-product / cosine retriever using FAISS with NumPy fallback."""

    def __init__(
        self,
        embedder: EmbeddingBackend,
        *,
        prefer_faiss: bool = True,
    ) -> None:
        self.embedder = embedder
        self.prefer_faiss = prefer_faiss
        self._faiss = _try_import_faiss() if prefer_faiss else None
        self.backend_used: str = "faiss" if self._faiss is not None else "numpy"
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._index = None

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def build_index(self, chunks: Sequence[Chunk]) -> None:
        """Embed and index ``chunks`` using FAISS (or exact NumPy cosine fallback)."""
        assert_unique_chunk_ids(chunks, context="DenseRetriever.build_index")
        self._chunks = list(chunks)
        if not self._chunks:
            self._vectors = None
            self._index = None
            return

        texts = [c.text for c in self._chunks]
        vectors = _l2_normalize(self.embedder.embed(texts))
        if vectors.shape[0] != len(self._chunks):
            raise ValueError(
                f"Embedder returned {vectors.shape[0]} vectors for {len(self._chunks)} chunks"
            )
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        if self._faiss is not None:
            try:
                dim = self._vectors.shape[1]
                index = self._faiss.IndexFlatIP(dim)
                index.add(self._vectors)
                self._index = index
                self.backend_used = "faiss"
                return
            except Exception as exc:  # pragma: no cover
                logger.warning("FAISS indexing failed (%s); falling back to NumPy", exc)

        self._index = None
        self.backend_used = "numpy"

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-k chunks ordered by descending cosine similarity."""
        if not self._chunks or self._vectors is None or top_k <= 0:
            return []

        k = min(top_k, len(self._chunks))
        q_vec = np.ascontiguousarray(_l2_normalize(self.embedder.embed([query])), dtype=np.float32)

        if self.backend_used == "faiss" and self._index is not None:
            scores, indices = self._index.search(q_vec, k)
            ranked = list(zip(indices[0].tolist(), scores[0].tolist()))
        else:
            sims = self._vectors @ q_vec[0]
            order = np.argsort(-sims, kind="stable")[:k]
            ranked = [(int(i), float(sims[i])) for i in order]

        results: list[RetrievedChunk] = []
        rank_pos = 0
        for idx, score in ranked:
            if idx < 0 or idx >= len(self._chunks):
                continue
            rank_pos += 1
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    retriever="dense",
                    raw_score=float(score),
                    rank=rank_pos,
                    dense_score=float(score),
                    dense_rank=rank_pos,
                    provenance={
                        "mode": "end_to_end_retrieval",
                        "source_id": chunk.metadata.get("source_id", chunk.doc_id),
                        "source": chunk.metadata.get("source", chunk.doc_id),
                        "embedding_model": self.embedder.model_name,
                        "dense_backend": self.backend_used,
                    },
                )
            )
        return results

    def save(self, directory: str | Path) -> None:
        """Persist chunks, vectors, metadata, and optional FAISS index to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        chunks_path = out_dir / "chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8") as fh:
            for chunk in self._chunks:
                fh.write(chunk.model_dump_json() + "\n")

        if self._vectors is not None:
            np.save(out_dir / "vectors.npy", self._vectors)

        saved_faiss = False
        if self.backend_used == "faiss" and self._index is not None and self._faiss is not None:
            self._faiss.write_index(self._index, str(out_dir / "index.faiss"))
            saved_faiss = True

        meta = {
            "embedding_model": self.embedder.model_name,
            "num_chunks": len(self._chunks),
            "backend_used": self.backend_used,
            "saved_faiss": saved_faiss,
            "dim": int(self._vectors.shape[1]) if self._vectors is not None else 0,
        }
        (out_dir / "index_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: EmbeddingBackend,
        *,
        prefer_faiss: bool = True,
    ) -> "DenseRetriever":
        """Reload a persisted index using FAISS if available, else NumPy fallback."""
        in_dir = Path(directory)
        chunks_path = in_dir / "chunks.jsonl"
        if not chunks_path.is_file():
            raise FileNotFoundError(f"Index chunks file not found: {chunks_path}")

        chunks: list[Chunk] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(Chunk.model_validate_json(line))
        assert_unique_chunk_ids(chunks, context="DenseRetriever.load")

        retriever = cls(embedder=embedder, prefer_faiss=prefer_faiss)
        retriever._chunks = chunks

        vectors_path = in_dir / "vectors.npy"
        if vectors_path.is_file():
            retriever._vectors = np.ascontiguousarray(
                np.load(vectors_path), dtype=np.float32
            )

        faiss_path = in_dir / "index.faiss"
        if prefer_faiss and retriever._faiss is not None and faiss_path.is_file():
            retriever._index = retriever._faiss.read_index(str(faiss_path))
            retriever.backend_used = "faiss"
        else:
            retriever._index = None
            retriever.backend_used = "numpy"

        return retriever

    def unload_embedder(self) -> None:
        """Unload embedding model weights from RAM after indexing/retrieval."""
        self.embedder.unload()
