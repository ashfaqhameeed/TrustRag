"""Configurable lazy cross-encoder passage reranker (local CPU or Colab GPU)."""

from __future__ import annotations

import logging
import time
from typing import Protocol, Sequence, runtime_checkable

from trustrag.retrieval.validation import assert_unique_retrieved_chunk_ids
from trustrag.schemas import RetrievedChunk
from trustrag.utils.env import bootstrap_cache_env
from trustrag.utils.profiling import release_model_memory

logger = logging.getLogger("trustrag.retrieval.reranker")


@runtime_checkable
class RerankerBackend(Protocol):
    """Protocol shared by real CrossEncoder models and offline test fakes."""

    model_name: str

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        ...

    def unload(self) -> None:
        ...


class SentenceTransformerCrossEncoderBackend:
    """Lazy wrapper around ``sentence_transformers.CrossEncoder``."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 8,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self._model = None

    def load(self) -> None:
        """Explicitly load cross-encoder weights (separating cold-start timing)."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        bootstrap_cache_env(create_dirs=True)
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder reranker %s on %s", self.model_name, self.device)
        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
            local_files_only=self.local_files_only,
        )

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        self._ensure_loaded()
        scores = self._model.predict(  # type: ignore[union-attr]
            list(pairs),
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            release_model_memory()


class CrossEncoderReranker:
    """Reranks candidate chunks while preserving all upstream scores & provenance."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 8,
        enabled: bool = True,
        local_files_only: bool = False,
        backend: RerankerBackend | None = None,
    ) -> None:
        self.enabled = enabled
        self.backend: RerankerBackend = backend or SentenceTransformerCrossEncoderBackend(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            local_files_only=local_files_only,
        )
        self.model_name = self.backend.model_name

    def load(self) -> None:
        """Explicitly load underlying backend weights if it exposes ``load()``."""
        loader = getattr(self.backend, "load", None)
        if callable(loader):
            loader()

    def rerank_with_telemetry(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Rerank ``candidates`` and return reordered hits plus latency (ms)."""
        if not candidates or top_k <= 0:
            return [], {"rerank_ms": 0.0}
        assert_unique_retrieved_chunk_ids(
            candidates, context="CrossEncoderReranker.rerank"
        )

        if not self.enabled:
            trimmed = [c.model_copy(deep=True) for c in candidates[:top_k]]
            for idx, item in enumerate(trimmed, start=1):
                item.rank = idx
            return trimmed, {"rerank_ms": 0.0}

        t0 = time.perf_counter()
        pairs = [(query, rc.chunk.text) for rc in candidates]
        scores = self.backend.score_pairs(pairs)
        if len(scores) != len(candidates):
            raise ValueError(
                f"Reranker returned {len(scores)} scores for {len(candidates)} candidates"
            )

        indexed = list(zip(candidates, scores))
        # Deterministic tie-break using chunk_id
        indexed.sort(key=lambda pair: (-float(pair[1]), pair[0].chunk.chunk_id))
        selected = indexed[:top_k]

        reranked: list[RetrievedChunk] = []
        for new_rank, (orig, r_score) in enumerate(selected, start=1):
            updated = orig.model_copy(deep=True)
            prov = dict(updated.provenance)
            prov["pre_rerank_rank"] = orig.rank
            prov["pre_rerank_retriever"] = orig.retriever
            prov["reranker_model"] = self.model_name
            updated.provenance = prov
            updated.reranker_score = float(r_score)
            updated.rank = new_rank
            reranked.append(updated)

        rerank_ms = (time.perf_counter() - t0) * 1000.0
        return reranked, {"rerank_ms": round(rerank_ms, 3)}

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Convenience wrapper returning reranked :class:`RetrievedChunk` list."""
        hits, _ = self.rerank_with_telemetry(query, candidates, top_k=top_k)
        return hits

    def unload(self) -> None:
        """Unload cross-encoder weights from RAM/VRAM."""
        self.backend.unload()
