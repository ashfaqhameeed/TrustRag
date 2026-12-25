"""Integrated end-to-end TrustRAG inference engine for custom questions & documents.

Strictly separated from the controlled fixed-context Phase 7 research runner:
- Accepts user-entered questions and custom documents (never reads frozen test splits).
- Performs deterministic chunking, Dense (FAISS/NumPy), BM25, Hybrid RRF (default
  per Phase 3D dev findings), and optional Cross-Encoder reranking.
- Connects retrieved evidence directly to the actual TrustRAG C3 pipeline using
  the **unmodified frozen Phase 5E uncertainty policy** (zero tuning on Phase 7).
- Records per-stage timings, RAM/VRAM memory snapshot, full retrieval provenance,
  generated candidate, served answer, citations, verification signals, and refusal reasons.
- Never silently substitutes mock outputs or downloads heavy models unexpectedly.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field

from trustrag.config import load_config
from trustrag.document_processing.chunker import chunk_documents
from trustrag.evaluation.controlled_runner import (
    build_config_for_frozen_ablation,
    load_frozen_policy_manifest,
    sha256_file,
)
from trustrag.generation.llm_client import LLMClient
from trustrag.pipeline import TrustRAGPipeline
from trustrag.retrieval.dense import DenseRetriever, EmbeddingBackend
from trustrag.retrieval.hybrid import HybridRetriever
from trustrag.retrieval.reranker import CrossEncoderReranker
from trustrag.retrieval.sparse import BM25Retriever
from trustrag.retrieval.validation import assert_unique_chunk_ids
from trustrag.schemas import (
    Chunk,
    Document,
    RetrievedChunk,
    TrustRAGResponse,
)
from trustrag.utils.profiling import get_hardware_summary
from trustrag.verification.nli_backend import NLIBackend

RetrievalMethod = Literal["dense", "bm25", "hybrid_rrf"]

_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


def _slugify(value: str, fallback: str) -> str:
    cleaned = _SLUG_RE.sub("_", value.strip()).strip("_").lower()
    return cleaned[:48] if cleaned else fallback


class EndToEndDocument(BaseModel):
    """User-supplied custom document for end-to-end retrieval & verification."""

    doc_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    title: str = ""
    source: str = "user_supplied"
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class EndToEndConfig:
    """Configuration for live end-to-end TrustRAG inference (separate from Phase 7)."""

    retrieval_method: RetrievalMethod = "hybrid_rrf"
    use_reranker: bool = False
    chunk_strategy: Literal["recursive", "fixed"] = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_dense: int = 10
    top_k_sparse: int = 10
    top_k_fused: int = 6
    top_k_rerank: int = 4
    top_k_context: int = 4
    rrf_k: int = 60
    config_path: str = "configs/frozen_policy_phase5e.yaml"
    manifest_path: str = "experiments/configs/phase5e_frozen_exploratory_policy.json"
    allow_mock: bool = False


@dataclass
class EndToEndResult:
    """Complete structured output from one end-to-end TrustRAG query."""

    question: str
    retrieval_method: str
    use_reranker: bool
    num_documents: int
    num_chunks: int
    retrieved_chunks: list[RetrievedChunk]
    response: TrustRAGResponse
    plain_summary: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    memory_snapshot: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleanly to JSON-compatible dict for artifact export & UI display."""
        resp = self.response
        return {
            "evaluation_track": "end_to_end_live_demo",
            "question": self.question,
            "retrieval_method": self.retrieval_method,
            "use_reranker": self.use_reranker,
            "num_documents": self.num_documents,
            "num_chunks": self.num_chunks,
            "status": resp.status.value,
            "abstained": resp.abstained,
            "plain_summary": self.plain_summary,
            "generated_candidate_text": resp.generated_candidate_text,
            "served_answer": resp.served_answer,
            "refusal_reason": resp.refusal_reason,
            "cited_chunk_ids": list(resp.cited_chunk_ids),
            "refusal_cited_chunk_ids": list(resp.refusal_cited_chunk_ids),
            "retrieved_passages": [
                {
                    "chunk_id": rc.chunk.chunk_id,
                    "doc_id": rc.chunk.doc_id,
                    "source": rc.chunk.metadata.get("source", rc.chunk.doc_id),
                    "title": rc.chunk.metadata.get("title", ""),
                    "text": rc.chunk.text,
                    "retriever": rc.retriever,
                    "rank": rc.rank,
                    "raw_score": rc.raw_score,
                    "dense_score": rc.dense_score,
                    "dense_rank": rc.dense_rank,
                    "sparse_score": rc.sparse_score,
                    "sparse_rank": rc.sparse_rank,
                    "fused_score": rc.fused_score,
                    "reranker_score": rc.reranker_score,
                    "provenance": dict(rc.provenance),
                }
                for rc in self.retrieved_chunks
            ],
            "evidence_sufficiency": (
                resp.evidence_sufficiency.model_dump() if resp.evidence_sufficiency else None
            ),
            "verification_summary": (
                resp.verification_summary.model_dump() if resp.verification_summary else None
            ),
            "uncertainty": resp.uncertainty.model_dump() if resp.uncertainty else None,
            "claim_verifications": [cv.model_dump() for cv in resp.claim_verifications],
            "conflict_pairs": [cp.model_dump() for cp in resp.conflict_pairs],
            "all_conflict_pairs": resp.metadata.get("all_conflict_pairs", []),
            "citation_verifications": [cv.model_dump() for cv in resp.citation_verifications],
            "opaque_id_map": resp.metadata.get("opaque_id_map", {}),
            "timings_ms": dict(self.timings_ms),
            "memory_snapshot": dict(self.memory_snapshot),
            "provenance": dict(self.provenance),
            "is_mock": bool(resp.is_mock),
        }


def _plain_summary_for_response(resp: TrustRAGResponse) -> str:
    if resp.abstained:
        if resp.status.value == "REFUSE_CONFLICTING_SOURCES":
            return "Answer withheld because retrieved documents appeared to disagree with each other."
        return "Answer withheld because retrieved documents did not clearly back up the drafted answer."
    return resp.served_answer


def prepare_unique_chunks(
    documents: Sequence[EndToEndDocument],
    *,
    strategy: Literal["recursive", "fixed"] = "recursive",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Convert custom documents into deterministic, globally unique ``Chunk`` objects."""
    if not documents:
        raise ValueError("At least one source document is required.")

    seen_doc_ids: set[str] = set()
    normalized_docs: list[Document] = []
    for idx, doc in enumerate(documents, start=1):
        text = doc.text.strip()
        if not text:
            raise ValueError(f"Document {doc.doc_id!r} has empty text.")
        base_id = _slugify(doc.doc_id, f"doc_{idx}")
        unique_doc_id = base_id
        suffix = 2
        while unique_doc_id in seen_doc_ids:
            unique_doc_id = f"{base_id}_{suffix}"
            suffix += 1
        seen_doc_ids.add(unique_doc_id)

        meta = dict(doc.metadata)
        meta.setdefault("source", doc.source)
        meta.setdefault("source_id", unique_doc_id)
        if doc.title:
            meta.setdefault("title", doc.title)
        normalized_docs.append(
            Document(
                doc_id=unique_doc_id,
                source=doc.source,
                title=doc.title or unique_doc_id,
                text=text,
                metadata=meta,
            )
        )

    chunks = chunk_documents(
        normalized_docs,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("No non-empty chunks were produced from the supplied documents.")

    # Guarantee globally unique deterministic chunk IDs across all user documents
    remapped: list[Chunk] = []
    for global_idx, ch in enumerate(chunks, start=1):
        remapped.append(
            ch.model_copy(
                update={
                    "chunk_id": f"{ch.doc_id}_ch{ch.chunk_index:03d}_{global_idx:04d}",
                }
            )
        )
    assert_unique_chunk_ids(remapped, context="prepare_unique_chunks")
    return remapped


def detect_live_inference_status() -> dict[str, Any]:
    """Safely inspect whether a real local live backend is available (no downloads!).

    Notice: an Ollama HTTP ping alone does NOT guarantee a model is loaded or
    that NLI/embedding weights exist locally. We explicitly report what is and
    is not available so the UI never substitutes a connectivity check for live
    inference.
    """
    status: dict[str, Any] = {
        "live_ready": False,
        "cuda_available": False,
        "torch_version": None,
        "gpu_name": None,
        "sentence_transformers_installed": False,
        "transformers_installed": False,
        "ollama_reachable": False,
        "ollama_models": [],
        "reason": "Full live TrustRAG requires embeddings, NLI verification, and a loaded generator backend.",
    }
    try:
        import torch

        status["torch_version"] = str(torch.__version__)
        status["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            status["gpu_name"] = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    for mod_name, flag_key in (
        ("sentence_transformers", "sentence_transformers_installed"),
        ("transformers", "transformers_installed"),
    ):
        try:
            __import__(mod_name)
            status[flag_key] = True
        except Exception:
            status[flag_key] = False

    try:
        import httpx

        with httpx.Client(timeout=1.0) as client:
            resp = client.get("http://localhost:11434/api/tags")
            resp.raise_for_status()
            models = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
            status["ollama_reachable"] = True
            status["ollama_models"] = models
    except Exception:
        pass

    # Only report live_ready when CUDA + required ML packages are present, or an Ollama model is pulled + ML stack installed
    if status["sentence_transformers_installed"] and status["transformers_installed"]:
        if status["cuda_available"]:
            status["live_ready"] = True
            status["reason"] = f"CUDA GPU detected ({status['gpu_name']}). Ready for explicit live model execution."
        elif status["ollama_reachable"] and status["ollama_models"]:
            status["live_ready"] = False
            status["reason"] = (
                "Local Ollama is reachable, but automatic live execution is kept disabled on "
                "CPU-only 8 GB laptops to avoid unexpected Hugging Face NLI/embedding downloads. "
                "Use the Phase 9A Google Colab T4 notebook for full GPU-backed live runs."
            )
    return status


class EndToEndTrustRAG:
    """Integrated chunking → retrieval → optional rerank → C3 verification & frozen policy."""

    def __init__(
        self,
        e2e_config: EndToEndConfig | None = None,
        *,
        llm_client: LLMClient,
        nli_backend: NLIBackend,
        embedder: EmbeddingBackend | None = None,
        reranker: CrossEncoderReranker | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.e2e_config = e2e_config or EndToEndConfig()
        if self.e2e_config.retrieval_method in {"dense", "hybrid_rrf"} and embedder is None:
            raise ValueError(
                f"EmbeddingBackend is required for retrieval_method={self.e2e_config.retrieval_method!r}."
            )
        if self.e2e_config.use_reranker and reranker is None:
            raise ValueError("CrossEncoderReranker is required when use_reranker=True.")

        root = Path(repo_root) if repo_root else Path.cwd()
        cfg_path = Path(self.e2e_config.config_path)
        if not cfg_path.is_file():
            cfg_path = root / self.e2e_config.config_path
        man_path = Path(self.e2e_config.manifest_path)
        if not man_path.is_file():
            man_path = root / self.e2e_config.manifest_path

        base_cfg = load_config(cfg_path, enforce_cache_env=False)
        self.manifest = load_frozen_policy_manifest(man_path)
        self.manifest_sha256 = sha256_file(man_path)
        self.resolved_config = build_config_for_frozen_ablation(
            base_cfg,
            self.manifest,
            "C3_trustrag_full",
        )

        self.allow_mock = bool(self.e2e_config.allow_mock)
        self.llm_client = llm_client
        self.nli_backend = nli_backend
        self.embedder = embedder
        self.reranker = reranker

        self.dense_retriever: DenseRetriever | None = (
            DenseRetriever(embedder, prefer_faiss=True) if embedder is not None else None
        )
        self.sparse_retriever = BM25Retriever()
        self.hybrid_retriever: HybridRetriever | None = (
            HybridRetriever(
                self.dense_retriever,
                self.sparse_retriever,
                fusion_method="rrf",
                rrf_k=self.e2e_config.rrf_k,
            )
            if self.dense_retriever is not None
            else None
        )
        self.pipeline = TrustRAGPipeline(
            self.resolved_config,
            llm_client=llm_client,
            config_id="C3_trustrag_full",
            nli_backend=nli_backend,
            allow_mock=self.allow_mock,
        )

        self._documents: list[EndToEndDocument] = []
        self._chunks: list[Chunk] = []
        self._index_timings_ms: dict[str, float] = {}

    def index_documents(self, documents: Sequence[EndToEndDocument]) -> dict[str, Any]:
        """Chunk custom documents and build the configured retrieval index."""
        t0 = time.perf_counter()
        chunks = prepare_unique_chunks(
            documents,
            strategy=self.e2e_config.chunk_strategy,
            chunk_size=self.e2e_config.chunk_size,
            chunk_overlap=self.e2e_config.chunk_overlap,
        )
        chunk_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        method = self.e2e_config.retrieval_method
        if method == "bm25":
            self.sparse_retriever.build_index(chunks)
        elif method == "dense":
            assert self.dense_retriever is not None
            self.dense_retriever.build_index(chunks)
        elif method == "hybrid_rrf":
            assert self.hybrid_retriever is not None
            self.hybrid_retriever.build_index(chunks)
        else:
            raise ValueError(f"Unsupported retrieval_method: {method!r}")
        index_ms = (time.perf_counter() - t1) * 1000.0

        self._documents = list(documents)
        self._chunks = chunks
        self._index_timings_ms = {
            "chunking_ms": round(chunk_ms, 3),
            "indexing_ms": round(index_ms, 3),
        }
        return {
            "num_documents": len(self._documents),
            "num_chunks": len(self._chunks),
            "retrieval_method": method,
            **self._index_timings_ms,
        }

    def retrieve(self, question: str) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Retrieve relevant chunks using the configured method (+ optional reranking)."""
        if not self._chunks:
            raise RuntimeError("No documents indexed. Call index_documents() first.")
        q = question.strip()
        if not q:
            raise ValueError("Question must not be empty.")

        cfg = self.e2e_config
        timings: dict[str, float] = {}
        method = cfg.retrieval_method

        if method == "bm25":
            t0 = time.perf_counter()
            candidates = self.sparse_retriever.search(q, top_k=cfg.top_k_sparse)
            timings["sparse_retrieval_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            timings["total_retrieval_ms"] = timings["sparse_retrieval_ms"]
        elif method == "dense":
            assert self.dense_retriever is not None
            t0 = time.perf_counter()
            candidates = self.dense_retriever.search(q, top_k=cfg.top_k_dense)
            timings["dense_retrieval_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            timings["total_retrieval_ms"] = timings["dense_retrieval_ms"]
        elif method == "hybrid_rrf":
            assert self.hybrid_retriever is not None
            candidates, ret_t = self.hybrid_retriever.search_with_telemetry(
                q,
                top_k_dense=cfg.top_k_dense,
                top_k_sparse=cfg.top_k_sparse,
                top_k_fused=cfg.top_k_fused,
            )
            timings.update(ret_t)
        else:
            raise ValueError(f"Unsupported retrieval_method: {method!r}")

        if cfg.use_reranker and self.reranker is not None:
            hits, rr_t = self.reranker.rerank_with_telemetry(
                q,
                candidates,
                top_k=cfg.top_k_rerank,
            )
            timings.update(rr_t)
            selected = hits[: cfg.top_k_context]
        else:
            timings["rerank_ms"] = 0.0
            selected = candidates[: cfg.top_k_context]
        return selected, timings

    def answer(
        self,
        question: str,
        *,
        example_id: str | None = None,
    ) -> EndToEndResult:
        """Run full end-to-end retrieval + C3 generation/verification/frozen-policy scoring."""
        t_total = time.perf_counter()
        retrieved, ret_timings = self.retrieve(question)
        resp = self.pipeline.run_on_chunks(
            question.strip(),
            retrieved,
            example_id=example_id,
        )
        total_ms = (time.perf_counter() - t_total) * 1000.0

        timings = dict(self._index_timings_ms)
        timings.update(ret_timings)
        timings["verification_and_generation_ms"] = resp.telemetry.total_latency_ms
        timings["end_to_end_query_ms"] = round(total_ms, 3)

        is_mock = bool(
            resp.is_mock
            or getattr(self.llm_client, "is_mock", False)
            or getattr(self.nli_backend, "is_mock", False)
            or getattr(self.embedder, "is_mock", False)
        )
        pol = self.manifest["selected_policy"]
        provenance = {
            "evaluation_track": "end_to_end_live_demo",
            "frozen_manifest_version": self.manifest.get("manifest_version"),
            "frozen_manifest_sha256": self.manifest_sha256,
            "c3_temperature": self.resolved_config.uncertainty.calibrated_temperature,
            "conflict_aggregation": pol["conflict_aggregation"],
            "conflict_override_threshold": pol["conflict_override_threshold"],
            "calibrated_abstain_threshold": pol["calibrated_abstain_threshold"],
            "weights": dict(pol["weights"]),
            "retrieval_method": self.e2e_config.retrieval_method,
            "use_reranker": self.e2e_config.use_reranker,
            "embedding_model": getattr(self.embedder, "model_name", None),
            "reranker_model": getattr(self.reranker, "model_name", None) if self.e2e_config.use_reranker else None,
            "generator_model": getattr(self.llm_client, "model_name", None),
            "nli_model": getattr(self.nli_backend, "model_name", None),
            "is_mock": is_mock,
            "human_verified": False,
            "note": (
                "Independent end-to-end retrieval + verification demonstration. "
                "Do not pool with controlled fixed-context Phase 7 results."
            ),
        }
        return EndToEndResult(
            question=question.strip(),
            retrieval_method=self.e2e_config.retrieval_method,
            use_reranker=self.e2e_config.use_reranker,
            num_documents=len(self._documents),
            num_chunks=len(self._chunks),
            retrieved_chunks=retrieved,
            response=resp,
            plain_summary=_plain_summary_for_response(resp),
            timings_ms=timings,
            memory_snapshot=get_hardware_summary(),
            provenance=provenance,
        )
