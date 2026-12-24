"""Baseline RAG implementations: C1 (Conventional) and C2 (Prompt Abstention)."""

from __future__ import annotations

from typing import Literal, Sequence

from trustrag.config import TrustRAGConfig, apply_config_preset
from trustrag.evaluation.review_metrics import format_served_answer
from trustrag.generation.generator import (
    GroundedGenerator,
    detect_prompt_abstention,
    extract_citations,
)
from trustrag.generation.llm_client import LLMClient
from trustrag.retrieval.dense import DenseRetriever
from trustrag.schemas import (
    BenchmarkExample,
    Chunk,
    EvidenceCondition,
    ResponseStatus,
    RetrievedChunk,
    StageTelemetry,
    TrustRAGResponse,
)
from trustrag.utils.profiling import profile_stage

BaselineConfigId = Literal["C1_conventional_rag", "C2_prompt_abstention_rag"]


def passages_to_retrieved_chunks(example: BenchmarkExample) -> list[RetrievedChunk]:
    """Convert supplied paired-benchmark passages into :class:`RetrievedChunk` items.

    Keeps ``retriever="supplied"`` distinct from end-to-end retrieval while
    preserving original source and retrieval metadata inside ``provenance``.
    """
    chunks: list[RetrievedChunk] = []
    for idx, p in enumerate(example.supplied_passages):
        meta = dict(p.metadata)
        provenance: dict[str, object] = {
            "mode": "controlled_supplied_evidence",
            "example_id": example.example_id,
            "base_question_id": example.base_question_id,
            "source_id": p.source_id or example.base_question_id,
            "slot_index": idx,
            "is_supporting": p.is_supporting,
        }
        if "retrieval_score" in meta:
            provenance["original_retrieval_score"] = meta["retrieval_score"]
        if "retriever" in meta:
            provenance["original_retriever"] = meta["retriever"]
        chunk = Chunk(
            chunk_id=p.passage_id,
            doc_id=p.source_id or example.base_question_id,
            text=p.text,
            chunk_index=idx,
            metadata=meta,
        )
        chunks.append(
            RetrievedChunk(
                chunk=chunk,
                retriever="supplied",
                raw_score=1.0,
                rank=idx + 1,
                provenance=provenance,
            )
        )
    return chunks


class BaselineRAGPipeline:
    """Controlled implementation of C1 (Conventional RAG) and C2 (Prompt Abstention).

    Supports both:
    - Fixed-context controlled benchmark runs (supplied passages preserved verbatim)
    - Standard retrieve-then-generate runs via :class:`DenseRetriever`
    """

    def __init__(
        self,
        config: TrustRAGConfig,
        llm_client: LLMClient,
        *,
        config_id: BaselineConfigId = "C1_conventional_rag",
        retriever: DenseRetriever | None = None,
        allow_mock: bool = False,
    ) -> None:
        if config_id not in {"C1_conventional_rag", "C2_prompt_abstention_rag"}:
            raise ValueError(
                f"BaselineRAGPipeline only supports C1/C2, got {config_id!r}"
            )
        self.config = apply_config_preset(config, config_id)
        self.config_id: BaselineConfigId = config_id
        self.retriever = retriever
        self.generator = GroundedGenerator(
            llm_client=llm_client,
            temperature=self.config.generation.temperature,
            max_tokens=self.config.generation.max_tokens,
            require_inline_citations=self.config.generation.require_inline_citations,
            allow_mock=allow_mock or self.config.project.allow_mock_in_experiments,
        )

    def run_on_chunks(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        example_id: str | None = None,
        base_question_id: str | None = None,
        condition: EvidenceCondition | None = None,
        retrieval_latency_ms: float = 0.0,
    ) -> TrustRAGResponse:
        """Execute C1 or C2 directly over supplied/retrieved chunks."""
        timings: dict[str, float] = {}
        if retrieval_latency_ms > 0.0:
            timings["retrieval"] = round(retrieval_latency_ms, 3)

        abstention_enabled = self.config.generation.abstention_prompt_enabled

        with profile_stage("generation", timings) as gen_stats:
            gen_result = self.generator.generate_answer(
                question,
                chunks,
                abstention_prompt_enabled=abstention_enabled,
            )

        if abstention_enabled:
            abstained, refusal_reason = detect_prompt_abstention(gen_result.text)
        else:
            abstained, refusal_reason = False, None

        status = (
            ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
            if abstained
            else ResponseStatus.ANSWER
        )
        all_extracted_citations = extract_citations(gen_result.text)
        cited_ids = [] if abstained else all_extracted_citations
        refusal_cited_ids = all_extracted_citations if abstained else []
        total_ms = round(sum(timings.values()), 3)

        return TrustRAGResponse(
            config_id=self.config_id,
            example_id=example_id,
            base_question_id=base_question_id,
            condition=condition,
            query=question,
            status=status,
            answer=gen_result.text,
            served_answer=format_served_answer(
                status,
                gen_result.text,
                refusal_reason=refusal_reason,
            ),
            generated_candidate_text=gen_result.text,
            abstained=abstained,
            refusal_reason=refusal_reason,
            cited_chunk_ids=cited_ids,
            refusal_cited_chunk_ids=refusal_cited_ids,
            retrieved_chunks=list(chunks),
            telemetry=StageTelemetry(
                stage_latencies_ms=timings,
                total_latency_ms=total_ms,
                peak_process_rss_mb=gen_stats.get("peak_rss_mb"),
                system_ram_used_pct=gen_stats.get("system_used_pct"),
                gpu_name=gen_stats.get("gpu_name"),
                cuda_mem_allocated_mb=gen_stats.get("cuda_mem_allocated_mb"),
                cuda_max_mem_allocated_mb=gen_stats.get("cuda_max_mem_allocated_mb"),
                prompt_tokens=gen_result.prompt_tokens,
                completion_tokens=gen_result.completion_tokens,
            ),
            raw_generation=gen_result.text,
            is_mock=gen_result.is_mock,
            metadata={"model": gen_result.model},
        )

    def run_query(
        self,
        question: str,
        *,
        top_k: int | None = None,
    ) -> TrustRAGResponse:
        """Execute retrieve-then-generate using the attached :class:`DenseRetriever`."""
        if self.retriever is None:
            raise RuntimeError("No DenseRetriever attached to BaselineRAGPipeline.")
        k = top_k if top_k is not None else self.config.retrieval.top_k_final
        ret_timings: dict[str, float] = {}
        with profile_stage("retrieval", ret_timings):
            chunks = self.retriever.search(question, top_k=k)
        return self.run_on_chunks(
            question,
            chunks,
            retrieval_latency_ms=ret_timings.get("retrieval", 0.0),
        )

    def run_example(self, example: BenchmarkExample) -> TrustRAGResponse:
        """Execute fixed-context baseline evaluation on one paired benchmark example."""
        chunks = passages_to_retrieved_chunks(example)
        return self.run_on_chunks(
            example.question,
            chunks,
            example_id=example.example_id,
            base_question_id=example.base_question_id,
            condition=example.condition,
        )
