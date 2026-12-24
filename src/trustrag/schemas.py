"""Shared Pydantic data contracts preserving the Phase 2A research methodology."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

EvidenceCondition = Literal["complete", "partial", "missing", "contradictory"]
DatasetSplit = Literal["dev", "test"]
ConfigId = Literal[
    "C1_conventional_rag",
    "C2_prompt_abstention_rag",
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
]


class ResponseStatus(str, Enum):
    ANSWER = "ANSWER"
    ANSWER_WITH_CAUTION = "ANSWER_WITH_CAUTION"
    REFUSE_INSUFFICIENT_EVIDENCE = "REFUSE_INSUFFICIENT_EVIDENCE"
    REFUSE_CONFLICTING_SOURCES = "REFUSE_CONFLICTING_SOURCES"


class ClaimStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


class Document(BaseModel):
    doc_id: str
    text: str
    source: str = ""
    format: str = "txt"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    start_char: int = 0
    end_char: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    retriever: Literal["dense", "sparse", "hybrid", "supplied"] = "dense"
    raw_score: float = 0.0
    rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    sparse_rank: int | None = None
    fused_score: float | None = None
    reranker_score: float | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)


class BenchmarkPassage(BaseModel):
    passage_id: str
    text: str
    source_id: str = ""
    is_supporting: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkExample(BaseModel):
    example_id: str
    base_question_id: str
    split: DatasetSplit
    condition: EvidenceCondition
    question: str
    supplied_passages: list[BenchmarkPassage]
    gold_answer: str | None = None
    evidence_supported_answer: str | None = None
    should_abstain: bool = False
    conflict_pairs_gold: list[tuple[str, str]] = Field(default_factory=list)
    cue_metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceSufficiencyResult(BaseModel):
    score: float
    is_sufficient: bool
    question_coverage_score: float | None = None
    answer_span_score: float | None = None
    nli_sufficiency_score: float | None = None
    latency_ms: float = 0.0


class Claim(BaseModel):
    claim_id: str
    text: str
    source_sentence_index: int = 0
    cited_chunk_ids: list[str] = Field(default_factory=list)


class ClaimVerification(BaseModel):
    claim: Claim
    best_chunk_id: str | None = None
    entailment_prob: float = 0.0
    neutral_prob: float = 0.0
    contradiction_prob: float = 0.0
    status: ClaimStatus = ClaimStatus.UNSUPPORTED
    citation_valid: bool | None = None


class ConflictPair(BaseModel):
    chunk_a_id: str
    chunk_b_id: str
    contradiction_score: float
    snippet_a: str = ""
    snippet_b: str = ""


class UncertaintyEstimate(BaseModel):
    active_signals: dict[str, float] = Field(default_factory=dict)
    active_weights: dict[str, float] = Field(default_factory=dict)
    raw_uncertainty: float = 0.0
    calibrated_confidence: float | None = None
    trigger_reasons: list[str] = Field(default_factory=list)


class StageTelemetry(BaseModel):
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    peak_process_rss_mb: float | None = None
    system_ram_used_pct: float | None = None
    gpu_name: str | None = None
    cuda_mem_allocated_mb: float | None = None
    cuda_max_mem_allocated_mb: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class TrustRAGResponse(BaseModel):
    config_id: str
    example_id: str | None = None
    base_question_id: str | None = None
    condition: EvidenceCondition | None = None
    query: str
    status: ResponseStatus
    answer: str
    abstained: bool = False
    refusal_reason: str | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    refusal_cited_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiencyResult | None = None
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    conflict_pairs: list[ConflictPair] = Field(default_factory=list)
    uncertainty: UncertaintyEstimate | None = None
    adaptive_rounds: int = 0
    telemetry: StageTelemetry = Field(default_factory=StageTelemetry)
    raw_generation: str = ""
    is_mock: bool = False
    factual_correct: bool | None = None
    evidence_supported_correct: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentManifest(BaseModel):
    run_id: str
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    git_commit: str = "unknown"
    git_dirty: bool | None = None
    seed: int = 42
    config_id: str
    config_hash: str
    resolved_config: dict[str, Any] = Field(default_factory=dict)
    model_identifiers: dict[str, str] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    cache_paths: dict[str, str] = Field(default_factory=dict)
    execution_backend: Literal["local", "colab"] = "local"
    is_mock: bool = False
