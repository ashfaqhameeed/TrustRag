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
    semantic_similarity_score: float | None = None
    scores_are_calibrated: bool = False
    explanation: str = ""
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
    unsupported_flag: bool = True
    hallucination_risk_label: Literal[
        "LOW_EVIDENCE_RISK",
        "UNSUPPORTED_CLAIM",
        "CONTRADICTED_BY_EVIDENCE",
        "CONFLICTING_EVIDENCE",
    ] = "UNSUPPORTED_CLAIM"
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    contradicting_chunk_ids: list[str] = Field(default_factory=list)
    is_conflicted: bool = False
    scores_are_calibrated: bool = False
    explanation: str = ""


class ConflictPair(BaseModel):
    chunk_a_id: str
    chunk_b_id: str
    contradiction_score: float
    score_ab: float | None = None
    score_ba: float | None = None
    aggregation_mode: Literal["max", "mean", "min"] = "max"
    snippet_a: str = ""
    snippet_b: str = ""
    scores_are_calibrated: bool = False
    explanation: str = ""


class CitationVerification(BaseModel):
    claim_id: str
    cited_chunk_id: str
    exists: bool
    lexical_relevance: float = 0.0
    nli_entailment_score: float | None = None
    is_supported_by_cited: bool | None = None
    citation_correct: bool = False
    scores_are_calibrated: bool = False
    explanation: str = ""


class VerificationSummary(BaseModel):
    config_id: str
    evidence_sufficiency_enabled: bool = False
    claim_verification_enabled: bool = False
    contradiction_detection_enabled: bool = False
    citation_verification_enabled: bool = False
    num_claims: int = 0
    num_supported_claims: int = 0
    num_unsupported_claims: int = 0
    num_contradicted_claims: int = 0
    unsupported_claim_rate: float | None = None
    has_conflict: bool = False
    max_conflict_score: float | None = None
    num_citations_checked: int = 0
    citation_existence_rate: float | None = None
    citation_correctness_rate: float | None = None
    preliminary_decision: str = "ANSWER"
    decision_reasons: list[str] = Field(default_factory=list)
    evidence_support_note: str = (
        "Evidence support reflects entailment by supplied passages, NOT guaranteed real-world truth. "
        "Raw NLI scores are NOT calibrated probabilities."
    )
    scores_are_calibrated: bool = False


class UncertaintyEstimate(BaseModel):
    active_signals: dict[str, float] = Field(default_factory=dict)
    active_weights: dict[str, float] = Field(default_factory=dict)
    raw_uncertainty: float = 0.0
    calibrated_confidence: float | None = None
    scores_are_calibrated: bool = False
    decision_action: Literal["ANSWER", "ANSWER_WITH_CAUTION", "ABSTAIN"] | None = None
    caution_threshold: float | None = None
    abstain_threshold: float | None = None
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
    served_answer: str | None = None
    generated_candidate_text: str | None = None
    abstained: bool = False
    refusal_reason: str | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    refusal_cited_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiencyResult | None = None
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    conflict_pairs: list[ConflictPair] = Field(default_factory=list)
    citation_verifications: list[CitationVerification] = Field(default_factory=list)
    verification_summary: VerificationSummary | None = None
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
