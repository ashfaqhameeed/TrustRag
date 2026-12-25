"""Configuration loading, validation, and 6-configuration ablation presets."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from trustrag.schemas import ConfigId
from trustrag.utils.env import (
    bootstrap_cache_env,
    get_default_cache_root,
    is_windows_drive_path,
    resolve_portable_path,
)


class ProjectConfig(BaseModel):
    name: str = "TrustRAG"
    title: str = (
        "TrustRAG: A Controlled Evaluation of Evidence Verification and "
        "Uncertainty-Aware Abstention in Retrieval-Augmented Generation"
    )
    seed: int = 42
    mode: Literal["baseline", "trustrag"] = "trustrag"
    config_id: ConfigId = "C3_trustrag_full"
    allow_mock_in_experiments: bool = False


class RuntimeConfig(BaseModel):
    device: str = "cpu"
    sequential_model_loading: bool = True
    unload_after_stage: bool = True
    max_ram_budget_gb: float = 6.0
    nli_batch_size: int = 8
    embedding_batch_size: int = 16
    reranker_batch_size: int = 8
    execution_backend: Literal["local", "colab"] = "local"


class CacheConfig(BaseModel):
    root: str = "D:/TrustRAG_cache"
    hf_home: str = "D:/TrustRAG_cache/huggingface"
    ollama_models: str = "D:/TrustRAG_cache/ollama_models"
    pip_cache_dir: str = "D:/TrustRAG_cache/pip"
    tmp_dir: str = "D:/TrustRAG_cache/tmp"
    enforce_before_imports: bool = True


class PathsConfig(BaseModel):
    raw_data: str = "data/raw"
    processed_data: str = "data/processed"
    benchmarks: str = "data/benchmarks"
    indices: str = "data/indices"
    results: str = "experiments/results"
    artifacts: str = "experiments/artifacts"
    failure_analysis_template: str = (
        "experiments/templates/failure_analysis_template.csv"
    )


class CheckpointingConfig(BaseModel):
    enabled: bool = True
    resume: bool = True
    checkpoint_every: int = 1
    checkpoint_dir: str = "experiments/results/checkpoints"


class DocumentProcessingConfig(BaseModel):
    chunk_strategy: Literal["fixed", "recursive"] = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64


class RetrievalConfig(BaseModel):
    strategy: Literal["dense", "sparse", "hybrid"] = "hybrid"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k_dense: int = 10
    top_k_sparse: int = 10
    top_k_fused: int = 8
    rrf_k: int = 60
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k_final: int = 5


class AdaptiveRetrievalConfig(BaseModel):
    enabled: bool = False
    max_rounds: int = 2
    trigger_uncertainty_threshold: float = 0.55
    expand_top_k_step: int = 5


class GenerationConfig(BaseModel):
    backend: Literal["ollama", "transformers", "mock"] = "ollama"
    model: str = "qwen2.5:1.5b"
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    local_files_only: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_keep_alive: str = "0"
    temperature: float = 0.0
    max_tokens: int = 256
    require_inline_citations: bool = True
    abstention_prompt_enabled: bool = True
    consistency_samples: int = 1


class EvidenceSufficiencyConfig(BaseModel):
    enabled: bool = True
    sufficiency_threshold: float = 0.50
    check_question_coverage: bool = True
    check_answer_span_signal: bool = True
    use_nli_sufficiency: bool = False  # Isolated by default (interrogative NLI OOD issue)
    use_lightweight_normalization: bool = True
    use_semantic_similarity: bool = False
    gate_mode: Literal["soft_signal", "hard_refusal"] = "soft_signal"


class ClaimVerificationConfig(BaseModel):
    enabled: bool = True
    entailment_threshold: float = 0.60


class ContradictionDetectionConfig(BaseModel):
    enabled: bool = True
    contradiction_threshold: float = 0.65
    aggregation: Literal["max", "mean", "min"] = "max"


class CitationVerificationConfig(BaseModel):
    enabled: bool = True


class VerificationConfig(BaseModel):
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    evidence_sufficiency: EvidenceSufficiencyConfig = Field(
        default_factory=EvidenceSufficiencyConfig
    )
    claim_verification: ClaimVerificationConfig = Field(
        default_factory=ClaimVerificationConfig
    )
    contradiction_detection: ContradictionDetectionConfig = Field(
        default_factory=ContradictionDetectionConfig
    )
    citation_verification: CitationVerificationConfig = Field(
        default_factory=CitationVerificationConfig
    )


class UncertaintyConfig(BaseModel):
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "evidence_sufficiency": 0.25,
            "claim_verification": 0.35,
            "contradiction": 0.25,
            "citation_validity": 0.15,
        }
    )
    refusal_threshold: float = 0.55  # Legacy alias retained for compatibility
    caution_threshold: float = 0.35  # Untuned placeholder — fit on dev set
    abstain_threshold: float = 0.55  # Untuned placeholder — fit on dev set
    min_evidence_score: float = 0.35
    missing_citation_penalty: float = 0.50
    claim_risk_mode: Literal["mean_non_entailment", "unsupported_rate"] = (
        "mean_non_entailment"
    )
    aggregation_family: Literal[
        "linear", "conflict_override", "nonlinear_interaction"
    ] = "linear"
    conflict_override_threshold: float = 0.65
    conflict_override_floor: float = 0.85
    calibrated_temperature: float | None = None
    calibration_source_status: str | None = None
    policy_mode: Literal["uncertainty_tiered", "legacy_rule_based"] = (
        "uncertainty_tiered"
    )
    hard_conflict_abstain: bool = False
    calibration_method: Literal["none", "temperature", "platt", "isotonic"] = (
        "temperature"
    )


class BootstrapConfig(BaseModel):
    enabled: bool = True
    n_resamples: int = 10000
    confidence_level: float = 0.95
    group_by: str = "base_question_id"


class ExperimentConfig(BaseModel):
    benchmark_mode: Literal["fixed_context", "adaptive_separate"] = "fixed_context"
    conditions: list[str] = Field(
        default_factory=lambda: ["complete", "partial", "missing", "contradictory"]
    )
    num_base_test_questions: int = 50
    configs: list[ConfigId] = Field(
        default_factory=lambda: [
            "C1_conventional_rag",
            "C2_prompt_abstention_rag",
            "C3_trustrag_full",
            "C4_no_evidence_sufficiency",
            "C5_no_claim_verification",
            "C6_no_contradiction_detection",
        ]
    )
    total_planned_test_evaluations: int = 1200
    leakage_group_key: str = "base_question_id"
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    failure_analysis_target_cases: int = 30


class EvaluationConfig(BaseModel):
    metrics: list[str] = Field(default_factory=list)


class TrustRAGConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    checkpointing: CheckpointingConfig = Field(default_factory=CheckpointingConfig)
    document_processing: DocumentProcessingConfig = Field(
        default_factory=DocumentProcessingConfig
    )
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    adaptive_retrieval: AdaptiveRetrievalConfig = Field(
        default_factory=AdaptiveRetrievalConfig
    )
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    def config_hash(self) -> str:
        """Compute deterministic SHA-256 hash of the resolved configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def apply_cache_env(self, *, override_existing: bool = False) -> dict[str, str]:
        """Enforce D-drive cache paths in the current process environment."""
        return bootstrap_cache_env(
            cache_overrides={
                "HF_HOME": self.cache.hf_home,
                "OLLAMA_MODELS": self.cache.ollama_models,
                "PIP_CACHE_DIR": self.cache.pip_cache_dir,
                "TMP": self.cache.tmp_dir,
                "TEMP": self.cache.tmp_dir,
            },
            override_existing=override_existing,
            create_dirs=True,
        )


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Apply recognized ``TRUSTRAG_*`` / ``OLLAMA_*`` env overrides cleanly."""
    data = json.loads(json.dumps(raw))
    project = data.setdefault("project", {})
    runtime = data.setdefault("runtime", {})
    cache = data.setdefault("cache", {})
    generation = data.setdefault("generation", {})
    retrieval = data.setdefault("retrieval", {})
    verification = data.setdefault("verification", {})

    if os.environ.get("TRUSTRAG_SEED"):
        project["seed"] = int(os.environ["TRUSTRAG_SEED"])
    if os.environ.get("TRUSTRAG_ALLOW_MOCK"):
        project["allow_mock_in_experiments"] = (
            os.environ["TRUSTRAG_ALLOW_MOCK"].strip().lower() == "true"
        )
    if os.environ.get("TRUSTRAG_DEVICE"):
        runtime["device"] = os.environ["TRUSTRAG_DEVICE"].strip()
    if os.environ.get("HF_HOME"):
        cache["hf_home"] = os.environ["HF_HOME"]
    if os.environ.get("OLLAMA_MODELS"):
        cache["ollama_models"] = os.environ["OLLAMA_MODELS"]
    if os.environ.get("PIP_CACHE_DIR"):
        cache["pip_cache_dir"] = os.environ["PIP_CACHE_DIR"]
    if os.environ.get("TMP"):
        cache["tmp_dir"] = os.environ["TMP"]
    if os.environ.get("TRUSTRAG_LLM_BACKEND"):
        generation["backend"] = os.environ["TRUSTRAG_LLM_BACKEND"].strip()
    if os.environ.get("TRUSTRAG_LLM_MODEL"):
        generation["model"] = os.environ["TRUSTRAG_LLM_MODEL"].strip()
    if os.environ.get("OLLAMA_BASE_URL"):
        generation["ollama_base_url"] = os.environ["OLLAMA_BASE_URL"].strip()
    if os.environ.get("OLLAMA_KEEP_ALIVE"):
        generation["ollama_keep_alive"] = os.environ["OLLAMA_KEEP_ALIVE"].strip()
    if os.environ.get("TRUSTRAG_LLM_TEMPERATURE"):
        generation["temperature"] = float(os.environ["TRUSTRAG_LLM_TEMPERATURE"])
    if os.environ.get("TRUSTRAG_LLM_MAX_TOKENS"):
        generation["max_tokens"] = int(os.environ["TRUSTRAG_LLM_MAX_TOKENS"])
    if os.environ.get("TRUSTRAG_EMBEDDING_MODEL"):
        retrieval["embedding_model"] = os.environ["TRUSTRAG_EMBEDDING_MODEL"].strip()
    if os.environ.get("TRUSTRAG_RERANKER_MODEL"):
        retrieval["reranker_model"] = os.environ["TRUSTRAG_RERANKER_MODEL"].strip()
    if os.environ.get("TRUSTRAG_LLM_DTYPE"):
        generation["dtype"] = os.environ["TRUSTRAG_LLM_DTYPE"].strip()
    if os.environ.get("TRUSTRAG_EXECUTION_BACKEND"):
        runtime["execution_backend"] = os.environ["TRUSTRAG_EXECUTION_BACKEND"].strip()
    if os.environ.get("TRUSTRAG_NLI_MODEL"):
        verification["nli_model"] = os.environ["TRUSTRAG_NLI_MODEL"].strip()
    return data


def _normalize_portable_cache_config(cfg: TrustRAGConfig) -> TrustRAGConfig:
    """Remap Windows drive cache paths cleanly when running on Linux / Colab."""
    if os.name == "nt":
        return cfg
    if is_windows_drive_path(cfg.cache.root):
        cfg.cache.root = str(get_default_cache_root())
    cfg.cache.hf_home = resolve_portable_path(
        cfg.cache.hf_home, fallback_under_cache="huggingface"
    )
    cfg.cache.ollama_models = resolve_portable_path(
        cfg.cache.ollama_models, fallback_under_cache="ollama_models"
    )
    cfg.cache.pip_cache_dir = resolve_portable_path(
        cfg.cache.pip_cache_dir, fallback_under_cache="pip"
    )
    cfg.cache.tmp_dir = resolve_portable_path(
        cfg.cache.tmp_dir, fallback_under_cache="tmp"
    )
    return cfg


def apply_config_preset(config: TrustRAGConfig, config_id: ConfigId) -> TrustRAGConfig:
    """Return a copy of ``config`` with module toggles matching ``config_id``.

    Preserves the exact 6-configuration experimental design from RESEARCH_DESIGN.md.
    Adaptive retrieval is forced ``False`` for controlled fixed-context presets.
    """
    cfg = config.model_copy(deep=True)
    cfg.project.config_id = config_id
    cfg.adaptive_retrieval.enabled = False

    if config_id == "C1_conventional_rag":
        cfg.project.mode = "baseline"
        cfg.generation.abstention_prompt_enabled = False
        cfg.verification.evidence_sufficiency.enabled = False
        cfg.verification.claim_verification.enabled = False
        cfg.verification.contradiction_detection.enabled = False
        cfg.verification.citation_verification.enabled = False
    elif config_id == "C2_prompt_abstention_rag":
        cfg.project.mode = "baseline"
        cfg.generation.abstention_prompt_enabled = True
        cfg.verification.evidence_sufficiency.enabled = False
        cfg.verification.claim_verification.enabled = False
        cfg.verification.contradiction_detection.enabled = False
        cfg.verification.citation_verification.enabled = False
    elif config_id == "C3_trustrag_full":
        cfg.project.mode = "trustrag"
        cfg.generation.abstention_prompt_enabled = True
        cfg.verification.evidence_sufficiency.enabled = True
        cfg.verification.claim_verification.enabled = True
        cfg.verification.contradiction_detection.enabled = True
        cfg.verification.citation_verification.enabled = True
    elif config_id == "C4_no_evidence_sufficiency":
        cfg.project.mode = "trustrag"
        cfg.generation.abstention_prompt_enabled = True
        cfg.verification.evidence_sufficiency.enabled = False
        cfg.verification.claim_verification.enabled = True
        cfg.verification.contradiction_detection.enabled = True
        cfg.verification.citation_verification.enabled = True
    elif config_id == "C5_no_claim_verification":
        cfg.project.mode = "trustrag"
        cfg.generation.abstention_prompt_enabled = True
        cfg.verification.evidence_sufficiency.enabled = True
        cfg.verification.claim_verification.enabled = False
        cfg.verification.contradiction_detection.enabled = True
        cfg.verification.citation_verification.enabled = True
    elif config_id == "C6_no_contradiction_detection":
        cfg.project.mode = "trustrag"
        cfg.generation.abstention_prompt_enabled = True
        cfg.verification.evidence_sufficiency.enabled = True
        cfg.verification.claim_verification.enabled = True
        cfg.verification.contradiction_detection.enabled = False
        cfg.verification.citation_verification.enabled = True
    else:
        raise ValueError(f"Unsupported config_id: {config_id!r}")

    return cfg


def load_config(
    config_path: str | Path = "configs/default.yaml",
    *,
    env_file: str | Path | None = None,
    enforce_cache_env: bool = True,
) -> TrustRAGConfig:
    """Load YAML configuration, apply env overrides, and optionally enforce cache env."""
    if enforce_cache_env:
        bootstrap_cache_env(env_file=env_file, create_dirs=True)

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    merged = _apply_env_overrides(raw)
    cfg = TrustRAGConfig.model_validate(merged)
    cfg = _normalize_portable_cache_config(cfg)

    if enforce_cache_env and cfg.cache.enforce_before_imports:
        cfg.apply_cache_env(override_existing=False)

    return cfg
