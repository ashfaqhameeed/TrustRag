"""Frozen-policy C1-C6 controlled-evidence evaluation runner (Phase 6A/7).

Key invariants:
- Single source of truth for loading ``phase5e_frozen_exploratory_policy.json``
  and applying each ablation's **independently fitted temperature** (C3-C6) while
  keeping C1/C2 baselines identical (shared generation model/seed/temp/evidence).
- Strictly separates controlled fixed-context evaluation (``adaptive_retrieval.enabled=False``)
  from end-to-end retrieval experiments.
- Atomic JSONL checkpointing & resumption via :class:`JSONLCheckpointStore` with
  unique ``run_id``, SHA-256 verification, and separate failure logging.
- Gold answers, ``should_abstain``, and ``conflict_pairs_gold`` are attached **only
  after** ``pipeline.run_example(example)`` completes — never passed to models.
- Never silently marks mock outputs as real experimental findings.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from trustrag.config import TrustRAGConfig, apply_config_preset
from trustrag.evaluation.benchmark_validator import load_benchmark_jsonl
from trustrag.evaluation.phase4c_diagnostics import (
    check_opaque_id_leakage,
    inspect_citation_format,
)
from trustrag.generation.llm_client import LLMClient
from trustrag.schemas import BenchmarkExample, ConfigId, TrustRAGResponse
from trustrag.utils.checkpoint import JSONLCheckpointStore
from trustrag.utils.profiling import get_hardware_summary
from trustrag.utils.seeding import set_global_seed
from trustrag.verification.nli_backend import NLIBackend

ALL_SIX_CONFIGS: tuple[ConfigId, ...] = (
    "C1_conventional_rag",
    "C2_prompt_abstention_rag",
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
)

ABLATION_CONFIGS: tuple[ConfigId, ...] = (
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_state(repo_root: str | Path | None = None) -> tuple[str, bool | None]:
    cwd = str(repo_root) if repo_root else None
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=cwd,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        dirty_out = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        return commit, bool(dirty_out)
    except Exception:
        return "unknown", None


def load_frozen_policy_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Frozen policy manifest not found: {p}")
    manifest = json.loads(p.read_text(encoding="utf-8"))
    required_keys = {"manifest_version", "selected_policy", "c3_c6_ablations"}
    missing = required_keys - set(manifest.keys())
    if missing:
        raise ValueError(f"Frozen policy manifest missing required keys: {sorted(missing)}")
    return manifest


def build_config_for_frozen_ablation(
    base_config: TrustRAGConfig,
    manifest: dict[str, Any],
    config_id: ConfigId,
) -> TrustRAGConfig:
    """Return resolved config for ``config_id`` using frozen Phase 5E manifest.

    - Enforces ``adaptive_retrieval.enabled = False`` and ``benchmark_mode = "fixed_context"``.
    - Leaves ``C1`` and ``C2`` baselines untouched (only applies preset toggles).
    - For ``C3``–``C6``, strictly injects the frozen policy hyperparameters and
      **that ablation's own independently fitted temperature**.
    """
    cfg = apply_config_preset(base_config, config_id)
    cfg.adaptive_retrieval.enabled = False
    cfg.experiment.benchmark_mode = "fixed_context"

    if config_id in {"C1_conventional_rag", "C2_prompt_abstention_rag"}:
        return cfg

    pol = manifest["selected_policy"]
    ablations = manifest["c3_c6_ablations"]
    if config_id not in ablations:
        raise ValueError(f"Config {config_id!r} missing from frozen manifest c3_c6_ablations.")
    ab_entry = ablations[config_id]
    temp = ab_entry.get("fitted_temperature")
    if temp is None or float(temp) <= 0.0:
        raise ValueError(f"Invalid fitted_temperature for {config_id!r}: {temp!r}")

    # Verification settings matching frozen Phase 5E policy
    cfg.verification.evidence_sufficiency.gate_mode = "soft_signal"
    cfg.verification.evidence_sufficiency.use_nli_sufficiency = False
    cfg.verification.evidence_sufficiency.use_lightweight_normalization = True
    cfg.verification.contradiction_detection.aggregation = pol["conflict_aggregation"]

    # Uncertainty estimator & decision policy settings matching frozen Phase 5E manifest
    cfg.uncertainty.weights = dict(pol["weights"])
    cfg.uncertainty.missing_citation_penalty = float(pol["missing_citation_penalty"])
    cfg.uncertainty.claim_risk_mode = pol["claim_risk_mode"]
    cfg.uncertainty.aggregation_family = pol["aggregation_family"]
    cfg.uncertainty.conflict_override_threshold = float(pol["conflict_override_threshold"])
    cfg.uncertainty.conflict_override_floor = float(pol["conflict_override_floor"])
    cfg.uncertainty.calibration_method = pol["calibration_method"]
    cfg.uncertainty.caution_threshold = float(pol["caution_threshold"])
    cfg.uncertainty.abstain_threshold = float(pol["calibrated_abstain_threshold"])
    cfg.uncertainty.refusal_threshold = float(pol["calibrated_abstain_threshold"])
    cfg.uncertainty.policy_mode = "uncertainty_tiered"
    cfg.uncertainty.hard_conflict_abstain = False
    cfg.uncertainty.calibrated_temperature = float(temp)
    cfg.uncertainty.calibration_source_status = str(
        manifest.get("policy_status", "exploratory_ai_reviewed_frozen")
    )
    return cfg


def compute_run_fingerprint(
    *,
    base_config: TrustRAGConfig,
    manifest_sha256: str,
    benchmark_sha256: str,
    configs: Sequence[ConfigId],
    seed: int,
    per_config_temps: dict[str, float | None],
) -> str:
    payload = {
        "base_config_hash": base_config.config_hash(),
        "manifest_sha256": manifest_sha256,
        "benchmark_sha256": benchmark_sha256,
        "configs": list(configs),
        "seed": int(seed),
        "per_config_temps": per_config_temps,
        "benchmark_mode": "fixed_context",
        "adaptive_retrieval_enabled": False,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def serialize_controlled_record(
    resp: TrustRAGResponse,
    example: BenchmarkExample,
    *,
    run_id: str,
    policy_status: str,
    manifest_version: str,
    calibrated_temperature_used: float | None,
    wall_latency_ms: float,
) -> dict[str, Any]:
    """Serialize one completed controlled-evidence evaluation record.

    Gold benchmark fields are attached **strictly post-inference**.
    """
    omap = resp.metadata.get("opaque_id_map") or {}
    cit_diag = (
        inspect_citation_format(resp.raw_generation or "", list(omap.keys()))
        if resp.config_id not in {"C1_conventional_rag", "C2_prompt_abstention_rag"}
        else None
    )
    return {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_id": resp.config_id,
        "example_id": example.example_id,
        "base_question_id": example.base_question_id,
        "split": example.split,
        "condition": example.condition,
        "benchmark_mode": "fixed_context",
        "annotation_status": example.cue_metadata.get("annotation_status"),
        "policy_status": policy_status,
        "manifest_version": manifest_version,
        "calibrated_temperature_used": calibrated_temperature_used,
        # Post-inference gold evaluation targets (never passed to models)
        "should_abstain_gold": example.should_abstain,
        "gold_answer": example.gold_answer,
        "evidence_supported_answer": example.evidence_supported_answer,
        "conflict_pairs_gold": [list(pair) for pair in example.conflict_pairs_gold],
        # Pipeline outputs
        "status": resp.status.value,
        "abstained": resp.abstained,
        "served_answer": resp.served_answer,
        "generated_candidate_text": resp.generated_candidate_text,
        "raw_generation": resp.raw_generation,
        "refusal_reason": resp.refusal_reason,
        "cited_chunk_ids": resp.cited_chunk_ids,
        "refusal_cited_chunk_ids": resp.refusal_cited_chunk_ids,
        "opaque_id_leak_detected": check_opaque_id_leakage(omap) if omap else False,
        "citation_diagnostics": cit_diag,
        "evidence_sufficiency": (
            resp.evidence_sufficiency.model_dump() if resp.evidence_sufficiency else None
        ),
        "conflict_pairs": [cp.model_dump() for cp in resp.conflict_pairs],
        "all_conflict_pairs": resp.metadata.get("all_conflict_pairs", []),
        "conflict_aggregation_summary": resp.metadata.get("conflict_aggregation_summary"),
        "claim_verifications": [cv.model_dump() for cv in resp.claim_verifications],
        "citation_verifications": [cit.model_dump() for cit in resp.citation_verifications],
        "uncertainty": resp.uncertainty.model_dump() if resp.uncertainty else None,
        "verification_summary": (
            resp.verification_summary.model_dump() if resp.verification_summary else None
        ),
        "scores_are_calibrated": (
            bool(resp.uncertainty.scores_are_calibrated) if resp.uncertainty else False
        ),
        "telemetry": resp.telemetry.model_dump(),
        "wall_latency_ms": round(wall_latency_ms, 3),
        "is_mock": bool(resp.is_mock),
        "factual_correct": None,
        "evidence_supported_correct": None,
    }


def run_controlled_evaluation(
    *,
    base_config: TrustRAGConfig,
    manifest_path: str | Path,
    benchmark_path: str | Path,
    checkpoint_path: str | Path,
    llm_client: LLMClient,
    nli_backend: NLIBackend | None = None,
    configs: Sequence[ConfigId] = ALL_SIX_CONFIGS,
    max_examples: int | None = None,
    allow_mock: bool = False,
    pilot_forbid_test_split: bool = False,
    continue_on_error: bool = False,
    sync_fn: Callable[[], None] | None = None,
    repo_root: str | Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute or resume a frozen-policy controlled-evidence evaluation run."""
    if not allow_mock:
        if getattr(llm_client, "is_mock", False):
            raise ValueError("Refusing to run controlled evaluation with mock LLM (pass allow_mock=True for tests only).")
        if nli_backend is not None and getattr(nli_backend, "is_mock", False):
            raise ValueError("Refusing to run controlled evaluation with mock NLI backend (pass allow_mock=True for tests only).")

    needs_nli = any(c in ABLATION_CONFIGS for c in configs)
    if needs_nli and nli_backend is None:
        raise ValueError("nli_backend is required when running C3-C6 configurations.")

    manifest = load_frozen_policy_manifest(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    benchmark_sha = sha256_file(benchmark_path)
    examples = load_benchmark_jsonl(benchmark_path)

    if pilot_forbid_test_split and any(ex.split == "test" for ex in examples):
        raise ValueError(
            "Pilot guard triggered: refusing to run pilot execution on held-out 'test' split!"
        )
    if max_examples is not None:
        examples = examples[: int(max_examples)]
    if not examples:
        raise ValueError(f"No benchmark examples loaded from {benchmark_path}")

    set_global_seed(base_config.project.seed, include_torch=False)

    resolved_configs: dict[ConfigId, TrustRAGConfig] = {}
    per_config_temps: dict[str, float | None] = {}

    for cid in configs:
        rc = build_config_for_frozen_ablation(base_config, manifest, cid)
        resolved_configs[cid] = rc
        per_config_temps[cid] = (
            rc.uncertainty.calibrated_temperature if cid in ABLATION_CONFIGS else None
        )

    fingerprint = compute_run_fingerprint(
        base_config=base_config,
        manifest_sha256=manifest_sha,
        benchmark_sha256=benchmark_sha,
        configs=configs,
        seed=base_config.project.seed,
        per_config_temps=per_config_temps,
    )

    store = JSONLCheckpointStore(checkpoint_path, expected_config_hash=fingerprint)
    resolved_run_id = run_id or f"ctrl_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    git_commit, git_dirty = get_git_state(repo_root)
    is_mock_run = bool(
        getattr(llm_client, "is_mock", False)
        or (nli_backend is not None and getattr(nli_backend, "is_mock", False))
    )

    meta = {
        "run_id": resolved_run_id,
        "config_hash": fingerprint,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "benchmark_file": str(benchmark_path),
        "benchmark_sha256": benchmark_sha,
        "num_examples": len(examples),
        "configs": list(configs),
        "total_planned_evaluations": len(configs) * len(examples),
        "manifest_file": str(manifest_path),
        "manifest_version": manifest["manifest_version"],
        "manifest_sha256": manifest_sha,
        "policy_status": manifest.get("policy_status", "exploratory_ai_reviewed_frozen"),
        "human_verified": False,
        "confirmatory": False,
        "seed": base_config.project.seed,
        "benchmark_mode": "fixed_context",
        "adaptive_retrieval_enabled": False,
        "generator_model": base_config.generation.model,
        "nli_model": manifest.get("provenance", {}).get("nli_model", base_config.verification.nli_model),
        "per_config_temperatures": per_config_temps,
        "is_mock": is_mock_run,
        "hardware": get_hardware_summary(),
    }
    if not store.meta_path.is_file():
        store.write_meta(meta)

    failures_path = Path(checkpoint_path).with_suffix(".failures.jsonl")
    executed = 0
    skipped = 0
    failed = 0
    policy_status = str(manifest.get("policy_status", "exploratory_ai_reviewed_frozen"))

    from trustrag.pipeline import TrustRAGPipeline

    for cid in configs:
        rc = resolved_configs[cid]
        pipe = TrustRAGPipeline(
            rc,
            llm_client,
            config_id=cid,
            nli_backend=nli_backend if cid in ABLATION_CONFIGS else None,
            allow_mock=allow_mock,
        )
        for ex in examples:
            if store.has(cid, ex.example_id):
                skipped += 1
                continue
            try:
                if sync_fn is not None:
                    sync_fn()
                t0 = time.perf_counter()
                resp = pipe.run_example(ex)
                if sync_fn is not None:
                    sync_fn()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                record = serialize_controlled_record(
                    resp,
                    ex,
                    run_id=resolved_run_id,
                    policy_status=policy_status,
                    manifest_version=str(manifest["manifest_version"]),
                    calibrated_temperature_used=per_config_temps[cid],
                    wall_latency_ms=wall_ms,
                )
                store.append(cid, ex.example_id, record)
                executed += 1
            except Exception as exc:
                failed += 1
                fail_entry = {
                    "run_id": resolved_run_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "config_id": cid,
                    "example_id": ex.example_id,
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                }
                with failures_path.open("a", encoding="utf-8") as ff:
                    ff.write(json.dumps(fail_entry, ensure_ascii=False) + "\n")
                    ff.flush()
                if not continue_on_error:
                    raise

    return {
        "run_id": resolved_run_id,
        "checkpoint_path": str(checkpoint_path),
        "meta_path": str(store.meta_path),
        "failures_path": str(failures_path) if failed else None,
        "config_hash": fingerprint,
        "total_planned": len(configs) * len(examples),
        "total_completed": len(store),
        "executed_this_call": executed,
        "skipped_existing": skipped,
        "failed_this_call": failed,
        "is_mock": is_mock_run,
        "per_config_temperatures": per_config_temps,
        "complete": len(store) == len(configs) * len(examples),
    }
