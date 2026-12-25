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
import os
import shutil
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
    """Return ``(short_commit, is_dirty)`` from Git, falling back to ``build_info.json``."""
    cwd = Path(repo_root) if repo_root else Path.cwd()
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(cwd),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        dirty_out = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(cwd),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        return commit, bool(dirty_out)
    except Exception:
        # Colab ZIP excludes .git/; read embedded build_info.json if present
        info_path = cwd / "build_info.json"
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                commit = str(info.get("git_commit") or "unknown")
                dirty = info.get("git_dirty")
                return commit, bool(dirty) if dirty is not None else None
            except Exception:
                pass
        return "unknown", None


def load_build_info(repo_root: str | Path | None = None) -> dict[str, Any] | None:
    """Load embedded ``build_info.json`` provenance if present."""
    root = Path(repo_root) if repo_root else Path.cwd()
    info_path = root / "build_info.json"
    if not info_path.is_file():
        return None
    return json.loads(info_path.read_text(encoding="utf-8"))


def write_resume_verification_artifact(
    output_path: str | Path,
    *,
    run_result: dict[str, Any],
    completed_before: int,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Persist machine-readable checkpoint resume verification stats as JSON."""
    ckpt = Path(checkpoint_path)
    seen_keys: set[str] = set()
    dup_keys = 0
    if ckpt.is_file():
        for raw_line in ckpt.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(obj.get("key") or "")
            if not key:
                continue
            if key in seen_keys:
                dup_keys += 1
            seen_keys.add(key)

    artifact = {
        "schema_version": "trustrag_resume_check_v1",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_result.get("run_id"),
        "config_hash": run_result.get("config_hash"),
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt) if ckpt.is_file() else None,
        "completed_before": int(completed_before),
        "executed_this_call": int(run_result.get("executed_this_call", 0)),
        "skipped_existing": int(run_result.get("skipped_existing", 0)),
        "completed_after": int(run_result.get("total_completed", 0)),
        "total_planned": int(run_result.get("total_planned", 0)),
        "duplicate_keys_detected": dup_keys,
        "resume_idempotent": (
            int(run_result.get("executed_this_call", 0)) == 0
            and int(run_result.get("skipped_existing", 0)) == int(completed_before)
            and dup_keys == 0
        ),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact


def restore_checkpoint_files(
    *,
    source_jsonl: str | Path,
    source_meta: str | Path,
    dest_checkpoint_path: str | Path,
    expected_config_hash: str,
    expected_manifest_sha256: str,
    expected_benchmark_sha256: str,
    expected_jsonl_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate and atomically restore a downloaded checkpoint into a fresh runtime.

    Enforces:
    - Exact ``expected_jsonl_sha256`` match (if supplied)
    - Exact ``config_hash``, ``manifest_sha256``, and ``benchmark_sha256`` match
      inside ``.meta.json``
    - Zero duplicate keys inside the JSONL checkpoint
    - Valid JSON on every line (skips only a single trailing truncated line if present)
    - Atomic replacement of destination checkpoint + metadata
    """
    src_j = Path(source_jsonl)
    src_m = Path(source_meta)
    dst_j = Path(dest_checkpoint_path)
    dst_m = dst_j.with_suffix(dst_j.suffix + ".meta.json")

    if not src_j.is_file():
        raise FileNotFoundError(f"Source checkpoint JSONL not found: {src_j}")
    if not src_m.is_file():
        raise FileNotFoundError(f"Source checkpoint metadata not found: {src_m}")

    actual_jsonl_sha = sha256_file(src_j)
    if expected_jsonl_sha256 and actual_jsonl_sha != expected_jsonl_sha256:
        raise ValueError(
            f"Checkpoint JSONL SHA-256 mismatch: expected={expected_jsonl_sha256}, actual={actual_jsonl_sha}"
        )

    meta = json.loads(src_m.read_text(encoding="utf-8"))
    for field, expected_val in (
        ("config_hash", expected_config_hash),
        ("manifest_sha256", expected_manifest_sha256),
        ("benchmark_sha256", expected_benchmark_sha256),
    ):
        stored = meta.get(field)
        if stored != expected_val:
            raise ValueError(
                f"Checkpoint compatibility mismatch on {field!r}: stored={stored!r}, expected={expected_val!r}"
            )

    raw_lines = src_j.read_text(encoding="utf-8").splitlines()
    seen_keys: set[str] = set()
    valid_lines: list[str] = []
    skipped_truncated_tail = False
    for idx, raw_line in enumerate(raw_lines):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            if idx == len(raw_lines) - 1:
                skipped_truncated_tail = True
                continue
            raise ValueError(f"Corrupt non-trailing line {idx + 1} in checkpoint JSONL: {exc}") from exc
        key = rec.get("key")
        if not key:
            raise ValueError(f"Missing 'key' at line {idx + 1} in checkpoint JSONL.")
        key_str = str(key)
        if key_str in seen_keys:
            raise ValueError(f"Duplicate checkpoint key detected during restore: {key_str!r}")
        seen_keys.add(key_str)
        valid_lines.append(line)

    dst_j.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = dst_j.with_suffix(dst_j.suffix + ".tmp")
    tmp_m = dst_m.with_suffix(dst_m.suffix + ".tmp")
    with tmp_j.open("w", encoding="utf-8") as fh:
        for line in valid_lines:
            fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    shutil.copy2(src_m, tmp_m)
    os.replace(tmp_j, dst_j)
    os.replace(tmp_m, dst_m)

    return {
        "restored_checkpoint_path": str(dst_j),
        "restored_meta_path": str(dst_m),
        "restored_records": len(valid_lines),
        "source_jsonl_sha256": actual_jsonl_sha,
        "restored_jsonl_sha256": sha256_file(dst_j),
        "skipped_truncated_tail": skipped_truncated_tail,
        "config_hash": expected_config_hash,
        "manifest_sha256": expected_manifest_sha256,
        "benchmark_sha256": expected_benchmark_sha256,
    }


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
    max_new_evaluations: int | None = None,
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
    completed_before = len(store)
    resolved_run_id = run_id or f"ctrl_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    git_commit, git_dirty = get_git_state(repo_root)
    build_info = load_build_info(repo_root)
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
        "build_source_version": build_info.get("source_version") if build_info else None,
        "build_info_present": build_info is not None,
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
    batch_limit_reached = False
    policy_status = str(manifest.get("policy_status", "exploratory_ai_reviewed_frozen"))

    from trustrag.pipeline import TrustRAGPipeline

    for cid in configs:
        if batch_limit_reached:
            break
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
            if max_new_evaluations is not None and executed >= int(max_new_evaluations):
                batch_limit_reached = True
                break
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

    total_planned = len(configs) * len(examples)
    total_completed = len(store)
    return {
        "run_id": resolved_run_id,
        "checkpoint_path": str(checkpoint_path),
        "meta_path": str(store.meta_path),
        "failures_path": str(failures_path) if failed else None,
        "config_hash": fingerprint,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "total_planned": total_planned,
        "completed_before": completed_before,
        "total_completed": total_completed,
        "remaining": max(0, total_planned - total_completed),
        "batch_limit_reached": batch_limit_reached,
        "max_new_evaluations": max_new_evaluations,
        "executed_this_call": executed,
        "skipped_existing": skipped,
        "failed_this_call": failed,
        "is_mock": is_mock_run,
        "per_config_temperatures": per_config_temps,
        "complete": total_completed == total_planned,
    }
