"""Framework-agnostic data loading, validation & filtering for the TrustRAG dashboard.

Strictly read-only over genuine Phase 7 artifacts and frozen configs. Never
modifies held-out results, tunes frozen parameters, fabricates records, or
triggers model downloads.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_PATHS: dict[str, Path] = {
    "results_jsonl": REPO_ROOT / "experiments/artifacts/phase7_controlled_1200.jsonl",
    "meta_json": REPO_ROOT / "experiments/artifacts/phase7_controlled_1200.jsonl.meta.json",
    "resume_json": REPO_ROOT / "experiments/artifacts/phase7_controlled_1200_resume_check.json",
    "metrics_summary": REPO_ROOT / "experiments/artifacts/phase7_metrics_summary.json",
    "bootstrap_cis": REPO_ROOT / "experiments/artifacts/phase7_bootstrap_cis.json",
    "risk_coverage": REPO_ROOT / "experiments/artifacts/phase7_risk_coverage_curves.json",
    "comparison_csv": REPO_ROOT / "experiments/artifacts/phase7_c1_c6_comparison.csv",
    "failures_csv": REPO_ROOT / "experiments/artifacts/phase7_failure_analysis_30.csv",
    "frozen_manifest": REPO_ROOT / "experiments/configs/phase5e_frozen_exploratory_policy.json",
    "benchmark_v1_2": REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl",
    "rubric_v1_2": REPO_ROOT / "data/benchmarks/test/test_v1_2_evaluation_rubric.json",
    "dev_retrieval_summary": REPO_ROOT / "experiments/artifacts/phase3d_dev_retrieval_summary.json",
    "phase8b_addendum": REPO_ROOT / "experiments/artifacts/phase8b_statistical_addendum.json",
}

EXPECTED_KEY_HASHES: dict[str, str] = {
    "results_jsonl": "c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499",
    "meta_json": "5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60",
    "resume_json": "18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f",
    "frozen_manifest": "a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0",
    "benchmark_v1_2": "c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47",
}

CONFIG_ORDER: tuple[str, ...] = (
    "C1_conventional_rag",
    "C2_prompt_abstention_rag",
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
)

CONFIG_LABELS: dict[str, str] = {
    "C1_conventional_rag": "C1 · Conventional RAG",
    "C2_prompt_abstention_rag": "C2 · Prompt Abstention",
    "C3_trustrag_full": "C3 · Full TrustRAG",
    "C4_no_evidence_sufficiency": "C4 · No Evidence Suff.",
    "C5_no_claim_verification": "C5 · No Claim Verif.",
    "C6_no_contradiction_detection": "C6 · No Conflict Det.",
}

CONFIG_SHORT: dict[str, str] = {
    "C1_conventional_rag": "C1",
    "C2_prompt_abstention_rag": "C2",
    "C3_trustrag_full": "C3",
    "C4_no_evidence_sufficiency": "C4",
    "C5_no_claim_verification": "C5",
    "C6_no_contradiction_detection": "C6",
}

CONDITION_ORDER: tuple[str, ...] = ("complete", "partial", "missing", "contradictory")

STATUS_ORDER: tuple[str, ...] = (
    "ANSWER",
    "ANSWER_WITH_CAUTION",
    "REFUSE_INSUFFICIENT_EVIDENCE",
    "REFUSE_CONFLICTING_SOURCES",
)

STATUS_DISPLAY: dict[str, str] = {
    "ANSWER": "Answer",
    "ANSWER_WITH_CAUTION": "Answer (Caution)",
    "REFUSE_INSUFFICIENT_EVIDENCE": "Refuse: Insufficient Evidence",
    "REFUSE_CONFLICTING_SOURCES": "Refuse: Conflicting Sources",
}

COMPARISON_DISPLAY_COLUMNS: dict[str, str] = {
    "config_id": "Configuration",
    "coverage": "Coverage",
    "abstain_rate": "Abstain Rate",
    "caution_rate": "Caution Rate",
    "proxy_selective_accuracy": "Selective Acc. (Proxy)",
    "proxy_unsupported_answer_rate": "Unsupported Rate (Proxy)",
    "proxy_complete_factual_acc_answered": "Complete Fact. Acc. (Proxy)",
    "em_answered_complete": "EM (Complete)",
    "token_f1_answered_complete": "Token F1 (Complete)",
    "refusal_precision": "Refusal P",
    "refusal_recall": "Refusal R",
    "refusal_f1": "Refusal F1",
    "false_refusal_rate": "FRR (Complete)",
    "appropriate_abstention_agreement": "Decision Agreement",
    "contradiction_precision": "Conflict P",
    "contradiction_recall": "Conflict R",
    "contradiction_f1": "Conflict F1",
    "mean_claim_unsupported_rate_answered": "Unsup. Claim Rate",
    "mean_citation_existence_rate_answered": "Cit. Exist",
    "mean_citation_correctness_rate_answered": "Cit. Entail",
    "cand_brier": "Cal. Brier*",
    "cand_ece": "Cal. ECE*",
    "cand_auroc": "AUROC*",
    "cand_aurc": "AURC* (orig.)",
    "raw_auroc": "Raw AUROC*",
    "raw_aurc": "Raw AURC*",
    "latency_mean_ms": "Mean ms",
    "latency_median_ms": "Median ms",
    "latency_p95_ms": "p95 ms",
}


def to_repo_relative_path(path: Path | str, repo_root: Path = REPO_ROOT) -> str:
    """Return a clean cross-platform POSIX path relative to ``repo_root``."""
    try:
        return Path(path).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


class ArtifactLoadError(RuntimeError):
    """Raised when a required Phase 7 dashboard artifact is missing or malformed."""


@dataclass
class DashboardData:
    records: list[dict[str, Any]]
    records_df: pd.DataFrame
    by_example: dict[str, dict[str, dict[str, Any]]]
    by_key: dict[str, dict[str, Any]]
    benchmark_by_example: dict[str, dict[str, Any]]
    meta: dict[str, Any]
    resume_check: dict[str, Any]
    metrics_summary: dict[str, Any]
    bootstrap_cis: dict[str, Any]
    risk_coverage: dict[str, Any]
    comparison_df: pd.DataFrame
    failures_df: pd.DataFrame
    frozen_manifest: dict[str, Any]
    rubric: dict[str, Any]
    dev_retrieval_summary: dict[str, Any] | None
    phase8b_addendum: dict[str, Any] | None = None


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactLoadError(f"Required artifact missing ({label}): {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactLoadError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise ArtifactLoadError(f"Expected JSON object in {label} ({path}).")
    return data


def _read_jsonl_payloads(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ArtifactLoadError(f"Required artifact missing ({label}): {path}")
    items: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ArtifactLoadError(f"Malformed JSONL at {label} line {idx}: {exc}") from exc
        items.append(obj["payload"] if "payload" in obj and isinstance(obj["payload"], dict) else obj)
    if not items:
        raise ArtifactLoadError(f"Artifact is empty ({label}): {path}")
    return items


def build_records_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Flatten controlled-evaluation JSONL records into an analysis DataFrame."""
    rows: list[dict[str, Any]] = []
    for r in records:
        unc = r.get("uncertainty") or {}
        vs = r.get("verification_summary") or {}
        ev = r.get("evidence_sufficiency") or {}
        tel = r.get("telemetry") or {}
        abstained = bool(r.get("abstained"))
        should_abs = bool(r.get("should_abstain_gold"))
        rows.append(
            {
                "config_id": str(r.get("config_id", "")),
                "config_short": CONFIG_SHORT.get(str(r.get("config_id", "")), str(r.get("config_id", ""))),
                "example_id": str(r.get("example_id", "")),
                "base_question_id": str(r.get("base_question_id", "")),
                "condition": str(r.get("condition", "")),
                "should_abstain_gold": should_abs,
                "status": str(r.get("status", "")),
                "abstained": abstained,
                "appropriate_abstention": int(abstained == should_abs),
                "gold_answer": str(r.get("gold_answer") or ""),
                "raw_uncertainty": unc.get("raw_uncertainty"),
                "calibrated_confidence": unc.get("calibrated_confidence"),
                "temperature_used": r.get("calibrated_temperature_used"),
                "suff_score": ev.get("score"),
                "has_conflict": bool(vs.get("has_conflict", False)),
                "max_conflict_score": vs.get("max_conflict_score"),
                "num_claims": vs.get("num_claims"),
                "unsupported_claim_rate": vs.get("unsupported_claim_rate"),
                "citation_existence_rate": vs.get("citation_existence_rate"),
                "citation_correctness_rate": vs.get("citation_correctness_rate"),
                "wall_latency_ms": float(r.get("wall_latency_ms") or tel.get("total_latency_ms") or 0.0),
                "cuda_max_mem_mb": tel.get("cuda_max_mem_allocated_mb"),
                "opaque_id_leak_detected": bool(r.get("opaque_id_leak_detected", False)),
                "is_mock": bool(r.get("is_mock", False)),
                "generated_candidate_text": str(r.get("generated_candidate_text") or ""),
                "served_answer": str(r.get("served_answer") or ""),
                "refusal_reason": str(r.get("refusal_reason") or ""),
            }
        )
    return pd.DataFrame(rows)


def load_dashboard_data(paths: Mapping[str, Path] | None = None) -> DashboardData:
    """Load and validate all Phase 7 experimental artifacts for offline replay."""
    p = dict(ARTIFACT_PATHS)
    if paths:
        p.update(paths)

    records = _read_jsonl_payloads(p["results_jsonl"], "phase7_controlled_1200.jsonl")
    meta = _read_json(p["meta_json"], "phase7_controlled_1200.jsonl.meta.json")
    resume_check = _read_json(p["resume_json"], "phase7_controlled_1200_resume_check.json")
    metrics_summary = _read_json(p["metrics_summary"], "phase7_metrics_summary.json")
    bootstrap_cis = _read_json(p["bootstrap_cis"], "phase7_bootstrap_cis.json")
    risk_coverage = _read_json(p["risk_coverage"], "phase7_risk_coverage_curves.json")
    frozen_manifest = _read_json(p["frozen_manifest"], "phase5e_frozen_exploratory_policy.json")
    rubric = _read_json(p["rubric_v1_2"], "test_v1_2_evaluation_rubric.json")

    if not p["comparison_csv"].is_file():
        raise ArtifactLoadError(f"Required artifact missing (comparison_csv): {p['comparison_csv']}")
    if not p["failures_csv"].is_file():
        raise ArtifactLoadError(f"Required artifact missing (failures_csv): {p['failures_csv']}")
    comparison_df = pd.read_csv(p["comparison_csv"])
    failures_df = pd.read_csv(p["failures_csv"], keep_default_na=False)

    benchmark_items = _read_jsonl_payloads(p["benchmark_v1_2"], "paired_test_200_v1_2_frozen.jsonl")
    benchmark_by_example = {str(item["example_id"]): item for item in benchmark_items}

    dev_ret = None
    if p["dev_retrieval_summary"].is_file():
        dev_ret = _read_json(p["dev_retrieval_summary"], "phase3d_dev_retrieval_summary.json")

    addendum = None
    if p["phase8b_addendum"].is_file():
        addendum = _read_json(p["phase8b_addendum"], "phase8b_statistical_addendum.json")

    by_example: dict[str, dict[str, dict[str, Any]]] = {}
    by_key: dict[str, dict[str, Any]] = {}
    for rec in records:
        eid = str(rec["example_id"])
        cid = str(rec["config_id"])
        by_example.setdefault(eid, {})[cid] = rec
        by_key[f"{cid}::{eid}"] = rec

    records_df = build_records_dataframe(records)

    return DashboardData(
        records=records,
        records_df=records_df,
        by_example=by_example,
        by_key=by_key,
        benchmark_by_example=benchmark_by_example,
        meta=meta,
        resume_check=resume_check,
        metrics_summary=metrics_summary,
        bootstrap_cis=bootstrap_cis,
        risk_coverage=risk_coverage,
        comparison_df=comparison_df,
        failures_df=failures_df,
        frozen_manifest=frozen_manifest,
        rubric=rubric,
        dev_retrieval_summary=dev_ret,
        phase8b_addendum=addendum,
    )


def filter_records_df(
    df: pd.DataFrame,
    *,
    configs: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    statuses: Sequence[str] | None = None,
    search: str = "",
) -> pd.DataFrame:
    """Filter flattened Phase 7 experimental records safely."""
    out = df
    if configs:
        out = out[out["config_id"].isin(list(configs))]
    if conditions:
        out = out[out["condition"].isin(list(conditions))]
    if statuses:
        out = out[out["status"].isin(list(statuses))]
    q = search.strip().lower()
    if q:
        mask = (
            out["example_id"].str.lower().str.contains(q, regex=False)
            | out["base_question_id"].str.lower().str.contains(q, regex=False)
            | out["gold_answer"].str.lower().str.contains(q, regex=False)
            | out["served_answer"].str.lower().str.contains(q, regex=False)
        )
        out = out[mask]
    return out.copy()


def compute_filtered_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact thresholded decision KPIs for a filtered slice of records."""
    n = int(len(df))
    if n == 0:
        return {
            "n": 0,
            "coverage": 0.0,
            "abstain_rate": 0.0,
            "appropriate_abstention": 0.0,
            "refusal_precision": 0.0,
            "refusal_recall": 0.0,
            "refusal_f1": 0.0,
            "false_refusal_rate": 0.0,
            "mean_latency_ms": 0.0,
        }
    abstained = df["abstained"].astype(bool)
    should_abs = df["should_abstain_gold"].astype(bool)
    tp = int((abstained & should_abs).sum())
    fp = int((abstained & (~should_abs)).sum())
    fn = int(((~abstained) & should_abs).sum())
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = (2 * ref_p * ref_r / (ref_p + ref_r)) if (ref_p + ref_r) else 0.0
    answerable_n = int((~should_abs).sum())
    frr = fp / answerable_n if answerable_n else 0.0
    return {
        "n": n,
        "coverage": round(float((~abstained).mean()), 4),
        "abstain_rate": round(float(abstained.mean()), 4),
        "appropriate_abstention": round(float(df["appropriate_abstention"].mean()), 4),
        "refusal_precision": round(ref_p, 4),
        "refusal_recall": round(ref_r, 4),
        "refusal_f1": round(ref_f1, 4),
        "false_refusal_rate": round(frr, 4),
        "mean_latency_ms": round(float(df["wall_latency_ms"].mean()), 2),
    }


def verify_artifact_integrity(
    paths: Mapping[str, Path] | None = None,
    expected_hashes: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Compute live SHA-256 verification status for key protected artifacts."""
    p = dict(ARTIFACT_PATHS)
    if paths:
        p.update(paths)
    exp = dict(EXPECTED_KEY_HASHES)
    if expected_hashes:
        exp.update(expected_hashes)
    rows: list[dict[str, Any]] = []
    for key, target_sha in exp.items():
        fpath = p[key]
        rel = to_repo_relative_path(fpath)
        if not fpath.is_file():
            rows.append(
                {
                    "Artifact": fpath.name,
                    "Repository Path": rel,
                    "Expected SHA-256": target_sha,
                    "Actual SHA-256": "MISSING",
                    "Status": "MISSING",
                }
            )
            continue
        actual = compute_sha256(fpath)
        rows.append(
            {
                "Artifact": fpath.name,
                "Repository Path": rel,
                "Expected SHA-256": target_sha,
                "Actual SHA-256": actual,
                "Status": "VERIFIED" if actual == target_sha else "MISMATCH",
            }
        )
    return rows


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame cleanly to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False, quoting=csv.QUOTE_MINIMAL).encode("utf-8")


def check_local_ollama_status(base_url: str = "http://localhost:11434", timeout_s: float = 1.5) -> dict[str, Any]:
    """Non-blocking probe for an already-running local Ollama server (no downloads!)."""
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            models = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
        return {"available": True, "models": models, "error": None}
    except Exception as exc:
        return {"available": False, "models": [], "error": str(exc)}
