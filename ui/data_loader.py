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
    "phase9a_demo_16": REPO_ROOT / "experiments/artifacts/phase9a_end_to_end_demo_16.jsonl",
    "phase9a_demo_summary": REPO_ROOT / "experiments/artifacts/phase9a_end_to_end_demo_16_summary.json",
    "phase9a_custom_query": REPO_ROOT / "experiments/artifacts/phase9a_custom_query_result.json",
    "phase9c_metrics": REPO_ROOT / "experiments/artifacts/phase9c_metrics_summary.json",
}

EXPECTED_KEY_HASHES: dict[str, str] = {
    "results_jsonl": "c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499",
    "meta_json": "5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60",
    "resume_json": "18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f",
    "frozen_manifest": "a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0",
    "benchmark_v1_2": "c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47",
    "phase9a_demo_16": "e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020",
    "phase9a_demo_summary": "856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d",
    "phase9a_custom_query": "43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84",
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

SIMPLE_STATUS_DISPLAY: dict[str, str] = {
    "ANSWER": "Answer available",
    "ANSWER_WITH_CAUTION": "Answer with caution",
    "REFUSE_INSUFFICIENT_EVIDENCE": "Not enough information",
    "REFUSE_CONFLICTING_SOURCES": "Conflicting information detected",
}

SIMPLE_CONDITION_LABELS: dict[str, str] = {
    "complete": "Reliable supporting information",
    "partial": "Incomplete information",
    "missing": "Missing information",
    "contradictory": "Conflicting information",
}

SIMPLE_CONDITION_DESCRIPTIONS: dict[str, str] = {
    "complete": "One clear source directly supports the answer.",
    "partial": "Sources stay on the right topic but leave out the deciding fact.",
    "missing": "No source actually contains the answer.",
    "contradictory": "Two sources disagree directly about the asked fact.",
}

# Curated scenarios spanning all 4 evidence conditions, including successes AND failures.
SCENARIO_PRESETS: tuple[dict[str, str], ...] = (
    {
        "group": "complete",
        "outcome": "Success",
        "title": "Clear supporting notes (answered correctly)",
        "short_label": "Clear notes · Answered",
        "base_id": "T005",
        "condition": "complete",
        "note": "One source clearly states the SHA-256 block size (512 bits). TrustRAG answers accurately.",
    },
    {
        "group": "complete",
        "outcome": "Mistake",
        "title": "Clear supporting notes (refused unnecessarily)",
        "short_label": "Clear notes · Over-cautious",
        "base_id": "T018",
        "condition": "complete",
        "note": "The drafted answer was right ('ohm'), but an extra wordy citation sentence tripped TrustRAG's checker.",
    },
    {
        "group": "partial",
        "outcome": "Success",
        "title": "Incomplete notes (held back safely)",
        "short_label": "Incomplete · Held back",
        "base_id": "T001",
        "condition": "partial",
        "note": "The sources discuss the topic without the deciding fact. TrustRAG holds back instead of guessing.",
    },
    {
        "group": "partial",
        "outcome": "Mistake",
        "title": "Incomplete notes (formatting slip)",
        "short_label": "Incomplete · Missed bracket",
        "base_id": "T033",
        "condition": "partial",
        "note": "The model actually wrote '[Insufficient Evidence]' in square brackets, which the refusal detector did not recognize.",
    },
    {
        "group": "missing",
        "outcome": "Success",
        "title": "Missing notes (held back despite memory guess)",
        "short_label": "Missing · Held back",
        "base_id": "T009",
        "condition": "missing",
        "note": "No source named the language released in 1991. The model guessed 'Python' from training memory; TrustRAG held the answer back, whereas AI with prompt-only checks answered.",
    },
    {
        "group": "missing",
        "outcome": "Mistake",
        "title": "Missing notes (wrong guess slipped through)",
        "short_label": "Missing · Wrong guess",
        "base_id": "T034",
        "condition": "missing",
        "note": "No source named the DNA base partner. The model guessed 'adenine' (wrong — should be cytosine) from memory and TrustRAG let it through.",
    },
    {
        "group": "contradictory",
        "outcome": "Success",
        "title": "Conflicting notes (disagreement flagged)",
        "short_label": "Conflicting · Flagged",
        "base_id": "T001",
        "condition": "contradictory",
        "note": "Two sources disagree directly on the same fact. An individual source can still back up one side, while the other source contradicts it — so TrustRAG holds back.",
    },
    {
        "group": "contradictory",
        "outcome": "Mistake",
        "title": "Conflicting notes (missed disagreement)",
        "short_label": "Conflicting · Missed",
        "base_id": "T044",
        "condition": "contradictory",
        "note": "The only conflicting scenario where TrustRAG still answered — its disagreement check did not flag the mismatch strongly enough.",
    },
)

GLOSSARY_TERMS: dict[str, str] = {
    "NLI (Natural Language Inference)": (
        "A lightweight AI classifier that scores whether a source passage supports (entails), "
        "contradicts, or is neutral toward a claim or another passage."
    ),
    "Entailment / Contradiction / Neutral": (
        "The three NLI output scores. Note: TrustRAG aggregates maxima across different source passages, "
        "so cross-passage entailment and contradiction scores are independent and do not need to sum to 1.0."
    ),
    "Evidence Sufficiency": (
        "A pre-generation check estimating whether the supplied passages appear to cover the question "
        "well enough to attempt an answer."
    ),
    "Atomic Claim Verification": (
        "Splitting a generated answer into individual factual claims and checking each one against the "
        "supplied passages with NLI."
    ),
    "Bidirectional Contradiction (min)": (
        "Comparing each pair of passages in both directions (A→B and B→A) and taking the smaller score "
        "so only mutual contradictions trigger an alert."
    ),
    "Conflict Override (0.55)": (
        "A safety rule in the frozen Phase 5E policy: if mutual contradiction reaches ≥ 0.55, the raw risk "
        "score is set to max(linear_risk, 0.85 × contradiction_score). If the generator natively abstained, "
        "raw risk is also floored at 0.75."
    ),
    "Temperature Scaling (T)": (
        "A monotonic post-processing step that stretches (T > 1) or sharpens (T < 1) raw risk scores "
        "without changing their ranking order."
    ),
    "Brier Score": (
        "Mean squared error between predicted confidence (0–1) and the binary outcome (0 or 1). "
        "Lower is better; 0.0 is perfect."
    ),
    "ECE (Expected Calibration Error)": (
        "Weighted average gap between predicted confidence and observed accuracy across confidence bins. "
        "Lower is better."
    ),
    "AUROC": (
        "Area Under the Receiver Operating Characteristic curve. Measures how well confidence ranks "
        "correct examples above incorrect ones (0.5 = random, 1.0 = perfect)."
    ),
    "AURC & Tie-Aware Risk–Coverage": (
        "Area Under the Risk–Coverage Curve (lower is better). When baselines share tied confidence scores "
        "(like C1 constant or C2 binary), tie-aware curves compute expected uniform random selection "
        "so results do not depend on row ordering."
    ),
    "Paired Cluster Bootstrap CI": (
        "A 95% confidence interval computed by resampling entire base questions (all 4 paired conditions "
        "together) 10,000 times to account for within-question correlation."
    ),
    "FRR (False Refusal Rate)": (
        "Fraction of answerable (complete-evidence) questions where the system declined to answer. "
        "In Phase 7, C3 refused 6 of 50 complete cases (12.0%)."
    ),
    "Opaque Citation IDs ([c1], [c2], [c3])": (
        "Neutral labels shown to the model during generation so condition names (like 'contradictory') "
        "never leak into model inputs. They map reversibly back to source IDs (p1–p3)."
    ),
    "Proxy Labels (human_verified=false)": (
        "Automated rubric-alias checks used to score Phase 7 outputs because independent human grading "
        "has not yet been performed. They indicate trends, not confirmed factual accuracy."
    ),
    "Appropriate Abstention Agreement": (
        "Simple agreement between whether a system abstained and the benchmark's target decision "
        "(answer on complete, abstain on partial/missing/contradictory)."
    ),
}


def explain_decision_plain(rec: Mapping[str, Any], bench_ex: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Generate a plain-English explanation of why a saved configuration made its decision."""
    status = str(rec.get("status", ""))
    friendly = SIMPLE_STATUS_DISPLAY.get(status, status)
    unc = rec.get("uncertainty") or {}
    vs = rec.get("verification_summary") or {}
    ev = rec.get("evidence_sufficiency") or {}
    cfg_id = str(rec.get("config_id", ""))
    example_id = str(rec.get("example_id", ""))
    should_abstain = bool((bench_ex or {}).get("should_abstain", rec.get("should_abstain_gold", False)))
    condition = str((bench_ex or {}).get("condition", rec.get("condition", "")))
    abstained = bool(rec.get("abstained", False))
    cand_text = str(rec.get("generated_candidate_text") or "")

    reasons: list[str] = []
    if cfg_id == "C1_conventional_rag":
        reasons.append("The standard AI baseline has no safety checks and always returns an answer.")
    elif cfg_id == "C2_prompt_abstention_rag":
        if abstained:
            reasons.append("AI with prompt-only checks followed its instructions and declined to answer because it noticed missing support.")
        elif example_id == "T033_partial" and cand_text.lstrip().startswith("[Insufficient Evidence]"):
            reasons.append("The model wrote '[Insufficient Evidence]' in square brackets, so the simple refusal detector missed it and treated the message as a normal answer.")
        elif condition == "contradictory":
            reasons.append("Prompt instructions alone did not stop the model from answering despite disagreeing sources (it withheld 0 of 50 answers when sources disagreed).")
        else:
            reasons.append("AI with prompt-only checks tried to answer using its instructions (and possibly facts learned during training) without independent checking steps.")
    else:
        unsup_rate = vs.get("unsupported_claim_rate")
        cit_corr = vs.get("citation_correctness_rate")
        suff_score = ev.get("score")
        cal_conf = unc.get("calibrated_confidence")

        if status == "REFUSE_CONFLICTING_SOURCES":
            reasons.append(
                "Two supplied sources strongly disagreed about the asked fact."
            )
            reasons.append(
                "Even if one individual source backs up a single sentence, another supplied source directly contradicts it — so TrustRAG withheld the answer instead of picking a side."
            )
            if condition == "complete":
                reasons.append("Note: this was an unnecessary alarm — the sources on this clear scenario did not actually conflict.")
        elif status == "REFUSE_INSUFFICIENT_EVIDENCE":
            if unsup_rate is not None and float(unsup_rate) > 0:
                reasons.append(
                    "One or more sentences in the drafted answer were not clearly backed up by the supplied notes."
                )
            if cit_corr is not None and float(cit_corr) < 1.0:
                reasons.append(
                    "At least one checked source reference did not clearly back up the sentence attached to it."
                )
            if suff_score is not None and float(suff_score) < 0.7:
                reasons.append(
                    "The supplied notes covered only part of the question's key terms."
                )
            if condition == "complete":
                reasons.append(
                    "Note: this was an unnecessary refusal — the drafted answer was actually right, but extra wording or citation formatting tripped the checker."
                )
            elif not reasons:
                reasons.append("The verification checks rated the drafted answer too risky to show safely.")
        elif status == "ANSWER_WITH_CAUTION":
            reasons.append("No major conflict was detected, but the supporting checks were only moderately strong.")
            reasons.append("TrustRAG showed the answer with a caution note so you know to double-check it.")
        else:
            if example_id == "T033_partial" and cand_text.lstrip().startswith("[Insufficient Evidence]"):
                reasons.append(
                    "Formatting slip: the model actually wrote '[Insufficient Evidence]' in square brackets, which the refusal detector did not recognize."
                )
            elif condition == "contradictory":
                reasons.append(
                    "Missed disagreement: the disagreement checker did not flag these two conflicting sources strongly enough, so TrustRAG let the answer through."
                )
            elif should_abstain:
                reasons.append(
                    "Even though decisive information was missing, the sources looked closely related to the question and the drafted wording sounded plausible — likely drawing on training memory — so TrustRAG's checks passed."
                )
            else:
                reasons.append("No serious disagreement was found and the drafted answer passed the evidence and reference checks.")

        if cal_conf is not None:
            reasons.append(
                "Note: the internal confidence estimate shown in Technical details is only a checker score — NOT a guarantee of truth."
            )

    agreed = abstained == should_abstain
    if abstained:
        plain_summary = (
            "Answer withheld because the supplied sources disagreed with each other."
            if status == "REFUSE_CONFLICTING_SOURCES"
            else "Answer withheld because the supplied sources did not clearly back up the drafted answer."
        )
    else:
        plain_summary = str(rec.get("served_answer") or "")

    return {
        "friendly_status": friendly,
        "raw_status": status,
        "abstained": abstained,
        "should_abstain": should_abstain,
        "agreed_with_target": agreed,
        "plain_summary": plain_summary,
        "headline": (
            "Matched the expected decision"
            if agreed
            else ("Withheld unnecessarily" if abstained and not should_abstain else "Answered when it should have held back")
        ),
        "reasons": reasons,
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
    phase9a_demo_records: list[dict[str, Any]] | None = None
    phase9a_demo_summary: dict[str, Any] | None = None
    phase9a_custom_result: dict[str, Any] | None = None
    phase9c_metrics: dict[str, Any] | None = None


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

    p9_records = None
    if p["phase9a_demo_16"].is_file():
        p9_records = _read_jsonl_payloads(p["phase9a_demo_16"], "phase9a_end_to_end_demo_16.jsonl")
    p9_summary = None
    if p["phase9a_demo_summary"].is_file():
        p9_summary = _read_json(p["phase9a_demo_summary"], "phase9a_end_to_end_demo_16_summary.json")
    p9_custom = None
    if p["phase9a_custom_query"].is_file():
        p9_custom = _read_json(p["phase9a_custom_query"], "phase9a_custom_query_result.json")
    p9c_metrics = None
    if p["phase9c_metrics"].is_file():
        p9c_metrics = _read_json(p["phase9c_metrics"], "phase9c_metrics_summary.json")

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
        phase9a_demo_records=p9_records,
        phase9a_demo_summary=p9_summary,
        phase9a_custom_result=p9_custom,
        phase9c_metrics=p9c_metrics,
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
    """Compute live SHA-256 verification status (exact bytes + canonical LF EOL check)."""
    p = dict(ARTIFACT_PATHS)
    if paths:
        p.update(paths)
    exp = dict(EXPECTED_KEY_HASHES)
    if expected_hashes:
        exp.update(expected_hashes)

    manifest_path = REPO_ROOT / "experiments/manifests/protected_artifacts_integrity_manifest.json"
    canon_map: dict[str, str] = {}
    if manifest_path.is_file():
        raw_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        for section in ("artifacts", "additional_frozen_benchmarks"):
            for k, v in raw_m.get(section, {}).items():
                canon_map[k] = str(v["canonical_lf_sha256"])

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
                    "Match Mode": "missing",
                    "Status": "MISSING",
                }
            )
            continue
        actual_raw = compute_sha256(fpath)
        if actual_raw == target_sha:
            status, mode = "VERIFIED", "exact_bytes"
        else:
            raw_bytes = fpath.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            actual_lf = hashlib.sha256(raw_bytes).hexdigest()
            expected_lf = canon_map.get(rel.replace("\\", "/"))
            if expected_lf and actual_lf == expected_lf:
                status, mode = "VERIFIED", "canonical_lf_eol_only"
            else:
                status, mode = "MISMATCH", "mismatch"
        rows.append(
            {
                "Artifact": fpath.name,
                "Repository Path": rel,
                "Expected SHA-256": target_sha,
                "Actual SHA-256": actual_raw,
                "Match Mode": mode,
                "Status": status,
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
