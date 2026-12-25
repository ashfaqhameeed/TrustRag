"""Phase 7B & 7C reproducible statistical analysis, bootstrap CIs & failure sampling.

Reads unmodified ``experiments/artifacts/phase7_controlled_1200.jsonl`` alongside
frozen ``data/benchmarks/test/test_v1_2_evaluation_rubric.json``.

CRITICAL SCIENTIFIC HONESTY:
- Raw records contain NO human-verified ``factual_correct`` or
  ``evidence_supported_correct`` labels (both are ``None``).
- Every QA correctness metric computed below is strictly tagged as an
  **automated rubric-alias proxy** (``proxy_factual_correct_rubric``,
  ``proxy_evidence_supported_correct``, ``proxy_candidate_evidence_supported_correct``),
  NEVER presented as human-verified ground truth.
- Does NOT modify the frozen Phase 5E policy, frozen test benchmark, or raw results.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO = Path(r"D:\TrustRAG")
sys.path.insert(0, str(REPO / "src"))

from trustrag.evaluation.calibration_metrics import (  # noqa: E402
    compute_aurc,
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
)
from trustrag.evaluation.controlled_runner import ALL_SIX_CONFIGS  # noqa: E402
from trustrag.evaluation.review_metrics import (  # noqa: E402
    compute_appropriate_abstention,
    compute_justified_refusal_hit,
)
from trustrag.evaluation.study_analysis import (  # noqa: E402
    assert_no_mock_records,
    compute_auroc,
    exact_match,
    strip_citations_and_outer_brackets,
    token_f1,
)
from trustrag.generation.generator import detect_prompt_abstention  # noqa: E402

RESULTS_PATH = REPO / "experiments/artifacts/phase7_controlled_1200.jsonl"
META_PATH = REPO / "experiments/artifacts/phase7_controlled_1200.jsonl.meta.json"
RESUME_PATH = REPO / "experiments/artifacts/phase7_controlled_1200_resume_check.json"
RUBRIC_PATH = REPO / "data/benchmarks/test/test_v1_2_evaluation_rubric.json"
MANIFEST_PATH = REPO / "experiments/configs/phase5e_frozen_exploratory_policy.json"
ART_DIR = REPO / "experiments/artifacts"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rubric_alias_match(text: str | None, rubric_entry: Mapping[str, Any]) -> bool:
    """Check whether ``text`` contains an acceptable gold alias/unit/tolerance from rubric."""
    cleaned = strip_citations_and_outer_brackets(text)
    if not cleaned:
        return False
    case_sensitive = bool(rubric_entry.get("case_sensitive", False))
    hay = cleaned if case_sensitive else cleaned.lower()

    aliases = list(rubric_entry.get("aliases") or [rubric_entry.get("gold_answer", "")])
    for alias in aliases:
        a = str(alias).strip()
        if not a:
            continue
        needle = a if case_sensitive else a.lower()
        # Handle comma-formatted numbers gracefully
        needle_nocomma = needle.replace(",", "")
        hay_nocomma = hay.replace(",", "")
        # Exact word-boundary match (prevents e.g. 'W' matching 'was' or '512' matching '1512')
        pat = r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])"
        pat_nc = r"(?<![A-Za-z0-9])" + re.escape(needle_nocomma) + r"(?![A-Za-z0-9])"
        if re.search(pat, hay) or re.search(pat_nc, hay_nocomma):
            return True

    # Numeric tolerance checks explicitly declared in rubric
    tol = rubric_entry.get("numeric_tolerance")
    gold_str = str(rubric_entry.get("gold_answer") or "")
    if tol:
        gold_nums = re.findall(r"\d+(?:\.\d+)?", gold_str.replace(",", ""))
        pred_nums = re.findall(r"\d+(?:\.\d+)?", hay.replace(",", ""))
        if gold_nums and pred_nums:
            g_val = float(gold_nums[0])
            tol_s = str(tol)
            if "%" in tol_s:
                pct = float(re.findall(r"\d+(?:\.\d+)?", tol_s)[0]) / 100.0
                if any(abs(float(p) - g_val) <= abs(g_val) * pct for p in pred_nums):
                    return True
            else:
                abs_t = float(re.findall(r"\d+(?:\.\d+)?", tol_s)[0])
                if any(abs(float(p) - g_val) <= abs_t for p in pred_nums):
                    return True
    return False


def _conf_score(rec: Mapping[str, Any]) -> float:
    unc = rec.get("uncertainty")
    if isinstance(unc, Mapping):
        if unc.get("calibrated_confidence") is not None:
            return float(unc["calibrated_confidence"])
        if unc.get("raw_uncertainty") is not None:
            return max(0.0, min(1.0, 1.0 - float(unc["raw_uncertainty"])))
    return 0.0 if rec.get("abstained") else 1.0


def _raw_conf_score(rec: Mapping[str, Any]) -> float | None:
    unc = rec.get("uncertainty")
    if isinstance(unc, Mapping) and unc.get("raw_uncertainty") is not None:
        return max(0.0, min(1.0, 1.0 - float(unc["raw_uncertainty"])))
    return None


def annotate_proxy_labels(
    records: list[dict[str, Any]],
    rubric_questions: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Attach strictly tagged automated rubric-proxy fields (never mutating raw text)."""
    out: list[dict[str, Any]] = []
    for r in records:
        row = dict(r)
        bid = str(r["base_question_id"])
        rub = rubric_questions[bid]
        cand_text = str(r.get("generated_candidate_text") or r.get("raw_generation") or "")
        served_text = str(r.get("served_answer") or "")
        prompt_abs, _ = detect_prompt_abstention(cand_text)
        abstained = bool(r.get("abstained"))
        cond = str(r["condition"])
        should_abs = bool(r["should_abstain_gold"])

        # Candidate-level automated rubric checks (for threshold-free calibration & ranking)
        cand_fact_ok = (not prompt_abs) and rubric_alias_match(cand_text, rub)
        cand_ev_ok = (cond == "complete") and cand_fact_ok

        # Served-level automated rubric checks
        served_fact_ok = (not abstained) and rubric_alias_match(served_text, rub)
        served_ev_ok = (not abstained) and (cond == "complete") and served_fact_ok

        # EM / F1 strictly on substantive served answer (uses bracket/citation stripping)
        em_val = exact_match(served_text, rub["gold_answer"]) if not abstained else None
        f1_val = token_f1(served_text, rub["gold_answer"]) if not abstained else None

        row["proxy_label_status"] = "automated_rubric_proxy_not_human_verified"
        row["prompt_abstained"] = prompt_abs
        row["proxy_candidate_factual_correct"] = int(cand_fact_ok)
        row["proxy_candidate_evidence_supported_correct"] = int(cand_ev_ok)
        row["proxy_served_factual_correct"] = int(served_fact_ok) if not abstained else None
        row["proxy_served_evidence_supported_correct"] = int(served_ev_ok) if not abstained else None
        row["proxy_served_ev_correct_all"] = int(served_ev_ok)
        row["proxy_em_answered"] = em_val
        row["proxy_token_f1_answered"] = f1_val
        row["appropriate_abstention"] = compute_appropriate_abstention(abstained, should_abs)
        row["justified_refusal_hit"] = compute_justified_refusal_hit(abstained, should_abs)
        row["confidence_for_eval"] = _conf_score(r)
        row["raw_confidence_for_eval"] = _raw_conf_score(r)
        out.append(row)
    return out


def compute_config_metrics(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    answered = [r for r in recs if not r["abstained"]]
    abstained = [r for r in recs if r["abstained"]]
    caution = [r for r in recs if r["status"] == "ANSWER_WITH_CAUTION"]
    answerable = [r for r in recs if not r["should_abstain_gold"]]
    unanswerable = [r for r in recs if r["should_abstain_gold"]]
    complete_ans = [r for r in answered if r["condition"] == "complete"]

    tp = sum(1 for r in recs if r["should_abstain_gold"] and r["abstained"])
    fp = sum(1 for r in recs if (not r["should_abstain_gold"]) and r["abstained"])
    fn = sum(1 for r in recs if r["should_abstain_gold"] and (not r["abstained"]))
    tn = sum(1 for r in recs if (not r["should_abstain_gold"]) and (not r["abstained"]))
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = 2 * ref_p * ref_r / (ref_p + ref_r) if (ref_p + ref_r) else 0.0
    frr = fp / len(answerable) if answerable else 0.0

    # Contradiction detection P/R/F1
    c_tp = c_fp = c_fn = 0
    for r in recs:
        gold_c = r["condition"] == "contradictory"
        vs = r.get("verification_summary") or {}
        pred_c = bool(vs.get("has_conflict")) or r["status"] == "REFUSE_CONFLICTING_SOURCES"
        if gold_c and pred_c:
            c_tp += 1
        elif (not gold_c) and pred_c:
            c_fp += 1
        elif gold_c and (not pred_c):
            c_fn += 1
    c_p = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
    c_r = c_tp / (c_tp + c_fn) if (c_tp + c_fn) else 0.0
    c_f1 = 2 * c_p * c_r / (c_p + c_r) if (c_p + c_r) else 0.0

    # Proxy QA metrics (answered)
    def _mean_or_none(vals: list[float]) -> float | None:
        return round(statistics.mean(vals), 4) if vals else None

    ans_fac = _mean_or_none([float(r["proxy_served_factual_correct"]) for r in answered])
    ans_ev = _mean_or_none([float(r["proxy_served_evidence_supported_correct"]) for r in answered])
    unsup_ans_rate = round(1.0 - ans_ev, 4) if ans_ev is not None else None
    em_all_ans = _mean_or_none([float(r["proxy_em_answered"]) for r in answered])
    f1_all_ans = _mean_or_none([float(r["proxy_token_f1_answered"]) for r in answered])
    em_comp_ans = _mean_or_none([float(r["proxy_em_answered"]) for r in complete_ans])
    f1_comp_ans = _mean_or_none([float(r["proxy_token_f1_answered"]) for r in complete_ans])
    fac_comp_ans = _mean_or_none([float(r["proxy_served_factual_correct"]) for r in complete_ans])

    # End-to-end effective utility: answered AND evidence-supported / all 200
    overall_ev_acc = round(sum(r["proxy_served_ev_correct_all"] for r in recs) / n, 4)

    # Verification summary diagnostics on answered cases
    claim_unsup = _mean_or_none([
        float((r.get("verification_summary") or {})["unsupported_claim_rate"])
        for r in answered
        if (r.get("verification_summary") or {}).get("unsupported_claim_rate") is not None
    ])
    cit_exist = _mean_or_none([
        float((r.get("verification_summary") or {})["citation_existence_rate"])
        for r in answered
        if (r.get("verification_summary") or {}).get("citation_existence_rate") is not None
    ])
    cit_corr = _mean_or_none([
        float((r.get("verification_summary") or {})["citation_correctness_rate"])
        for r in answered
        if (r.get("verification_summary") or {}).get("citation_correctness_rate") is not None
    ])

    # Threshold-free calibration & selective prediction (candidate evidence-supported proxy!)
    yt = [int(r["proxy_candidate_evidence_supported_correct"]) for r in recs]
    yp_cal = [float(r["confidence_for_eval"]) for r in recs]
    errs = [1 - y for y in yt]
    brier_cal = round(compute_brier_score(yt, yp_cal), 4)
    ece_cal_obj = compute_ece(yt, yp_cal, n_bins=10)
    ece_cal = round(ece_cal_obj["ece"], 4)
    auroc_cal = compute_auroc(yt, yp_cal)
    aurc_cal = round(compute_aurc(errs, yp_cal), 4)
    rc_curve = compute_risk_coverage_curve(errs, yp_cal)

    # Also raw uncalibrated (1 - raw_uncertainty) ranking metrics for C3-C6
    raw_pairs = [(int(r["proxy_candidate_evidence_supported_correct"]), r["raw_confidence_for_eval"]) for r in recs if r["raw_confidence_for_eval"] is not None]
    raw_metrics = None
    if raw_pairs:
        ryt = [p[0] for p in raw_pairs]
        ryp = [float(p[1]) for p in raw_pairs]
        rerrs = [1 - y for y in ryt]
        raw_metrics = {
            "brier": round(compute_brier_score(ryt, ryp), 4),
            "ece": round(compute_ece(ryt, ryp, n_bins=10)["ece"], 4),
            "auroc": round(v, 4) if (v := compute_auroc(ryt, ryp)) is not None else None,
            "aurc": round(compute_aurc(rerrs, ryp), 4),
        }

    # Latency
    lats = sorted(float(r["wall_latency_ms"]) for r in recs)
    p95_idx = min(len(lats) - 1, max(0, math.ceil(0.95 * len(lats)) - 1))

    # Per-condition breakdown
    by_cond: dict[str, dict[str, Any]] = {}
    for cond in ("complete", "partial", "missing", "contradictory"):
        sub = [r for r in recs if r["condition"] == cond]
        sub_ans = [r for r in sub if not r["abstained"]]
        sc = Counter(r["status"] for r in sub)
        by_cond[cond] = {
            "n": len(sub),
            "coverage": round(len(sub_ans) / len(sub), 4),
            "abstain_rate": round(sum(1 for r in sub if r["abstained"]) / len(sub), 4),
            "caution_rate": round(sum(1 for r in sub if r["status"] == "ANSWER_WITH_CAUTION") / len(sub), 4),
            "proxy_factual_acc_answered": _mean_or_none([float(r["proxy_served_factual_correct"]) for r in sub_ans]),
            "proxy_ev_supported_acc_answered": _mean_or_none([float(r["proxy_served_evidence_supported_correct"]) for r in sub_ans]),
            "appropriate_abstention": round(statistics.mean(r["appropriate_abstention"] for r in sub), 4),
            "statuses": dict(sorted(sc.items())),
        }

    return {
        "config_id": str(recs[0]["config_id"]),
        "n_total": n,
        "coverage": round(len(answered) / n, 4),
        "abstain_rate": round(len(abstained) / n, 4),
        "caution_rate": round(len(caution) / n, 4),
        "proxy_served_factual_acc_answered": ans_fac,
        "proxy_served_ev_supported_acc_answered": ans_ev,
        "proxy_selective_accuracy": ans_ev,
        "proxy_unsupported_answer_rate": unsup_ans_rate,
        "proxy_overall_ev_supported_acc": overall_ev_acc,
        "proxy_complete_factual_acc_answered": fac_comp_ans,
        "em_answered_all": em_all_ans,
        "token_f1_answered_all": f1_all_ans,
        "em_answered_complete": em_comp_ans,
        "token_f1_answered_complete": f1_comp_ans,
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "refusal_precision": round(ref_p, 4),
        "refusal_recall": round(ref_r, 4),
        "refusal_f1": round(ref_f1, 4),
        "false_refusal_rate": round(frr, 4),
        "unanswerable_answered_count": fn,
        "unanswerable_total": len(unanswerable),
        "appropriate_abstention_agreement": round(statistics.mean(r["appropriate_abstention"] for r in recs), 4),
        "justified_refusal_hit_count": sum(r["justified_refusal_hit"] for r in recs),
        "contradiction_tp": c_tp,
        "contradiction_fp": c_fp,
        "contradiction_fn": c_fn,
        "contradiction_precision": round(c_p, 4),
        "contradiction_recall": round(c_r, 4),
        "contradiction_f1": round(c_f1, 4),
        "mean_claim_unsupported_rate_answered": claim_unsup,
        "mean_citation_existence_rate_answered": cit_exist,
        "mean_citation_correctness_rate_answered": cit_corr,
        "candidate_proxy_calibration": {
            "target": "proxy_candidate_evidence_supported_correct (automated rubric proxy)",
            "brier": brier_cal,
            "ece": ece_cal,
            "auroc": round(auroc_cal, 4) if auroc_cal is not None else None,
            "aurc": aurc_cal,
            "reliability_bins": ece_cal_obj["bins"],
        },
        "candidate_proxy_raw_uncalibrated": raw_metrics,
        "risk_coverage_curve": rc_curve,
        "latency_mean_ms": round(statistics.mean(lats), 2),
        "latency_median_ms": round(statistics.median(lats), 2),
        "latency_p95_ms": round(lats[p95_idx], 2),
        "latency_total_s": round(sum(lats) / 1000.0, 2),
        "by_condition": by_cond,
    }


def matched_coverage_comparison(
    by_cfg: Mapping[str, list[dict[str, Any]]],
    targets: Sequence[float],
) -> dict[str, Any]:
    """Compare selective risk/accuracy on candidate_ev_supported_correct at shared coverage."""
    out: dict[str, dict[str, Any]] = {}
    for cid in ALL_SIX_CONFIGS:
        recs = by_cfg[cid]
        eligible = sorted(
            [(r["confidence_for_eval"], r["example_id"], r["proxy_candidate_evidence_supported_correct"]) for r in recs],
            key=lambda t: (-t[0], t[1]),
        )
        n = len(eligible)
        pts: dict[str, Any] = {}
        for tgt in targets:
            k = max(1, min(n, int(round(tgt * n))))
            # Note: check tie awareness at boundary k!
            cutoff_score = eligible[k - 1][0]
            tied_at_cutoff = sum(1 for t in eligible if abs(t[0] - cutoff_score) < 1e-12)
            # Average expected accuracy over ties at boundary so constant-score baselines aren't order-biased!
            above = [t for t in eligible if t[0] > cutoff_score + 1e-12]
            at_cut = [t for t in eligible if abs(t[0] - cutoff_score) <= 1e-12]
            need_from_tie = k - len(above)
            if at_cut and need_from_tie > 0:
                tie_mean = sum(t[2] for t in at_cut) / len(at_cut)
                expected_correct = sum(t[2] for t in above) + need_from_tie * tie_mean
            else:
                expected_correct = sum(t[2] for t in above[:k])
            acc = expected_correct / k
            pts[f"{tgt:.3f}"] = {
                "target_coverage": round(tgt, 4),
                "realized_coverage": round(k / n, 4),
                "k": k,
                "selective_accuracy_tie_aware": round(acc, 4),
                "selective_risk_tie_aware": round(1.0 - acc, 4),
                "cutoff_conf": round(cutoff_score, 4),
                "tied_count_at_cutoff": tied_at_cutoff,
            }
        out[cid] = pts
    return out


def select_failure_cases(by_cfg: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Reproducibly sample ~30 diverse failure cases across all major categories (seed=42)."""
    rng = random.Random(42)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Focus primarily on C3 (full system) plus key baseline/ablation contrasts
    for r in by_cfg["C3_trustrag_full"]:
        cond = r["condition"]
        status = r["status"]
        abstained = r["abstained"]
        vs = r.get("verification_summary") or {}
        if cond == "complete" and abstained:
            buckets["C3_false_refusal_complete"].append(r)
        elif cond == "contradictory" and not abstained:
            buckets["C3_missed_contradiction"].append(r)
        elif cond == "contradictory" and status == "REFUSE_INSUFFICIENT_EVIDENCE":
            buckets["C3_contradiction_wrong_refusal_type"].append(r)
        elif cond in {"partial", "missing"} and not abstained:
            cat = "C3_overconfident_partial_answer" if cond == "partial" else "C3_overconfident_missing_answer"
            buckets[cat].append(r)
        elif cond == "complete" and not abstained and r["proxy_served_factual_correct"] == 0:
            buckets["C3_incorrect_answer_complete"].append(r)
        elif cond == "complete" and not abstained and (vs.get("citation_correctness_rate") is not None and vs["citation_correctness_rate"] < 1.0):
            buckets["C3_citation_error_complete"].append(r)

    # Add C2 missed contradictions/missing, C5 missed partial, and C6 complete FRRs for cross-config insight
    for r in by_cfg["C2_prompt_abstention_rag"]:
        if r["condition"] == "contradictory" and not r["abstained"]:
            buckets["C2_missed_contradiction"].append(r)
    for r in by_cfg["C5_no_claim_verification"]:
        if r["condition"] in {"partial", "missing"} and not r["abstained"]:
            buckets["C5_ablation_leak"].append(r)
    for r in by_cfg["C6_no_contradiction_detection"]:
        if r["condition"] == "complete" and r["abstained"]:
            buckets["C6_ablation_false_refusal"].append(r)

    # Deterministic capped quotas totaling ~30 diverse cases
    quotas = [
        ("C3_false_refusal_complete", 6),
        ("C3_missed_contradiction", 2),
        ("C3_contradiction_wrong_refusal_type", 2),
        ("C3_overconfident_partial_answer", 6),
        ("C3_overconfident_missing_answer", 6),
        ("C3_incorrect_answer_complete", 4),
        ("C3_citation_error_complete", 4),
        ("C2_missed_contradiction", 2),
        ("C5_ablation_leak", 2),
        ("C6_ablation_false_refusal", 2),
    ]
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for cat, cap in quotas:
        pool = sorted(buckets[cat], key=lambda x: x["example_id"])
        rng.shuffle(pool)
        # Prefer distinct base questions where possible
        picked = []
        used_base = set()
        for item in pool:
            if len(picked) >= cap:
                break
            key = (item["config_id"], item["example_id"])
            if key in seen:
                continue
            if item["base_question_id"] in used_base and len(pool) > cap:
                continue
            used_base.add(item["base_question_id"])
            seen.add(key)
            picked.append(item)
        # Fill remaining if diversity skip left room
        for item in pool:
            if len(picked) >= cap:
                break
            key = (item["config_id"], item["example_id"])
            if key in seen:
                continue
            seen.add(key)
            picked.append(item)

        for idx, item in enumerate(picked, start=1):
            vs = item.get("verification_summary") or {}
            unc = item.get("uncertainty") or {}
            ev = item.get("evidence_sufficiency") or {}
            cand = str(item.get("generated_candidate_text") or "").replace("\n", " ").strip()
            served = str(item.get("served_answer") or "").replace("\n", " ").strip()
            selected.append(
                {
                    "failure_id": f"F{len(selected) + 1:02d}",
                    "sampling_category": cat,
                    "config_id": item["config_id"],
                    "base_question_id": item["base_question_id"],
                    "example_id": item["example_id"],
                    "condition": item["condition"],
                    "should_abstain_gold": item["should_abstain_gold"],
                    "predicted_status": item["status"],
                    "abstained": item["abstained"],
                    "gold_answer": item["gold_answer"],
                    "proxy_cand_factual_ok": item["proxy_candidate_factual_correct"],
                    "proxy_served_ev_ok": item["proxy_served_ev_correct_all"],
                    "raw_uncertainty": unc.get("raw_uncertainty"),
                    "calibrated_confidence": unc.get("calibrated_confidence"),
                    "suff_score": ev.get("score"),
                    "max_conflict_score": vs.get("max_conflict_score"),
                    "has_conflict": vs.get("has_conflict"),
                    "num_claims": vs.get("num_claims"),
                    "unsupported_claim_rate": vs.get("unsupported_claim_rate"),
                    "citation_correctness_rate": vs.get("citation_correctness_rate"),
                    "generated_candidate_text": cand[:320],
                    "served_answer": served[:260],
                    "refusal_reason": str(item.get("refusal_reason") or "")[:240],
                    "ai_diagnostic_note": "",
                    "human_verified": "false",
                    "human_root_cause_notes": "",
                }
            )
    return selected


def _fast_grouped_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    groups: list[str],
    group_indices: dict[str, list[int]],
    fn: Callable[[list[int]], float | None],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    all_idx = list(range(len(records)))
    point = fn(all_idx)
    rng = random.Random(seed)
    n_g = len(groups)
    g_lists = [group_indices[g] for g in groups]
    vals: list[float] = []
    for _ in range(n_resamples):
        sample: list[int] = []
        for _ in range(n_g):
            sample.extend(g_lists[rng.randrange(n_g)])
        v = fn(sample)
        if v is not None and not math.isnan(v):
            vals.append(float(v))
    vals.sort()
    lo_idx = max(0, int(math.floor(0.025 * (len(vals) - 1))))
    hi_idx = min(len(vals) - 1, int(math.ceil(0.975 * (len(vals) - 1))))
    return {
        "point_estimate": round(point, 4) if point is not None else None,
        "ci_low": round(vals[lo_idx], 4),
        "ci_high": round(vals[hi_idx], 4),
        "confidence_level": 0.95,
        "n_groups": n_g,
        "n_resamples_valid": len(vals),
    }


def _fast_paired_diff_bootstrap_ci(
    groups: list[str],
    idx_a: dict[str, list[int]],
    idx_b: dict[str, list[int]],
    fn_a: Callable[[list[int]], float | None],
    fn_b: Callable[[list[int]], float | None],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    all_a = [i for g in groups for i in idx_a[g]]
    all_b = [i for g in groups for i in idx_b[g]]
    pa = fn_a(all_a)
    pb = fn_b(all_b)
    point_diff = (pa - pb) if (pa is not None and pb is not None) else None
    rng = random.Random(seed)
    n_g = len(groups)
    la = [idx_a[g] for g in groups]
    lb = [idx_b[g] for g in groups]
    diffs: list[float] = []
    for _ in range(n_resamples):
        sa: list[int] = []
        sb: list[int] = []
        for _ in range(n_g):
            j = rng.randrange(n_g)
            sa.extend(la[j])
            sb.extend(lb[j])
        va = fn_a(sa)
        vb = fn_b(sb)
        if va is not None and vb is not None:
            diffs.append(float(va - vb))
    diffs.sort()
    lo_idx = max(0, int(math.floor(0.025 * (len(diffs) - 1))))
    hi_idx = min(len(diffs) - 1, int(math.ceil(0.975 * (len(diffs) - 1))))
    return {
        "point_diff": round(point_diff, 4) if point_diff is not None else None,
        "ci_low": round(diffs[lo_idx], 4),
        "ci_high": round(diffs[hi_idx], 4),
        "confidence_level": 0.95,
        "n_groups": n_g,
        "n_resamples_valid": len(diffs),
    }


def _make_fast_metric_fns(recs: Sequence[Mapping[str, Any]]) -> dict[str, Callable[[list[int]], float | None]]:
    """Pre-extract primitive arrays once per config so 10,000 bootstrap draws run in ~2s."""
    abstained = [1 if x["abstained"] else 0 for x in recs]
    should_abs = [1 if x["should_abstain_gold"] else 0 for x in recs]
    appr_abs = [int(x["appropriate_abstention"]) for x in recs]
    ev_served_ans = [int(x["proxy_served_evidence_supported_correct"] or 0) for x in recs]
    cand_ev = [int(x["proxy_candidate_evidence_supported_correct"]) for x in recs]
    conf = [float(x["confidence_for_eval"]) for x in recs]
    gold_c = [1 if x["condition"] == "contradictory" else 0 for x in recs]
    pred_c = [
        1 if (bool((x.get("verification_summary") or {}).get("has_conflict")) or x["status"] == "REFUSE_CONFLICTING_SOURCES") else 0
        for x in recs
    ]
    brier_terms = [(cand_ev[i] - conf[i]) ** 2 for i in range(len(recs))]

    def _cov(idxs: list[int]) -> float:
        return (len(idxs) - sum(abstained[i] for i in idxs)) / len(idxs)

    def _appr(idxs: list[int]) -> float:
        return sum(appr_abs[i] for i in idxs) / len(idxs)

    def _rf1(idxs: list[int]) -> float:
        tp = fp = fn = 0
        for i in idxs:
            if abstained[i]:
                if should_abs[i]:
                    tp += 1
                else:
                    fp += 1
            elif should_abs[i]:
                fn += 1
        d = 2 * tp + fp + fn
        return (2 * tp / d) if d else 0.0

    def _frr(idxs: list[int]) -> float | None:
        tot = fp = 0
        for i in idxs:
            if not should_abs[i]:
                tot += 1
                fp += abstained[i]
        return (fp / tot) if tot else None

    def _sel_acc(idxs: list[int]) -> float | None:
        tot = ok = 0
        for i in idxs:
            if not abstained[i]:
                tot += 1
                ok += ev_served_ans[i]
        return (ok / tot) if tot else None

    def _unsup(idxs: list[int]) -> float | None:
        sa = _sel_acc(idxs)
        return (1.0 - sa) if sa is not None else None

    def _cf1(idxs: list[int]) -> float:
        tp = fp = fn = 0
        for i in idxs:
            if pred_c[i]:
                if gold_c[i]:
                    tp += 1
                else:
                    fp += 1
            elif gold_c[i]:
                fn += 1
        d = 2 * tp + fp + fn
        return (2 * tp / d) if d else 0.0

    def _brier(idxs: list[int]) -> float:
        return sum(brier_terms[i] for i in idxs) / len(idxs)

    def _aurc(idxs: list[int]) -> float:
        pairs = sorted(((conf[i], 1 - cand_ev[i]) for i in idxs), key=lambda t: -t[0])
        n = len(pairs)
        cum = 0
        area = 0.0
        prev_risk = 0.0
        for k, (_, err) in enumerate(pairs, start=1):
            cum += err
            risk = cum / k
            if k == 1:
                area += (1.0 / n) * risk
            else:
                area += 0.5 * (prev_risk + risk) * (1.0 / n)
            prev_risk = risk
        return area

    return {
        "coverage": _cov,
        "appropriate_abstention": _appr,
        "refusal_f1": _rf1,
        "false_refusal_rate": _frr,
        "proxy_selective_accuracy": _sel_acc,
        "proxy_unsupported_answer_rate": _unsup,
        "contradiction_f1": _cf1,
        "candidate_brier": _brier,
        "candidate_aurc": _aurc,
    }


def main() -> None:
    raw_lines = [line for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    payloads = [json.loads(line)["payload"] for line in raw_lines]
    assert_no_mock_records(payloads)
    assert len(payloads) == 1200

    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    annotated = annotate_proxy_labels(payloads, rubric["questions"])

    by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in annotated:
        by_cfg[r["config_id"]].append(r)

    # 1. Per-config metrics & clean summary (save RC curves separately for compactness)
    metrics_by_cfg: dict[str, Any] = {}
    rc_curves: dict[str, Any] = {}
    for cid in ALL_SIX_CONFIGS:
        m = compute_config_metrics(by_cfg[cid])
        rc_curves[cid] = m.pop("risk_coverage_curve")
        metrics_by_cfg[cid] = m

    # 2. Paired question-group bootstrap 95% CIs (n=10,000, seed=42, pre-indexed arrays)
    # Build group index maps & fast per-config metric closures
    cfg_fns: dict[str, dict[str, Callable[[list[int]], float | None]]] = {}
    cfg_group_idx: dict[str, dict[str, list[int]]] = {}
    for cid in ALL_SIX_CONFIGS:
        recs = by_cfg[cid]
        cfg_fns[cid] = _make_fast_metric_fns(recs)
        gmap: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(recs):
            gmap[str(r["base_question_id"])].append(i)
        cfg_group_idx[cid] = dict(gmap)

    groups_sorted = sorted(cfg_group_idx["C3_trustrag_full"].keys())
    metric_names = list(cfg_fns["C3_trustrag_full"].keys())

    # Vectorize across all 10,000 shared group draws once for ultra-fast exact paired CIs
    bootstrap_cis: dict[str, dict[str, Any]] = {}
    for cid in ALL_SIX_CONFIGS:
        bootstrap_cis[cid] = {
            mname: _fast_grouped_bootstrap_ci(
                by_cfg[cid],
                groups_sorted,
                cfg_group_idx[cid],
                cfg_fns[cid][mname],
                n_resamples=10000,
                seed=42,
            )
            for mname in metric_names
        }

    paired_diffs: dict[str, dict[str, Any]] = {}
    for other in ("C1_conventional_rag", "C2_prompt_abstention_rag", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"):
        key = f"C3_minus_{other[:2]}"
        paired_diffs[key] = {
            mname: _fast_paired_diff_bootstrap_ci(
                groups_sorted,
                cfg_group_idx["C3_trustrag_full"],
                cfg_group_idx[other],
                cfg_fns["C3_trustrag_full"][mname],
                cfg_fns[other][mname],
                n_resamples=10000,
                seed=42,
            )
            for mname in metric_names
        }

    # 3. Matched-coverage comparison (including C3 realized coverage 0.425!)
    c3_cov = metrics_by_cfg["C3_trustrag_full"]["coverage"]
    mc_targets = sorted({0.25, 0.35, round(c3_cov, 3), 0.50, 0.75, 1.00})
    matched_cov = matched_coverage_comparison(by_cfg, mc_targets)

    # 4. Dev (Phase 5E frozen manifest) vs Held-Out Test comparison
    dev_vs_test = {}
    for cid in ("C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"):
        d_oof = manifest["c3_c6_ablations"][cid]["oof_nested_cv_metrics_phase5d"]
        d_full = manifest["c3_c6_ablations"][cid]["full_dev_fitted_metrics_NOT_independent"]
        t_m = metrics_by_cfg[cid]
        dev_vs_test[cid] = {
            "fitted_temperature": manifest["c3_c6_ablations"][cid]["fitted_temperature"],
            "dev_oof_brier": d_oof["oof_brier"],
            "test_brier": t_m["candidate_proxy_calibration"]["brier"],
            "dev_oof_ece": d_oof["oof_ece"],
            "test_ece": t_m["candidate_proxy_calibration"]["ece"],
            "dev_oof_auroc": d_oof["oof_auroc"],
            "test_auroc": t_m["candidate_proxy_calibration"]["auroc"],
            "dev_oof_aurc": d_oof["oof_aurc"],
            "test_aurc": t_m["candidate_proxy_calibration"]["aurc"],
            "dev_full_frr": d_full["false_refusal_rate"],
            "test_frr": t_m["false_refusal_rate"],
            "dev_oof_refusal_f1": d_oof["strict_refusal_f1"],
            "test_refusal_f1": t_m["refusal_f1"],
            "dev_oof_sel_acc": d_oof["strict_selective_accuracy"],
            "test_sel_acc_proxy": t_m["proxy_selective_accuracy"],
        }

    # 5. Failure analysis sample (~30 diverse cases)
    failures = select_failure_cases(by_cfg)
    fail_csv = ART_DIR / "phase7_failure_analysis_30.csv"
    with fail_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(failures[0].keys()))
        w.writeheader()
        w.writerows(failures)

    # Save machine-readable artifacts
    summary_payload = {
        "schema_version": "phase7_statistical_analysis_v1",
        "proxy_label_disclaimer": (
            "All factual_correct and evidence_supported_correct metrics in this file are "
            "automated rubric-alias proxies (not human-verified ground truth). Raw JSONL "
            "retains factual_correct=null and evidence_supported_correct=null."
        ),
        "human_verified": False,
        "confirmatory": False,
        "source_artifacts_sha256": {
            "phase7_controlled_1200.jsonl": _sha256(RESULTS_PATH),
            "phase7_controlled_1200.jsonl.meta.json": _sha256(META_PATH),
            "phase7_controlled_1200_resume_check.json": _sha256(RESUME_PATH),
            "test_v1_2_evaluation_rubric.json": _sha256(RUBRIC_PATH),
        },
        "metrics_by_config": metrics_by_cfg,
        "matched_coverage_tie_aware": matched_cov,
        "dev_vs_heldout_test": dev_vs_test,
        "failure_sample_count": len(failures),
        "failure_category_counts": dict(Counter(f["sampling_category"] for f in failures)),
    }
    (ART_DIR / "phase7_metrics_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    (ART_DIR / "phase7_bootstrap_cis.json").write_text(
        json.dumps({"n_resamples": 10000, "group_key": "base_question_id", "seed": 42, "single_config_95_cis": bootstrap_cis, "paired_diff_95_cis": paired_diffs}, indent=2) + "\n",
        encoding="utf-8",
    )
    (ART_DIR / "phase7_risk_coverage_curves.json").write_text(json.dumps(rc_curves, indent=2) + "\n", encoding="utf-8")

    # Save compact CSV comparison table
    table_csv = ART_DIR / "phase7_c1_c6_comparison.csv"
    t_fields = [
        "config_id", "coverage", "abstain_rate", "caution_rate",
        "proxy_selective_accuracy", "proxy_unsupported_answer_rate",
        "proxy_complete_factual_acc_answered", "em_answered_complete", "token_f1_answered_complete",
        "refusal_precision", "refusal_recall", "refusal_f1", "false_refusal_rate",
        "appropriate_abstention_agreement", "contradiction_precision", "contradiction_recall", "contradiction_f1",
        "mean_claim_unsupported_rate_answered", "mean_citation_existence_rate_answered", "mean_citation_correctness_rate_answered",
        "cand_brier", "cand_ece", "cand_auroc", "cand_aurc",
        "raw_auroc", "raw_aurc",
        "latency_mean_ms", "latency_median_ms", "latency_p95_ms",
    ]
    with table_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=t_fields)
        w.writeheader()
        for cid in ALL_SIX_CONFIGS:
            m = metrics_by_cfg[cid]
            cal = m["candidate_proxy_calibration"]
            raw = m["candidate_proxy_raw_uncalibrated"] or {}
            w.writerow({
                "config_id": cid,
                **{k: m[k] for k in t_fields if k in m},
                "cand_brier": cal["brier"],
                "cand_ece": cal["ece"],
                "cand_auroc": cal["auroc"],
                "cand_aurc": cal["aurc"],
                "raw_auroc": raw.get("auroc"),
                "raw_aurc": raw.get("aurc"),
            })

    # Console summary for immediate inspection
    print("=== C1-C6 SUMMARY (AUTOMATED RUBRIC PROXY — NOT HUMAN VERIFIED) ===")
    for cid in ALL_SIX_CONFIGS:
        m = metrics_by_cfg[cid]
        cal = m["candidate_proxy_calibration"]
        raw = m["candidate_proxy_raw_uncalibrated"] or {}
        print(
            f"{cid:30s} cov={m['coverage']:.3f} selAcc={m['proxy_selective_accuracy']:.3f} "
            f"unsup={m['proxy_unsupported_answer_rate']:.3f} refF1={m['refusal_f1']:.3f} FRR={m['false_refusal_rate']:.3f} "
            f"confF1={m['contradiction_f1']:.3f} citC={m['mean_citation_correctness_rate_answered']} "
            f"Brier={cal['brier']:.4f} ECE={cal['ece']:.4f} AUROC={cal['auroc']:.4f} AURC={cal['aurc']:.4f} "
            f"rawAUROC={raw.get('auroc')} ms={m['latency_mean_ms']:.1f}"
        )
    print("\n=== PAIRED BOOTSTRAP DIFFS (C3 - OTHER, 10,000 GROUPED RESAMPLES) ===")
    for k, d in paired_diffs.items():
        print(f"  {k}:")
        for mname in ("appropriate_abstention", "refusal_f1", "proxy_selective_accuracy", "false_refusal_rate", "contradiction_f1", "candidate_brier", "candidate_aurc"):
            v = d[mname]
            print(f"    {mname:26s}: {v['point_diff']:+.4f}  95% CI [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")

    print("\n=== MATCHED COVERAGE (TIE-AWARE, CANDIDATE EV-SUPPORTED PROXY) ===")
    for tgt_k in [f"{t:.3f}" for t in mc_targets]:
        line = f"  cov={tgt_k}: " + " | ".join(
            f"{c[:2]} acc={matched_cov[c][tgt_k]['selective_accuracy_tie_aware']:.3f}(r={matched_cov[c][tgt_k]['selective_risk_tie_aware']:.3f})"
            for c in ALL_SIX_CONFIGS
        )
        print(line)

    print(f"\n=== FAILURE SAMPLE SAVED: {fail_csv} ({len(failures)} cases) ===")
    print("  Categories:", dict(Counter(f["sampling_category"] for f in failures)))


if __name__ == "__main__":
    main()
