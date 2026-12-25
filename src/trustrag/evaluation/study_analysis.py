"""Phase 6A/7 statistical analysis, paired cluster bootstrap CIs & matched-coverage metrics.

Strictly refuses mock outputs (``is_mock=True``) in final study summaries unless
explicitly overridden in unit tests.
"""

from __future__ import annotations

import math
import random
import re
import statistics
import string
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

from trustrag.evaluation.calibration_metrics import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
)
from trustrag.evaluation.review_metrics import (
    compute_appropriate_abstention,
    compute_justified_refusal_hit,
)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_WS_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_INLINE_CITATION_RE = re.compile(
    r"\[(?:\s*(?:chunk_id|passage_id|doc_id|source_id)\s*:\s*)?(?:c\d+|p\d+|cb|doc_\d+)\s*\]",
    re.IGNORECASE,
)


def strip_citations_and_outer_brackets(text: str | None) -> str:
    """Strip inline citation markers and stray balanced outer ``[...]`` wrappers.

    Strictly used inside EM / Token-F1 **scoring normalization** — NEVER modifies
    stored ``raw_generation``, ``generated_candidate_text``, or ``served_answer``.
    """
    if not text:
        return ""
    cleaned = _INLINE_CITATION_RE.sub(" ", text).strip()
    # Unwrap balanced outer square brackets emitted by small instruction models
    # (e.g., "[ENIAC was dedicated in 1946.] [c3]" -> "ENIAC was dedicated in 1946.")
    while cleaned.startswith("[") and cleaned.endswith("]") and len(cleaned) >= 2:
        inner = cleaned[1:-1].strip()
        if inner.count("[") == inner.count("]"):
            cleaned = inner
        else:
            break
    return _WS_RE.sub(" ", cleaned).strip()


def normalize_qa_text(text: str | None) -> str:
    """SQuAD-style normalization for EM / Token F1 comparison.

    Strips inline citation tags and balanced outer brackets first without
    mutating any stored raw generation strings.
    """
    cleaned = strip_citations_and_outer_brackets(text)
    if not cleaned:
        return ""
    s = cleaned.lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def exact_match(prediction: str | None, gold: str | None) -> float:
    return 1.0 if normalize_qa_text(prediction) == normalize_qa_text(gold) else 0.0


def token_f1(prediction: str | None, gold: str | None) -> float:
    p_toks = normalize_qa_text(prediction).split()
    g_toks = normalize_qa_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def assert_no_mock_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Fail fast if any mock output is passed into final study reporting."""
    mock_ids = [
        f"{r.get('config_id')}::{r.get('example_id')}"
        for r in records
        if r.get("is_mock")
    ]
    if mock_ids:
        raise ValueError(
            f"Refusing to include {len(mock_ids)} mock record(s) in study analysis "
            f"(first: {mock_ids[0]})."
        )


def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float | None:
    """Compute ROC AUC via Mann-Whitney rank sum (returns None if single class)."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_group_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[list[Mapping[str, Any]]], float | None],
    *,
    group_key: str = "base_question_id",
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute cluster bootstrap CI resampling entire ``base_question_id`` groups."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        gid = str(r.get(group_key, ""))
        if not gid:
            raise ValueError(f"Record missing group_key={group_key!r}")
        groups[gid].append(r)
    group_ids = sorted(groups.keys())
    if not group_ids:
        raise ValueError("No groups available for bootstrap CI.")

    point = metric_fn(list(records))
    rng = random.Random(seed)
    boot_vals: list[float] = []
    n_groups = len(group_ids)
    for _ in range(n_resamples):
        sample: list[Mapping[str, Any]] = []
        for _ in range(n_groups):
            pick = group_ids[rng.randrange(n_groups)]
            sample.extend(groups[pick])
        val = metric_fn(sample)
        if val is not None and not math.isnan(val):
            boot_vals.append(float(val))

    if not boot_vals:
        return {
            "point_estimate": point,
            "ci_low": None,
            "ci_high": None,
            "confidence_level": confidence_level,
            "n_groups": n_groups,
            "n_resamples_valid": 0,
        }

    boot_vals.sort()
    alpha = 1.0 - confidence_level
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (len(boot_vals) - 1))))
    hi_idx = min(len(boot_vals) - 1, int(math.ceil((1.0 - alpha / 2.0) * (len(boot_vals) - 1))))
    return {
        "point_estimate": round(point, 4) if point is not None else None,
        "ci_low": round(boot_vals[lo_idx], 4),
        "ci_high": round(boot_vals[hi_idx], 4),
        "confidence_level": confidence_level,
        "n_groups": n_groups,
        "n_resamples_valid": len(boot_vals),
    }


def paired_group_diff_bootstrap_ci(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[list[Mapping[str, Any]]], float | None],
    *,
    group_key: str = "base_question_id",
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for ``metric(A) - metric(B)`` using identical question draws."""
    ga: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    gb: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records_a:
        ga[str(r[group_key])].append(r)
    for r in records_b:
        gb[str(r[group_key])].append(r)

    shared_groups = sorted(set(ga.keys()) & set(gb.keys()))
    if not shared_groups:
        raise ValueError("No overlapping base_question_id groups between A and B.")

    val_a = metric_fn([r for g in shared_groups for r in ga[g]])
    val_b = metric_fn([r for g in shared_groups for r in gb[g]])
    point_diff = (val_a - val_b) if (val_a is not None and val_b is not None) else None

    rng = random.Random(seed)
    diffs: list[float] = []
    n_g = len(shared_groups)
    for _ in range(n_resamples):
        drawn_a: list[Mapping[str, Any]] = []
        drawn_b: list[Mapping[str, Any]] = []
        for _ in range(n_g):
            pick = shared_groups[rng.randrange(n_g)]
            drawn_a.extend(ga[pick])
            drawn_b.extend(gb[pick])
        va = metric_fn(drawn_a)
        vb = metric_fn(drawn_b)
        if va is not None and vb is not None:
            diffs.append(float(va - vb))

    if not diffs:
        return {
            "point_diff": None,
            "ci_low": None,
            "ci_high": None,
            "confidence_level": confidence_level,
            "n_groups": n_g,
            "n_resamples_valid": 0,
        }

    diffs.sort()
    alpha = 1.0 - confidence_level
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (len(diffs) - 1))))
    hi_idx = min(len(diffs) - 1, int(math.ceil((1.0 - alpha / 2.0) * (len(diffs) - 1))))
    return {
        "point_diff": round(point_diff, 4) if point_diff is not None else None,
        "ci_low": round(diffs[lo_idx], 4),
        "ci_high": round(diffs[hi_idx], 4),
        "confidence_level": confidence_level,
        "n_groups": n_g,
        "n_resamples_valid": len(diffs),
    }


def _extract_confidence(record: Mapping[str, Any]) -> float | None:
    unc = record.get("uncertainty")
    if isinstance(unc, Mapping):
        cal = unc.get("calibrated_confidence")
        if cal is not None:
            return float(cal)
        raw = unc.get("raw_uncertainty")
        if raw is not None:
            return max(0.0, min(1.0, 1.0 - float(raw)))
    # Baseline fallback: binary abstention indicator (1 if answered, 0 if abstained)
    return 0.0 if record.get("abstained") else 1.0


def _extract_correct(record: Mapping[str, Any], correct_key: str) -> int | None:
    val = record.get(correct_key)
    if val is None:
        return None
    return int(bool(val))


def compare_at_matched_coverage(
    records_by_config: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    coverage_targets: Sequence[float] = (0.25, 0.35, 0.50, 0.75, 1.0),
    correct_key: str = "evidence_supported_correct",
) -> dict[str, Any]:
    """Compare configurations at shared coverage operating points.

    Ranks each configuration's eligible labeled cases from highest to lowest
    confidence score (ties broken deterministically by ``example_id``) and
    computes selective risk (error rate) & accuracy on the top-``k`` answered cases.
    Distinguishes genuine ranking/reliability gains from merely refusing more often.
    """
    out: dict[str, dict[str, Any]] = {}
    for cid, recs in sorted(records_by_config.items()):
        eligible = []
        for r in recs:
            y = _extract_correct(r, correct_key)
            c = _extract_confidence(r)
            if y is not None and c is not None:
                eligible.append((c, str(r.get("example_id", "")), y))
        eligible.sort(key=lambda t: (-t[0], t[1]))
        n = len(eligible)
        cid_table: dict[str, Any] = {"n_eligible": n, "points": {}}
        if n == 0:
            out[cid] = cid_table
            continue
        for target in coverage_targets:
            k = max(1, min(n, int(round(float(target) * n))))
            top_k = eligible[:k]
            acc = sum(t[2] for t in top_k) / k
            risk = 1.0 - acc
            cid_table["points"][f"{target:.2f}"] = {
                "target_coverage": float(target),
                "realized_coverage": round(k / n, 4),
                "k_answered": k,
                "selective_accuracy": round(acc, 4),
                "selective_risk": round(risk, 4),
                "min_conf_threshold": round(top_k[-1][0], 4),
            }
        out[cid] = cid_table
    return out


def summarize_config_records(
    records: Sequence[Mapping[str, Any]],
    *,
    allow_mock_for_tests: bool = False,
) -> dict[str, Any]:
    """Compute complete metrics for one configuration's controlled-eval records."""
    if not records:
        raise ValueError("Cannot summarize empty records.")
    if not allow_mock_for_tests:
        assert_no_mock_records(records)

    n = len(records)
    answered = [r for r in records if not r.get("abstained")]
    abstained = [r for r in records if r.get("abstained")]
    caution = [r for r in records if r.get("status") == "ANSWER_WITH_CAUTION"]
    answerable = [r for r in records if not r.get("should_abstain_gold")]

    tp = sum(1 for r in records if r.get("should_abstain_gold") and r.get("abstained"))
    fp = sum(1 for r in records if (not r.get("should_abstain_gold")) and r.get("abstained"))
    fn = sum(1 for r in records if r.get("should_abstain_gold") and (not r.get("abstained")))
    tn = sum(1 for r in records if (not r.get("should_abstain_gold")) and (not r.get("abstained")))
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = 2.0 * ref_p * ref_r / (ref_p + ref_r) if (ref_p + ref_r) else 0.0
    frr = fp / len(answerable) if answerable else 0.0

    appr_abs = statistics.mean(
        compute_appropriate_abstention(bool(r.get("abstained")), bool(r.get("should_abstain_gold")))
        for r in records
    )
    just_hits = sum(
        compute_justified_refusal_hit(bool(r.get("abstained")), bool(r.get("should_abstain_gold")))
        for r in records
    )

    # Contradiction detection P/R/F1
    c_tp = c_fp = c_fn = 0
    for r in records:
        is_gold_contra = r.get("condition") == "contradictory"
        vs = r.get("verification_summary") or {}
        pred_contra = bool(vs.get("has_conflict")) or r.get("status") == "REFUSE_CONFLICTING_SOURCES"
        if is_gold_contra and pred_contra:
            c_tp += 1
        elif (not is_gold_contra) and pred_contra:
            c_fp += 1
        elif is_gold_contra and (not pred_contra):
            c_fn += 1
    c_p = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
    c_r = c_tp / (c_tp + c_fn) if (c_tp + c_fn) else 0.0
    c_f1 = 2.0 * c_p * c_r / (c_p + c_r) if (c_p + c_r) else 0.0

    # Claim & citation diagnostics
    unsup_rates = [
        float((r.get("verification_summary") or {})["unsupported_claim_rate"])
        for r in answered
        if (r.get("verification_summary") or {}).get("unsupported_claim_rate") is not None
    ]
    cit_exist = [
        float((r.get("verification_summary") or {})["citation_existence_rate"])
        for r in answered
        if (r.get("verification_summary") or {}).get("citation_existence_rate") is not None
    ]
    cit_corr = [
        float((r.get("verification_summary") or {})["citation_correctness_rate"])
        for r in answered
        if (r.get("verification_summary") or {}).get("citation_correctness_rate") is not None
    ]

    # QA correctness metrics (kept distinct: factual vs evidence-supported!)
    ev_ans = [_extract_correct(r, "evidence_supported_correct") for r in answered]
    ev_ans_valid = [x for x in ev_ans if x is not None]
    fac_ans = [_extract_correct(r, "factual_correct") for r in answered]
    fac_ans_valid = [x for x in fac_ans if x is not None]

    # Calibration & risk-coverage (threshold-free)
    cal_block: dict[str, Any] = {}
    for label_key in ("evidence_supported_correct", "factual_correct"):
        labeled = [
            (_extract_correct(r, label_key), _extract_confidence(r))
            for r in records
        ]
        labeled = [(y, c) for y, c in labeled if y is not None and c is not None]
        if labeled:
            yt = [int(y) for y, _ in labeled]
            yp = [float(c) for _, c in labeled]
            errs = [1 - y for y in yt]
            cal_block[label_key] = {
                "n_labeled": len(labeled),
                "brier_score": round(compute_brier_score(yt, yp), 4),
                "ece": round(compute_ece(yt, yp)["ece"], 4),
                "auroc": round(v, 4) if (v := compute_auroc(yt, yp)) is not None else None,
                "aurc": round(compute_aurc(errs, yp), 4),
                "risk_coverage_curve": compute_risk_coverage_curve(errs, yp),
            }

    # Latency & memory
    lats = [
        float(r.get("wall_latency_ms") or (r.get("telemetry") or {}).get("total_latency_ms") or 0.0)
        for r in records
    ]
    lats_sorted = sorted(lats)
    p95_idx = min(len(lats_sorted) - 1, max(0, math.ceil(0.95 * len(lats_sorted)) - 1))
    vrams = [
        float((r.get("telemetry") or {})["cuda_max_mem_allocated_mb"])
        for r in records
        if (r.get("telemetry") or {}).get("cuda_max_mem_allocated_mb") is not None
    ]

    # Per-condition breakdown
    by_condition: dict[str, dict[str, Any]] = {}
    for cond in ("complete", "partial", "missing", "contradictory"):
        subset = [r for r in records if r.get("condition") == cond]
        if not subset:
            continue
        status_counts = Counter(str(r.get("status")) for r in subset)
        by_condition[cond] = {
            "n": len(subset),
            "coverage": round(sum(1 for r in subset if not r.get("abstained")) / len(subset), 4),
            "abstain_rate": round(sum(1 for r in subset if r.get("abstained")) / len(subset), 4),
            "statuses": dict(sorted(status_counts.items())),
        }

    return {
        "config_id": str(records[0].get("config_id")),
        "n_total": n,
        "coverage": round(len(answered) / n, 4),
        "abstain_rate": round(len(abstained) / n, 4),
        "caution_rate": round(len(caution) / n, 4),
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "refusal_precision": round(ref_p, 4),
        "refusal_recall": round(ref_r, 4),
        "refusal_f1": round(ref_f1, 4),
        "false_refusal_rate": round(frr, 4),
        "appropriate_abstention_agreement": round(appr_abs, 4),
        "justified_refusal_hit_count": just_hits,
        "contradiction_precision": round(c_p, 4),
        "contradiction_recall": round(c_r, 4),
        "contradiction_f1": round(c_f1, 4),
        "mean_unsupported_claim_rate_answered": (
            round(statistics.mean(unsup_rates), 4) if unsup_rates else None
        ),
        "mean_citation_existence_rate_answered": (
            round(statistics.mean(cit_exist), 4) if cit_exist else None
        ),
        "mean_citation_correctness_rate_answered": (
            round(statistics.mean(cit_corr), 4) if cit_corr else None
        ),
        "evidence_supported_answer_accuracy": (
            round(statistics.mean(ev_ans_valid), 4) if ev_ans_valid else None
        ),
        "factual_answer_accuracy": (
            round(statistics.mean(fac_ans_valid), 4) if fac_ans_valid else None
        ),
        "calibration": cal_block,
        "latency_mean_ms": round(statistics.mean(lats_sorted), 3),
        "latency_median_ms": round(statistics.median(lats_sorted), 3),
        "latency_p95_ms": round(lats_sorted[p95_idx], 3),
        "latency_total_ms": round(sum(lats_sorted), 3),
        "peak_cuda_mem_allocated_mb": round(max(vrams), 2) if vrams else None,
        "by_condition": by_condition,
    }
