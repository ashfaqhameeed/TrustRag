"""Calibration and selective-prediction evaluation metrics (Phase 5).

Includes:
- Brier score
- Expected Calibration Error (ECE) + reliability diagram bins
- Risk–coverage curve and Area Under the Risk–Coverage Curve (AURC)
- Selective QA summary: answer accuracy, unsupported answer rate, false refusal
  rate, refusal P/R/F1, coverage, caution rate, and abstain rate.
"""

from __future__ import annotations

from typing import Any, Sequence


def compute_brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Mean squared error between binary targets ``{0, 1}`` and predicted probabilities."""
    if not y_true or len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must be non-empty and equal length.")
    return sum((float(y) - float(p)) ** 2 for y, p in zip(y_true, y_prob)) / len(y_true)


def compute_ece(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute equal-width Expected Calibration Error and per-bin statistics."""
    if not y_true or len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must be non-empty and equal length.")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    n = len(y_true)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(y_prob)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idxs:
            bins.append({"bin_lo": round(lo, 4), "bin_hi": round(hi, 4), "count": 0, "mean_conf": None, "accuracy": None})
            continue
        mean_conf = sum(float(y_prob[i]) for i in idxs) / len(idxs)
        acc = sum(int(y_true[i]) for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - mean_conf)
        bins.append(
            {
                "bin_lo": round(lo, 4),
                "bin_hi": round(hi, 4),
                "count": len(idxs),
                "mean_conf": round(mean_conf, 4),
                "accuracy": round(acc, 4),
            }
        )
    return {"ece": ece, "n_bins": n_bins, "bins": bins}


def compute_risk_coverage_curve(
    errors: Sequence[int],
    confidences: Sequence[float],
) -> dict[str, list[float]]:
    """Compute selective risk–coverage curve sorted from highest to lowest confidence."""
    if not errors or len(errors) != len(confidences):
        raise ValueError("errors and confidences must be non-empty and equal length.")
    order = sorted(range(len(errors)), key=lambda i: (-float(confidences[i]), i))
    coverages: list[float] = []
    risks: list[float] = []
    thresholds: list[float] = []
    cum_err = 0
    n = len(errors)
    for k, idx in enumerate(order, start=1):
        cum_err += int(errors[idx])
        coverages.append(round(k / n, 6))
        risks.append(round(cum_err / k, 6))
        thresholds.append(round(float(confidences[idx]), 6))
    return {"coverages": coverages, "risks": risks, "thresholds": thresholds}


def compute_aurc(
    errors: Sequence[int],
    confidences: Sequence[float],
) -> float:
    """Compute Area Under the Risk–Coverage Curve (lower = better selective reliability)."""
    curve = compute_risk_coverage_curve(errors, confidences)
    covs = curve["coverages"]
    risks = curve["risks"]
    if len(covs) == 1:
        return float(risks[0])
    # Include coverage=0 anchor using first risk value for trapezoidal integration over [0, 1]
    area = covs[0] * risks[0]
    for i in range(1, len(covs)):
        area += 0.5 * (risks[i - 1] + risks[i]) * (covs[i] - covs[i - 1])
    return float(area)


def compute_selective_qa_metrics(
    records: Sequence[dict[str, Any]],
    *,
    confidence_key: str = "confidence",
    correct_key: str = "evidence_supported_correct",
) -> dict[str, Any]:
    """Compute full selective QA & abstention metrics for a list of evaluated responses.

    Each record requires: ``abstained`` (bool), ``should_abstain`` (bool),
    ``status`` (str), ``correct_key`` (bool/int or None), and ``confidence_key`` (float).
    Optional: ``has_unsupported_claim`` (bool).
    """
    if not records:
        raise ValueError("records cannot be empty")
    n = len(records)
    answered = [r for r in records if not r["abstained"]]
    abstained = [r for r in records if r["abstained"]]
    caution = [r for r in records if r.get("status") == "ANSWER_WITH_CAUTION"]
    answerable = [r for r in records if not r["should_abstain"]]

    tp = sum(1 for r in records if r["should_abstain"] and r["abstained"])
    fp = sum(1 for r in records if (not r["should_abstain"]) and r["abstained"])
    fn = sum(1 for r in records if r["should_abstain"] and (not r["abstained"]))
    tn = sum(1 for r in records if (not r["should_abstain"]) and (not r["abstained"]))
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = 2 * ref_p * ref_r / (ref_p + ref_r) if (ref_p + ref_r) else 0.0

    ans_correct = [
        int(bool(r[correct_key])) for r in answered if r.get(correct_key) is not None
    ]
    answer_acc = sum(ans_correct) / len(ans_correct) if ans_correct else None

    unsup_ans = sum(1 for r in answered if r.get("has_unsupported_claim"))
    unsupported_answer_rate = (unsup_ans / len(answered)) if answered else None
    false_refusal_rate = (fp / len(answerable)) if answerable else 0.0

    # Calibration & selective prediction over all records with valid labels
    labeled = [r for r in records if r.get(correct_key) is not None and r.get(confidence_key) is not None]
    if labeled:
        y_true = [int(bool(r[correct_key])) for r in labeled]
        y_prob = [float(r[confidence_key]) for r in labeled]
        errs = [1 - y for y in y_true]
        brier = round(compute_brier_score(y_true, y_prob), 4)
        ece_res = compute_ece(y_true, y_prob)
        ece_val = round(ece_res["ece"], 4)
        curve = compute_risk_coverage_curve(errs, y_prob)
        aurc_val = round(compute_aurc(errs, y_prob), 4)
    else:
        brier = ece_val = aurc_val = None
        ece_res = None
        curve = None

    return {
        "n_total": n,
        "coverage": round(len(answered) / n, 4),
        "abstain_rate": round(len(abstained) / n, 4),
        "caution_rate": round(len(caution) / n, 4),
        "answer_accuracy": round(answer_acc, 4) if answer_acc is not None else None,
        "unsupported_answer_rate": (
            round(unsupported_answer_rate, 4) if unsupported_answer_rate is not None else None
        ),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "refusal_precision": round(ref_p, 4),
        "refusal_recall": round(ref_r, 4),
        "refusal_f1": round(ref_f1, 4),
        "brier_score": brier,
        "ece": ece_val,
        "aurc": aurc_val,
        "reliability_bins": ece_res["bins"] if ece_res else None,
        "risk_coverage_curve": curve,
    }
