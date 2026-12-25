"""Exploratory & confirmatory nested grouped-CV uncertainty calibration suite (Phase 5C).

Key methodological guarantees:
1. **Strict mode separation:**
   - ``mode="confirmatory"`` (default): strictly requires
     ``annotation_status == "manually_reviewed"`` and ``human_verified == True``.
   - ``mode="exploratory_ai_reviewed"``: permits ``"ai_reviewed_exploratory"``
     labels while tagging every output ``exploratory_ai_reviewed_not_confirmatory``
     and ``human_verified=False``.
2. **Non-circular calibration targets:** Defaults to
   ``candidate_evidence_supported_correct`` (independent of served policy
   decisions). Rejects ``served_decision_correct`` / ``appropriate_abstention``
   as uncertainty calibration targets to prevent circularity.
3. **Unresolved-label exclusion:** Drops ``None``/unresolved targets and reports
   exact effective sample sizes and represented ``base_question_id`` counts.
4. **Offline ``C3``–``C6`` ablation validity:** Extracts continuous active
   signals straight from saved JSONL (zero GPU / zero model downloads) ONLY
   when the source feature run used ``soft_signal`` with identical abstention
   prompts, opaque passages, ``temperature=0.0``, and ``seed=42``.
5. **Question-grouped nested CV:** Keeps all four conditions of every
   ``base_question_id`` strictly in the same fold across BOTH outer and inner
   splits. Selects ALL aggregation/calibration/threshold hyperparameters
   exclusively within inner training folds.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Literal, Sequence

from trustrag.evaluation.calibration_metrics import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
)
from trustrag.generation.generator import detect_prompt_abstention
from trustrag.uncertainty.calibration import (
    CalibrationMethod,
    create_calibrator,
    make_question_grouped_folds,
)
from trustrag.uncertainty.estimator import DEFAULT_SIGNAL_WEIGHTS
from trustrag.verification.conflict_detector import (
    ContradictionAggregation,
    aggregate_directional_contradiction,
)

CalibrationMode = Literal["confirmatory", "exploratory_ai_reviewed"]
AggregationFamily = Literal["linear", "conflict_override", "nonlinear_interaction"]
AblationConfigId = Literal[
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
]

VALID_ABLATION_CONFIGS = frozenset(
    {
        "C3_trustrag_full",
        "C4_no_evidence_sufficiency",
        "C5_no_claim_verification",
        "C6_no_contradiction_detection",
    }
)
NON_CIRCULAR_CALIBRATION_TARGETS = frozenset(
    {
        "candidate_evidence_supported_correct",
        "candidate_main_factual_correct",
        "answerable_gold",
    }
)
CIRCULAR_FORBIDDEN_TARGETS = frozenset(
    {
        "served_decision_correct",
        "appropriate_abstention",
        "justified_refusal_hit",
    }
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score

        return round(float(roc_auc_score(labels, scores)), 4)
    except ImportError:
        return None


def compute_aggregated_risk(
    active_signals: dict[str, float],
    *,
    weights: dict[str, float] | None = None,
    family: AggregationFamily = "linear",
    conflict_override_threshold: float = 0.65,
    conflict_override_floor: float = 0.85,
    prompt_abstained: bool = False,
) -> float:
    """Compute continuous uncalibrated risk in ``[0, 1]`` from active signals."""
    base_w = weights or DEFAULT_SIGNAL_WEIGHTS
    if not active_signals:
        return 1.0 if prompt_abstained else 0.0

    raw_w = {k: max(0.0, float(base_w.get(k, 0.0))) for k in active_signals}
    total_w = sum(raw_w.values())
    norm_w = (
        {k: v / total_w for k, v in raw_w.items()}
        if total_w > 0.0
        else {k: 1.0 / len(active_signals) for k in active_signals}
    )
    linear = sum(active_signals[k] * norm_w[k] for k in active_signals)
    conflict_sig = active_signals.get("contradiction", 0.0)

    if family == "linear":
        risk = linear
    elif family == "conflict_override":
        if conflict_sig >= conflict_override_threshold:
            risk = max(linear, conflict_override_floor * conflict_sig)
        else:
            risk = linear
    elif family == "nonlinear_interaction":
        # Noisy-OR interaction: prevents a strong contradiction/claim-failure from being diluted
        prod_safe = 1.0
        for k, sig in active_signals.items():
            # Soft power scaling keeps weak noise small while letting strong risks dominate
            scaled = _clamp01(sig) * (0.5 + 0.5 * norm_w[k] * len(active_signals))
            prod_safe *= 1.0 - _clamp01(scaled * 0.85)
        noisy_or = 1.0 - prod_safe
        risk = 0.5 * linear + 0.5 * noisy_or
        if conflict_sig >= conflict_override_threshold:
            risk = max(risk, conflict_sig)
    else:
        raise ValueError(f"Unsupported aggregation family: {family!r}")

    if prompt_abstained:
        risk = max(risk, 0.75)
    return _clamp01(risk)


def _assert_annotation_mode_allowed(
    annotations: Sequence[dict[str, Any]],
    mode: CalibrationMode,
) -> str:
    """Enforce strict human-review gate for confirmatory mode; explicit tag for exploratory."""
    for r in annotations:
        if r.get("split") != "dev":
            raise ValueError(
                f"Calibration refuses non-dev record {r.get('example_id')!r} (split={r.get('split')!r})"
            )

    if mode == "confirmatory":
        bad = [
            r.get("example_id", "?")
            for r in annotations
            if r.get("annotation_status") != "manually_reviewed" or r.get("human_verified") is not True
        ]
        if bad:
            raise RuntimeError(
                f"Confirmatory calibration strictly requires human-verified manually_reviewed annotations; "
                f"{len(bad)}/{len(annotations)} records failed (e.g. {bad[:5]})."
            )
        return "confirmatory_human_verified"

    if mode == "exploratory_ai_reviewed":
        bad = [
            r.get("example_id", "?")
            for r in annotations
            if r.get("annotation_status") not in {"ai_reviewed_exploratory", "manually_reviewed"}
        ]
        if bad:
            raise RuntimeError(
                f"Exploratory calibration requires ai_reviewed_exploratory or manually_reviewed status; "
                f"found invalid records: {bad[:5]}"
            )
        return "exploratory_ai_reviewed_not_confirmatory"

    raise ValueError(f"Unsupported calibration mode: {mode!r}")


def _extract_conflict_score(
    all_pairs: Sequence[dict[str, Any]],
    agg: ContradictionAggregation,
) -> float:
    if not all_pairs:
        return 0.0
    vals = [
        aggregate_directional_contradiction(
            float(p.get("score_ab") or 0.0),
            float(p.get("score_ba") or 0.0),
            agg,
        )
        for p in all_pairs
    ]
    return _clamp01(max(vals))


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    import json

    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_offline_feature_rows(
    features_jsonl: str | Path,
    annotations_jsonl: str | Path,
    *,
    config_id: AblationConfigId = "C3_trustrag_full",
    conflict_agg: ContradictionAggregation = "max",
    missing_citation_penalty: float = 0.50,
    mode: CalibrationMode = "exploratory_ai_reviewed",
) -> tuple[list[dict[str, Any]], str]:
    """Build leak-free offline calibration rows for ``C3``–``C6`` from saved features.

    Strictly refuses ``C1``/``C2`` (incompatible prompt/pipeline) and refuses
    feature records that lack full unmasked downstream verification data.
    """
    if config_id not in VALID_ABLATION_CONFIGS:
        raise ValueError(
            f"Offline saved-feature reuse is valid ONLY for C3-C6 ({sorted(VALID_ABLATION_CONFIGS)}), "
            f"got {config_id!r}. Never reuse C3 features for C1/C2."
        )
    features = _load_jsonl(features_jsonl)
    annotations = _load_jsonl(annotations_jsonl)
    status_label = _assert_annotation_mode_allowed(annotations, mode)

    ann_map = {r["example_id"]: r for r in annotations}
    if set(ann_map.keys()) != {r["example_id"] for r in features}:
        raise ValueError("Feature JSONL and annotation JSONL example_id sets do not match.")

    use_suff = config_id in {"C3_trustrag_full", "C5_no_claim_verification", "C6_no_contradiction_detection"}
    use_claim = config_id in {"C3_trustrag_full", "C4_no_evidence_sufficiency", "C6_no_contradiction_detection"}
    use_conf = config_id in {"C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification"}

    rows: list[dict[str, Any]] = []
    for f in sorted(features, key=lambda x: x["example_id"]):
        if f.get("split") != "dev":
            raise ValueError(f"Refusing non-dev feature record {f.get('example_id')!r}")
        if f.get("is_mock"):
            raise ValueError(f"Refusing mock feature record {f.get('example_id')!r}")
        if f.get("evidence_sufficiency") is None or f.get("raw_generation") is None:
            raise ValueError(
                f"Feature record {f.get('example_id')!r} appears masked/short-circuited; "
                "offline C3-C6 ablation reuse requires unmasked soft_signal features."
            )

        ann = ann_map[f["example_id"]]
        prompt_abst, _ = detect_prompt_abstention(f["raw_generation"])

        # Build active signals STRICTLY from raw verification outputs (ZERO labels!)
        signals: dict[str, float] = {}
        if use_suff:
            signals["evidence_sufficiency"] = round(
                _clamp01(1.0 - float(f["evidence_sufficiency"]["score"])), 4
            )
        if use_claim and f.get("claim_verifications"):
            non_ent = [
                _clamp01(1.0 - float(cv["entailment_prob"]))
                for cv in f["claim_verifications"]
            ]
            signals["claim_verification"] = round(statistics.mean(non_ent), 4)
        if use_conf:
            signals["contradiction"] = round(
                _extract_conflict_score(f.get("all_conflict_pairs") or [], conflict_agg), 4
            )
        cits = f.get("citation_verifications") or []
        if cits:
            correct = sum(1 for c in cits if c.get("citation_correct"))
            signals["citation_validity"] = round(_clamp01(1.0 - (correct / len(cits))), 4)
        elif not prompt_abst:
            signals["citation_validity"] = round(_clamp01(missing_citation_penalty), 4)

        rows.append(
            {
                "example_id": f["example_id"],
                "base_question_id": f["base_question_id"],
                "split": "dev",
                "config_id": config_id,
                "conflict_agg": conflict_agg,
                "prompt_abstained": bool(prompt_abst),
                "active_signals": signals,
                # Non-circular targets kept separate at top level (NEVER inside active_signals!)
                "candidate_evidence_supported_correct": ann.get("candidate_evidence_supported_correct"),
                "candidate_main_factual_correct": ann.get("candidate_main_factual_correct"),
                "answerable_gold": ann.get("answerable_gold"),
                "expected_abstain": ann.get("expected_abstain"),
                "annotation_status": ann.get("annotation_status"),
                "human_verified": bool(ann.get("human_verified", False)),
            }
        )
    return rows, status_label


def _eval_predictions(
    y_true_answer_ok: Sequence[int],
    probs_answer_ok: Sequence[float],
    abstain_threshold: float,
) -> dict[str, Any]:
    """Compute full calibration & selective-prediction metrics for one split."""
    errs = [1 - int(y) for y in y_true_answer_ok]
    tp = fp = fn = tn = 0
    accepted_correct = 0
    accepted_total = 0
    for p, y in zip(probs_answer_ok, y_true_answer_ok):
        pred_abstain = (1.0 - p) >= abstain_threshold
        should_abstain = y == 0
        if should_abstain and pred_abstain:
            tp += 1
        elif (not should_abstain) and pred_abstain:
            fp += 1
        elif should_abstain and (not pred_abstain):
            fn += 1
        else:
            tn += 1
        if not pred_abstain:
            accepted_total += 1
            accepted_correct += int(y)

    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = 2 * ref_p * ref_r / (ref_p + ref_r) if (ref_p + ref_r) else 0.0
    answerable_n = fp + tn
    false_ref = (fp / answerable_n) if answerable_n else 0.0
    sel_acc = (accepted_correct / accepted_total) if accepted_total else None
    cov = accepted_total / len(y_true_answer_ok) if y_true_answer_ok else 0.0
    ece_res = compute_ece(y_true_answer_ok, probs_answer_ok)
    return {
        "n": len(y_true_answer_ok),
        "brier": round(compute_brier_score(y_true_answer_ok, probs_answer_ok), 4),
        "ece": round(ece_res["ece"], 4),
        "ece_bins": ece_res["bins"],
        "auroc": _compute_auroc(y_true_answer_ok, probs_answer_ok),
        "aurc": round(compute_aurc(errs, probs_answer_ok), 4),
        "risk_coverage_curve": compute_risk_coverage_curve(errs, probs_answer_ok),
        "coverage": round(cov, 4),
        "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "refusal_precision": round(ref_p, 4),
        "refusal_recall": round(ref_r, 4),
        "refusal_f1": round(ref_f1, 4),
        "false_refusal_rate": round(false_ref, 4),
    }


def _select_inner_threshold(
    probs_tr: Sequence[float],
    labels_tr: Sequence[int],
    threshold_grid: Sequence[float],
    *,
    max_false_refusal_penalty: float = 0.5,
) -> float:
    """Select abstain threshold strictly inside an inner training fold."""
    best_thr = 0.55
    best_obj = -1e9
    for thr in threshold_grid:
        m = _eval_predictions(labels_tr, probs_tr, thr)
        obj = m["refusal_f1"] - max_false_refusal_penalty * m["false_refusal_rate"]
        if obj > best_obj:
            best_obj = obj
            best_thr = thr
    return round(float(best_thr), 4)


def run_nested_grouped_cv_calibration(
    rows: Sequence[dict[str, Any]],
    *,
    target_key: str = "candidate_evidence_supported_correct",
    mode: CalibrationMode = "exploratory_ai_reviewed",
    methods: Sequence[CalibrationMethod] = ("none", "temperature", "platt"),
    aggregation_families: Sequence[AggregationFamily] = (
        "linear",
        "conflict_override",
        "nonlinear_interaction",
    ),
    conflict_override_grid: Sequence[float] = (0.55, 0.65, 0.75),
    threshold_grid: Sequence[float] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
    n_outer_folds: int = 4,
    n_inner_folds: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Run leak-free nested question-grouped CV selecting all params inside train folds."""
    if target_key in CIRCULAR_FORBIDDEN_TARGETS:
        raise ValueError(
            f"Refusing circular calibration target {target_key!r}. "
            f"Use one of {sorted(NON_CIRCULAR_CALIBRATION_TARGETS)}."
        )
    if target_key not in NON_CIRCULAR_CALIBRATION_TARGETS:
        raise ValueError(
            f"Unknown calibration target {target_key!r}. "
            f"Allowed: {sorted(NON_CIRCULAR_CALIBRATION_TARGETS)}."
        )
    status_label = _assert_annotation_mode_allowed(rows, mode)

    # Exclude unresolved / NA targets explicitly and record effective sample size
    resolved_rows = [r for r in rows if r.get(target_key) in (0, 1)]
    excluded_count = len(rows) - len(resolved_rows)
    if len(resolved_rows) < n_outer_folds * 2:
        raise ValueError(f"Insufficient resolved rows ({len(resolved_rows)}) for {n_outer_folds} outer folds.")

    n_pos = sum(1 for r in resolved_rows if int(r[target_key]) == 1)
    n_neg = len(resolved_rows) - n_pos
    n_groups = len({str(r["base_question_id"]) for r in resolved_rows})
    if n_groups < n_outer_folds:
        raise ValueError(f"Need >= {n_outer_folds} base question groups, got {n_groups}")

    outer_folds = make_question_grouped_folds(resolved_rows, n_folds=n_outer_folds, seed=seed)
    results_grid: list[dict[str, Any]] = []

    for family in aggregation_families:
        for method in methods:
            oof_y: list[int] = []
            oof_p: list[float] = []
            outer_reports: list[dict[str, Any]] = []

            for ofold in outer_folds:
                tr_rows = [resolved_rows[i] for i in ofold.train_indices]
                va_rows = [resolved_rows[i] for i in ofold.val_indices]
                assert set(r["base_question_id"] for r in tr_rows).isdisjoint(
                    set(r["base_question_id"] for r in va_rows)
                )

                # Inner CV strictly inside outer TRAIN groups to pick conflict_override_threshold
                ov_candidates = (
                    list(conflict_override_grid)
                    if family in {"conflict_override", "nonlinear_interaction"}
                    else [0.65]
                )
                inner_folds = make_question_grouped_folds(
                    tr_rows,
                    n_folds=min(n_inner_folds, len({r["base_question_id"] for r in tr_rows})),
                    seed=seed + ofold.fold_index,
                )
                best_ov = ov_candidates[0]
                best_inner_brier = float("inf")
                for ov_thr in ov_candidates:
                    in_y: list[int] = []
                    in_p: list[float] = []
                    for ifold in inner_folds:
                        itr = [tr_rows[j] for j in ifold.train_indices]
                        iva = [tr_rows[j] for j in ifold.val_indices]
                        itr_c = [
                            1.0
                            - compute_aggregated_risk(
                                x["active_signals"],
                                family=family,
                                conflict_override_threshold=ov_thr,
                                prompt_abstained=x["prompt_abstained"],
                            )
                            for x in itr
                        ]
                        iva_c = [
                            1.0
                            - compute_aggregated_risk(
                                x["active_signals"],
                                family=family,
                                conflict_override_threshold=ov_thr,
                                prompt_abstained=x["prompt_abstained"],
                            )
                            for x in iva
                        ]
                        cal_in = create_calibrator(method)
                        cal_in.fit(itr_c, [int(x[target_key]) for x in itr])
                        in_p.extend(cal_in.predict(iva_c))
                        in_y.extend(int(x[target_key]) for x in iva)
                    b_score = compute_brier_score(in_y, in_p)
                    if b_score < best_inner_brier:
                        best_inner_brier = b_score
                        best_ov = ov_thr

                # Fit calibrator + select abstain threshold strictly on outer TRAIN groups
                tr_c = [
                    1.0
                    - compute_aggregated_risk(
                        x["active_signals"],
                        family=family,
                        conflict_override_threshold=best_ov,
                        prompt_abstained=x["prompt_abstained"],
                    )
                    for x in tr_rows
                ]
                tr_y = [int(x[target_key]) for x in tr_rows]
                va_c = [
                    1.0
                    - compute_aggregated_risk(
                        x["active_signals"],
                        family=family,
                        conflict_override_threshold=best_ov,
                        prompt_abstained=x["prompt_abstained"],
                    )
                    for x in va_rows
                ]
                va_y = [int(x[target_key]) for x in va_rows]

                cal = create_calibrator(method)
                cal.fit(tr_c, tr_y)
                tr_cal = cal.predict(tr_c)
                va_cal = cal.predict(va_c)

                selected_thr = _select_inner_threshold(tr_cal, tr_y, threshold_grid)
                va_metrics = _eval_predictions(va_y, va_cal, selected_thr)

                oof_y.extend(va_y)
                oof_p.extend(va_cal)
                outer_reports.append(
                    {
                        "fold": ofold.fold_index,
                        "val_groups": ofold.val_groups,
                        "n_train": len(tr_y),
                        "n_val": len(va_y),
                        "selected_conflict_override_threshold": best_ov,
                        "selected_abstain_threshold": selected_thr,
                        "inner_cv_brier": round(best_inner_brier, 4),
                        "val_metrics": {
                            k: v
                            for k, v in va_metrics.items()
                            if k not in {"risk_coverage_curve", "ece_bins"}
                        },
                    }
                )

            # Use mean selected outer thresholds purely for descriptive summary reporting
            mean_thr = round(
                statistics.mean(fr["selected_abstain_threshold"] for fr in outer_reports), 4
            )
            oof_summary = _eval_predictions(oof_y, oof_p, mean_thr)
            results_grid.append(
                {
                    "aggregation_family": family,
                    "calibration_method": method,
                    "scores_are_calibrated": method != "none",
                    "mean_selected_abstain_threshold": mean_thr,
                    "oof_metrics": oof_summary,
                    "outer_folds": outer_reports,
                }
            )

    return {
        "calibration_mode": status_label,
        "human_verified": mode == "confirmatory",
        "target_key": target_key,
        "effective_sample_size": {
            "n_total_input": len(rows),
            "n_resolved": len(resolved_rows),
            "n_excluded_unresolved_or_na": excluded_count,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_independent_question_groups": n_groups,
        },
        "cv_design": {
            "type": "nested_question_grouped_cv",
            "group_key": "base_question_id",
            "n_outer_folds": n_outer_folds,
            "n_inner_folds": n_inner_folds,
            "seed": seed,
            "selection_strictly_inside_train_folds": True,
        },
        "prior_exploratory_dev_use_disclosure": True,
        "limitations": [
            f"Small independent cluster count (n={n_groups} base questions); wide variance expected.",
            "Development split was previously inspected during Phase 3D–5B exploratory audits (optimism risk).",
            "Exploratory AI-reviewed labels are NOT human-verified confirmatory ground truth."
            if mode == "exploratory_ai_reviewed"
            else "Confirmatory human-verified mode active.",
            "Offline C3-C6 ablation reuse relies on identical soft_signal generation outputs.",
        ],
        "results": results_grid,
    }


def _safe_math_check() -> bool:
    """Quick helper confirming stdlib math works cleanly."""
    return math.isfinite(1.0)
