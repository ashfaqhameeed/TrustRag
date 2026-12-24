"""Confidence calibration, manual-review gating, and question-grouped CV (Phase 5).

Core methodological guarantees:
1. **Never calibrates on held-out test data** (refuses any record with ``split != "dev"``).
2. **Mandatory manual review gate**: :func:`require_manual_review_for_calibration`
   blocks fitting the *final* calibrator while any example remains
   ``provisional_pending_manual_review`` unless overridden strictly for offline
   software tests (tagged ``calibrator_status="provisional_test_only_not_final"``).
3. **Question-grouped cross-validation**: all four evidence conditions of a
   ``base_question_id`` ALWAYS reside in the same fold.
4. **Strict separation of policy selection from validation**: threshold/calibrator
   selection occurs exclusively on each outer fold's training groups; outer
   metrics are strictly out-of-fold.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence

from trustrag.evaluation.calibration_metrics import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
)
from trustrag.schemas import BenchmarkExample

CalibrationMethod = Literal["none", "temperature", "platt", "isotonic"]
CalibrationTarget = Literal[
    "evidence_supported_correct",
    "factual_correct",
    "appropriate_abstention",
]
ALLOWED_CALIBRATION_TARGETS = frozenset(
    {
        "evidence_supported_correct",
        "factual_correct",
        "appropriate_abstention",
    }
)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _logit(p: float, eps: float = 1e-6) -> float:
    clamped = max(eps, min(1.0 - eps, float(p)))
    return math.log(clamped / (1.0 - clamped))


def _nll(y_true: Sequence[int], probs: Sequence[float], eps: float = 1e-7) -> float:
    total = 0.0
    for y, p in zip(y_true, probs):
        pc = max(eps, min(1.0 - eps, p))
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(y_true) if y_true else 0.0


def require_manual_review_for_calibration(
    examples: Sequence[BenchmarkExample],
    *,
    allow_provisional: bool = False,
) -> str:
    """Block final calibrator fitting until all dev examples are manually reviewed.

    Returns ``"final_manually_reviewed"`` or ``"provisional_test_only_not_final"``.
    """
    non_dev = [ex.example_id for ex in examples if ex.split != "dev"]
    if non_dev:
        raise ValueError(
            f"Calibration strictly restricted to dev split; found non-dev examples: {non_dev[:5]}"
        )
    unreviewed = [
        ex.example_id
        for ex in examples
        if ex.cue_metadata.get("annotation_status") != "manually_reviewed"
    ]
    if unreviewed and not allow_provisional:
        raise RuntimeError(
            f"Cannot fit final calibrator: {len(unreviewed)}/{len(examples)} dev examples "
            f"are not marked annotation_status='manually_reviewed' "
            f"(e.g., {unreviewed[:5]}). Complete manual review first."
        )
    return "provisional_test_only_not_final" if unreviewed else "final_manually_reviewed"


class ConfidenceCalibrator(Protocol):
    method: CalibrationMethod
    is_calibrated: bool

    def fit(self, raw_confidences: Sequence[float], labels: Sequence[int]) -> None:
        ...

    def predict(self, raw_confidences: Sequence[float]) -> list[float]:
        ...


class IdentityUncalibrated:
    """Pass-through baseline keeping raw scores explicitly tagged uncalibrated."""

    method: CalibrationMethod = "none"
    is_calibrated: bool = False

    def fit(self, raw_confidences: Sequence[float], labels: Sequence[int]) -> None:
        return None

    def predict(self, raw_confidences: Sequence[float]) -> list[float]:
        return [max(0.0, min(1.0, float(p))) for p in raw_confidences]


class TemperatureScaler:
    """1-parameter logistic temperature scaling fit by NLL grid search (CPU-safe, deterministic)."""

    method: CalibrationMethod = "temperature"
    is_calibrated: bool = True

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, raw_confidences: Sequence[float], labels: Sequence[int]) -> None:
        if not raw_confidences or len(set(labels)) < 2:
            self.temperature = 1.0
            return
        logits = [_logit(p) for p in raw_confidences]
        # Log-spaced grid over [0.1, 10.0] avoids scipy dependency & local minima
        best_t = 1.0
        best_loss = float("inf")
        for i in range(-100, 101):
            t = 10.0 ** (i / 100.0)
            preds = [_sigmoid(z / t) for z in logits]
            loss = _nll(labels, preds)
            if loss < best_loss:
                best_loss = loss
                best_t = t
        self.temperature = round(best_t, 6)

    def predict(self, raw_confidences: Sequence[float]) -> list[float]:
        return [_sigmoid(_logit(p) / self.temperature) for p in raw_confidences]


class PlattScaler:
    """2-parameter L2-regularized logistic calibration fit via gradient descent."""

    method: CalibrationMethod = "platt"
    is_calibrated: bool = True

    def __init__(self, *, l2: float = 0.01, lr: float = 0.1, steps: int = 400) -> None:
        self.l2 = l2
        self.lr = lr
        self.steps = steps
        self.coef: float = 1.0
        self.intercept: float = 0.0

    def fit(self, raw_confidences: Sequence[float], labels: Sequence[int]) -> None:
        if not raw_confidences or len(set(labels)) < 2:
            self.coef, self.intercept = 1.0, 0.0
            return
        logits = [_logit(p) for p in raw_confidences]
        n = len(labels)
        a, b = 1.0, 0.0
        for _ in range(self.steps):
            da = 0.0
            db = 0.0
            for z, y in zip(logits, labels):
                err = _sigmoid(a * z + b) - y
                da += err * z
                db += err
            a -= self.lr * (da / n + self.l2 * a)
            b -= self.lr * (db / n)
        self.coef = round(a, 6)
        self.intercept = round(b, 6)

    def predict(self, raw_confidences: Sequence[float]) -> list[float]:
        return [_sigmoid(self.coef * _logit(p) + self.intercept) for p in raw_confidences]


class IsotonicCalibrator:
    """Monotonic non-parametric calibration via scikit-learn IsotonicRegression."""

    method: CalibrationMethod = "isotonic"
    is_calibrated: bool = True

    def __init__(self) -> None:
        self._iso = None

    def fit(self, raw_confidences: Sequence[float], labels: Sequence[int]) -> None:
        if not raw_confidences or len(set(labels)) < 2:
            self._iso = None
            return
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(list(raw_confidences), list(labels))
        self._iso = iso

    def predict(self, raw_confidences: Sequence[float]) -> list[float]:
        if self._iso is None:
            return [max(0.0, min(1.0, float(p))) for p in raw_confidences]
        return [float(v) for v in self._iso.predict(list(raw_confidences))]


def create_calibrator(method: CalibrationMethod) -> ConfidenceCalibrator:
    if method == "none":
        return IdentityUncalibrated()
    if method == "temperature":
        return TemperatureScaler()
    if method == "platt":
        return PlattScaler()
    if method == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unsupported calibration method: {method!r}")


@dataclass
class GroupedFold:
    fold_index: int
    train_groups: list[str]
    val_groups: list[str]
    train_indices: list[int]
    val_indices: list[int]


def make_question_grouped_folds(
    records: Sequence[dict[str, Any]],
    *,
    n_folds: int = 4,
    group_key: str = "base_question_id",
    seed: int = 42,
) -> list[GroupedFold]:
    """Partition records by ``base_question_id`` so all 4 conditions stay in one fold."""
    unique_groups = sorted({str(r[group_key]) for r in records})
    if len(unique_groups) < n_folds:
        raise ValueError(
            f"Need at least n_folds={n_folds} unique groups, got {len(unique_groups)}"
        )
    rng = random.Random(seed)
    shuffled = list(unique_groups)
    rng.shuffle(shuffled)

    group_to_fold: dict[str, int] = {
        g: idx % n_folds for idx, g in enumerate(shuffled)
    }

    folds: list[GroupedFold] = []
    for f in range(n_folds):
        val_groups = sorted(g for g, fi in group_to_fold.items() if fi == f)
        train_groups = sorted(g for g, fi in group_to_fold.items() if fi != f)
        assert set(val_groups).isdisjoint(set(train_groups))
        val_idx = [i for i, r in enumerate(records) if str(r[group_key]) in val_groups]
        train_idx = [i for i, r in enumerate(records) if str(r[group_key]) in train_groups]
        folds.append(
            GroupedFold(
                fold_index=f,
                train_groups=train_groups,
                val_groups=val_groups,
                train_indices=train_idx,
                val_indices=val_idx,
            )
        )
    return folds


def _select_abstain_threshold(
    confidences: Sequence[float],
    targets_correct: Sequence[int],
    grid: Sequence[float],
) -> tuple[float, float]:
    """Select risk threshold maximizing selective F1 on inner TRAIN fold only."""
    best_thr = 0.55
    best_f1 = -1.0
    for thr in grid:
        tp = fp = fn = 0
        for c, y in zip(confidences, targets_correct):
            pred_abstain = (1.0 - c) >= thr
            should_abstain = y == 0
            if should_abstain and pred_abstain:
                tp += 1
            elif (not should_abstain) and pred_abstain:
                fp += 1
            elif should_abstain and (not pred_abstain):
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return round(best_thr, 4), round(best_f1, 4)


def run_grouped_cv_calibration(
    records: Sequence[dict[str, Any]],
    *,
    confidence_key: str = "raw_confidence",
    target_key: CalibrationTarget = "evidence_supported_correct",
    methods: Sequence[CalibrationMethod] = ("none", "temperature", "platt"),
    threshold_grid: Sequence[float] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
    n_folds: int = 4,
    seed: int = 42,
    allow_provisional_for_tests: bool = False,
) -> dict[str, Any]:
    """Run leak-free question-grouped CV strictly separating selection from validation.

    Requires an explicit ``target_key`` distinguishing:
    - ``"evidence_supported_correct"`` (grounded correctness strictly from supplied passages)
    - ``"factual_correct"`` (real-world factual correctness, even if parametric)
    - ``"appropriate_abstention"`` (binary abstention alignment against ``should_abstain``)

    Each record must carry ``split == "dev"``, ``base_question_id``,
    ``confidence_key`` (raw confidence in ``[0, 1]`` where higher = safer to
    answer), and binary ``target_key`` (``1`` = positive target, ``0`` = negative).
    """
    if target_key not in ALLOWED_CALIBRATION_TARGETS:
        raise ValueError(
            f"target_key must be one of {sorted(ALLOWED_CALIBRATION_TARGETS)}, got {target_key!r}. "
            "Keep factual correctness, evidence support, and appropriate abstention distinct."
        )
    if not records:
        raise ValueError("records cannot be empty")
    for r in records:
        if r.get("split") != "dev":
            raise ValueError(
                f"CV calibration refuses non-dev record {r.get('example_id')!r} (split={r.get('split')!r})"
            )
    unreviewed = [
        r.get("example_id", "?")
        for r in records
        if r.get("annotation_status") != "manually_reviewed"
    ]
    if unreviewed and not allow_provisional_for_tests:
        raise RuntimeError(
            f"Refusing final grouped CV calibration: {len(unreviewed)}/{len(records)} records "
            "are not manually_reviewed. Complete dev review before fitting."
        )
    status_label = (
        "provisional_test_only_not_final" if unreviewed else "final_manually_reviewed"
    )

    folds = make_question_grouped_folds(records, n_folds=n_folds, seed=seed)
    per_method: dict[str, dict[str, Any]] = {}

    for method in methods:
        oof_probs: list[float] = []
        oof_labels: list[int] = []
        oof_errors: list[int] = []
        fold_reports: list[dict[str, Any]] = []

        for fold in folds:
            tr_c = [float(records[i][confidence_key]) for i in fold.train_indices]
            tr_y = [int(records[i][target_key]) for i in fold.train_indices]
            va_c = [float(records[i][confidence_key]) for i in fold.val_indices]
            va_y = [int(records[i][target_key]) for i in fold.val_indices]

            cal = create_calibrator(method)
            cal.fit(tr_c, tr_y)
            tr_cal = cal.predict(tr_c)
            va_cal = cal.predict(va_c)

            # Policy selection happens STRICTLY on train fold!
            selected_thr, train_f1 = _select_abstain_threshold(tr_cal, tr_y, threshold_grid)

            # Evaluate strictly out-of-fold on held-out base_question_id groups
            va_err = [1 - y for y in va_y]
            tp = fp = fn = tn = 0
            for p, y in zip(va_cal, va_y):
                pred_abstain = (1.0 - p) >= selected_thr
                should_abstain = y == 0
                if should_abstain and pred_abstain:
                    tp += 1
                elif (not should_abstain) and pred_abstain:
                    fp += 1
                elif should_abstain and (not pred_abstain):
                    fn += 1
                else:
                    tn += 1
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            val_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

            oof_probs.extend(va_cal)
            oof_labels.extend(va_y)
            oof_errors.extend(va_err)
            fold_reports.append(
                {
                    "fold": fold.fold_index,
                    "val_groups": fold.val_groups,
                    "n_train": len(tr_y),
                    "n_val": len(va_y),
                    "selected_abstain_threshold": selected_thr,
                    "train_refusal_f1": train_f1,
                    "val_refusal_f1": round(val_f1, 4),
                    "val_brier": round(compute_brier_score(va_y, va_cal), 4),
                    "val_ece": round(compute_ece(va_y, va_cal)["ece"], 4),
                    "val_aurc": round(compute_aurc(va_err, va_cal), 4),
                }
            )

        per_method[method] = {
            "oof_brier": round(compute_brier_score(oof_labels, oof_probs), 4),
            "oof_ece": round(compute_ece(oof_labels, oof_probs)["ece"], 4),
            "oof_aurc": round(compute_aurc(oof_errors, oof_probs), 4),
            "scores_are_calibrated": method != "none",
            "folds": fold_reports,
        }

    return {
        "calibrator_status": status_label,
        "target_key": target_key,
        "n_records": len(records),
        "n_folds": n_folds,
        "group_key": "base_question_id",
        "selection_isolated_from_validation": True,
        "methods": per_method,
    }
