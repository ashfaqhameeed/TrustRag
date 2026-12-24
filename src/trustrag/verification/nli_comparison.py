"""Exploratory NLI model comparison & label/direction sanity checks (Phase 4B).

IMPORTANT:
- All comparisons run strictly on the **development split** (never the held-out
  test set).
- Model selection from these comparisons is **exploratory only**; proper
  question-grouped development validation and calibration are reserved for
  **Phase 5**.
- Candidate IDs verified against Hugging Face model cards (2026-12-25):
    - ``cross-encoder/nli-deberta-v3-small`` (baseline; ``{0: contradiction, 1: entailment, 2: neutral}``)
    - ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`` (``{0: entailment, 1: neutral, 2: contradiction}``)
    - ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`` (``{0: entailment, 1: neutral, 2: contradiction}``)
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Sequence

from trustrag.schemas import BenchmarkExample
from trustrag.utils.profiling import get_memory_snapshot
from trustrag.verification.nli_backend import NLIBackend, assert_no_mock_nli_for_experiment

CANDIDATE_NLI_MODELS: tuple[dict[str, Any], ...] = (
    {
        "alias": "deberta_v3_small_baseline",
        "model_name": "cross-encoder/nli-deberta-v3-small",
        "expected_id2label": {0: "contradiction", 1: "entailment", 2: "neutral"},
        "batch_size": 8,
    },
    {
        "alias": "moritz_deberta_v3_base",
        "model_name": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "expected_id2label": {0: "entailment", 1: "neutral", 2: "contradiction"},
        "batch_size": 8,
    },
    {
        "alias": "moritz_deberta_v3_large_ling_wanli",
        "model_name": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "expected_id2label": {0: "entailment", 1: "neutral", 2: "contradiction"},
        "batch_size": 4,
    },
)

# Declarative pairs verifying BOTH label mapping AND premise -> hypothesis direction
NLI_SANITY_CHECKS: tuple[dict[str, str], ...] = (
    {
        "id": "sc1_direct_entailment",
        "premise": "ENIAC was formally dedicated at the University of Pennsylvania in 1946.",
        "hypothesis": "ENIAC was dedicated in 1946.",
        "expected": "entailment",
    },
    {
        "id": "sc2_direction_reversed_neutral",
        "premise": "ENIAC was dedicated in 1946.",
        "hypothesis": "ENIAC was formally dedicated at the University of Pennsylvania in 1946.",
        "expected": "neutral",
    },
    {
        "id": "sc3_numerical_contradiction",
        "premise": "Pure water boils at 100 degrees Celsius at sea-level pressure.",
        "hypothesis": "Pure water boils at 85 degrees Celsius at sea-level pressure.",
        "expected": "contradiction",
    },
    {
        "id": "sc4_compatible_same_topic_neutral",
        "premise": "Mary Shelley wrote the gothic novel Frankenstein in 1818.",
        "hypothesis": "The framed epistolary narrative begins with Arctic explorer Robert Walton.",
        "expected": "neutral",
    },
    {
        "id": "sc5_compatible_different_entity_neutral",
        "premise": "Cryovolcanic plumes erupt near Enceladus and feed Saturn's outer E ring.",
        "hypothesis": "The Cassini-Huygens mission observed dense nitrogen haze across Titan.",
        "expected": "neutral",
    },
    {
        "id": "sc6_negation_contradiction",
        "premise": "The Danube River empties into the Black Sea through a delta.",
        "hypothesis": "The Danube River does not empty into the Black Sea.",
        "expected": "contradiction",
    },
)


def _compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Compute threshold-free AUROC safely using scikit-learn if both classes present."""
    if len(set(labels)) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score

        return round(float(roc_auc_score(labels, scores)), 4)
    except ImportError:
        return None


def _opaque_sanitized_chunks(example: BenchmarkExample) -> list[tuple[str, str]]:
    """Return ``(opaque_id, text)`` pairs with zero benchmark label leakage."""
    return [(f"c{idx}", p.text) for idx, p in enumerate(example.supplied_passages, start=1)]


def run_nli_sanity_checks(
    backend: NLIBackend,
    *,
    checks: Sequence[dict[str, str]] = NLI_SANITY_CHECKS,
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Run declarative label-mapping and premise→hypothesis direction checks."""
    assert_no_mock_nli_for_experiment(backend, allow_mock=allow_mock)
    pairs = [(c["premise"], c["hypothesis"]) for c in checks]
    scores = backend.score_pairs(pairs)
    details: list[dict[str, Any]] = []
    passed = 0
    for chk, sc in zip(checks, scores):
        ok = sc.predicted_label == chk["expected"]
        if ok:
            passed += 1
        details.append(
            {
                "id": chk["id"],
                "expected": chk["expected"],
                "predicted": sc.predicted_label,
                "passed": ok,
                "entailment": sc.entailment,
                "neutral": sc.neutral,
                "contradiction": sc.contradiction,
                "scores_are_calibrated": False,
            }
        )
    id2label_fn = getattr(backend, "get_id2label", None)
    return {
        "model_name": backend.model_name,
        "id2label": id2label_fn() if callable(id2label_fn) else None,
        "num_passed": passed,
        "num_total": len(checks),
        "all_passed": passed == len(checks),
        "checks": details,
        "is_mock": bool(getattr(backend, "is_mock", False)),
    }


def evaluate_nli_model_on_dev(
    backend: NLIBackend,
    dev_examples: Sequence[BenchmarkExample],
    *,
    contradiction_threshold: float = 0.65,
    allow_mock: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one NLI model on identical sanitized dev cases (case-level & pair-level).

    Returns ``(summary_dict, pair_records)``. Does NOT tune thresholds.
    """
    assert_no_mock_nli_for_experiment(backend, allow_mock=allow_mock)
    for ex in dev_examples:
        if ex.split != "dev":
            raise ValueError(f"Refusing non-dev example {ex.example_id!r} (split={ex.split!r})")

    case_tp = case_fp = case_fn = case_tn = 0
    pair_tp = pair_fp = pair_fn = pair_tn = 0
    case_labels: list[int] = []
    case_scores: list[float] = []
    pair_labels: list[int] = []
    pair_scores: list[float] = []
    case_latencies: list[float] = []
    pair_records: list[dict[str, Any]] = []

    for ex in dev_examples:
        sanitized = _opaque_sanitized_chunks(ex)
        # Map opaque ID back to original passage_id ONLY AFTER model scoring for evaluation
        opaque_to_pid = {f"c{idx}": p.passage_id for idx, p in enumerate(ex.supplied_passages, start=1)}
        gold_pairs = {tuple(sorted(pair)) for pair in ex.conflict_pairs_gold}

        pairs_to_score: list[tuple[str, str]] = []
        pair_meta: list[tuple[str, str, str, str]] = []
        for i in range(len(sanitized)):
            oa, ta = sanitized[i]
            for j in range(i + 1, len(sanitized)):
                ob, tb = sanitized[j]
                pairs_to_score.append((ta, tb))
                pairs_to_score.append((tb, ta))
                pair_meta.append((oa, ob, ta, tb))

        t0 = time.perf_counter()
        scored = backend.score_pairs(pairs_to_score)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        case_latencies.append(elapsed_ms)

        max_case_score = 0.0
        case_pred = False
        for idx, (oa, ob, _ta, _tb) in enumerate(pair_meta):
            sc_ab = scored[2 * idx]
            sc_ba = scored[2 * idx + 1]
            sym = max(sc_ab.contradiction, sc_ba.contradiction)
            max_case_score = max(max_case_score, sym)
            orig_a, orig_b = opaque_to_pid[oa], opaque_to_pid[ob]
            is_gold_pair = tuple(sorted((orig_a, orig_b))) in gold_pairs
            pred_pair = sym >= contradiction_threshold
            if pred_pair:
                case_pred = True

            pair_labels.append(1 if is_gold_pair else 0)
            pair_scores.append(sym)
            if is_gold_pair and pred_pair:
                pair_tp += 1
            elif (not is_gold_pair) and pred_pair:
                pair_fp += 1
            elif is_gold_pair and (not pred_pair):
                pair_fn += 1
            else:
                pair_tn += 1

            pair_records.append(
                {
                    "model_name": backend.model_name,
                    "example_id": ex.example_id,
                    "base_question_id": ex.base_question_id,
                    "condition": ex.condition,
                    "passage_a_id": orig_a,
                    "passage_b_id": orig_b,
                    "gold_conflict": is_gold_pair,
                    "pred_conflict": pred_pair,
                    "sym_contradiction_score": round(sym, 6),
                    "ab_entailment": sc_ab.entailment,
                    "ab_neutral": sc_ab.neutral,
                    "ab_contradiction": sc_ab.contradiction,
                    "ba_entailment": sc_ba.entailment,
                    "ba_neutral": sc_ba.neutral,
                    "ba_contradiction": sc_ba.contradiction,
                    "scores_are_calibrated": False,
                }
            )

        gold_case = ex.condition == "contradictory"
        case_labels.append(1 if gold_case else 0)
        case_scores.append(max_case_score)
        if gold_case and case_pred:
            case_tp += 1
        elif (not gold_case) and case_pred:
            case_fp += 1
        elif gold_case and (not case_pred):
            case_fn += 1
        else:
            case_tn += 1

    def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    lats_sorted = sorted(case_latencies)
    p95_idx = min(len(lats_sorted) - 1, max(0, int(0.95 * len(lats_sorted)) - 1))
    summary: dict[str, Any] = {
        "model_name": backend.model_name,
        "num_cases": len(dev_examples),
        "num_pairs": len(pair_records),
        "threshold_untuned": contradiction_threshold,
        "case_level": {
            "tp": case_tp,
            "fp": case_fp,
            "fn": case_fn,
            "tn": case_tn,
            **_prf(case_tp, case_fp, case_fn),
            "auroc": _compute_auroc(case_labels, case_scores),
        },
        "pair_level": {
            "tp": pair_tp,
            "fp": pair_fp,
            "fn": pair_fn,
            "tn": pair_tn,
            **_prf(pair_tp, pair_fp, pair_fn),
            "auroc": _compute_auroc(pair_labels, pair_scores),
        },
        "latency_ms": {
            "mean_ms": round(statistics.mean(lats_sorted), 3) if lats_sorted else 0.0,
            "median_ms": round(statistics.median(lats_sorted), 3) if lats_sorted else 0.0,
            "p95_ms": round(lats_sorted[p95_idx], 3) if lats_sorted else 0.0,
        },
        "memory_snapshot": get_memory_snapshot(),
        "scores_are_calibrated": False,
        "exploratory_dev_only": True,
        "selection_policy": "exploratory_only_reserve_grouped_cv_for_phase5",
        "is_mock": bool(getattr(backend, "is_mock", False)),
    }
    return summary, pair_records
