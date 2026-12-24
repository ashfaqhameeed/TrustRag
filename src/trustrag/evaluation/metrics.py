"""Retrieval evaluation metrics (Phase 3) — extended with QA/verification metrics in Phase 7."""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence


def _dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Sequence[str],
    k: int,
) -> float:
    """Fraction of relevant IDs retrieved in the top ``k`` unique results."""
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    top = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return len(top & rel) / len(rel)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Sequence[str],
    k: int,
) -> float:
    """Fraction of top ``k`` results that are relevant."""
    if k <= 0:
        return 0.0
    rel = set(relevant_ids)
    top = _dedupe_preserve_order(retrieved_ids)[:k]
    return sum(1 for cid in top if cid in rel) / float(k)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Sequence[str],
    k: int | None = None,
) -> float:
    """Reciprocal rank of the first relevant result (0.0 if none found)."""
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    ranked = _dedupe_preserve_order(retrieved_ids)
    if k is not None:
        ranked = ranked[:k]
    for pos, cid in enumerate(ranked, start=1):
        if cid in rel:
            return 1.0 / float(pos)
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Sequence[str],
    k: int,
    relevance_grades: Mapping[str, float] | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain at ``k`` (binary or graded relevance)."""
    if k <= 0:
        return 0.0
    rel = set(relevant_ids)
    if relevance_grades is not None:
        grades = {cid: float(val) for cid, val in relevance_grades.items() if val > 0}
    else:
        grades = {cid: 1.0 for cid in rel}
    if not grades:
        return 0.0

    top = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for pos, cid in enumerate(top, start=1):
        gain = grades.get(cid, 0.0)
        if gain > 0.0:
            dcg += gain / math.log2(pos + 1.0)

    ideal_gains = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(gain / math.log2(pos + 1.0) for pos, gain in enumerate(ideal_gains, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compute summary latency statistics (ms): mean, median, p95, min, max."""
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    vals = sorted(float(x) for x in latencies_ms)
    p95_idx = min(len(vals) - 1, max(0, math.ceil(0.95 * len(vals)) - 1))
    return {
        "mean_ms": round(statistics.mean(vals), 3),
        "median_ms": round(statistics.median(vals), 3),
        "p95_ms": round(vals[p95_idx], 3),
        "min_ms": round(vals[0], 3),
        "max_ms": round(vals[-1], 3),
    }


def evaluate_retrieval_run(
    records: Sequence[Mapping[str, Any]],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Aggregate retrieval metrics over query records.

    Each record requires ``retrieved_ids`` (list[str]) and ``relevant_ids``
    (list[str]), with optional ``latency_ms`` (float) and ``relevance_grades``.
    """
    n = len(records)
    if n == 0:
        return {"num_queries": 0, "mrr": 0.0, "metrics_at_k": {}, "latency": summarize_latencies([])}

    metrics_at_k: dict[str, dict[str, float]] = {}
    for k in ks:
        recalls = [
            recall_at_k(r["retrieved_ids"], r["relevant_ids"], k) for r in records
        ]
        precisions = [
            precision_at_k(r["retrieved_ids"], r["relevant_ids"], k) for r in records
        ]
        mrrs_k = [
            reciprocal_rank(r["retrieved_ids"], r["relevant_ids"], k=k) for r in records
        ]
        ndcgs = [
            ndcg_at_k(
                r["retrieved_ids"],
                r["relevant_ids"],
                k,
                relevance_grades=r.get("relevance_grades"),
            )
            for r in records
        ]
        metrics_at_k[str(k)] = {
            f"recall@{k}": round(statistics.mean(recalls), 4),
            f"precision@{k}": round(statistics.mean(precisions), 4),
            f"mrr@{k}": round(statistics.mean(mrrs_k), 4),
            f"ndcg@{k}": round(statistics.mean(ndcgs), 4),
        }

    full_mrr = statistics.mean(
        reciprocal_rank(r["retrieved_ids"], r["relevant_ids"], k=None) for r in records
    )
    latencies = [float(r["latency_ms"]) for r in records if r.get("latency_ms") is not None]
    return {
        "num_queries": n,
        "mrr": round(full_mrr, 4),
        "metrics_at_k": metrics_at_k,
        "latency": summarize_latencies(latencies),
    }
