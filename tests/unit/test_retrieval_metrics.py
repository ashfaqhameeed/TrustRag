"""Unit tests for Recall@K, Precision@K, MRR, NDCG@K, and latency summaries."""

from __future__ import annotations

import math

import pytest

from trustrag.evaluation import (
    evaluate_retrieval_run,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
)


def test_recall_precision_mrr_and_ndcg() -> None:
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d"}

    assert recall_at_k(retrieved, relevant, 1) == pytest.approx(0.0)
    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(1.0)

    assert precision_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)

    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant, k=1) == pytest.approx(0.0)
    assert reciprocal_rank(retrieved, {"z"}) == pytest.approx(0.0)

    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(retrieved, relevant, 4) == pytest.approx(expected_dcg / expected_idcg)


def test_evaluate_retrieval_run_and_latency_summary() -> None:
    records = [
        {"retrieved_ids": ["a", "b", "c"], "relevant_ids": ["a"], "latency_ms": 10.0},
        {"retrieved_ids": ["x", "b", "c"], "relevant_ids": ["b"], "latency_ms": 30.0},
    ]
    res = evaluate_retrieval_run(records, ks=(1, 3))
    assert res["num_queries"] == 2
    assert res["mrr"] == pytest.approx(0.75)
    assert res["metrics_at_k"]["1"]["recall@1"] == pytest.approx(0.5)
    assert res["metrics_at_k"]["3"]["recall@3"] == pytest.approx(1.0)
    assert res["latency"]["mean_ms"] == pytest.approx(20.0)
    assert res["latency"]["max_ms"] == pytest.approx(30.0)

    empty_lat = summarize_latencies([])
    assert empty_lat["mean_ms"] == 0.0
