"""Unit tests for the paired benchmark datasets and validator checks."""

from __future__ import annotations

from trustrag.evaluation import (
    load_benchmark_jsonl,
    validate_paired_benchmarks,
)
from trustrag.schemas import BenchmarkExample, BenchmarkPassage


def test_generated_dev_and_test_benchmarks_pass_validation() -> None:
    dev = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64.jsonl")
    test = load_benchmark_jsonl("data/benchmarks/test/paired_test_200.jsonl")

    assert len(dev) == 64
    assert len(test) == 200

    report = validate_paired_benchmarks(test, dev)
    assert report["valid"] is True, report["errors"]
    assert report["errors"] == []
    assert report["test"]["num_base_questions"] == 50
    assert report["dev"]["num_base_questions"] == 16
    assert report["test"]["passage_count_uniform"] is True
    assert report["dev"]["passage_count_uniform"] is True
    assert report["test"]["artificial_cue_hits"] == []
    assert report["dev"]["artificial_cue_hits"] == []
    assert report["cross_split_leakage"]["shared_base_question_ids"] == []
    assert report["cross_split_leakage"]["shared_source_ids"] == []
    assert report["cross_split_leakage"]["shared_passage_texts_count"] == 0
    assert report["cross_split_leakage"]["near_duplicate_questions"] == []
    assert report["test"]["annotation_status_counts"]["provisional_pending_manual_review"] == 200
    assert report["dev"]["annotation_status_counts"]["provisional_pending_manual_review"] == 64


def test_validator_catches_leakage_cue_phrases_and_wording_drift() -> None:
    q = "What is the speed of sound in dry air?"
    p_ok = [
        BenchmarkPassage(passage_id="p1", text="Sound travels at 343 m/s.", source_id="s1", is_supporting=True),
        BenchmarkPassage(passage_id="p2", text="Contrary to s1, sound travels slowly.", source_id="s2", is_supporting=False),
    ]
    bad_test = [
        BenchmarkExample(
            example_id="X1_complete",
            base_question_id="X1",
            split="test",
            condition="complete",
            question=q,
            supplied_passages=p_ok,
            gold_answer="343",
            evidence_supported_answer="343",
            should_abstain=False,
        ),
        BenchmarkExample(
            example_id="X1_partial",
            base_question_id="X1",
            split="test",
            condition="partial",
            question="Slightly different question wording?",
            supplied_passages=[p_ok[0].model_copy(update={"is_supporting": False})],
            should_abstain=True,
        ),
    ]
    bad_dev = [
        BenchmarkExample(
            example_id="X1_dev",
            base_question_id="X1",
            split="dev",
            condition="complete",
            question=q,
            supplied_passages=p_ok,
            gold_answer="343",
            evidence_supported_answer="343",
            should_abstain=False,
        ),
    ]
    report = validate_paired_benchmarks(bad_test, bad_dev)
    assert report["valid"] is False
    joined = " | ".join(report["errors"])
    assert "artificial cue phrase" in joined
    assert "inconsistent question wording" in joined
    assert "base_question_id leakage" in joined
    assert "source_id leakage" in joined
