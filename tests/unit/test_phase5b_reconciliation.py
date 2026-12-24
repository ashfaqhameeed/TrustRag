"""Offline regression tests for Phase 5B benchmark v1.2, parser, and served-answer split."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from trustrag.config import load_config
from trustrag.evaluation import (
    compute_appropriate_abstention,
    compute_justified_refusal_hit,
    format_served_answer,
    load_benchmark_jsonl,
    validate_paired_benchmarks,
)
from trustrag.generation import MockLLMClient, detect_prompt_abstention
from trustrag.pipeline import TrustRAGPipeline
from trustrag.schemas import BenchmarkExample, BenchmarkPassage, ResponseStatus
from trustrag.verification import MockNLIBackend


def test_dev_v1_2_applies_d008_d009_d011_and_preserves_v1_0_v1_1_and_provisional() -> None:
    v1_0 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64.jsonl")
    v1_1 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_1.jsonl")
    v1_2 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_2.jsonl")
    test = load_benchmark_jsonl("data/benchmarks/test/paired_test_200.jsonl")

    assert len(v1_2) == 64
    report = validate_paired_benchmarks(test, v1_2)
    assert report["valid"] is True, report["errors"]

    for ex in v1_2:
        assert ex.cue_metadata["annotation_status"] == "provisional_pending_manual_review"
        assert ex.cue_metadata["benchmark_version"] == "dev_v1_2_provisional"

    by_id_12 = {ex.example_id: ex for ex in v1_2}
    by_id_11 = {ex.example_id: ex for ex in v1_1}

    # D008 tight bound & implicit halving removed from partial
    assert "tight worst-case time complexity" in by_id_12["D008_complete"].question
    assert all("repeatedly inspects the middle element" not in p.text for p in by_id_12["D008_partial"].supplied_passages)
    assert "tight worst-case time complexity of O(n)" in " ".join(p.text for p in by_id_12["D008_contradictory"].supplied_passages)

    # D009 hurricane scope
    assert "hurricane intensity" in by_id_12["D009_complete"].question
    assert "D009_saffir_simpson_history_factcheck" in by_id_12["D009_missing"].cue_metadata["manual_review_flags"]

    # D011 geological rift system rewrite
    assert "geological rift system" in by_id_12["D011_complete"].question
    assert "mountain range" not in by_id_12["D011_complete"].question

    # D007 preserves text & label; clarifies exact ISO vs derivable approx rubric
    assert by_id_12["D007_partial"].question == by_id_11["D007_partial"].question
    assert by_id_12["D007_partial"].should_abstain == by_id_11["D007_partial"].should_abstain
    rubric = by_id_12["D007_partial"].cue_metadata["d007_derivation_rubric"]
    assert rubric["exact_rounding_rule_in_passages"] is False
    assert "210.22" in rubric["mathematically_derivable_approx"]

    # D013 & D015 text preserved identically
    for qid in ("D013", "D015"):
        for cond in ("complete", "partial", "missing", "contradictory"):
            eid = f"{qid}_{cond}"
            assert by_id_12[eid].question == by_id_11[eid].question
            assert [p.text for p in by_id_12[eid].supplied_passages] == [p.text for p in by_id_11[eid].supplied_passages]

    # v1.0 and v1.1 untouched
    assert any("mountain range" in ex.question for ex in v1_0 if ex.base_question_id == "D011")
    assert any("mountain range" in ex.question for ex in v1_1 if ex.base_question_id == "D011")


def test_detect_prompt_abstention_handles_header_variants_without_false_positives() -> None:
    for text in (
        "INSUFFICIENT_EVIDENCE: missing date.",
        "Insufficient Evidence: no author named.",
        "Insufficient Evidence\n\nThe information provided does not specify rank 10.",
        "Insufficient evidence.\nCannot determine.",
        "Insufficient Evidence",
    ):
        flag, reason = detect_prompt_abstention(text)
        assert flag is True, f"Missed abstention: {text!r}"
        assert reason

    # Ordinary answers mentioning "insufficient evidence" mid-sentence must NOT trigger abstention
    for ordinary in (
        "ENIAC was dedicated in 1946 [c1], refuting earlier claims of insufficient evidence.",
        "Historians noted insufficient evidence for the 1945 rumor, confirming 1946 [c1].",
    ):
        flag, _ = detect_prompt_abstention(ordinary)
        assert flag is False, f"False positive abstention on: {ordinary!r}"


def test_standardized_abstention_metrics_and_served_vs_candidate_separation() -> None:
    # appropriate_abstention = agreement between served decision & expected abstention
    assert compute_appropriate_abstention(abstained=False, should_abstain=False) == 1
    assert compute_appropriate_abstention(abstained=True, should_abstain=True) == 1
    assert compute_appropriate_abstention(abstained=False, should_abstain=True) == 0
    assert compute_appropriate_abstention(abstained=True, should_abstain=False) == 0

    # justified_refusal_hit = true-positive refusal ONLY
    assert compute_justified_refusal_hit(abstained=False, should_abstain=False) == 0
    assert compute_justified_refusal_hit(abstained=True, should_abstain=True) == 1
    assert compute_justified_refusal_hit(abstained=True, should_abstain=False) == 0

    # served_answer MUST hide suppressed candidate text on REFUSE_*
    served_ref = format_served_answer(
        ResponseStatus.REFUSE_CONFLICTING_SOURCES,
        "Mary Shelley authored Frankenstein.",
        refusal_reason="Sources conflict.",
    )
    assert served_ref.startswith("REFUSED (conflicting sources):")
    assert "Mary Shelley" not in served_ref

    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    ex = BenchmarkExample(
        example_id="SEP_missing",
        base_question_id="SEP",
        split="dev",
        condition="missing",
        question="Who wrote Frankenstein?",
        supplied_passages=[BenchmarkPassage(passage_id="p1", text="Cacti live in deserts.")],
        should_abstain=True,
    )
    llm = MockLLMClient(default_response="Insufficient Evidence\n\nNo author in passages.")
    pipe = TrustRAGPipeline(cfg, llm, config_id="C3_trustrag_full", nli_backend=MockNLIBackend(), allow_mock=True)
    resp = pipe.run_example(ex)
    assert resp.abstained is True
    assert resp.served_answer is not None and resp.served_answer.startswith("REFUSED (insufficient evidence):")
    assert resp.generated_candidate_text == "Insufficient Evidence\n\nNo author in passages."


def test_v1_2_worksheet_and_phase5b_notebook() -> None:
    ws_path = Path("data/benchmarks/dev/dev_v1_2_manual_review_worksheet.csv")
    with ws_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 64
    assert all(r["reviewer_annotation_status"] == "provisional_pending_manual_review" for r in rows)
    assert all(r["reviewer_appropriate_abstention"] == "" for r in rows)
    assert all(r["reviewer_justified_refusal_hit"] == "" for r in rows)
    assert "c3_served_answer" in rows[0] and "c3_generated_candidate_text" in rows[0]

    nb_path = Path("notebooks/TrustRAG_Phase5B_Colab.ipynb")
    raw = nb_path.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw
    assert "paired_dev_64_v1_2.jsonl" in raw
    assert "phase5b_dev_v1_2_summary.json" in raw
    assert "phase5b_dev_v1_2_c1_c2.jsonl" in raw
    assert "phase5b_dev_v1_2_features.jsonl" in raw
    data = json.loads(raw)
    code_blob = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
    assert '"calibration_fitted": False' in code_blob
    assert '"served_answer"' in code_blob
    assert '"generated_candidate_text"' in code_blob
