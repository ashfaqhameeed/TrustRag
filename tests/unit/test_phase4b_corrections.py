"""Regression tests for Phase 4B verification reliability corrections (offline)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from trustrag.config import load_config
from trustrag.evaluation import load_benchmark_jsonl, validate_paired_benchmarks
from trustrag.generation import (
    ABSTENTION_SYSTEM_PROMPT,
    STANDARD_SYSTEM_PROMPT,
    build_prompt,
    extract_citations,
)
from trustrag.schemas import Chunk, RetrievedChunk
from trustrag.verification import (
    CANDIDATE_NLI_MODELS,
    EvidenceSufficiencyChecker,
    MockNLIBackend,
    evaluate_nli_model_on_dev,
    run_nli_sanity_checks,
)
from trustrag.verification.evidence_sufficiency import _answer_span_heuristic


def _rc(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, doc_id="d", text=text, chunk_index=0),
        retriever="supplied",
        raw_score=1.0,
    )


def test_citation_prompts_use_concrete_c1_examples_and_parser_normalizes() -> None:
    assert "[chunk_id]" not in STANDARD_SYSTEM_PROMPT
    assert "[chunk_id]" not in ABSTENTION_SYSTEM_PROMPT
    assert "[c1]" in STANDARD_SYSTEM_PROMPT
    assert "[c1]" in ABSTENTION_SYSTEM_PROMPT

    prompt = build_prompt("Year?", [_rc("c1", "Text.")], require_inline_citations=True)
    assert "[chunk_id]" not in prompt
    assert "[c1]" in prompt

    assert extract_citations("[chunk_id:c3] Fact here [c1].") == ["c3", "c1"]
    assert extract_citations("[CHUNK_ID:p2] Another [c2].") == ["p2", "c2"]
    assert extract_citations("Bad [chunk_id] and [id] and [passage_id] and [source_id].") == []
    assert extract_citations("Duplicate [c1] and [chunk_id:c1].") == ["c1"]


def test_sufficiency_isolates_interrogative_nli_by_default_and_tightens_spans() -> None:
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    assert cfg.verification.evidence_sufficiency.use_nli_sufficiency is False

    mock = MockNLIBackend()
    checker = EvidenceSufficiencyChecker(nli_backend=mock, allow_mock=True)
    res = checker.check("In what year was ENIAC dedicated?", [_rc("c1", "ENIAC was dedicated in 1946.")])
    assert res.nli_sufficiency_score is None
    assert mock.calls == []  # Interrogative NLI NOT called by default!

    # Explicit opt-in still invokes NLI
    opt_in = EvidenceSufficiencyChecker(nli_backend=mock, use_nli_sufficiency=True, allow_mock=True)
    res2 = opt_in.check("In what year was ENIAC dedicated?", [_rc("c1", "ENIAC was dedicated in 1946.")])
    assert res2.nli_sufficiency_score is not None
    assert len(mock.calls) == 1

    # Tightened answer-span heuristics reject book titles & catalog identifiers
    assert _answer_span_heuristic("Who authored Frankenstein?", "Frankenstein, or The Modern Prometheus, debuted in 1818.") == 0.0
    assert _answer_span_heuristic("Who authored Frankenstein?", "Mary Shelley wrote Frankenstein in 1818.") == 1.0
    assert _answer_span_heuristic("How many symphonies did Beethoven complete?", "Beethoven wrote Symphony No. 9 in Vienna.") == 0.0
    assert _answer_span_heuristic("How many symphonies did Beethoven complete?", "Beethoven completed 9 symphonies.") == 1.0
    assert _answer_span_heuristic("What is the bit length of ISO 216?", "Standard ISO 216 defines paper ratios.") == 0.0


def test_dev_benchmark_v1_1_fixes_d004_and_flags_d011_preserving_provisional() -> None:
    v1_1 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_1.jsonl")
    test = load_benchmark_jsonl("data/benchmarks/test/paired_test_200.jsonl")
    assert len(v1_1) == 64

    report = validate_paired_benchmarks(test, v1_1)
    assert report["valid"] is True, report["errors"]

    for ex in v1_1:
        assert ex.cue_metadata["annotation_status"] == "provisional_pending_manual_review"
        assert ex.cue_metadata["benchmark_version"] == "dev_v1_1_provisional"
        if ex.base_question_id == "D004":
            for p in ex.supplied_passages:
                assert "Symphony No. 9" not in p.text or ex.condition in {"complete", "contradictory"}
                if ex.condition in {"partial", "missing"}:
                    assert "Symphony No. 9" not in p.text
        if ex.base_question_id == "D011":
            assert "D011_zone_vs_range_wording_nuance" in ex.cue_metadata["manual_review_flags"]

    # Confirm original v1.0 paired_dev_64.jsonl was NOT overwritten
    v1_0 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64.jsonl")
    d004_p = next(ex for ex in v1_0 if ex.example_id == "D004_partial")
    assert any("Symphony No. 9" in p.text for p in d004_p.supplied_passages)


def test_nli_comparison_sanity_checks_and_candidate_catalog() -> None:
    names = [m["model_name"] for m in CANDIDATE_NLI_MODELS]
    assert names == [
        "cross-encoder/nli-deberta-v3-small",
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    ]

    mock = MockNLIBackend()
    sc = run_nli_sanity_checks(mock, allow_mock=True)
    assert sc["num_total"] == 6
    assert sc["is_mock"] is True

    dev_subset = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_1.jsonl")[:8]
    summary, pair_records = evaluate_nli_model_on_dev(
        mock, dev_subset, contradiction_threshold=0.65, allow_mock=True
    )
    assert summary["num_cases"] == 8
    assert summary["num_pairs"] == 24
    assert summary["exploratory_dev_only"] is True
    assert summary["scores_are_calibrated"] is False
    assert summary["selection_policy"] == "exploratory_only_reserve_grouped_cv_for_phase5"
    assert len(pair_records) == 24


def test_phase4b_colab_notebook_valid_dev_only_and_new_filenames() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase4B_Colab.ipynb")
    raw_text = nb_path.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw_text
    assert "paired_dev_64_v1_1.jsonl" in raw_text
    assert "phase4b_nli_comparison_summary.json" in raw_text
    assert "phase4b_nli_comparison_pairs.jsonl" in raw_text
    assert "phase4b_sanity_checks.json" in raw_text
    assert "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli" in raw_text
    assert "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli" in raw_text
    assert "nli.unload()" in raw_text
    assert "sanity_check_failed" in raw_text
    assert "oom_failed" in raw_text
    assert "empty_cache()" in raw_text
    assert "accepted_as_valid_candidate" in raw_text

    data = json.loads(raw_text)
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        ast.parse("\n".join(src_lines), filename=f"phase4b_colab_cell_{idx}.py")
