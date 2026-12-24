"""Offline tests for Phase 4C diagnostic helpers and Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from trustrag.evaluation import (
    check_opaque_id_leakage,
    evaluate_sufficiency_on_dev,
    inspect_citation_format,
    load_benchmark_jsonl,
)
from trustrag.verification import EvidenceSufficiencyChecker


def test_inspect_citation_format_detects_placeholders_prefixes_and_invalid() -> None:
    clean = inspect_citation_format("ENIAC debuted in 1946 [c1] and used vacuum tubes [c2].", ["c1", "c2"])
    assert clean["uses_exact_opaque_format_only"] is True
    assert clean["valid_opaque_citations"] == ["c1", "c2"]
    assert clean["literal_placeholders_found"] == []
    assert clean["prefixed_citations_found"] == []

    prefixed = inspect_citation_format("Fact [chunk_id:c2] and [c1].", ["c1", "c2"])
    assert prefixed["uses_exact_opaque_format_only"] is False
    assert prefixed["prefixed_citations_found"] == ["chunk_id:c2"]
    assert prefixed["normalized_citations"] == ["c2", "c1"]

    placeholder = inspect_citation_format("Ref [chunk_id] and [id] and hallucinated [c9].", ["c1", "c2"])
    assert placeholder["uses_exact_opaque_format_only"] is False
    assert placeholder["literal_placeholders_found"] == ["chunk_id", "id"]
    assert placeholder["invalid_or_hallucinated_citations"] == ["c9"]


def test_check_opaque_id_leakage() -> None:
    assert check_opaque_id_leakage({"c1": "dev_D001_complete_p1", "c2": "dev_D001_complete_p2"}) is False
    assert check_opaque_id_leakage({"dev_D001_contradictory_p1": "x"}) is True
    assert check_opaque_id_leakage({"c1_partial": "x"}) is True
    assert check_opaque_id_leakage(None) is False


def test_evaluate_sufficiency_on_dev_v1_1_offline() -> None:
    v1_1 = load_benchmark_jsonl("data/benchmarks/dev/paired_dev_64_v1_1.jsonl")
    checker = EvidenceSufficiencyChecker(use_nli_sufficiency=False, sufficiency_threshold=0.50)
    summary, records = evaluate_sufficiency_on_dev(checker, v1_1)
    assert summary["num_cases"] == 64
    assert summary["use_nli_sufficiency"] is False
    assert summary["scores_are_calibrated"] is False
    assert len(records) == 64
    assert set(summary["by_condition"].keys()) == {"complete", "partial", "missing", "contradictory"}
    for cond in ("complete", "partial", "missing", "contradictory"):
        assert summary["by_condition"][cond]["count"] == 16
    assert set(summary["spotlight"].keys()) == {"D004", "D009", "D011"}

    # D004 separates cleanly after Phase 4B v1.1 fix + tightened numeric span heuristic
    d004 = {r["condition"]: r for r in summary["spotlight"]["D004"]}
    assert d004["complete"]["is_sufficient"] is True
    assert d004["partial"]["is_sufficient"] is False
    assert d004["missing"]["is_sufficient"] is False

    # D009 has interrogative NLI disabled; Phase 4C raw un-normalized fallback scored 0.3636,
    # whereas Phase 5 lightweight normalization raises D009_complete above 0.50.
    checker_raw = EvidenceSufficiencyChecker(
        use_nli_sufficiency=False,
        use_lightweight_normalization=False,
        sufficiency_threshold=0.50,
    )
    summary_raw, _ = evaluate_sufficiency_on_dev(checker_raw, v1_1)
    d009_raw = {r["condition"]: r for r in summary_raw["spotlight"]["D009"]}
    d009_norm = {r["condition"]: r for r in summary["spotlight"]["D009"]}
    assert all(r["nli_sufficiency_score"] is None for r in records)
    assert d009_raw["complete"]["score"] < 0.50
    assert d009_norm["complete"]["score"] > d009_raw["complete"]["score"]
    assert d009_norm["complete"]["score"] >= 0.50

    # Overall untuned dev v1.1 ordering holds across conditions
    bc = summary["by_condition"]
    assert bc["complete"]["mean_score"] > bc["partial"]["mean_score"] > bc["missing"]["mean_score"]

    # Refuse non-dev split
    test_ex = load_benchmark_jsonl("data/benchmarks/test/paired_test_200.jsonl")[:1]
    with pytest.raises(ValueError, match="Refusing non-dev"):
        evaluate_sufficiency_on_dev(checker, test_ex)


def test_phase4c_colab_notebook_valid_dev_only_and_new_filenames() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase4C_Colab.ipynb")
    raw_text = nb_path.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw_text
    assert "paired_dev_64_v1_1.jsonl" in raw_text
    assert "phase4c_dev_v1_1_summary.json" in raw_text
    assert "phase4c_dev_v1_1_sufficiency_64.jsonl" in raw_text
    assert "phase4c_dev_v1_1_c1_c6.jsonl" in raw_text
    assert "provisional_leading_candidate_not_finalized" in raw_text
    assert "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli" in raw_text
    assert "use_nli_sufficiency=False" in raw_text
    assert "oom_failed" in raw_text
    assert "empty_cache()" in raw_text
    assert "nli.unload()" in raw_text
    assert "llm.unload()" in raw_text

    data = json.loads(raw_text)
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 9
    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        ast.parse("\n".join(src_lines), filename=f"phase4c_colab_cell_{idx}.py")
