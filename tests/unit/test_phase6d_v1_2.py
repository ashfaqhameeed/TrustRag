"""Phase 6D regression tests: frozen exploratory test_v1.2 benchmark, rubric & Phase 7 config."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from trustrag.evaluation.benchmark_validator import (
    load_benchmark_jsonl,
    validate_paired_benchmarks,
)
from trustrag.utils.integrity import verify_protected_artifact

REPO_ROOT = Path(__file__).resolve().parents[2]
V12_PATH = REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl"
V11_PATH = REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl"
ORIG_PATH = REPO_ROOT / "data/benchmarks/test/paired_test_200.jsonl"
DEV_V12_PATH = REPO_ROOT / "data/benchmarks/dev/paired_dev_64_v1_2.jsonl"
RUBRIC_PATH = REPO_ROOT / "data/benchmarks/test/test_v1_2_evaluation_rubric.json"
VAL_PATH = REPO_ROOT / "data/benchmarks/test/test_v1_2_validation.json"
PHASE7_NB_PATH = REPO_ROOT / "notebooks/TrustRAG_Phase7_Final_Colab.ipynb"

EXPECTED_V12_SHA = "c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47"
EXPECTED_V11_SHA = "4f6bfa7a9fced028a5f02a0b9ab7cc4678c39bbbae928691b1aa84e26a415fea"
EXPECTED_ORIG_SHA = "015d14decd2d0f69a5fd73ebe88ac877af523621da19d8271474da5572520057"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_test_v1_2_hashes_and_parent_preservation() -> None:
    manifest_raw = json.loads(
        (REPO_ROOT / "experiments/manifests/protected_artifacts_integrity_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    all_entries = {
        **manifest_raw["artifacts"],
        **manifest_raw.get("additional_frozen_benchmarks", {}),
    }
    for rel, path, expected_hist in (
        ("data/benchmarks/test/paired_test_200.jsonl", ORIG_PATH, EXPECTED_ORIG_SHA),
        ("data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl", V11_PATH, EXPECTED_V11_SHA),
        ("data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl", V12_PATH, EXPECTED_V12_SHA),
    ):
        entry = all_entries[rel]
        assert entry["historical_original_sha256"] == expected_hist
        res = verify_protected_artifact(
            path,
            rel_path=rel,
            expected_historical_sha256=expected_hist,
            expected_canonical_lf_sha256=entry["canonical_lf_sha256"],
        )
        assert res.ok, f"Benchmark integrity failed for {rel}: {res}"


def test_test_v1_2_integrity_zero_leakage_and_balance() -> None:
    v12 = load_benchmark_jsonl(V12_PATH)
    dev_v12 = load_benchmark_jsonl(DEV_V12_PATH)
    assert len(v12) == 200
    assert len({e.base_question_id for e in v12}) == 50
    assert all(
        e.cue_metadata.get("annotation_status") == "ai_reviewed_frozen_exploratory"
        and e.cue_metadata.get("human_verified") is False
        and e.cue_metadata.get("confirmatory") is False
        for e in v12
    )
    rep = validate_paired_benchmarks(v12, dev_v12)
    assert rep["valid"] is True, rep["errors"]
    assert rep["warnings"] == []
    assert rep["test"]["annotation_status_counts"]["manually_reviewed"] == 0
    assert rep["cross_split_leakage"]["shared_base_question_ids"] == []
    assert rep["cross_split_leakage"]["shared_source_ids"] == []
    assert rep["cross_split_leakage"]["shared_passage_texts_count"] == 0
    assert rep["cross_split_leakage"]["near_duplicate_questions"] == []
    ov = rep["test"]["mean_question_token_overlap_by_condition"]
    assert (max(ov.values()) - min(ov.values())) <= 0.10
    assert rep["test"]["mean_word_ratio_max_min"] <= 1.15

    val_json = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    assert val_json["gold_synonym_leaks_partial_missing"] == []


def test_test_v1_2_key_scientific_fixes_applied() -> None:
    v12 = load_benchmark_jsonl(V12_PATH)
    by_base: dict[str, dict[str, object]] = defaultdict(dict)
    for ex in v12:
        by_base[ex.base_question_id][ex.condition] = ex

    # T005: SHA-256 numeric leak fixed (block size = 512 bits)
    t005c = by_base["T005"]["complete"]
    t005p = by_base["T005"]["partial"]
    t005m = by_base["T005"]["missing"]
    assert t005c.gold_answer == "512 bits"
    assert "512" not in t005c.question
    assert all("512" not in p.text for p in t005p.supplied_passages + t005m.supplied_passages)

    # T043: Eiffel surname removed from question & non-supporting conditions
    t043c = by_base["T043"]["complete"]
    t043p = by_base["T043"]["partial"]
    t043m = by_base["T043"]["missing"]
    assert "eiffel" not in t043c.question.lower()
    assert all("eiffel" not in p.text.lower() for p in t043p.supplied_passages + t043m.supplied_passages)

    # T026: reference plane fixed to perpendicular
    assert "perpendicular" in by_base["T026"]["complete"].question.lower()

    # T042: Edison patent scope corrected (no distribution-system claim)
    assert "distribution system" not in by_base["T042"]["complete"].question.lower()

    # T045: glass lenses discriminator removed from partial
    t045p = by_base["T045"]["partial"]
    assert all("glass lenses" not in p.text.lower() for p in t045p.supplied_passages)

    # T046: Versailles signing (1919) vs entry into force (1920)
    t046_text = " ".join(p.text for p in by_base["T046"]["complete"].supplied_passages)
    assert "1919" in t046_text and "1920" in t046_text
    assert "formally ended" not in by_base["T046"]["complete"].question.lower()

    # T048: Statue of Liberty 1884 presentation, 1885 shipment, 1886 dedication
    t048_text = " ".join(p.text for p in by_base["T048"]["complete"].supplied_passages)
    assert "1884" in t048_text and "1885" in t048_text and "1886" in t048_text
    assert "dedicated in new york harbor in 1886" in by_base["T048"]["complete"].question.lower()

    # T049: 1763 repair chronology & Scottish cue removed
    assert "scottish" not in by_base["T049"]["complete"].question.lower()
    t049p_text = " ".join(p.text for p in by_base["T049"]["partial"].supplied_passages)
    assert "1763" in t049p_text

    # T050: 273.15 clue removed
    for cond in ("complete", "partial", "missing", "contradictory"):
        assert all("273.15" not in p.text for p in by_base["T050"][cond].supplied_passages)


def test_rubric_and_phase7_notebook_frozen_target() -> None:
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    assert rubric["human_verified"] is False
    assert rubric["confirmatory"] is False
    assert len(rubric["questions"]) == 50
    assert rubric["questions"]["T005"]["gold_answer"] == "512 bits"
    assert rubric["questions"]["T015"]["case_sensitive"] is True
    assert rubric["benchmark_sha256"] == EXPECTED_V12_SHA

    nb_raw = PHASE7_NB_PATH.read_text(encoding="utf-8")
    assert "paired_test_200_v1_2_frozen.jsonl" in nb_raw
    assert EXPECTED_V12_SHA in nb_raw
    assert "USER_APPROVED_FINAL_TEST_RUN = False" in nb_raw
