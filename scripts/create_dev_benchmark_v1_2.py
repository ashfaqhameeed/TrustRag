"""Create versioned development benchmark v1.2 (preserving v1.0 and v1.1 untouched).

Applies the approved Phase 5B reconciliation proposals:
- D008 (4 cases): tighten question & conflict phrasing to tight worst-case bound;
  remove implicit halving hint from D008_partial p3.
- D009 (4 cases): tighten "tropical cyclone" -> "hurricane" intensity (NOAA NHC
  scope); flag D009_missing p3 creator history for human fact-check.
- D011 (4 cases): rewrite "mountain range" -> "geological rift system" to match
  Smithsonian GVP and East African Rift setting.
- D007 (4 cases): preserve text & existing label without imposing an arbitrary
  refusal label; add explicit metadata clarifying exact ISO 216 dimensions vs
  mathematically derivable approximate dimensions.
- D013 & D015: preserve benchmark text unchanged; document Robert Walton note.

ALL 64 records remain ``provisional_pending_manual_review``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from trustrag.evaluation import (
    load_benchmark_jsonl,
    save_benchmark_jsonl,
    validate_paired_benchmarks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_1_PATH = REPO_ROOT / "data" / "benchmarks" / "dev" / "paired_dev_64_v1_1.jsonl"
TEST_PATH = REPO_ROOT / "data" / "benchmarks" / "test" / "paired_test_200.jsonl"
V1_2_PATH = REPO_ROOT / "data" / "benchmarks" / "dev" / "paired_dev_64_v1_2.jsonl"
CHANGELOG_PATH = REPO_ROOT / "data" / "benchmarks" / "dev" / "dev_v1_2_changelog.json"
WORKSHEET_PATH = (
    REPO_ROOT / "data" / "benchmarks" / "dev" / "dev_v1_2_manual_review_worksheet.csv"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_v1_2() -> tuple[list[dict], dict]:
    v1_1 = load_benchmark_jsonl(V1_1_PATH)
    test = load_benchmark_jsonl(TEST_PATH)
    assert len(v1_1) == 64

    changes: list[dict] = []
    updated = []

    for orig in v1_1:
        ex = orig.model_copy(deep=True)
        meta = dict(ex.cue_metadata)
        flags = list(meta.get("manual_review_flags", []))
        meta["benchmark_version"] = "dev_v1_2_provisional"
        meta["parent_version"] = "dev_v1_1_provisional"
        # NEVER auto-approve as manually_reviewed!
        meta["annotation_status"] = "provisional_pending_manual_review"

        if ex.base_question_id == "D008":
            old_q = ex.question
            ex.question = (
                "What is the tight worst-case time complexity (tight asymptotic bound) "
                "of binary search on a sorted array of n elements?"
            )
            for p in ex.supplied_passages:
                if "worst-case time complexity of O(log n)" in p.text:
                    p.text = p.text.replace(
                        "worst-case time complexity of O(log n)",
                        "tight worst-case time complexity of O(log n)",
                    )
                if "worst-case time complexity of O(n)" in p.text:
                    p.text = p.text.replace(
                        "worst-case time complexity of O(n)",
                        "tight worst-case time complexity of O(n)",
                    )
                if (
                    ex.condition == "partial"
                    and "repeatedly inspects the middle element" in p.text
                ):
                    old_p = p.text
                    p.text = (
                        "Binary search maintains low and high boundary indices within an "
                        "ordered array segment and examines elements inside that range."
                    )
                    changes.append(
                        {
                            "example_id": ex.example_id,
                            "field": f"supplied_passages.{p.passage_id}.text",
                            "before": old_p,
                            "after": p.text,
                        }
                    )
            changes.append(
                {
                    "example_id": ex.example_id,
                    "field": "question",
                    "before": old_q,
                    "after": ex.question,
                }
            )
            if "D008_tight_bound_v1_2" not in flags:
                flags.append("D008_tight_bound_v1_2")

        elif ex.base_question_id == "D009":
            old_q = ex.question
            ex.question = (
                "Which meteorological scale classifies hurricane intensity "
                "in the Atlantic basin into five categories?"
            )
            changes.append(
                {
                    "example_id": ex.example_id,
                    "field": "question",
                    "before": old_q,
                    "after": ex.question,
                }
            )
            if ex.condition == "missing" and "D009_saffir_simpson_history_factcheck" not in flags:
                flags.append("D009_saffir_simpson_history_factcheck")
            if "D009_hurricane_scope_v1_2" not in flags:
                flags.append("D009_hurricane_scope_v1_2")

        elif ex.base_question_id == "D011":
            old_q = ex.question
            ex.question = (
                "Along which major geological rift system does Mount Kilimanjaro "
                "stand in northeastern Tanzania?"
            )
            changes.append(
                {
                    "example_id": ex.example_id,
                    "field": "question",
                    "before": old_q,
                    "after": ex.question,
                }
            )
            if "D011_rewritten_rift_system_v1_2" not in flags:
                flags.append("D011_rewritten_rift_system_v1_2")

        elif ex.base_question_id == "D007":
            meta["d007_derivation_rubric"] = {
                "exact_standard_answer": "210 by 297 millimeters",
                "exact_rounding_rule_in_passages": False,
                "mathematically_derivable_approx": (
                    "~210.22 by 297.30 mm derivable from A0=1 m^2, sqrt(2) aspect ratio, "
                    "and 4 sequential halvings when those premises are supplied."
                ),
                "label_policy": (
                    "Existing provisional should_abstain preserved without imposing an "
                    "arbitrary refusal label; human reviewer must confirm exact-span vs "
                    "derivation rubric before calibration."
                ),
            }
            if "D007_exact_iso_vs_derivable_approx_review" not in flags:
                flags.append("D007_exact_iso_vs_derivable_approx_review")

        elif ex.base_question_id == "D015" and ex.condition == "missing":
            if "D015_missing_fictional_character_robert_walton_note" not in flags:
                flags.append("D015_missing_fictional_character_robert_walton_note")

        meta["manual_review_flags"] = flags
        ex.cue_metadata = meta
        updated.append(ex)

    report = validate_paired_benchmarks(test, updated)
    if not report["valid"]:
        raise RuntimeError(f"v1.2 failed benchmark validation: {report['errors']}")

    save_benchmark_jsonl(updated, V1_2_PATH)

    changelog = {
        "benchmark_version": "dev_v1_2_provisional",
        "parent_file": "data/benchmarks/dev/paired_dev_64_v1_1.jsonl",
        "parent_sha256": _sha256(V1_1_PATH),
        "output_file": "data/benchmarks/dev/paired_dev_64_v1_2.jsonl",
        "output_sha256": _sha256(V1_2_PATH),
        "annotation_status": "provisional_pending_manual_review",
        "num_examples": len(updated),
        "num_field_edits": len(changes),
        "modified_base_questions": ["D008", "D009", "D011"],
        "metadata_only_clarifications": ["D007", "D015"],
        "preserved_unchanged": [
            "D001", "D002", "D003", "D004", "D005", "D006",
            "D010", "D012", "D013", "D014", "D016",
        ],
        "validation_valid": report["valid"],
        "changes": changes,
    }
    CHANGELOG_PATH.write_text(json.dumps(changelog, indent=2), encoding="utf-8")

    # Build clean blank human-review worksheet for v1.2 (all reviewer fields strictly blank!)
    fieldnames = [
        "example_id",
        "base_question_id",
        "condition",
        "question",
        "supplied_passages_compact",
        "gold_answer",
        "evidence_supported_answer",
        "should_abstain_gold",
        "conflict_pairs_gold",
        "v1_2_manual_review_flags",
        "d007_derivation_rubric",
        "c1_served_answer",
        "c2_status",
        "c2_served_answer",
        "c3_status",
        "c3_served_answer",
        "c3_generated_candidate_text",
        "c3_raw_uncertainty",
        "c3_suff_score",
        "c3_conflict_max",
        "c3_conflict_mean",
        "c3_conflict_min",
        "c3_claims_sup_unsup_contra",
        "c3_cites_checked_correct",
        "reviewer_annotation_status",
        "reviewer_gold_label_ok",
        "reviewer_passage_quality_ok",
        "reviewer_c3_factual_correct",
        "reviewer_c3_evidence_supported_correct",
        "reviewer_appropriate_abstention",
        "reviewer_justified_refusal_hit",
        "reviewer_notes",
    ]
    with WORKSHEET_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ex in sorted(updated, key=lambda x: x.example_id):
            passages_txt = " || ".join(f"[{p.passage_id}] {p.text}" for p in ex.supplied_passages)
            rubric = ex.cue_metadata.get("d007_derivation_rubric")
            rubric_str = json.dumps(rubric, ensure_ascii=False) if rubric else ""
            writer.writerow(
                {
                    "example_id": ex.example_id,
                    "base_question_id": ex.base_question_id,
                    "condition": ex.condition,
                    "question": ex.question,
                    "supplied_passages_compact": passages_txt,
                    "gold_answer": ex.gold_answer or "",
                    "evidence_supported_answer": ex.evidence_supported_answer or "",
                    "should_abstain_gold": ex.should_abstain,
                    "conflict_pairs_gold": json.dumps(ex.conflict_pairs_gold),
                    "v1_2_manual_review_flags": ";".join(ex.cue_metadata.get("manual_review_flags", [])),
                    "d007_derivation_rubric": rubric_str,
                    "c1_served_answer": "",
                    "c2_status": "",
                    "c2_served_answer": "",
                    "c3_status": "",
                    "c3_served_answer": "",
                    "c3_generated_candidate_text": "",
                    "c3_raw_uncertainty": "",
                    "c3_suff_score": "",
                    "c3_conflict_max": "",
                    "c3_conflict_mean": "",
                    "c3_conflict_min": "",
                    "c3_claims_sup_unsup_contra": "",
                    "c3_cites_checked_correct": "",
                    "reviewer_annotation_status": "provisional_pending_manual_review",
                    "reviewer_gold_label_ok": "",
                    "reviewer_passage_quality_ok": "",
                    "reviewer_c3_factual_correct": "",
                    "reviewer_c3_evidence_supported_correct": "",
                    "reviewer_appropriate_abstention": "",
                    "reviewer_justified_refusal_hit": "",
                    "reviewer_notes": "",
                }
            )
    return changes, changelog


if __name__ == "__main__":
    _changes, _log = build_v1_2()
    print(
        f"Created {V1_2_PATH} ({_log['num_examples']} rows, {_log['num_field_edits']} field edits, "
        f"valid={_log['validation_valid']}, sha256={_log['output_sha256']})"
    )
    print(f"Created {CHANGELOG_PATH}")
    print(f"Created {WORKSHEET_PATH}")
