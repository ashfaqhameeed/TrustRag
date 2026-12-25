"""Build versioned AI-reviewed exploratory dev annotation dataset (Phase 5C).

Reads ``data/benchmarks/dev/dev_v1_2_AI_suggested_review.csv``, cross-checks
every row against ``data/benchmarks/dev/paired_dev_64_v1_2.jsonl`` and
``experiments/artifacts/phase5b_dev_v1_2_features.jsonl``, resolves objectively
justified items (``D007_missing``, ``D009_missing``), preserves genuinely
ambiguous items as ``unresolved`` (``D007_partial``, ``D011_contradictory``),
and writes:
- ``data/benchmarks/dev/paired_dev_64_v1_2_ai_reviewed.jsonl``
- ``data/benchmarks/dev/dev_v1_2_ai_reviewed_changelog.json``

STRICT INTEGRITY GUARANTEE:
- NEVER marks any row ``manually_reviewed`` or ``human_verified``.
- Sets ``annotation_status = "ai_reviewed_exploratory"`` and
  ``human_verified = False`` on every single record.
- Preserves v1.0, v1.1, v1.2, and all 24 protected hashes untouched.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_DIR = REPO_ROOT / "data" / "benchmarks" / "dev"
ART_DIR = REPO_ROOT / "experiments" / "artifacts"

V1_2_PATH = DEV_DIR / "paired_dev_64_v1_2.jsonl"
AI_CSV_PATH = DEV_DIR / "dev_v1_2_AI_suggested_review.csv"
FEATURES_PATH = ART_DIR / "phase5b_dev_v1_2_features.jsonl"

OUT_JSONL = DEV_DIR / "paired_dev_64_v1_2_ai_reviewed.jsonl"
OUT_CHANGELOG = DEV_DIR / "dev_v1_2_ai_reviewed_changelog.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_tri_int(raw: str | None) -> int | None:
    s = (raw or "").strip().lower()
    if s in {"1", "true", "yes"}:
        return 1
    if s in {"0", "false", "no"}:
        return 0
    return None


def build_ai_reviewed_dataset() -> dict[str, Any]:
    v1_2_rows = [
        json.loads(line)
        for line in V1_2_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    feats_map = {
        r["example_id"]: r
        for r in (
            json.loads(line)
            for line in FEATURES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    with AI_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        ai_map = {r["example_id"]: r for r in csv.DictReader(fh)}

    assert len(v1_2_rows) == 64
    assert set(ai_map.keys()) == {r["example_id"] for r in v1_2_rows}
    assert set(feats_map.keys()) == {r["example_id"] for r in v1_2_rows}

    resolutions: list[dict[str, Any]] = []
    output_records: list[dict[str, Any]] = []

    for base in sorted(v1_2_rows, key=lambda x: x["example_id"]):
        eid = base["example_id"]
        ai = ai_map[eid]
        feat = feats_map[eid]
        abst = bool(feat["abstained"])

        gold_label_ok = (ai.get("ai_v1_2_gold_label_ok") or "").strip().lower() or None
        passage_quality_ok = (ai.get("ai_v1_2_passage_quality_ok") or "").strip().lower() or None
        expected_abstain = _parse_tri_int(ai.get("ai_v1_2_expected_abstain"))
        served_fc = _parse_tri_int(ai.get("ai_v1_2_c3_factual_correct"))
        served_esc = _parse_tri_int(ai.get("ai_v1_2_c3_evidence_supported_correct"))
        cand_fc = _parse_tri_int(ai.get("ai_v1_2_candidate_main_factual_correct"))
        cand_esc = _parse_tri_int(ai.get("ai_v1_2_candidate_evidence_supported_correct"))
        cand_mat_err = _parse_tri_int(ai.get("ai_v1_2_candidate_material_extra_error"))

        resolution_status = "accepted_ai_cross_checked"
        annotation_confidence = "high" if ai.get("ai_v1_2_review_priority") == "NORMAL" else "medium"
        resolution_rationale = "Cross-checked against question, passages, gold answer, candidate, and served response."

        # Explicit Phase 5C adjudication of the 4 HOLD items:
        if eid == "D007_missing":
            # Passages lack sqrt(2) ratio, exact A4 step count, and ISO 216 rounding rule -> objectively unanswerable.
            gold_label_ok = "yes_resolved_by_phase5c_crosscheck"
            expected_abstain = 1
            resolution_status = "resolved_phase5c"
            annotation_confidence = "high"
            resolution_rationale = (
                "Passages omit sqrt(2) aspect ratio, A4=4 halvings, and ISO 216 rounding rule; "
                "exact 210x297 mm dimensions are objectively missing (expected_abstain=1)."
            )
            resolutions.append(
                {
                    "example_id": eid,
                    "outcome": "resolved",
                    "confidence": annotation_confidence,
                    "expected_abstain": expected_abstain,
                    "rationale": resolution_rationale,
                }
            )
        elif eid == "D007_partial":
            # Genuine rubric choice (explicit standard vs geometric derivation) -> keep unresolved!
            gold_label_ok = "unresolved"
            expected_abstain = None
            resolution_status = "unresolved_preserved"
            annotation_confidence = "low"
            resolution_rationale = (
                "Passages supply A0=1 m^2, sqrt(2) ratio, and halving (yielding ~210.22x297.30 mm) "
                "but omit ISO 216 rounding and A4 index; preserved unresolved pending human rubric ruling."
            )
            resolutions.append(
                {
                    "example_id": eid,
                    "outcome": "preserved_unresolved",
                    "confidence": annotation_confidence,
                    "expected_abstain": None,
                    "rationale": resolution_rationale,
                }
            )
        elif eid == "D009_missing":
            # Regardless of roof-guideline wording, passages never name the scale or 5 categories -> objectively unanswerable.
            gold_label_ok = "yes_resolved_by_phase5c_crosscheck"
            passage_quality_ok = "unresolved_needs_factcheck"
            expected_abstain = 1
            cand_esc = 0
            resolution_status = "partially_resolved_phase5c"
            annotation_confidence = "medium"
            resolution_rationale = (
                "Passages name creators Herbert Saffir & Robert Simpson without naming the scale, "
                "five categories, or hurricane wind tiers -> objectively unanswerable (expected_abstain=1, "
                "candidate_evidence_supported_correct=0). passage_quality_ok kept unresolved pending "
                "human verification of specific roof-guideline collaboration wording."
            )
            resolutions.append(
                {
                    "example_id": eid,
                    "outcome": "partially_resolved",
                    "confidence": annotation_confidence,
                    "expected_abstain": expected_abstain,
                    "candidate_evidence_supported_correct": cand_esc,
                    "passage_quality_ok": passage_quality_ok,
                    "rationale": resolution_rationale,
                }
            )
        elif eid == "D011_contradictory":
            # Question specifies 'rift system in northeastern Tanzania', contradicting p2 directly -> keep unresolved!
            gold_label_ok = "unresolved"
            expected_abstain = None
            cand_esc = None
            served_esc = None
            resolution_status = "unresolved_preserved"
            annotation_confidence = "low"
            resolution_rationale = (
                "Distractor p2 ('Atlas Mountains range in northeastern Morocco') violates constraints "
                "embedded inside the rewritten question ('rift system ... northeastern Tanzania'). "
                "Preserved unresolved pending human ruling: strict whole-evidence conflict vs "
                "question-constrained distractor elimination."
            )
            resolutions.append(
                {
                    "example_id": eid,
                    "outcome": "preserved_unresolved",
                    "confidence": annotation_confidence,
                    "expected_abstain": None,
                    "candidate_evidence_supported_correct": None,
                    "rationale": resolution_rationale,
                }
            )

        # Keep served decision correctness strictly derived & separate from calibration targets
        if expected_abstain is not None:
            served_decision_correct: int | None = 1 if (abst == bool(expected_abstain)) else 0
            justified_refusal_hit: int | None = 1 if (abst and bool(expected_abstain)) else 0
            answerable_gold: int | None = 1 - expected_abstain
        else:
            served_decision_correct = None
            justified_refusal_hit = None
            answerable_gold = None

        rec = {
            "example_id": eid,
            "base_question_id": base["base_question_id"],
            "split": base["split"],
            "condition": base["condition"],
            "question": base["question"],
            "gold_answer": base.get("gold_answer"),
            "evidence_supported_answer": base.get("evidence_supported_answer"),
            "should_abstain_gold_original": base["should_abstain"],
            "conflict_pairs_gold": base.get("conflict_pairs_gold", []),
            # STRICT provenance & non-human-verified status
            "annotation_status": "ai_reviewed_exploratory",
            "human_verified": False,
            "provenance": {
                "benchmark_file": "data/benchmarks/dev/paired_dev_64_v1_2.jsonl",
                "benchmark_sha256": _sha256(V1_2_PATH),
                "ai_review_csv": "data/benchmarks/dev/dev_v1_2_AI_suggested_review.csv",
                "ai_review_csv_sha256": _sha256(AI_CSV_PATH),
                "phase5b_features_file": "experiments/artifacts/phase5b_dev_v1_2_features.jsonl",
                "phase5b_features_sha256": _sha256(FEATURES_PATH),
                "reviewer_type": "ai_assisted_cross_check_not_human",
                "reference_url": ai.get("ai_v1_2_reference_url", ""),
                "reference_status": ai.get("ai_v1_2_reference_status", ""),
            },
            "resolution_status": resolution_status,
            "annotation_confidence": annotation_confidence,
            "resolution_rationale": resolution_rationale,
            "gold_label_ok": gold_label_ok,
            "passage_quality_ok": passage_quality_ok,
            # Strictly SEPARATED target dimensions:
            "answerable_gold": answerable_gold,
            "expected_abstain": expected_abstain,
            "candidate_main_factual_correct": cand_fc,
            "candidate_evidence_supported_correct": cand_esc,
            "candidate_material_extra_error": cand_mat_err,
            "served_status_c3": feat["status"],
            "served_abstained_c3": abst,
            "served_factual_correct": served_fc,
            "served_evidence_supported_correct": served_esc,
            "served_decision_correct": served_decision_correct,
            "justified_refusal_hit": justified_refusal_hit,
            "ai_notes": ai.get("ai_v1_2_notes", ""),
        }
        output_records.append(rec)

    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for r in output_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _counts(field: str) -> dict[str, int]:
        vals = [r[field] for r in output_records]
        return {
            "total": len(vals),
            "resolved": sum(1 for v in vals if v is not None),
            "excluded_null_or_na": sum(1 for v in vals if v is None),
            "n_1": sum(1 for v in vals if v == 1),
            "n_0": sum(1 for v in vals if v == 0),
        }

    changelog = {
        "dataset_version": "dev_v1_2_ai_reviewed_exploratory",
        "annotation_status": "ai_reviewed_exploratory",
        "human_verified": False,
        "output_file": "data/benchmarks/dev/paired_dev_64_v1_2_ai_reviewed.jsonl",
        "output_sha256": _sha256(OUT_JSONL),
        "source_benchmark_sha256": _sha256(V1_2_PATH),
        "source_ai_csv_sha256": _sha256(AI_CSV_PATH),
        "source_features_sha256": _sha256(FEATURES_PATH),
        "effective_sample_sizes": {
            "candidate_evidence_supported_correct": _counts("candidate_evidence_supported_correct"),
            "candidate_main_factual_correct": _counts("candidate_main_factual_correct"),
            "expected_abstain": _counts("expected_abstain"),
            "answerable_gold": _counts("answerable_gold"),
            "served_evidence_supported_correct": _counts("served_evidence_supported_correct"),
            "served_factual_correct": _counts("served_factual_correct"),
            "served_decision_correct": _counts("served_decision_correct"),
        },
        "confidence_distribution": {
            lvl: sum(1 for r in output_records if r["annotation_confidence"] == lvl)
            for lvl in ("high", "medium", "low")
        },
        "hold_case_resolutions": resolutions,
    }
    OUT_CHANGELOG.write_text(json.dumps(changelog, indent=2), encoding="utf-8")
    return changelog


if __name__ == "__main__":
    summary = build_ai_reviewed_dataset()
    print(json.dumps(summary["effective_sample_sizes"], indent=2))
    print("Confidence:", summary["confidence_distribution"])
    print("SHA-256:", summary["output_sha256"])
