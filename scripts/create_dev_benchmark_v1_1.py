"""Create versioned development benchmark v1.1 WITHOUT overwriting v1.0.

Changes applied to ``paired_dev_64.jsonl`` -> ``paired_dev_64_v1_1.jsonl``:
1. ``D004`` distractor fix: replaces ``"Symphony No. 9"`` inside ``dist_a``
   (which leaked gold answer ``9`` into ``partial`` and ``missing``) with an
   answer-free neutral sentence referencing Beethoven's late choral symphony.
2. ``D011`` manual review flag: adds ``manual_review_flags=["D011_zone_vs_range_wording_nuance"]``
   without silently editing passage text.
3. Preserves ``annotation_status = "provisional_pending_manual_review"`` on all 64 cases.
4. NEVER reads or writes ``data/benchmarks/test/paired_test_200.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trustrag.evaluation.benchmark_validator import (  # noqa: E402
    load_benchmark_jsonl,
    save_benchmark_jsonl,
)

OLD_D004_DIST = (
    "The final movement of Beethoven's Symphony No. 9 sets text from "
    "Friedrich Schiller's poem Ode to Joy for soloists and chorus."
)
NEW_D004_DIST = (
    "The final movement of Beethoven's late choral symphony sets text from "
    "Friedrich Schiller's poem Ode to Joy for soloists and chorus."
)


def main() -> None:
    src_path = REPO_ROOT / "data" / "benchmarks" / "dev" / "paired_dev_64.jsonl"
    dst_path = REPO_ROOT / "data" / "benchmarks" / "dev" / "paired_dev_64_v1_1.jsonl"
    changelog_path = REPO_ROOT / "data" / "benchmarks" / "dev" / "dev_v1_1_changelog.json"

    examples = load_benchmark_jsonl(src_path)
    updated = []
    d004_edits = 0
    d011_flags = 0

    for orig in examples:
        ex = orig.model_copy(deep=True)
        ex.cue_metadata["benchmark_version"] = "dev_v1_1_provisional"
        ex.cue_metadata["derived_from"] = "paired_dev_64.jsonl"
        ex.cue_metadata["annotation_status"] = "provisional_pending_manual_review"

        if ex.base_question_id == "D004":
            for p in ex.supplied_passages:
                if p.text == OLD_D004_DIST:
                    p.text = NEW_D004_DIST
                    p.metadata["v1_1_edit"] = "removed_answer_leak_Symphony_No_9"
                    d004_edits += 1
            ex.cue_metadata["word_count_total"] = sum(len(p.text.split()) for p in ex.supplied_passages)

        if ex.base_question_id == "D011":
            flags = list(ex.cue_metadata.get("manual_review_flags", []))
            if "D011_zone_vs_range_wording_nuance" not in flags:
                flags.append("D011_zone_vs_range_wording_nuance")
            ex.cue_metadata["manual_review_flags"] = flags
            d011_flags += 1

        updated.append(ex)

    save_benchmark_jsonl(updated, dst_path)

    changelog = {
        "version": "dev_v1_1_provisional",
        "source_file": "data/benchmarks/dev/paired_dev_64.jsonl",
        "source_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
        "output_file": "data/benchmarks/dev/paired_dev_64_v1_1.jsonl",
        "output_sha256": hashlib.sha256(dst_path.read_bytes()).hexdigest(),
        "num_cases": len(updated),
        "annotation_status": "provisional_pending_manual_review",
        "changes": [
            {
                "base_question_id": "D004",
                "type": "answer_leakage_fix",
                "passages_updated": d004_edits,
                "old_text": OLD_D004_DIST,
                "new_text": NEW_D004_DIST,
            },
            {
                "base_question_id": "D011",
                "type": "manual_review_flag_only",
                "cases_flagged": d011_flags,
                "flag": "D011_zone_vs_range_wording_nuance",
                "note": "Passage text intentionally left unchanged pending human factual/wording review.",
            },
        ],
    }
    changelog_path.write_text(json.dumps(changelog, indent=2), encoding="utf-8")
    print(f"Created {dst_path} ({len(updated)} cases, D004 edits={d004_edits}, D011 flags={d011_flags})")
    print(f"Saved changelog: {changelog_path}")


if __name__ == "__main__":
    main()
