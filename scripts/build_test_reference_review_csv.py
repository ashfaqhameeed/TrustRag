"""Generate compact 50-question reference-review worksheet for test_v1_1_hardened.

Strictly factual provenance:
- Lists ONLY verified authoritative reference sources actually checked via search
  (T001, T024, T026, T042, T043, T045, T047, T049).
- Leaves authoritative_url blank for the remaining 42 textbook items pending
  live URL verification — NEVER fabricates URLs or claims human verification.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trustrag.evaluation.benchmark_validator import load_benchmark_jsonl  # noqa: E402

# Authoritative URLs / references ONLY from search_web results verified in Phase 6A
VERIFIED_AUTHORITATIVE_URLS: dict[str, str] = {
    "T001": "https://www.nist.gov/ (MIL-STD-1815 Dec 10, 1980; ANSI/MIL-STD-1815A Feb 17, 1983)",
    "T024": "https://science.nasa.gov/mission/voyager/voyager-1/ (Aug 25, 2012 heliopause crossing)",
    "T026": "https://science.nasa.gov/ (Earth obliquity ~23.4 deg)",
    "T042": "https://patents.google.com/patent/US223898A/en (US Patent 223,898, Jan 27, 1880)",
    "T043": "https://www.toureiffel.paris/ (joint patent Sept 18, 1884: Eiffel, Koechlin, Nouguier, Sauvestre)",
    "T045": "https://www.britannica.com/biography/Hans-Lippershey (Oct 2, 1608 patent application)",
    "T047": "https://www.britannica.com/biography/Johannes-Gutenberg (Strasbourg ~1440; Mainz ~1450)",
    "T049": "https://www.britannica.com/biography/James-Watt (May 1765 separate condenser, Univ. of Glasgow)",
}


def main() -> None:
    bench_path = REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl"
    changelog_path = REPO_ROOT / "data/benchmarks/test/test_v1_1_changelog.json"
    out_csv = REPO_ROOT / "data/benchmarks/test/test_v1_1_reference_review_worksheet.csv"

    examples = load_benchmark_jsonl(bench_path)
    changelog = json.loads(changelog_path.read_text(encoding="utf-8"))
    cl_by_id = {e["base_question_id"]: e for e in changelog["entries"]}

    by_base: dict[str, dict[str, object]] = defaultdict(dict)
    for ex in examples:
        by_base[ex.base_question_id][ex.condition] = ex

    fieldnames = [
        "base_question_id",
        "domain_family",
        "question",
        "gold_answer",
        "question_refined_in_v1_1",
        "conflict_rewritten_in_v1_1",
        "support_passage",
        "conflict_passage",
        "partial_passage",
        "missing_only_passage",
        "shared_distractor_a",
        "shared_distractor_b",
        "verification_flag",
        "authoritative_url_if_checked",
        "changes_summary",
        # Blank human-review columns (NEVER pre-filled as approved!)
        "reviewer_reference_url",
        "reviewer_fact_verified",
        "reviewer_partial_missing_non_answerable",
        "reviewer_conflict_coherent",
        "reviewer_decision",
        "reviewer_notes",
    ]

    rows: list[dict[str, str]] = []
    for bid in sorted(by_base):
        comp = by_base[bid]["complete"]  # type: ignore[assignment]
        part = by_base[bid]["partial"]  # type: ignore[assignment]
        miss = by_base[bid]["missing"]  # type: ignore[assignment]
        cont = by_base[bid]["contradictory"]  # type: ignore[assignment]
        cl = cl_by_id[bid]

        comp_pass = {p.source_id: p.text for p in comp.supplied_passages}
        part_pass = {p.source_id: p.text for p in part.supplied_passages}
        miss_pass = {p.source_id: p.text for p in miss.supplied_passages}
        cont_pass = {p.source_id: p.text for p in cont.supplied_passages}

        fam = str(comp.cue_metadata.get("source_family", ""))
        src_main = f"{fam}_{bid}_main"
        src_alt = f"{fam}_{bid}_alt"
        src_bg1 = f"{fam}_{bid}_bg1"
        src_bg2 = f"{fam}_{bid}_bg2"
        src_bg3 = f"{fam}_{bid}_bg3"

        is_search_ver = bid in VERIFIED_AUTHORITATIVE_URLS
        ver_flag = (
            "search_verified_2026_pending_human_signoff"
            if is_search_ver
            else "pending_live_url_verification_and_human_signoff"
        )
        rows.append(
            {
                "base_question_id": bid,
                "domain_family": fam,
                "question": comp.question,
                "gold_answer": comp.gold_answer or "",
                "question_refined_in_v1_1": "yes" if cl["question_changed"] else "no",
                "conflict_rewritten_in_v1_1": "yes" if cl["conflict_changed"] else "no",
                "support_passage": comp_pass.get(src_main, ""),
                "conflict_passage": cont_pass.get(src_alt, ""),
                "partial_passage": part_pass.get(src_main, ""),
                "missing_only_passage": miss_pass.get(src_bg3, ""),
                "shared_distractor_a": comp_pass.get(src_bg1, ""),
                "shared_distractor_b": comp_pass.get(src_bg2, ""),
                "verification_flag": ver_flag,
                "authoritative_url_if_checked": VERIFIED_AUTHORITATIVE_URLS.get(bid, ""),
                "changes_summary": "; ".join(cl["changes"]),
                "reviewer_reference_url": "",
                "reviewer_fact_verified": "",
                "reviewer_partial_missing_non_answerable": "",
                "reviewer_conflict_coherent": "",
                "reviewer_decision": "",
                "reviewer_notes": "",
            }
        )

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Saved {out_csv} ({len(rows)} base questions; "
        f"search_verified={len(VERIFIED_AUTHORITATIVE_URLS)}, "
        f"pending_live_url={len(rows) - len(VERIFIED_AUTHORITATIVE_URLS)})"
    )


if __name__ == "__main__":
    main()
