# TrustRAG Paired Benchmarks (Provisional — Pending Manual Review)

> **Status:** All `264` generated records (`64` dev + `200` test) are explicitly marked **`provisional_pending_manual_review`**. Do **not** treat this benchmark as frozen until manual factual verification and overlap hardening are complete.

## Files Tracked in Git

- `dev/paired_dev_64.jsonl` — **16 base dev questions × 4 paired conditions = 64 cases** (original `v1.0`, preserved unmodified).
- `dev/paired_dev_64_v1_1.jsonl` — **Versioned `v1.1` dev split** (fixes `D004` distractor leak `"Symphony No. 9"` in `partial`/`missing` and adds `D011_zone_vs_range_wording_nuance` review flag; see `dev/dev_v1_1_changelog.json`). All `64` cases remain `provisional_pending_manual_review`.
- `dev/dev_retrieval_corpus.jsonl` — **96 deduplicated chunks (96 globally unique deterministic IDs)** derived strictly from dev passages for the **separate end-to-end retrieval evaluation track** (rebuilt in Phase 3D to fix earlier `chunk_id` collisions; does not include test passages).
- `dev/dev_retrieval_queries.jsonl` — **16 dev queries** with **16 verified supporting chunk-ID mappings** (`is_supporting=True`, matching `base_question_id`).
- `dev/dev_retrieval_corpus_validation.json` — Automated uniqueness & provenance audit (`valid: true`).
- `test/paired_test_200.jsonl` — **50 base test questions × 4 paired conditions = 200 cases** (original `v1.0`, preserved unmodified, SHA-256 `015d14de...`).
- `test/paired_test_200_v1_1_hardened.jsonl` — **Phase 6A hardened held-out test split** (`50 × 4 = 200` cases, SHA-256 `4f6bfa7a...`, `annotation_status: "ai_reviewed_pending_human_approval"`, `human_verified: false`). Eliminates `35 → 0` gold/synonym leaks in `partial`/`missing`, narrows condition overlap spread `0.554 → 0.050` (`0.904 / 0.897 / 0.890 / 0.854`), fixes `4` questions (`T043`, `T044`, `T045`, `T047`), and makes `22` `conflict` passages internally coherent. See `test/test_v1_1_review_report.md` and `test/test_v1_1_changelog.json`. **Awaiting human approval before Phase 7 GPU run.**
- `test/test_v1_1_reference_review_worksheet.csv` — **Compact 50-question reference-review worksheet** (`T001`–`T050`, gold answers, all passages, `8` search-verified authoritative notes, `42` `pending_live_url_verification_and_human_signoff`, blank human-review columns).
- `test/paired_test_200_v1_2_frozen.jsonl` — **Phase 6D frozen exploratory held-out test split** (`50 × 4 = 200` cases, SHA-256 `c9d60d2d...`, `annotation_status: "ai_reviewed_frozen_exploratory"`, `human_verified: false`, `confirmatory: false`). Incorporates all `14` AI-recommended revisions (`T005`, `T008`, `T013`, `T026`, `T029`, `T032`, `T037`, `T042`, `T043`, `T045`, `T046`, `T048`, `T049`, `T050`) + `3` cue tightens (`T003`, `T014`, `T047`). See `test/test_v1_2_freeze_report.md`, `test/test_v1_2_evaluation_rubric.json`, and `test/test_v1_2_changelog.json`.
- `validation_report.json` — Automated audit produced by `scripts/build_paired_benchmark.py`.
- `MANUAL_REVIEW_CHECKLIST.md` — Blank per-question hardening & manual factual verification checklist covering all `16` dev (`D001`–`D016`) and `50` test (`T001`–`T050`) base questions.

## Automated Validation Summary (Seed `42`)

| Check | Dev (`16 × 4 = 64`) | Test (`50 × 4 = 200`) |
| --- | :---: | :---: |
| Condition counts (`complete`/`partial`/`missing`/`contradictory`) | `16 / 16 / 16 / 16` | `50 / 50 / 50 / 50` |
| Passages per case (uniform) | `3` | `3` |
| Mean total words ratio (`max / min`) | `1.044` | `1.108` |
| Supporting slot positions (`complete`) | `{0: 6, 1: 5, 2: 5}` | `{0: 17, 1: 17, 2: 16}` |
| Conflict slot positions (`contradictory`) | `{0: 11, 1: 10, 2: 11}` | `{0: 34, 1: 33, 2: 33}` |
| Artificial cue phrase hits | `0` | `0` |
| Within-split near-duplicate questions | `0` | `0` |
| Cross-split leakage (base IDs / sources / texts / near-dups) | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` |
| Mean question token overlap (`complete` / `contradictory` / `partial` / `missing`) | `0.676 / 0.666 / 0.439 / 0.220` | `0.775 / 0.764 / 0.315 / 0.221` |

## Required Manual Review Before Freezing for Phase 7

1. **Factual verification:** Independently confirm every `gold_answer`, `support`, and `conflict` statement against authoritative reference sources (note: a few pairs use close historical/scientific values that warrant careful checking, e.g., `T001` MIL-STD-1815 publication year, `T047` Gutenberg description).
2. **Lexical overlap hardening (important!):** The audit flagged lower exact question-token overlap on `partial` (`0.315` test / `0.439` dev) and `missing` (`0.221` test / `0.220` dev) compared to `complete` (`0.775` / `0.676`) and `contradictory` (`0.764` / `0.666`). Before freezing for Phase 7, edit `partial` and `missing` passages to reuse more target-entity and question keywords naturally so keyword-overlap heuristics cannot trivially separate conditions (aligning with `arXiv:2609.37469`).
3. **Boundary review (`partial` vs. `complete`):** Confirm every `partial` case truly omits the decisive fact needed to answer the question rather than accidentally implying it.
4. **Contradiction plausibility:** Confirm every `contradictory` pair is mutually incompatible and unambiguous without sounding unnatural.
5. **Status update:** After manual review, change `annotation_status` from `"provisional_pending_manual_review"` to `"manually_reviewed"` and record reviewer notes + frozen SHA-256 hashes.

Rebuild deterministically with:
```powershell
& D:\TrustRAG\venv\Scripts\python.exe scripts\build_paired_benchmark.py --seed 42
```
