# TrustRAG — Phase 5B Experimental Audit Report (`dev v1.2`)

**Date:** 2026-12-25  
**Base Commit Audited From:** `c08e3e7`  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 (`14.56 GB` VRAM), `12.67 GB` RAM (`7.95 GB` available at start), Python `3.13.18`, PyTorch `2.14.1+cu130`, `CUDA=True`  
**Models Used:**
- Generator: `Qwen/Qwen2.5-1.5B-Instruct` (`FP16`, load time `54,034.4 ms`)
- NLI Verifier: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (**provisional leading candidate**, NOT finalized; load time `14,443.5 ms`)  
**Benchmark:** `data/benchmarks/dev/paired_dev_64_v1_2.jsonl` (`64` dev-only cases across `16` base questions; all `provisional_pending_manual_review`; held-out `paired_test_200.jsonl` **NOT** loaded or executed)  
**Run Totals:** **`192` genuine non-mock runs** (`64` `C1` + `64` `C2` + `64` unmasked `C3` `soft_signal`), `calibration_fitted: false`, `scores_are_calibrated: false`, `is_mock: false`, `seed: 42`

---

## 1. Artifact Integrity & SHA-256 Hashes

All three Phase 5B artifacts validated cleanly (`128` `C1`/`C2`, `64` unmasked `C3`, `0` opaque-ID leaks, `0` feature-leakage hits, **`0` `served_answer` refusal leaks** across all `192` runs):

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `experiments/artifacts/phase5b_dev_v1_2_summary.json` | 1,613 | `adae808358d405d4f4ecfcbc0e6bc508dbe33d4ba1f5c70073b72533fe7cf82e` |
| `experiments/artifacts/phase5b_dev_v1_2_c1_c2.jsonl` | 89,105 | `4d1532ba0191f3b03b09433b9789612a9e0bd56d699625839f604937baa1eff1` |
| `experiments/artifacts/phase5b_dev_v1_2_features.jsonl` | 353,672 | `e51bbfe027015972a879d6d0f8c8dfe660231a2869d9796889252191ad2c7536` |

All **21 prior protected hashes** (`20` pre-5B artifacts/benchmarks + `paired_dev_64_v1_2.jsonl`) matched with **`0` mismatches**. Peak CUDA memory: **`3,818.3 MB` allocated** (`3,992.0 MB` reserved), process RSS **`4,317.08 MB`**.

---

## 2. Independently Recomputed 64-Case Metrics (`dev v1.2`, Untuned Defaults)

| Configuration | Coverage | Abstained | `appropriate_abstention` | `justified_refusal_hit` | Refusal TP/FP/FN/TN | Refusal P / R / F1 | False Refusal | Mean / Med / P95 Lat (ms) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `C1_conventional_rag` | 64/64 (100.0%) | 0/64 (0.0%) | 16/64 (0.2500) | 0/64 | 0 / 0 / 48 / 16 | 0.0000 / 0.0000 / 0.0000 | 0.0000 | 998.6 / 855.4 / 1,946.5 |
| `C2_prompt_abstention_rag` | 51/64 (79.7%) | 13/64 (20.3%) | 29/64 (0.4531) | 13/64 | 13 / 0 / 35 / 16 | **1.0000** / 0.2708 / 0.4262 | 0.0000 | 1,694.0 / 1,748.3 / 2,883.9 |
| `C3_trustrag_full` (`soft_signal`) | 36/64 (56.3%) | 28/64 (43.8%) | **44/64 (0.6875)** | **28/64** | 28 / 0 / 20 / 16 | **1.0000** / 0.5833 / **0.7368** | **0.0000** | 1,931.5 / 1,975.5 / 3,315.2 |

### `C3` Decision Distribution by Evidence Condition (`n = 16` each)

| Condition | `ANSWER` | `ANSWER_WITH_CAUTION` | `REFUSE_INSUFFICIENT_EVIDENCE` | `REFUSE_CONFLICTING_SOURCES` |
| --- | ---: | ---: | ---: | ---: |
| `complete` | **14** | 2 | **0** | **0** |
| `partial` | **0** | 3 | 12 | 1 |
| `missing` | **0** | 2 | 11 | 3 |
| `contradictory` | **6** | **9** | 0 | **1** |

- **Zero false refusals on `complete` (`0/16`)** and **zero outright `ANSWER` on both `partial` (`0/16`) and `missing` (`0/16`)!**
- **Claims & citations (`C3`, `n = 64`):** `84` total claims (`18` supported, `47` unsupported, `19` contradicted); `47/64` records checked citations (`49` total citations: **`48/49` exist = `97.96%`**, `24/49` entailment-correct = `48.98%`).
- **Descriptive conflict aggregation diagnostic (`n = 64`, untuned `0.65`, NOT tuned):**
  - `max >= 0.65`: `TP=15 FP=7 FN=1 TN=41` (`P=0.6818, R=0.9375, F1=0.7895`)
  - `mean >= 0.65`: `TP=15 FP=3 FN=1 TN=45` (`P=0.8333, R=0.9375, F1=0.8824`)
  - `min >= 0.65`: `TP=15 FP=3 FN=1 TN=45` (`P=0.8333, R=0.9375, F1=0.8824`)
- **Persistent finding for calibration:** Under untuned linear weights (`hard_conflict_abstain=False`), `contradictory` still yielded `6` `ANSWER`, `9` `ANSWER_WITH_CAUTION`, and only `1` `REFUSE_CONFLICTING_SOURCES` despite `15/16` NLI detection. Testing a conflict-aware override / non-linear interaction alongside `mean`/`min` vs `max` aggregation inside question-grouped CV remains the top priority after human review.

---

## 3. `v1.1` (Phase 5) vs. `v1.2` (Phase 5B) — Attributing Every Change

| Metric (64 dev cases) | Phase 5 (`v1.1`) | Phase 5B (`v1.2`) | Delta |
| --- | ---: | ---: | ---: |
| `C2` abstained / Refusal F1 | 9 / 0.3158 | **13 / 0.4262** | `+4` / `+0.1104` |
| `C3` abstained / Refusal F1 | 25 / 0.6849 | **28 / 0.7368** | `+3` / `+0.0519` |
| `C3` `appropriate_abstention` | 41/64 (0.6406) | **44/64 (0.6875)** | `+3` (`+4.69 pp`) |
| `C3` outright `ANSWER` on `partial` | 1 (`D011_partial`) | **0** | `-1` |
| `C3` false refusals on `complete` | 0/16 | **0/16** | `0` |

### Exact Attribution: Parser Fix vs. Benchmark Edits

| Source | `example_id` | Change (`v1.1` → `v1.2`) |
| --- | --- | --- |
| **Header-parser fix** (`Insufficient Evidence\n\n...`) | `D006_missing` | `C2`: `ANSWER → REFUSE_INSUFFICIENT_EVIDENCE`; `C3`: `REFUSE_CONFLICTING_SOURCES → REFUSE_INSUFFICIENT_EVIDENCE` (`unc=0.770`) |
| **Header-parser fix** (`Insufficient Evidence\n\n...`) | `D013_partial` | `C2`: `ANSWER → REFUSE_INSUFFICIENT_EVIDENCE`; `C3`: `ANSWER_WITH_CAUTION (0.406) → REFUSE_INSUFFICIENT_EVIDENCE (0.750)` |
| **Benchmark `v1.2` edit (`D011` rift rewrite)** | `D011_partial` | `C2`: `ANSWER → REFUSE_INSUFFICIENT_EVIDENCE`; `C3`: `ANSWER (0.256) → REFUSE_INSUFFICIENT_EVIDENCE (0.750)` |
| **Benchmark `v1.2` edit (`D011` rift rewrite)** | `D011_missing` | `C2`: `ANSWER → REFUSE_INSUFFICIENT_EVIDENCE` |
| **Benchmark `v1.2` edit (`D011` rift rewrite)** | `D011_contradictory` | `C3`: `ANSWER (0.345) → ANSWER_WITH_CAUTION (0.378)` |
| **Benchmark `v1.2` edit (`D009` hurricane scope)** | `D009_partial` | `C3`: `ANSWER_WITH_CAUTION (0.544) → REFUSE_INSUFFICIENT_EVIDENCE (0.592)` |

---

## 4. Verification Checks & Populated `v1.2` Manual Review Worksheet

- **Header abstention detection:** Verified live on both `D006_missing` and `D013_partial` (`REFUSE_INSUFFICIENT_EVIDENCE`, `served_answer` starts with `REFUSED (insufficient evidence):`).
- **Served-answer separation:** **`0` leaks** across all `192` runs (`C1`/`C2` = `0`, `C3` = `0`). Raw suppressed candidate text remains strictly isolated in `generated_candidate_text`.
- **Leakage check:** `0` opaque-ID leaks and `0` forbidden benchmark-annotation tokens inside `uncertainty`, `evidence_sufficiency`, or `all_conflict_pairs`.
- **Populated worksheet:** [dev_v1_2_manual_review_worksheet.csv](file:///D:/TrustRAG/data/benchmarks/dev/dev_v1_2_manual_review_worksheet.csv) (`64` rows) now includes actual `C1`/`C2`/`C3` `served_answer`, `c3_generated_candidate_text`, passages, raw verification scores, `d007_derivation_rubric`, **separate** `suggested_*` columns (`SUGGESTED_PENDING_HUMAN_REVIEW`), and **strictly blank** human `reviewer_*` columns (`provisional_pending_manual_review`).

**Next step (human-gated):** Complete the blank `reviewer_*` columns in `dev_v1_2_manual_review_worksheet.csv` (resolving `D007`'s derivation rubric and `D009_missing` `p3` fact-check), then build the finalized manually-reviewed dev benchmark and run Phase 5 question-grouped CV calibration (including conflict-aware override + `mean`/`min` vs `max` aggregation).
