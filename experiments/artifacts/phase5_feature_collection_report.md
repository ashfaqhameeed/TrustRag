# TrustRAG — Phase 5 Development Feature Collection & Audit Report

**Date:** 2026-12-25  
**Repository Commit Audited From:** `ad941fa`  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 (`14.56 GB` VRAM), `12.67 GB` RAM (`7.60 GB` available at start), Python `3.13.18`, PyTorch `2.14.1+cu130`, `CUDA=True`  
**Models Used:**
- Generator: `Qwen/Qwen2.5-1.5B-Instruct` (`FP16`, load time `57,725.6 ms`)
- NLI Verifier: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (**provisional leading candidate**, NOT finalized; load time `10,160.7 ms`)  
**Benchmark:** `data/benchmarks/dev/paired_dev_64_v1_1.jsonl` (`64` dev-only cases across `16` base questions; all `provisional_pending_manual_review`; held-out `paired_test_200.jsonl` **NOT** loaded or executed)  
**Run Totals:** **`192` genuine non-mock pipeline runs** (`64` `C1` + `64` `C2` + `64` unmasked `C3` `soft_signal`), `calibration_fitted: false`, `scores_are_calibrated: false`, `is_mock: false`, `seed: 42`

---

## 1. Artifact Integrity & SHA-256 Hashes

All three Phase 5 feature-collection artifacts passed structural and integrity validation (`128` `C1`/`C2`, `64` unmasked `C3`, `0` opaque-ID leaks, `0` feature-leakage hits, `64/64` complete `evidence_sufficiency`, `raw_generation`, `all_conflict_pairs` (`3/3` pairs), `uncertainty`, and active weights summing to `1.0`):

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `experiments/artifacts/phase5_dev_v1_1_summary.json` | 1,633 | `3b6ab609b1fdc32572abdcf6e1682d3cef44fedd0e8f6ed850383ccd85c11405` |
| `experiments/artifacts/phase5_dev_v1_1_c1_c2.jsonl` | 62,397 | `c29ea344d6c8416d945209af2ad8493a9c46bee7d4c20d20ea403fd51d374b2b` |
| `experiments/artifacts/phase5_dev_v1_1_features.jsonl` | 348,955 | `f50a023276a8e681f888686358d4d076fafd263e1797a62e82c3bdb75ed06108` |

All **17 prior protected artifacts and benchmark files** matched their SHA-256 hashes with **`0` mismatches**.

Peak GPU memory: **`3,818.3 MB` allocated** (`3,992.0 MB` reserved; ~26.2% of T4 VRAM), process RSS **`4,466.8 MB`**.

---

## 2. Independently Recomputed 64-Case Metrics (`untuned defaults`)

| Configuration | Coverage | Abstained | Refusal TP / FP / FN / TN | Refusal P / R / F1 | False Refusal Rate | Mean / Med / P95 Latency (ms) |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| `C1_conventional_rag` | 64/64 (100.0%) | 0/64 (0.0%) | 0 / 0 / 48 / 16 | 0.0000 / 0.0000 / 0.0000 | 0.0000 | 981.8 / 823.6 / 1,706.5 |
| `C2_prompt_abstention_rag` | 55/64 (85.9%) | 9/64 (14.1%) | 9 / 0 / 39 / 16 | 1.0000 / 0.1875 / 0.3158 | 0.0000 | 1,679.6 / 1,701.8 / 2,876.5 |
| `C3_trustrag_full` (`soft_signal`, `uncertainty_tiered`) | 39/64 (60.9%) | 25/64 (39.1%) | 25 / 0 / 23 / 16 | **1.0000** / 0.5208 / 0.6849 | **0.0000** | 1,946.9 / 1,947.7 / 3,393.8 |

### Decision Distribution by Evidence Condition (`C3`, `n = 16` per condition)

| Condition | `ANSWER` | `ANSWER_WITH_CAUTION` | `REFUSE_INSUFFICIENT_EVIDENCE` | `REFUSE_CONFLICTING_SOURCES` |
| --- | ---: | ---: | ---: | ---: |
| `complete` | **14** | 2 (`D008`, `D011`) | **0** | **0** |
| `partial` | 1 (`D011_partial`) | 5 | 9 | 1 |
| `missing` | **0** | 2 (`D004`, `D016`) | 10 | 4 |
| `contradictory` | **7** | **8** | 0 | **1 (`D010`)** |

- **Zero false refusals on `complete` (`0/16`)!** Both `complete` caution cases (`D008_complete=0.458`, `D011_complete=0.476`) were pulled into caution by known false-positive `contradiction` scores (`0.972` and `0.992`).
- **Strong `missing` protection:** `14/16` abstained, `2/16` flagged `ANSWER_WITH_CAUTION`, **`0/16` answered outright**.
- **Critical discovery — linear weighting diluted `contradictory` signals!** Even though `DeBERTa-v3-large` caught `15/16` contradictions (mean `conf_max=0.930`, `conf_mean=0.913`, `conf_min=0.900`), the untuned linear average (`weight=0.25`) diluted contradiction risk against low sufficiency risk and one supporting passage — leaving **`7` `ANSWER`, `8` `ANSWER_WITH_CAUTION`, and only `1` `REFUSE_CONFLICTING_SOURCES` (`D010_contradictory`, `unc=0.665`)**! This proves calibration/policy design **must** consider a conflict-aware override or non-linear interaction term rather than pure linear averaging alone.

### Uncalibrated Signal Distributions (`C3`, `n = 64`)

| Condition | `raw_uncertainty` mean / med `[min, max]` | `sufficiency` mean | `conflict_max` mean | `conflict_mean` mean | `conflict_min` mean |
| --- | --- | ---: | ---: | ---: | ---: |
| `complete` | 0.188 / 0.166 `[0.053, 0.476]` | 0.773 | 0.166 | 0.089 | 0.023 |
| `partial` | 0.588 / 0.593 `[0.256, 0.750]` | 0.454 | 0.154 | 0.115 | 0.075 |
| `missing` | 0.721 / 0.750 `[0.435, 0.920]` | 0.249 | 0.333 | 0.236 | 0.139 |
| `contradictory` | 0.379 / 0.356 `[0.192, 0.665]` | 0.785 | **0.930** | **0.913** | **0.900** |

### Descriptive Conflict Aggregation Diagnostic (`n = 64`, `threshold = 0.65`, NOT Tuned)

| Aggregation Mode | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `max >= 0.65` | 15 | 7 | 1 | 41 | 0.6818 | 0.9375 | 0.7895 |
| `mean >= 0.65` | 15 | **3** | 1 | **45** | **0.8333** | 0.9375 | **0.8824** |
| `min >= 0.65` | 15 | **3** | 1 | **45** | **0.8333** | 0.9375 | **0.8824** |

---

## 3. Trailing-Citation Fix & Audit of the 14 Records With `citations_checked == 0`

- **Fix verified live on GPU:**
  - `50/64` records reported `num_citations_checked > 0` (`52` total citations checked: **`51/52` exist = `98.08%`**, `25/52` NLI-entailment-correct = `48.08%`).
  - **`0`** `[chunk_id]` literal placeholders, **`0`** `[chunk_id:cN]` prefixed echoes.
  - The single invalid ID (`[cb]` on `D001_contradictory`) was **preserved by `claim_extractor.py` and properly rejected by `CitationVerifier`** (`exists=False, citation_correct=False`).
  - Claim breakdown across `64` unmasked runs: **`98` total claims** (`21` supported, `53` unsupported, `24` contradicted).
- **All `14` records with `citations_checked == 0` accounted for — ZERO dropped trailing citations:**
  - **`9/14` were structured `INSUFFICIENT_EVIDENCE:` prompt abstentions** (`0` claims extracted by design): `D001_partial`, `D001_missing`, `D003_partial`, `D003_missing` (cited `['c3']` in refusal text → properly routed to `refusal_cited_chunk_ids`), `D007_partial`, `D007_missing`, `D010_partial`, `D010_missing`, `D013_missing`.
  - **`5/14` were genuinely uncited LLM generations** (`raw_cites == []`): `D006_missing` (*"Insufficient Evidence..."* without colon), `D008_partial`, `D010_complete`, `D011_missing`, `D012_partial`.

---

## 4. Phase 4C vs. Phase 5 Comparison on Identical 5-Question Subset (`D001`, `D004`, `D009`, `D011`, `D014`; `n = 20`)

| Run / Config | Abstained | Refusal TP | False Refusal (`complete`) | Missed Refusal FN | `citations_checked` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 4C `C3` (hard gate, raw lex, legacy rule) | 17/20 (85%) | 14 | **3** | 1 | 3 |
| Phase 4C `C4` (no suff, legacy rule) | 7/20 (35%) | 6 | 1 | 9 | 4 |
| Phase 5 `C3` (`soft_signal` + norm + `uncertainty_tiered`) | 6/20 (30%) | 6 | **0** | 9 | **17** |

- Removing the hard gate + adding lightweight normalization completely eliminated false refusals on `complete` (`3 → 0`) and recovered full downstream verification (`citations_checked: 3 → 17`).
- Simultaneously, disabling `hard_conflict_abstain` under untuned linear weights exposed the dilution problem: `D001_contradictory`, `D011_contradictory`, and `D014_contradictory` dropped from `REFUSE` to `ANSWER`, and `D004_contradictory`/`D009_contradictory` became `ANSWER_WITH_CAUTION`.

---

## 5. Feature Leakage & `C3`–`C6` Ablation Compatibility Audit

- **Opaque-ID & feature leakage:** `0` opaque-ID leaks and `0` forbidden annotation tokens (`gold_answer`, `evidence_supported_answer`, `should_abstain`, `condition`, `origin_condition`, `is_supporting`, `conflict_pairs_gold`) inside `uncertainty`, `evidence_sufficiency`, or `all_conflict_pairs`.
- **`C3`–`C6` ablation completeness (`64/64` rows):** Every record preserves `evidence_sufficiency`, `raw_generation`, `all_conflict_pairs` (`3/3` raw directional `score_ab`/`score_ba` pairs), `conflict_aggregation_summary`, `claim_verifications`, `citation_verifications`, and `uncertainty`. `C1` and `C2` were run strictly separately (`128` rows). Because `gate_mode="soft_signal"` uses the identical abstention prompt, opaque passages, `temperature=0.0`, and `seed=42`, offline `C3`–`C6` ablation recomputation is methodologically valid **only** for this `soft_signal` cohort (never reused under `hard_refusal` or across `C1`/`C2`).

---

## 6. Manual Development Annotation Review Worksheet

Generated **`data/benchmarks/dev/dev_v1_1_manual_review_worksheet.csv`** covering all **`16` base questions / `64` paired cases** with passages, gold labels, `v1_1` review flags (`D011`), `C1`/`C2`/`C3` outputs, raw verification scores, and **blank human-review columns**:
- `reviewer_annotation_status` (kept strictly `"provisional_pending_manual_review"`!)
- `reviewer_gold_label_ok`
- `reviewer_passage_quality_ok`
- `reviewer_c3_factual_correct`
- `reviewer_c3_evidence_supported_correct`
- `reviewer_c3_appropriate_abstention`
- `reviewer_notes`

**No annotations were marked `manually_reviewed`, and no calibrator has been fitted.** Complete the human review worksheet first, then propagate verified labels into a versioned manually-reviewed dev benchmark file before running Phase 5 question-grouped CV calibration (testing `conflict` override + `mean`/`min` vs `max` aggregation alongside `none`/`temperature`/`platt`).
