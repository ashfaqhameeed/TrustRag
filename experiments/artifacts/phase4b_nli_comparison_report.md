# TrustRAG — Phase 4B Exploratory NLI Model Comparison Report

**Date:** 2026-12-25  
**Repository Commit Audited From:** `e439226`  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 (`14.56 GB` VRAM), `12.67 GB` RAM (`10.22 GB` available at start), Python `3.13.18`, PyTorch `2.14.1+cu130`, `CUDA=True`  
**Benchmark:** `data/benchmarks/dev/paired_dev_64_v1_1.jsonl` (`64` dev-only cases, `192` unordered pairs per model, `576` total pair evaluations; `provisional_pending_manual_review`; held-out `paired_test_200.jsonl` **NOT** loaded or executed)  
**Execution Policy:** `is_mock: false`, `seed: 42`, `scores_are_calibrated: false`, `threshold_untuned: 0.65`, `selection_policy: exploratory_only_reserve_grouped_cv_for_phase5`

> **Selection Status:** **`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** is recorded as the **provisional leading candidate** for Phase 4C/Phase 5 investigation — **NOT** a finalized model selection. Final selection, bidirectional aggregation rules, and threshold calibration are reserved for question-grouped development validation in Phase 5.

---

## 1. Artifact Integrity & SHA-256 Hashes

All three Phase 4B artifacts were validated structurally (`64` cases, `192` pairs per model, `576` total JSONL rows, `0` gold-label mismatches against `paired_dev_64_v1_1.jsonl`, `0` symmetry-formula mismatches, `0` threshold-prediction mismatches, `is_mock: false`) and preserved without modification:

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `experiments/artifacts/phase4b_nli_comparison_summary.json` | 5,098 | `e0d5159c35349ff613db43784b531a5cdc2bc6b3e8b60530dfef179d9c7f6c71` |
| `experiments/artifacts/phase4b_nli_comparison_pairs.jsonl` | 318,294 | `268dcf4b0f041002d7acb621ecfe5ee846fd2cdabc26c657991a5fe3ed7e3009` |
| `experiments/artifacts/phase4b_sanity_checks.json` | 6,457 | `eaa1dfaad9632fffe98210f34ac59f526b745da21643840b68657760762a9f50` |

All **11 prior protected artifacts and benchmark files** (`phase2c`, `phase3`, `phase3d`, `phase4`, `paired_test_200.jsonl`, `paired_dev_64.jsonl` v1.0) remain byte-for-byte unchanged (`git diff --stat` empty).

---

## 2. Independent Metric Recomputation (`threshold_untuned = 0.65`)

Metrics were independently recomputed from `phase4b_nli_comparison_pairs.jsonl` joined against `paired_dev_64_v1_1.jsonl` gold labels. Every count, precision, recall, F1, and AUROC **matched `phase4b_nli_comparison_summary.json` exactly** (`case=True, pair=True` for all three models).

### Case-Level Contradiction Detection (`n = 64`; `16` contradictory, `48` non-contradictory)

| Model (`alias`) | Sanity Status | TP | FP | FN | TN | Precision | Recall | F1 | AUROC | Exact Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `deberta_v3_small_baseline` (`cross-encoder/nli-deberta-v3-small`) | `sanity_check_failed` (`4/6`) | 15 | 29 | 1 | 19 | 0.3409 | 0.9375 | 0.5000 | 0.7754 | Yes |
| `moritz_deberta_v3_base` (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) | `sanity_check_failed` (`5/6`) | 16 | 10 | 0 | 38 | 0.6154 | 1.0000 | 0.7619 | **0.9616** | Yes |
| `moritz_deberta_v3_large_ling_wanli` (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) | **`passed` (`6/6`)** | 15 | **7** | 1 | **41** | **0.6818** | 0.9375 | **0.7895** | 0.9492 | Yes |

### Pair-Level Contradiction Detection (`n = 192`; `16` gold conflict pairs, `176` non-conflict pairs)

| Model (`alias`) | TP | FP | FN | TN | Precision | Recall | F1 | AUROC | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `deberta_v3_small_baseline` | 14 | 61 | 2 | 115 | 0.1867 | 0.8750 | 0.3077 | 0.8551 | Yes |
| `moritz_deberta_v3_base` | 15 | 21 | 1 | 155 | 0.4167 | 0.9375 | 0.5769 | 0.9615 | Yes |
| `moritz_deberta_v3_large_ling_wanli` | 15 | **16** | 1 | **160** | **0.4839** | 0.9375 | **0.6383** | **0.9719** | Yes |

> **Important nuance on Base's case-level `Recall = 1.0000`:** Base actually **missed** the true conflicting pair in `D008_contradictory` (`p1` vs `p2`, `sym = 0.1221`, `ba_E = 0.8359`), and was credited with a case-level TP only because it emitted two **false positives** on distractor pairs (`p1 vs p3 = 0.9902`, `p2 vs p3 = 0.9883`).

---

## 3. Sanity-Check Failure Investigation (`Small` & `Base`)

**Root cause confirmed: NOT an `id2label` or direction-reversal bug.**

All three models matched their verified Hugging Face `id2label` mappings (`id2label_matches_expected: true`):
- `cross-encoder/nli-deberta-v3-small`: `{0: "contradiction", 1: "entailment", 2: "neutral"}`
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`: `{0: "entailment", 1: "neutral", 2: "contradiction"}`
- `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`: `{0: "entailment", 1: "neutral", 2: "contradiction"}`

All three models passed:
- `sc1_direct_entailment` (premise entails shorter hypothesis)
- `sc2_direction_reversed_neutral` (reversed shorter→longer is neutral — *note:* Large had a smaller neutral margin: `N=0.8267, E=0.1731`, vs Small `N=0.9996` and Base `N=0.9941`)
- `sc3_numerical_contradiction` (`100°C` vs `85°C`)
- `sc6_negation_contradiction` (Danube River negation)

### Failed Checks (Over-Aggressive Contradiction Bias on Compatible Neutral Facts)

| Check ID | Expected | Small (`4/6`) | Base (`5/6`) | Large (`6/6`) |
| --- | --- | --- | --- | --- |
| `sc4_compatible_same_topic_neutral` (*Mary Shelley Frankenstein* vs *Robert Walton framed narrative*) | `neutral` | **FAIL** → `contradiction` (`C=0.9985, N=0.0015, E=0.0000`) | **FAIL** → `contradiction` (`C=0.7983, N=0.2004, E=0.0012`) | **PASS** → `neutral` (`N=0.9985, C=0.0007, E=0.0009`) |
| `sc5_compatible_different_entity_neutral` (*Enceladus plumes* vs *Cassini-Huygens Titan haze*) | `neutral` | **FAIL** → `contradiction` (`C=0.9974, N=0.0024, E=0.0002`) | **PASS** → `neutral` (`N=0.7510, C=0.2457, E=0.0033`) | **PASS** → `neutral` (`N=0.8965, C=0.0934, E=0.0100`) |

The sanity suite accurately diagnosed the exact failure mechanism observed on the dev benchmark: smaller models frequently treat compatible, same-topic or shared-domain neutral facts as contradictions. Neither Small nor Base is auto-accepted as a valid candidate (`accepted_as_valid_candidate: false`).

---

## 4. False Positive, False Negative & Asymmetry Analysis

### Case-Level FPs by Condition

| Model | `complete` | `partial` | `missing` | Total Case FPs |
| --- | ---: | ---: | ---: | ---: |
| Small | 10 | 9 | 10 | 29 |
| Base | 4 | 3 | 3 | 10 |
| Large | 2 | 1 | 4 | 7 |

- **Phase 4 (`v1.0`) → Phase 4B (`v1.1`) delta on Small (`28 → 29` case FPs):** Replacing `"Symphony No. 9"` with `"late choral symphony"` in `D004_missing` caused Small's score on `D004_missing` to shift from `0.0330` (v1.0) to `0.7725` (v1.1), adding 1 FP. Base flagged only `D004_partial` (`0.8291`); Large had **0** FPs on `D004`.
- **Shared FPs across Base & Large (`4` cases):** `D008_complete`, `D008_partial`, `D008_missing`, and `D011_complete`.
  - In **`D008`**, technical background passages (*midpoint integer overflow*, *random access constant-time indexing*, *linear scanning on unsorted records*) contain contrasting algorithmic terminology without actually contradicting one another — triggering both Base and Large.
  - In **`D011_complete`**, *Mount Kilimanjaro ... volcanic cones* vs *standalone stratovolcano along the East African Rift zone* triggered both Base and Large (`D011` remains flagged for manual phrasing review).
- **Large-only case FPs (`3` cases):** `D006_missing` (`0.7603`, autumn senescence vs gas exchange/reflectance), `D012_missing` (`0.9849`, concert hall reverberation vs underwater sonar), `D015_missing` (`0.9902`, Robert Walton letters vs Villa Diodati).

### Pair-Level Score Overlap (`max(ab_C, ba_C)`)

| Model | Pair FP Score Range (`median`) | Pair TP Score Range (`median`) | Overlap? |
| --- | --- | --- | --- |
| Small (`n_FP=61, n_TP=14`) | `0.6688 – 0.9999` (`0.9941`) | `0.9936 – 0.9998` (`0.9983`) | Severe |
| Base (`n_FP=21, n_TP=15`) | `0.6826 – 0.9990` (`0.9712`) | `0.9834 – 0.9990` (`0.9976`) | High |
| Large (`n_FP=16, n_TP=15`) | `0.7603 – 0.9990` (`0.9722`) | `0.8345 – 0.9995` (`0.9961`) | High |

### False Negatives

- **Small (`2` pair FNs, `1` case FN):**
  - `D008_contradictory` (`p1` vs `p2`, `O(n)` vs `O(log n)`): `sym=0.4308` (`ab_C=0.0176, ba_C=0.4308, ab_N=0.9749`). Caught at case level only via FP pair.
  - `D009_contradictory` (`p1` vs `p3`, *Saffir-Simpson* vs *Beaufort*): `sym=0.0541` (`ab_E=0.9758, ba_E=0.9155`).
- **Base (`1` pair FN, `0` case FNs):**
  - `D008_contradictory` (`p1` vs `p2`, `O(n)` vs `O(log n)`): `sym=0.1221` (`ba_E=0.8359, ab_N=0.7939`). Masked at case level by two FP pairs.
- **Large (`1` pair FN, `1` case FN):**
  - `D014_contradictory` (`p2` vs `p3`, *Indian Ocean & Pacific* vs *Atlantic & Pacific*): `sym=0.1247` (`ab_N=0.9150, ba_N=0.8706`; case `max_sym=0.1740`). This single low-scoring FN accounts for Large's lower case-level AUROC (`0.9492` vs Base `0.9616`) despite higher pair-level AUROC (`0.9719` vs `0.9615`).

### Key Diagnostic Discovery: One-Way Directional Asymmetry (Descriptive Only — NOT Tuned)

Under the current symmetric rule `max(C(A,B), C(B,A)) >= 0.65`, a large majority of false positives are triggered in **only one direction**:
- Small: **`38 / 61`** one-way (`mean |ab−ba| = 0.4983`, `median = 0.6528`)
- Base: **`16 / 21`** one-way (`mean |ab−ba| = 0.5365`, `median = 0.6578`)
- Large: **`13 / 16`** one-way (`mean |ab−ba| = 0.7362`, `median = 0.9236`)

For **descriptive diagnostic insight only** (no code change or threshold tuning performed prior to Phase 5), recomputing with `min(ab_C, ba_C) >= 0.65` (mutual contradiction) and `mean(ab_C, ba_C) >= 0.65` on these same dev records yields:

| Model | Rule (diagnostic only, untuned `0.65`) | Pair TP / FP / FN / TN | Case TP / FP / FN / TN |
| --- | --- | --- | --- |
| Small | `min(ab, ba) >= 0.65` | 14 / 23 / 2 / 153 | 15 / 15 / 1 / 33 |
| Base | `min(ab, ba) >= 0.65` | 15 / 5 / 1 / 171 | 16 / 3 / 0 / 45 |
| Large | `min(ab, ba) >= 0.65` | 15 / **3** / 1 / **173** | 15 / **3** / 1 / **45** |
| Large | `mean(ab, ba) >= 0.65` | 15 / **3** / 1 / **173** | — |

This motivates testing **mutual/averaged bidirectional contradiction aggregation** alongside threshold calibration inside **Phase 5 question-grouped cross-validation** — without altering the scoring rule prematurely.

---

## 5. Latency & GPU Memory Usage (Tesla T4)

| Model | Cold-Start Load (ms) | Warm Mean (ms/case) | Warm Median (ms/case) | Warm P95 (ms/case) | Peak CUDA Alloc (MB) | CUDA Reserved (MB) | Process RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 21,453.4 | 19.916 | 15.990 | 25.583 | 590.81 | 612.0 | 1,561.52 |
| Base | 5,112.5 | 28.159 | 27.386 | 31.229 | 389.47 | 402.0 | 1,791.12 |
| Large | 17,702.7 | 120.099 | 112.354 | 149.257 | 864.18 | 872.0 | 1,735.73 |

- **Sequential loading & VRAM safety:** All three models completed without OOM on the 14.56 GB T4 (highest peak VRAM `864.18 MB`, ~5.9% of T4 VRAM).
- **Latency trade-off:** Large is ~`4.3×` slower than Base and ~`6.0×` slower than Small per case (`120.1 ms` vs `28.2 ms` vs `19.9 ms`). At `1,200` planned fixed-context evaluations (plus claim/citation NLI calls), this remains tractable on T4 GPU, though materially slower than Small/Base on CPU.
- **Unverified precision observation:** Base (`389.47 MB`) used *less* peak VRAM than Small (`590.81 MB`), and sanity-check probabilities emitted by Base and Large sit on exact multiples of `2^-10 ≈ 0.0009765625` (e.g., `0.997559`, `0.994141`, `0.998535`, `0.826660`), whereas Small used full-precision values (`0.996483`, `0.999582`). Since `HuggingFaceNLIBackend` does not pass an explicit `torch_dtype`, this is consistent with MoritzLaurer Hugging Face checkpoints specifying `float16` in their checkpoint config — **flagged as an unverified observation pending direct inspection of HF `config.json` metadata**. Note also that `batch_size` differed (`8` for Small/Base, `4` for Large) as configured in `CANDIDATE_NLI_MODELS`.

---

## 6. Limitations & Provisional Conclusion

1. **Exploratory dev-only dataset:** `n = 64` cases across `16` base questions (`provisional_pending_manual_review`), not yet manually verified or frozen.
2. **Untuned fixed threshold (`0.65`) & `max(ab, ba)` aggregation:** No threshold tuning or aggregation-rule selection was performed here.
3. **Checkpoint precision & batch size differences:** `batch_size` (`8` vs `4`) and inferred native checkpoint dtype (`FP32` vs likely `FP16`) should be explicitly logged and aligned before final comparisons.
4. **Separate verification still required:** Citation prompt/parser fixes and tightened/isolated evidence sufficiency checks were **not** exercised in this NLI-only run and will be verified with real GPU models in **Phase 4C** before Phase 5.

**Provisional Leading Candidate:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` is the **only candidate passing `6/6` sanity checks**, achieving the highest exploratory case-level F1 (`0.7895`), pair-level F1 (`0.6383`), and pair-level AUROC (`0.9719`) with manageable VRAM (`864 MB`). It is **not** yet a finalized selection; Phase 4C will validate it end-to-end alongside `Qwen/Qwen2.5-1.5B-Instruct` on `paired_dev_64_v1_1.jsonl`, while keeping `configs/default.yaml` / `configs/colab.yaml` unchanged until Phase 5 grouped validation and calibration.
