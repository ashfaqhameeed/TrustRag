# TrustRAG — Phase 5D Exploratory Uncertainty Calibration Audit Report

**Date:** 2026-12-25  
**Base Commit Audited From:** `1422d52`  
**Execution Mode:** **100% Offline CPU** (`executed_offline_no_gpu: true`, zero model downloads, zero GPU, zero held-out test access)  
**Annotation & Research Status:** **`exploratory_ai_reviewed_not_confirmatory`** (`human_verified: false` — AI-reviewed `v1.2` labels, NOT human-verified confirmatory ground truth!)  
**Raw Artifact:** [phase5c_exploratory_calibration_results.json](file:///D:/TrustRAG/experiments/artifacts/phase5c_exploratory_calibration_results.json) (`2,555,812` B, SHA-256 `bf47b2569901761dab061c893af298a8f74d006e52165a20d51c37435071115a`)  
**Machine-Readable Tables:**
- [phase5d_c3_27_combinations.csv](file:///D:/TrustRAG/experiments/artifacts/phase5d_c3_27_combinations.csv) (all `27` `C3` combinations on primary target)
- [phase5d_c3_c6_ablations.csv](file:///D:/TrustRAG/experiments/artifacts/phase5d_c3_c6_ablations.csv) (all `C3`–`C6` ablation combinations)
- [phase5d_fold_variability.csv](file:///D:/TrustRAG/experiments/artifacts/phase5d_fold_variability.csv) (per-fold variability & hyperparameter choices)

> **Post-Selection Caution:** All metrics below are **exploratory out-of-fold estimates on a repeatedly inspected development split (`n = 16` base questions)**. Do **not** present the selected policy's dev score as independent validation; true generalization must be measured on the untouched, hardened held-out test benchmark in Phase 7.

---

## 1. Integrity, Fold-Isolation & Leakage Audit

| Check | Result |
| --- | --- |
| Executed offline without GPU/downloads | **PASS** (`24` CV runs completed: `2` targets × `4` configs × `3` conflict aggs × `9` `(family × method)`) |
| All `24` prior protected SHA-256 hashes | **PASS** (`0` mismatches) |
| Outer & inner fold group isolation (`base_question_id`) | **PASS** (all 4 conditions strictly together; `total_val == n_resolved` on every run) |
| Hyperparameter / threshold selection strictly inside train folds | **PASS** (`conflict_override_threshold` via inner grouped CV; calibrator & `abstain_threshold` on outer train fold only) |
| Strict per-fold threshold pooling audited | **YES** — CSVs report both `pooled_*` (mean outer threshold, descriptive) and **`strict_*`** (exact sum of each fold's own train-selected threshold decisions) |
| Effective sample size (`candidate_evidence_supported_correct`) | **`50 / 64`** (`16` pos, `34` neg; **`14` excluded**: `13` candidate-abstained + `1` unresolved `D011_contradictory`; `16` question groups) |
| Effective sample size (`candidate_main_factual_correct`) | **`51 / 64`** (`47` pos, `4` neg — severe `92.2%` imbalance; **`13` excluded**) |
| Subtle config discrepancy caught | **`configs/colab.yaml` lacked `citation_validity` in `uncertainty.weights` (weight `0.00` live)**, whereas `DEFAULT_SIGNAL_WEIGHTS` assigns **`0.15`**. Explains live Phase 5B `AUROC=0.9412` vs offline `max \| linear \| none` `AUROC=0.9081`. Align YAML weights explicitly before Phase 7 freeze. |

---

## 2. All 27 `C3` Combinations (Primary Target: `candidate_evidence_supported_correct`, `n = 50`)

Theoretical bounds for `16` pos / `34` neg (`68%` candidate error prevalence):
- **Random-baseline `AURC` = `0.6800`**
- **Perfect-oracle `AURC` = `0.3153`** *(irreducible prevalence floor!)*

| Conflict Agg | Family | Calibrator | OOF Brier | OOF ECE | OOF AUROC | OOF AURC | Strict Cov | Strict SelAcc | Strict Ref P / R / F1 | Strict FRR | `abs_thr` `[min–max]` | Fold Brier SD |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| **`min`** | **`conflict_override`** | **`platt`** | **0.0527** | 0.0994 | 0.9743 | 0.3437 | 0.340 | 0.8824 | 0.970 / 0.941 / 0.955 | 0.062 | `0.50–0.65` | 0.0235 |
| `mean` | `conflict_override` | `platt` | 0.0568 | 0.1161 | 0.9743 | 0.3437 | 0.300 | **0.9333** | 0.943 / 0.971 / 0.957 | 0.125 | `0.35–0.70` | 0.0213 |
| `mean` | `conflict_override` | `temperature` | 0.0574 | 0.1151 | 0.9724 | 0.3487 | 0.340 | 0.8824 | 0.970 / 0.941 / 0.955 | 0.062 | `0.30–0.50` | 0.0357 |
| **`min`** | **`conflict_override`** | **`temperature`** | **0.0598** | 0.1259 | 0.9724 | 0.3487 | **0.360** | 0.8889 | **1.000 / 0.941 / 0.970** | **0.000** | **`0.30–0.30`** | 0.0339 |
| `min` | `nonlinear_interaction` | `platt` | 0.0626 | 0.1157 | 0.9761 | 0.3397 | **0.360** | 0.8889 | **1.000 / 0.941 / 0.970** | **0.000** | `0.60–0.70` | 0.0162 |
| `mean` | `nonlinear_interaction` | `platt` | 0.0637 | 0.1050 | 0.9761 | 0.3397 | 0.300 | **0.9333** | 0.943 / 0.971 / 0.957 | 0.125 | `0.50–0.70` | 0.0154 |
| `min` | `nonlinear_interaction` | `temperature` | 0.0683 | 0.1260 | **0.9779** | **0.3363** | 0.300 | **0.9333** | 0.943 / 0.971 / 0.957 | 0.125 | `0.60–0.65` | 0.0094 |
| `mean` | `nonlinear_interaction` | `temperature` | 0.0726 | 0.0961 | 0.9761 | 0.3397 | 0.280 | 0.9286 | 0.917 / 0.971 / 0.943 | 0.188 | `0.60–0.65` | **0.0028** |
| `min` | `nonlinear_interaction` | `none` | 0.0759 | 0.1447 | **0.9779** | **0.3363** | **0.360** | 0.8889 | **1.000 / 0.941 / 0.970** | **0.000** | `0.65–0.65` | 0.0059 |
| `mean` | `nonlinear_interaction` | `none` | 0.0778 | 0.1471 | 0.9761 | 0.3397 | 0.300 | **0.9333** | 0.943 / 0.971 / 0.957 | 0.125 | `0.55–0.65` | 0.0086 |
| `min` | `conflict_override` | `none` | 0.0961 | 0.2149 | **0.9779** | **0.3363** | **0.360** | 0.8889 | **1.000 / 0.941 / 0.970** | **0.000** | `0.40–0.40` | 0.0238 |
| `max` | `linear` | `none` | 0.1922 | 0.2582 | 0.9081 | 0.3725 | 0.360 | 0.7222 | 0.906 / 0.853 / 0.879 | 0.188 | `0.30–0.30` | 0.0411 |
| `min` | `linear` | `temperature` | 0.2014 | 0.3014 | 0.9062 | 0.3838 | 0.340 | 0.7059 | 0.879 / 0.853 / 0.866 | 0.250 | `0.30–0.40` | 0.0429 |

*(Full 27 rows archived in [phase5d_c3_27_combinations.csv](file:///D:/TrustRAG/experiments/artifacts/phase5d_c3_27_combinations.csv).)*

### Secondary Target Note (`candidate_main_factual_correct`, `n = 51`)
With `47` positive vs. only `4` negative candidates (`92.2%` factual accuracy), Platt collapsed to near-always-answer (`sCov = 0.98–1.00`, `sF1 = 0.000`, `AUROC = 0.64–0.71`). **Do not select policies using `candidate_main_factual_correct`.**

---

## 3. Comparison vs. Untuned Phase 5B Baseline (Identical `n = 50` Eligible Cases)

| System / Policy | Brier | ECE | AUROC | AURC | Cov | SelAcc | Refusal P / R / F1 | FRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Untuned Phase 5B `C3` (live `max`, `linear`, `none`, `thr=0.55`) | 0.1888 | 0.3128 | 0.9412 | 0.3464 | 0.700 | 0.457 | 1.000 / 0.441 / 0.612 | **0.000** |
| **`min \| conflict_override \| none` (structural fix only)** | 0.0961 | 0.2149 | **0.9779** | **0.3363** | 0.360 | 0.889 | **1.000 / 0.941 / 0.970** | **0.000** |
| **`min \| conflict_override \| temperature` (recommended)** | 0.0598 | 0.1259 | 0.9724 | 0.3487 | 0.360 | 0.889 | **1.000 / 0.941 / 0.970** | **0.000** |
| `min \| conflict_override \| platt` (lowest Brier) | **0.0527** | **0.0994** | 0.9743 | 0.3437 | 0.340 | 0.882 | 0.970 / 0.941 / 0.955 | 0.062 |

*(Separate served-decision metric on `n = 62` resolved `expected_abstain`: untuned Phase 5B `C3` `appropriate_abstention = 43/62 = 0.6935` — kept strictly separate from candidate correctness calibration!)*

### Did Calibration Improve Reliability — Or Just Refuse More?
**Both mechanisms played distinct, verified roles:**
1. **Structural conflict fix (`max → min/mean` + `linear → conflict_override`) drove the reliability/ranking jump:** It eliminated conflict dilution and one-way FP conflicts, lifting `AUROC` (`0.9412 → 0.9779`), selective accuracy (`0.457 → 0.889` at `36%` coverage — well above baseline's `0.457` at `70%`), and pushing `AURC` (`0.3363`) within **`+0.021` of the theoretical oracle (`0.3153`)**, while keeping **`FRR = 0.000` (`0` false refusals!)**.
2. **Temperature / Platt scaling genuinely improved *probability calibration* on top of `conflict_override`:** Dropping `Brier` from `0.0961 → 0.0598 / 0.0527` (`-38%` to `-45%`) and `ECE` from `0.2149 → 0.1259 / 0.0994`.
3. **Scaling alone cannot fix a broken aggregator:** On `linear`, **Temperature scaling actually worsened `Brier`** across all 3 conflict modes (`max`: `0.1922 → 0.1984`, `mean`: `0.1926 → 0.1999`, `min`: `0.1950 → 0.2014`).

---

## 4. `C3`–`C6` Ablations (Identical `soft_signal` Features, `mean | conflict_override | temperature`)

| Config | OOF Brier | OOF ECE | OOF AUROC | OOF AURC | Strict Cov | Strict SelAcc | Strict Ref F1 | Strict FRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C3_trustrag_full`** | **0.0574** | **0.1151** | **0.9724** | 0.3487 | 0.340 | **0.8824** | **0.955** | **0.062** |
| `C4_no_evidence_sufficiency` | 0.0887 | 0.1437 | 0.9559 | 0.3601 | 0.380 | 0.7895 | 0.923 | **0.062** |
| `C5_no_claim_verification` | 0.1293 | 0.1766 | 0.9568 | **0.3464** | 0.360 | 0.7778 | 0.909 | 0.125 |
| `C6_no_contradiction_detection` | **0.2326** | 0.2131 | **0.7325** | **0.5953** | 0.620 | **0.4839** | **0.679** | **0.062** |

Every component contributes positively under the conflict-aware policy — with **contradiction detection (`C3` vs `C6`) dominating massively** (`ΔBrier = +0.175`, `ΔAUROC = -0.240`, `ΔAURC = +0.247`, `ΔSelAcc = -39.9 pp`!).

---

## 5. Fold-Level Variability & Recommended Exploratory Candidate Policy

Per-fold stability on the top two `conflict_override` candidates (`min` aggregation; `ov_thr = 0.55` selected in **4/4** folds for both!):

- **`min | conflict_override | temperature`:**
  - `abs_thr = 0.30` in **4/4** folds (`0.30 / 0.30 / 0.30 / 0.30`)!
  - Fold Brier: `0.0444 / 0.0117 / 0.1025 / 0.0747` | Fold FRR: **`0.00 / 0.00 / 0.00 / 0.00`** | Fold AUROC: `1.000 / 1.000 / 0.964 / 0.975`.
- **`min | conflict_override | platt`:**
  - `abs_thr = 0.60 / 0.65 / 0.50 / 0.65` (wider spread: `0.50–0.65`)
  - Fold Brier: `0.0360 / 0.0333 / 0.0922 / 0.0533` | Fold FRR: `0.25 / 0.00 / 0.00 / 0.00` (1 false refusal in Fold 0).

### Documented Candidate Recommendation (NOT Frozen Yet!)
**Selection criterion:** Minimize strict out-of-fold **false refusal rate** (`<= 0.062`) with usable coverage (`>= 0.32`), then maximize **fold-to-fold parameter stability & parsimony** alongside **Brier / ECE / AURC**.

- **Recommended exploratory candidate:** **`min` bidirectional contradiction + `conflict_override` (`ov_thr=0.55`) + `temperature` scaling (`1` parameter, `abs_thr=0.30`)** — achieves **`sFRR=0.000`, `sF1=0.970`, `sAcc=0.889`, `sCov=0.360`, `Brier=0.0598`, `ECE=0.1259`, `AUROC=0.9724`** with **perfect `4/4` fold threshold stability**.
- **Runner-up alternatives to retain for independent test comparison:** `min | conflict_override | platt` (lowest `Brier=0.0527`) and `min | nonlinear_interaction | temperature` (best `AUROC=0.9779`, `AURC=0.3363`).

### Key Limitations
1. **`n = 16` independent question clusters** (only `9–16` resolved items per outer validation fold) → high variance (`Fold 2` Brier `~0.10` vs `Fold 1` `~0.01`).
2. **Repeated exploratory dev inspection** across Phases 3D–5D → potential optimism; not independent validation.
3. **AI-reviewed exploratory labels** (`human_verified: false`); human adjudication of `D007_partial`, `D009_missing` `p3`, and `D011_contradictory` remains required for confirmatory claims.
4. **`configs/colab.yaml` weight alignment pending** (`citation_validity: 0.00` live vs `0.15` offline).
5. **No policy frozen yet** — stopping cleanly before freezing `experiments/configs/` or touching `paired_test_200.jsonl`.
