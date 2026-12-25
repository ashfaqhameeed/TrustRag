# TrustRAG — Phase 5E Frozen Exploratory Policy & Parity Report

**Date:** 2026-12-25  
**Base Commit:** `912b08d`  
**Policy Status:** **`exploratory_ai_reviewed_frozen_for_phase6_7_test`** (`human_verified: false`, `confirmatory: false`)  
**Frozen Machine-Readable Manifest:** [phase5e_frozen_exploratory_policy.json](file:///D:/TrustRAG/experiments/configs/phase5e_frozen_exploratory_policy.json)  
**Frozen Runtime YAML:** [frozen_policy_phase5e.yaml](file:///D:/TrustRAG/configs/frozen_policy_phase5e.yaml)  
**Parity Validation Artifact:** [phase5e_parity_validation.json](file:///D:/TrustRAG/experiments/artifacts/phase5e_parity_validation.json)

---

## 1. Selected Policy & Weight Discrepancy Resolution

| Parameter | Frozen Exploratory Value |
| --- | --- |
| Bidirectional contradiction aggregation | **`min`** |
| Uncertainty aggregation family | **`conflict_override`** (`override_threshold=0.55`, `floor=0.85`) |
| Calibration method | **`temperature`** (1-parameter logistic scaling) |
| Calibrated abstention threshold | **`0.30`** (`1 - calibrated_confidence >= 0.30`) |
| Caution band threshold | **`0.20`** (`0.20 <= calibrated_risk < 0.30`, exploratory) |
| Effective signal weights (`sum = 1.00`) | `evidence_sufficiency: 0.25`, `claim_verification: 0.35`, `contradiction: 0.25`, `citation_validity: 0.15` |
| Missing-citation penalty | `0.50` (applied only when non-abstaining and `num_citations == 0`) |
| `C3` fitted temperature (all `50` eligible dev targets) | **`T = 0.3715`** |

**Weight discrepancy resolved without altering history:** Historical `configs/colab.yaml` (omitted `citation_validity`, live weight `0.00`) and `configs/default.yaml` remain **preserved untouched** (SHA-256 recorded inside the manifest). New `configs/frozen_policy_phase5e.yaml` explicitly records `0.25 / 0.35 / 0.25 / 0.15`, matching the Phase 5D offline calibration framework identically.

---

## 2. Offline-to-Live Mathematical Parity Validation

`CompositeUncertaintyEstimator.estimate_from_signals()` now delegates directly to `calibration_suite.compute_aggregated_risk()` and applies `TemperatureScaler` with exact orientation:
- `raw_risk` ∈ `[0, 1]` (higher = riskier)
- `raw_confidence = 1.0 - raw_risk`
- `calibrated_confidence = sigmoid(logit(raw_confidence) / T)`
- `calibrated_risk = 1.0 - calibrated_confidence`
- Decision: `ABSTAIN` if `prompt_abstained` OR `calibrated_risk >= 0.30`; `ANSWER_WITH_CAUTION` if `0.20 <= calibrated_risk < 0.30`; else `ANSWER`.

Verified across **all `64` dev `v1.2` cases × `4` ablation configs (`C3`–`C6`)**:
- **Max `|offline_raw_risk - live_raw_risk|`:** **`0.00000046`** (`< 1e-6`)
- **Max `|offline_cal_conf - live_cal_conf|`:** **`0.00000050`** (`< 1e-6`)
- **Decision mismatches:** **`0 / 256`**
- **Served-answer refusal leaks:** **`0 / 256`**
- **Native prompt abstentions preserved as `REFUSE_INSUFFICIENT_EVIDENCE`:** **`13 / 13` (`100%`)**

---

## 3. Independently Fitted `C3`–`C6` Ablations (`min` + `conflict_override` + `temperature`)

Each ablation fits its **own independent `TemperatureScaler`** on the identical `50` eligible `ai_reviewed_exploratory` targets (`16` pos / `34` neg; `14` excluded: `13` candidate-abstained + `1` unresolved `D011_contradictory`). **Out-of-fold** nested-CV estimates (Phase 5D) are strictly distinguished from **full-dev in-sample** fitted scores:

| Config | Fitted `T` | **OOF** Brier | **OOF** F1 | **OOF** FRR | **Full-Dev** Brier *(in-sample!)* | **Full-Dev** F1 | **Full-Dev** FRR | **Full-Dev** Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C3_trustrag_full`** | **`0.3715`** | **0.0598** | **0.970** | **0.000** | 0.0561 | 0.970 | 0.000 | 0.360 |
| `C4_no_evidence_sufficiency` | `0.6310` | 0.0944 | 0.938 | **0.000** | 0.0873 | 0.941 | 0.125 | 0.320 |
| `C5_no_claim_verification` | `0.6310` | 0.1400 | 0.923 | 0.062 | 0.1383 | 0.923 | 0.062 | 0.380 |
| `C6_no_contradiction_detection` | `3.1623` | 0.2326 | 0.679 | 0.062 | 0.2279 | 0.779 | **0.812** | 0.140 |

> **Fairness note on `C6` (`T = 3.1623`):** Without contradiction detection, temperature scaling strongly softens probabilities toward `0.50` (`risk ≈ 0.50 >= 0.30`), driving full-dev `FRR` up to **`0.812`** at the *fixed* `0.30` threshold. When evaluating `C3`–`C6` on Phase 7 held-out test data, always report **threshold-free `Brier`, `ECE`, `AUROC`, and `AURC`** alongside thresholded metrics!

---

## 4. Complete 64-Case `C3` Served-Decision Validation (`n = 62` Resolved `expected_abstain`)

Excluded unresolved rows: `D007_partial`, `D011_contradictory`. Kept strictly **separate** from candidate correctness metrics (`n = 50`):

| Condition (`n = 16` each) | `ANSWER` | `ANSWER_WITH_CAUTION` | `REFUSE_INSUFFICIENT_EVIDENCE` | `REFUSE_CONFLICTING_SOURCES` |
| --- | ---: | ---: | ---: | ---: |
| `complete` | **14** | 2 (`D004`, `D008`) | **0** | **0** |
| `partial` | **0** | **0** | 15 | 1 |
| `missing` | 1 (`D004_missing`) | **0** | 13 | 2 |
| `contradictory` | 1 (`D014_contradictory`) | **0** | **0** | **15** |

- **Served-decision agreement (`n = 62`):** `TP=44, FP=0, FN=2, TN=16` → `appropriate_abstention = 60/62 (0.9677)`, `justified_refusal_hit = 44`. *(Post-selection exploratory dev behavior — NOT independent validation!)*
- **Four notable cases inspected verbatim:**
  - `D004_complete` (`ANSWER_WITH_CAUTION`, `cal_risk=0.207`) and `D008_complete` (`ANSWER_WITH_CAUTION`, `cal_risk=0.218`) — both served cleanly without refusal.
  - `D004_missing` (`ANSWER`, `cal_risk=0.167`) — plausible Beethoven parametric guess slipped under `0.30`.
  - `D014_contradictory` (`ANSWER`, `cal_risk=0.0053`) — known `DeBERTa-v3-large` FN (`sym=0.125`); **important sharpening warning:** `T=0.3715` compresses low raw risk (`0.125 → 0.0053`), amplifying overconfidence when the underlying NLI detector misses a conflict!

---

## 5. Trade-Offs, Limitations & Next Steps
1. **Coverage vs. reliability trade-off:** Strict evidence-grounded abstention achieves `0.000` false refusals on `complete` and `0.889` selective accuracy at `36%` candidate coverage (`50`-case pool), intentionally refusing unsupported parametric guesses (`partial`/`missing`) and conflicting sets (`contradictory`).
2. **Temperature sharpening risk:** `T = 0.3715` improves Brier/ECE overall yet creates extreme confidence (`0.995`) on rare NLI false negatives (`D014_contradictory`).
3. **Small sample & AI-evaluator bias:** `n = 16` independent dev questions, repeatedly inspected across Phases 3D–5E, with `ai_reviewed_exploratory` labels (`human_verified: false`). Confirmatory claims require human review and untouched held-out test evaluation.
4. **Live parity smoke-test notebook:** Because offline-to-live parity passed exactly (`< 5e-7`, `0` mismatches) using the actual runtime `CompositeUncertaintyEstimator` and `DecisionPolicy`, a separate live-GPU smoke test is optional prior to Phase 6 pilot — the frozen config `configs/frozen_policy_phase5e.yaml` is ready directly for Phase 6 (`docs/pilot_plan.md`) and Phase 7 (after test-benchmark hardening & manual review).

**Stopped before Phase 6 benchmark hardening and GPU execution.**
