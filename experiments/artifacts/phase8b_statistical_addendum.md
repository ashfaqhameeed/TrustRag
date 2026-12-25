# Phase 8B — Statistical Presentation Addendum (Versioned, Non-Destructive)

> Original Phase 7 artifacts (`phase7_controlled_1200.jsonl`, `phase7_metrics_summary.json`,
> `phase7_risk_coverage_curves.json`, etc.) remain **100% unmodified**.

## 1. Tie-Aware Baseline Risk–Coverage Correction (`C1`, `C2` Have No Native Confidence)

Because `C1` assigns a constant artificial score (`1.0` for all `200` cases) and `C2` assigns only a binary abstention indicator (`1.0` for `190` answered, `0.0` for `10` refused), insertion-order sorting inside `compute_risk_coverage_curve()` dipped early risk artificially to `0.0` at `cov=0.005` (`T001_complete`). Computing the **exact expected risk under uniform random tie breaking** eliminates order bias without ground-truth leakage:

| Config | Score Type | Largest Tie Group | Original AURC (order-dep.) | **Tie-Aware Expected AURC** | Diff |
| --- | --- | :---: | :---: | :---: | :---: |
| `C1_conventional_rag` | `artificial_constant_1.0_no_native_confidence` | `200` | `0.7359` | **`0.7550`** | `+0.0191` |
| `C2_prompt_abstention_rag` | `artificial_binary_abstention_indicator_no_continuous_confidence` | `190` | `0.7256` | **`0.7372`** | `+0.0116` |
| `C3_trustrag_full` | `temperature_calibrated_composite_uncertainty` | `11` | `0.4775` | **`0.4775`** | `+0.0000` |
| `C4_no_evidence_sufficiency` | `temperature_calibrated_composite_uncertainty` | `10` | `0.4729` | **`0.4729`** | `+0.0000` |
| `C5_no_claim_verification` | `temperature_calibrated_composite_uncertainty` | `10` | `0.5490` | **`0.5588`** | `+0.0098` |
| `C6_no_contradiction_detection` | `temperature_calibrated_composite_uncertainty` | `10` | `0.6158` | **`0.6165`** | `+0.0007` |

## 2. Pre- vs. Post-Calibration Held-Out Comparison (`C3`–`C6`)

Temperature scaling is strictly monotonic (`AUROC` and `AURC` unchanged), **yet on the held-out test set `C3`'s aggressive dev-fitted `T = 0.3715` worsened Brier score from `0.2102` → `0.2406` (`+0.0304`), while ECE improved slightly (`0.2949` → `0.2857`, `-0.0092`)**:

| Config | Temp (`T`) | Raw Brier | Cal. Brier | Δ Brier | Raw ECE | Cal. ECE | Δ ECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_trustrag_full` | `0.3715` | `0.2102` | `0.2406` | `+0.0304` | `0.2949` | `0.2857` | `-0.0092` |
| `C4_no_evidence_sufficiency` | `0.6310` | `0.1853` | `0.1882` | `+0.0029` | `0.2508` | `0.2331` | `-0.0177` |
| `C5_no_claim_verification` | `0.6310` | `0.3796` | `0.4191` | `+0.0395` | `0.4449` | `0.4518` | `+0.0069` |
| `C6_no_contradiction_detection` | `3.1623` | `0.3268` | `0.2804` | `-0.0464` | `0.3853` | `0.3427` | `-0.0426` |

## 3. Atomic Claim NLI Score Explanation (`T001_contradictory`)

In `src/trustrag/verification/evidence_verifier.py`, when a claim is simultaneously supported by one passage (`p2`, entailment `0.9971`) and contradicted by another (`p1`, contradiction `0.9858`), `EvidenceVerifier` records the **maximum raw entailment across passages** and the **maximum raw contradiction across passages** alongside `neutral` from the contradicting passage (`0.0029`). Because `0.9971 + 0.0029 + 0.9858 = 1.9858 > 1.0`, these are **independent cross-passage maxima** — NOT a single normalized softmax distribution. The dashboard now renders them as **grouped bars** with explicit labels.

## 4. Conflict Detection Signal vs. Conflict-Specific Refusal Status

| Config | Detector `has_conflict` (TP/FP/FN · F1) | Status `REFUSE_CONFLICTING_SOURCES` (TP/FP/FN · F1) |
| --- | :---: | :---: |
| `C1_conventional_rag` | `0/0/50 · 0.0000` | `0/0/50 · 0.0000` |
| `C2_prompt_abstention_rag` | `0/0/50 · 0.0000` | `0/0/50 · 0.0000` |
| `C3_trustrag_full` | `48/1/2 · 0.9697` | `48/1/2 · 0.9697` |
| `C4_no_evidence_sufficiency` | `48/1/2 · 0.9697` | `48/1/2 · 0.9697` |
| `C5_no_claim_verification` | `48/1/2 · 0.9697` | `48/1/2 · 0.9697` |
| `C6_no_contradiction_detection` | `0/0/50 · 0.0000` | `0/0/50 · 0.0000` |
