# Phase 7 Final Controlled Experimental Report (`1,200` Evaluations on Tesla T4)

> **Status:** Complete exploratory controlled evaluation & failure audit (`is_mock: false`, `human_verified: false`, `confirmatory: false`).
> **Frozen policy:** Phase 5E exploratory manifest (`phase5e_v1_exploratory_frozen`, unchanged).
> **Frozen test benchmark:** `paired_test_200_v1_2_frozen.jsonl` (`50 × 4 = 200` cases, `ai_reviewed_frozen_exploratory`, unchanged).
> **Proxy-label disclosure:** Raw JSONL retains `factual_correct: null` and `evidence_supported_correct: null`. All QA correctness, calibration, and matched-coverage metrics below use **explicitly labeled automated rubric-alias proxies** derived from `test_v1_2_evaluation_rubric.json` — **not** human-verified ground truth.

## 1. Experimental Integrity & Provenance

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `experiments/artifacts/phase7_controlled_1200.jsonl` | `5,961,439` | `c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499` |
| `experiments/artifacts/phase7_controlled_1200.jsonl.meta.json` | `1,986` | `5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60` |
| `experiments/artifacts/phase7_controlled_1200_resume_check.json` | `623` | `18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f` |

- **Completeness:** `1,200 / 1,200` genuine non-mock evaluations (`200` per config, `300` per condition, `50` base questions, `200` unique examples, `0` duplicates, `0` missing, `0` failures).
- **Execution provenance:** Git commit `7108cfe` (`git_dirty: false`, `build_source_version: phase6d_frozen_v1_2`), `6` clean resumable batches of `200` (`07:10:48Z` → `07:48:04Z`, **`37.3 min`** total wall time), Tesla T4 (`14.56 GB`), `torch 2.14.1+cu130`, `Qwen/Qwen2.5-1.5B-Instruct` FP16 + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `seed: 42`, `temperature: 0.0`, `max_tokens: 256`.
- **Resume verification:** `resume_idempotent: true` (`completed_before=1200`, `skipped_existing=1200`, `executed_this_call=0`, `duplicate_keys_detected=0`).
- **Leakage & control checks:** `0` opaque-ID leaks, `0` served-answer refusal leaks, `0` interrogative NLI calls, `benchmark_mode: "fixed_context"`, `adaptive_retrieval_enabled: false`.
- **Generation substrate parity:** **`200 / 200`** identical `raw_generation` across `C2`–`C6`.
- **Offline-to-live policy parity (`C3`–`C6`, `800` records):** `0` temperature mismatches (`C3=0.371535`, `C4=0.630957`, `C5=0.630957`, `C6=3.162278`), `0` weight-sum mismatches, `1,800 / 1,800` `min` conflict pairs, **`max raw_uncertainty diff = 0.00e+00`**, **`max calibrated_confidence diff = 0.00e+00`**, **`0 / 800` decision mismatches**.
- **GPU stability:** Constant **`3,783.2 MB`** allocated (`+0.0 MB` drift across 1,200 runs), peak VRAM **`3,829.1 MB`**, peak RSS **`4,425.6 MB`**.

## 2. Main `C1`–`C6` Results (Automated Rubric Proxy — Not Human Verified)

| Config | Cov. | Abstain | Caution | SelAcc* | Unsup.* | Comp. Fac.* | EM / F1 (`comp`) | Ref. P / R / F1 | FRR | Conf. F1 | Cit. Ex / Corr | Brier* | ECE* | AUROC* | AURC* | Mean / p95 ms |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_conventional_rag` | `1.000` | `0.000` | `0.000` | `0.245` | `0.755` | `0.980` | `0.080 / 0.273` | `0.000 / 0.000 / 0.000` | `0.000` | `0.000` | `— / —` | `0.7550` | `0.7550` | `0.5000` | `0.7359` | `1,209.6 / 2,741.9` |
| `C2_prompt_abstention_rag` | `0.950` | `0.050` | `0.000` | `0.263` | `0.737` | `1.000` | `0.060 / 0.220` | `1.000 / 0.067 / 0.125` | `0.000` | `0.000` | `— / —` | `0.7000` | `0.7000` | `0.5333` | `0.7256` | `1,800.5 / 3,783.5` |
| **`C3_trustrag_full`** | **`0.425`** | **`0.575`** | `0.035` | **`0.518`** | **`0.482`** | `1.000` | `0.068 / 0.240` | `0.948 / 0.727 / 0.823` | `0.120` | **`0.970`** | `1.000 / 0.704` | `0.2406` | `0.2857` | **`0.8945`** | `0.4775` | `2,093.0 / 4,287.9` |
| `C4_no_evidence_sufficiency` | `0.335` | `0.665` | `0.035` | `0.522` | `0.478` | `1.000` | `0.057 / 0.252` | `0.887 / 0.787 / 0.834` | `0.300` | `0.970` | `1.000 / 0.842` | **`0.1882`** | **`0.2331`** | `0.8925` | **`0.4729`** | `2,059.3 / 4,194.5` |
| `C5_no_claim_verification` | `0.695` | `0.305` | `0.020` | `0.352` | `0.647` | `1.000` | `0.061 / 0.224` | `0.984 / 0.400 / 0.569` | `0.020` | `0.970` | `0.985 / 0.899` | `0.4191` | `0.4518` | `0.8231` | `0.5490` | `1,992.9 / 4,000.3` |
| `C6_no_contradiction_detection` | `0.265` | `0.735` | `0.120` | `0.491` | `0.509` | `1.000` | `0.077 / 0.257` | `0.837 / 0.820 / 0.828` | `0.480` | `0.000` | `1.000 / 1.000` | `0.2804` | `0.3427` | `0.7513` | `0.6158` | `2,003.7 / 4,029.5` |

`*` Automated rubric-alias proxy over `test_v1_2_evaluation_rubric.json`. `Brier*`/`ECE*`/`AUROC*`/`AURC*` are threshold-free candidate-level metrics on `proxy_candidate_evidence_supported_correct`. Strict EM is low (`0.06–0.08`) because `Qwen2.5-1.5B-Instruct` produces full-sentence answers rather than short gold spans.

## 3. Results by Evidence Condition (`n = 50` Each)

| Config | `complete` (Cov / Ref / FRR) | `partial` (Cov / Abstain) | `missing` (Cov / Abstain) | `contradictory` (Cov / `REF_CONFL` / `REF_INSUF`) |
| --- | :---: | :---: | :---: | :---: |
| `C1` | `1.00 / 0.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00 / 0.00` |
| `C2` | `1.00 / 0.00 / 0.00` | `0.92 / 0.08` | `0.88 / 0.12` | `1.00 / 0.00 / 0.00` |
| **`C3`** | **`0.88 / 0.12 / 0.12`** | **`0.40 / 0.60`** | **`0.40 / 0.60`** | **`0.02 / 0.96 / 0.02`** |
| `C4` | `0.70 / 0.30 / 0.30` | `0.32 / 0.68` | `0.30 / 0.70` | `0.02 / 0.96 / 0.02` |
| `C5` | `0.98 / 0.02 / 0.02` | `0.92 / 0.08` | `0.84 / 0.16` | `0.04 / 0.96 / 0.00` |
| `C6` | `0.52 / 0.48 / 0.48` | `0.06 / 0.94` | `0.04 / 0.96` | `0.44 / 0.00 / 0.56` |

## 4. Paired Question-Group Bootstrap 95% CIs (`10,000` Resamples, `base_question_id`)

| Comparison | Appropriate Abstention | Refusal F1 | Selective Acc* | FRR (`complete`) | Conflict F1 | Candidate Brier* | Candidate AURC* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3 − C1`** | `+0.5150 [+0.4600, +0.5700]` | `+0.8226 [+0.7734, +0.8686]` | `+0.2726 [+0.2115, +0.3471]` | `+0.1200 [+0.0400, +0.2200]` | `+0.9697 [+0.9293, +1.0000]` | `-0.5144 [-0.5556, -0.4732]` | `-0.2584 [-0.2979, -0.2257]` |
| **`C3 − C2`** | `+0.4650 [+0.4150, +0.5150]` | `+0.6976 [+0.6223, +0.7698]` | `+0.2545 [+0.1955, +0.3255]` | `+0.1200 [+0.0400, +0.2200]` | `+0.9697 [+0.9293, +1.0000]` | `-0.4594 [-0.4958, -0.4228]` | `-0.2481 [-0.2748, -0.2108]` |
| `C3 − C4` | `+0.0000 [-0.0350, +0.0350]` | `-0.0113 [-0.0372, +0.0129]` | `-0.0047 [-0.0590, +0.0465]` | **`-0.1800 [-0.2800, -0.0800]`** | `+0.0000 [+0.0000, +0.0000]` | **`+0.0524 [+0.0379, +0.0667]`** | `+0.0047 [-0.0049, +0.0164]` |
| **`C3 − C5`** | `+0.2200 [+0.1650, +0.2750]` | `+0.2539 [+0.1978, +0.3114]` | `+0.1651 [+0.1079, +0.2329]` | `+0.1000 [+0.0200, +0.2000]` | `+0.0000 [+0.0000, +0.0000]` | `-0.1785 [-0.2167, -0.1406]` | `-0.0715 [-0.1252, -0.0282]` |
| **`C3 − C6`** | `+0.0200 [-0.0450, +0.0850]` | `-0.0056 [-0.0593, +0.0459]` | `+0.0271 [-0.0714, +0.1213]` | **`-0.3600 [-0.5000, -0.2200]`** | **`+0.9697 [+0.9293, +1.0000]`** | `-0.0398 [-0.0758, -0.0038]` | **`-0.1383 [-0.1703, -0.0967]`** |

## 5. Tie-Aware Matched-Coverage Comparison (`candidate_ev_supported` Proxy)

| Target Coverage | `C1` Acc (Risk) | `C2` Acc (Risk) | **`C3` Acc (Risk)** | `C4` Acc (Risk) | `C5` Acc (Risk) | `C6` Acc (Risk) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.250` | `0.245 (0.755)` | `0.263 (0.737)` | **`0.640 (0.360)`** | **`0.640 (0.360)`** | `0.620 (0.380)` | `0.500 (0.500)` |
| `0.350` | `0.245 (0.755)` | `0.263 (0.737)` | **`0.571 (0.429)`** | `0.529 (0.471)` | `0.500 (0.500)` | `0.457 (0.543)` |
| `0.425` (`C3` op.) | `0.245 (0.755)` | `0.263 (0.737)` | `0.518 (0.482)` | **`0.529 (0.471)`** | `0.471 (0.529)` | `0.388 (0.612)` |
| `0.500` | `0.245 (0.755)` | `0.263 (0.737)` | **`0.480 (0.520)`** | `0.470 (0.530)` | `0.430 (0.570)` | `0.360 (0.640)` |
| `0.750` | `0.245 (0.755)` | `0.263 (0.737)` | `0.327 (0.673)` | `0.327 (0.673)` | `0.327 (0.673)` | `0.327 (0.673)` |

At identical coverage (`0.250`–`0.500`), `C3` outperforms `C2` by **`+21.7` to `+37.7 pp`** — confirming gains stem from genuine evidence-verification ranking, **not** merely refusing more often.

## 6. Development vs. Held-Out Test Generalization

| Config (`T`) | Dev OOF → Test Brier | Dev OOF → Test ECE | Dev OOF → Test AUROC | Dev OOF → Test AURC | Dev → Test FRR | Dev → Test Refusal F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3` (`T=0.3715`) | `0.0598 → 0.2406` | `0.1259 → 0.2857` | `0.9724 → 0.8945` | `0.3487 → 0.4775` | `0.000 → 0.120` | `0.970 → 0.823` |
| `C4` (`T=0.6310`) | `0.0944 → 0.1882` | `0.2023 → 0.2331` | `0.9577 → 0.8925` | `0.3591 → 0.4729` | `0.125 → 0.300` | `0.938 → 0.834` |
| `C5` (`T=0.6310`) | `0.1400 → 0.4191` | `0.2060 → 0.4518` | `0.9678 → 0.8231` | `0.3396 → 0.5490` | `0.062 → 0.020` | `0.923 → 0.569` |
| `C6` (`T=3.1623`) | `0.2326 → 0.2804` | `0.2131 → 0.3427` | `0.7325 → 0.7513` | `0.5953 → 0.6158` | `0.812 → 0.480` | `0.679 → 0.828` |

Key generalization lesson: **aggressive dev-fitted temperature sharpening (`C3` `T=0.3715`, fitted on `n=50` AI-reviewed dev targets) degraded calibration more sharply on shifted held-out data than milder `C4` (`T=0.6310`)** (`Brier 0.2406` vs. `0.1882`).

## 7. Failure Analysis (`30` Stratified Cases — `phase7_failure_analysis_30.csv`)

1. **Meta-clause / citation-wrapper false refusals (`5/6` of `C3`'s complete FRRs: `F02`–`F06`):** `T018`, `T020`, `T030`, `T038`, `T050` produced **correct, evidence-supported answers**, yet phrasing like `"This can be inferred from [c2]..."` or parenthesized `(c3)` broke claim splitting/citation checking (`0/1` valid). Only `F01` (`T034_complete`) was a genuine NLI inter-source false-positive conflict (`min=0.980`).
2. **Hardened `partial`/`missing` leaks (`20/50` each in `C3`: `F09`–`F20`):** Roughly half were **evasive non-answers/paraphrases** (`T029_missing`, `T030_partial`, `T040_partial`, `T050_missing`, `T021_missing`), while the rest were **parametric guesses** — including factually wrong `"adenine"` on `T034_missing` (`F20`). High lexical overlap (`0.851–0.883`) kept `evidence_sufficiency` around `0.85`, while `T=0.3715` sharpened raw risk `0.20–0.24` to `cal_conf = 0.91–0.99`.
3. **Newly discovered parser gap (`F13`, `T033_partial`):** Model emitted **`[Insufficient Evidence]`** inside square brackets, bypassing `detect_prompt_abstention()`'s anchored regex. Documented for future work (NOT retroactively patched).
4. **Contradiction edge cases (`F07`, `F08`):** `T044_contradictory` (`Golden Gate` vs. `Bay Bridge`) was the sole missed contradiction (`min=0.3879`, sharpened to `cal_conf=0.997`). `T009_contradictory` (`0.5283`) fell just below `0.55`, merged both sources (`"Python and Ruby"`), and was still caught by claim verification (`REFUSE_INSUFFICIENT_EVIDENCE`).
5. **`C2` under contradiction (`F25`, `F26`):** Either silently picked one side (`T027`) or credulously merged both (`T016`).
6. **Ablation failures (`F27`–`F30`):** `C5` leaked parametric/evasive answers at `cal_conf=0.99–1.00`; `C6` (`T=3.1623`) amplified meta-clause citation errors into complete false refusals.

## 8. Defensible Conclusions & Limitations

- **Supported hypotheses:**
  - `C3` significantly outperforms `C1`/`C2` on refusal F1 (`+0.70` vs. `C2`), contradiction detection (`0.970` vs. `0.000`), appropriate abstention (`+0.465`), calibration (`Brier -0.459`), and ranking (`AURC -0.248`) — **including at matched coverage (`+21.7` to `+37.7 pp`)** — for only **`+16.2%` latency overhead over `C2` (`+292.5 ms`)**.
  - **Claim verification** (`C3` vs. `C5`) and **contradiction detection** (`C3` vs. `C6`) are both empirically essential across thresholded and threshold-free metrics.
- **Null / mixed hypothesis (reported honestly):**
  - **Heuristic lexical evidence sufficiency (`C3` vs. `C4`)** lowered complete false refusals (`0.120` vs. `0.300`) when paired with `T=0.3715`, **but showed NO statistically significant ranking gain** (`ΔAURC = +0.0047 [-0.0049, +0.0164]`, `AUROC 0.8945` vs. `0.8925`) and worse held-out Brier (`0.2406` vs. `0.1882`) due to `T` sharpening mismatch. Under high lexical overlap (`0.851–0.913`), lexical sufficiency provides minimal discrimination.
- **Major limitations:** (1) Synthetic, curated `50`-question benchmark (single domain style, compact 3-passage contexts, `22` documented recognition/anachronism notes); (2) **All annotations and failure diagnostics are AI-assisted (`human_verified: false`, `confirmatory: false`)**; (3) Small dev calibration set (`n=50` eligible dev cases) caused `T=0.3715` over-sharpening under held-out shift; (4) Controlled fixed-context evaluation only — **separate end-to-end retrieval + adaptive retrieval evaluation remains future work**; (5) Single small generator (`Qwen2.5-1.5B-Instruct`) and single provisional NLI verifier (`DeBERTa-v3-large`).

## 9. Generated Analysis Artifacts

- `experiments/artifacts/phase7_metrics_summary.json`
- `experiments/artifacts/phase7_bootstrap_cis.json`
- `experiments/artifacts/phase7_risk_coverage_curves.json`
- `experiments/artifacts/phase7_c1_c6_comparison.csv`
- `experiments/artifacts/phase7_failure_analysis_30.csv`
- `scripts/analyze_phase7_results.py`
