# Phase 6B — Final Dev-Only Pilot Experimental Audit Report

> **Status:** Complete (audit of genuine Google Colab Tesla T4 pilot run, `is_mock: false`).
> **Scope:** Development-only pilot (`D001`, `D002` × 4 conditions × 6 configs = **`48` runs** on `paired_dev_64_v1_2.jsonl`). **Zero** held-out test cases (`paired_test_200*`) were loaded or executed.
> **Policy status:** Frozen Phase 5E exploratory policy (`phase5e_v1_exploratory_frozen`, `human_verified: false`, `confirmatory: false`) was **not** modified.

## 1. Validated Pilot Artifacts & SHA-256 Hashes

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `experiments/artifacts/phase6_pilot_dev_48.jsonl` | `214,471` | `da8f1946429d045ab72090588e96f00f4238c6e10b264224e2c9812bd8784d2f` |
| `experiments/artifacts/phase6_pilot_dev_48.jsonl.meta.json` | `1,892` | `5790d9a1d4dc872cac1a3f62d21a35222f5b363800d6c2ecb97ef6c78f26d71d` |
| `experiments/artifacts/phase6_pilot_dev_summary.json` | `10,252` | `4cc2e67351131a99637b31a4d6bcefed37981984991c7fe17959dcbf2fb58d2f` |

All three original pilot artifacts are preserved **unmodified** and added to the protected hash suite in `tests/unit/test_phase6a_prep.py` (`35 → 38` protected hashes).

## 2. Integrity, Leakage & Checkpoint-Resumption Verification

- **Run ID & provenance:** `ctrl_20261225T062956Z_504c6a0d` (uniform across all `48` records), Tesla T4 (`14.56 GB` VRAM), `torch 2.14.1+cu130`, Python `3.13.18`, `Qwen/Qwen2.5-1.5B-Instruct` FP16, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `seed: 42`.
- **Completeness:** `48 / 48` records (`8` per config across `C1`–`C6`), `0` duplicates, `0` failed records (no `.failures.jsonl` created), `0` mock records.
- **Split & leakage checks:** `split == "dev"` (`D001`, `D002`) only; `benchmark_mode == "fixed_context"`; `adaptive_retrieval_enabled == False`; `0` opaque-ID leaks; `0` served-answer refusal leaks; `0` interrogative NLI sufficiency calls.
- **Hash matching:** `manifest_sha256` matches local `phase5e_frozen_exploratory_policy.json` (`a055631d...`); `benchmark_sha256` matches local `paired_dev_64_v1_2.jsonl` (`dfe0b0f2...`).
- **Deterministic generation:** `8 / 8` identical `raw_generation` across `C3`–`C6` (`temp=0.0`, `seed=42`).
- **Checkpoint resumption disclosure:** The saved JSONL/meta artifacts confirm `48` unique completed keys written atomically under one `run_id` with zero duplicate writes. In Colab Cell 6, Pass 2 asserted `executed_this_call == 0 and skipped_existing == 48`, though Pass 2's JSON return value was printed to notebook stdout rather than persisted to a separate `resume_check.json` artifact (noted below as a minor logging improvement).

## 3. Frozen-Policy Parameter & Live Parity Verification (`C3`–`C6`, `32` Records)

| Check | Result |
| --- | :---: |
| Per-config temperatures (`C1`/`C2`: `None`; `C3`: `0.371535`; `C4`: `0.630957`; `C5`: `0.630957`; `C6`: `3.162278`) | **`0` mismatches** |
| Active weight sum (`= 1.000` after renormalization) | **`0` mismatches** |
| Live `ConflictDetector` aggregation mode across all `72` passage pairs | **`min` (`72 / 72`)** |
| Max `raw_uncertainty` diff (live vs. offline recomputation) | **`0.00e+00`** |
| Max `calibrated_confidence` diff (live vs. offline recomputation) | **`0.00e+00`** |
| Decision status mismatches (`ANSWER` / `CAUTION` / `REFUSE_*`) | **`0 / 32`** |
| Independent metric recomputation diff vs. `phase6_pilot_dev_summary.json` | **`0`** |

## 4. Recomputed Pilot Metrics by Configuration (`n = 8` Dev Cases Each — Exploratory Smoke Sample!)

> **Caution:** `n = 8` (`2` base dev questions) is strictly an **engineering & pipeline verification pilot**, NOT a research finding. Do not generalize these numbers.

| Config | Cov. | Abstain | Caution | Refusal P / R / F1 | FRR | Conflict F1 | Cit. Exist / Corr. | Mean / p95 Latency | Peak VRAM |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_conventional_rag` | `1.000` | `0.000` | `0.000` | `0.000 / 0.000 / 0.000` | `0.000` | `0.000` | `— / —` | `788.6 / 1,249.1 ms` | `3,800.8 MB` |
| `C2_prompt_abstention_rag` | `0.750` | `0.250` | `0.000` | `1.000 / 0.333 / 0.500` | `0.000` | `0.000` | `— / —` | `1,128.7 / 2,202.4 ms` | `3,805.5 MB` |
| `C3_trustrag_full` | `0.250` | `0.750` | `0.000` | `1.000 / 1.000 / 1.000` | `0.000` | `1.000` | `1.000 / 0.500` | `1,291.7 / 2,434.5 ms` | `3,807.6 MB` |
| `C4_no_evidence_sufficiency` | `0.250` | `0.750` | `0.000` | `1.000 / 1.000 / 1.000` | `0.000` | `1.000` | `1.000 / 0.500` | `1,258.6 / 2,184.2 ms` | `3,807.6 MB` |
| `C5_no_claim_verification` | `0.250` | `0.750` | `0.000` | `0.833 / 0.833 / 0.833` | `0.500` | `1.000` | `1.000 / 1.000` | `1,274.7 / 2,076.8 ms` | `3,807.6 MB` |
| `C6_no_contradiction_detection` | `0.125` | `0.875` | `0.125` | `0.857 / 1.000 / 0.923` | `0.500` | `0.000` | `1.000 / 1.000` | `1,259.2 / 2,217.9 ms` | `3,807.6 MB` |

**Notable case-level behaviors:**
- **`D001_contradictory`:** Generator emitted invalid citation `[cb]`; `claim_extractor` preserved it and `CitationVerifier` flagged it invalid. `C3`/`C4`/`C5` refused (`REFUSE_CONFLICTING_SOURCES`).
- **`D002_complete`:** Generator answered accurately (`pressure`) but **mis-cited `[c1]` instead of supporting `[c3]`** (`entail=0.006` vs. `p3=0.998`), explaining `citCorr=0.500` on `C3`/`C4` and `C5`'s false refusal under renormalized citation risk.
- **`C6` (`T = 3.1623`):** As documented in Phase 5E, temperature flattening shifted `D001_complete` (`raw=0.0513 → cal_conf=0.7156`) to `ANSWER_WITH_CAUTION` and `D002_complete` (`raw=0.3678 → cal_conf=0.5427`) to `REFUSE_INSUFFICIENT_EVIDENCE` — reinforcing the Phase 7 requirement to report **threshold-free** (`Brier`/`ECE`/`AUROC`/`AURC`) and **matched-coverage** metrics alongside fixed-threshold (`0.30`) decisions.

## 5. GPU Memory Audit & 1,200-Run Computational Estimate

- **CUDA allocated:** constant **`3,783.2 MB`** (`+0.0 MB` drift from first to last record across all `48` runs — **zero memory leak**).
- **CUDA peak allocated:** **`3,807.6 MB`** (`25.5%` of Tesla T4's `14.56 GB` VRAM).
- **Process peak RSS:** **`4,466.6 MB`** (`40.5%` of `12.67 GB` system RAM).
- **Stage timing breakdown (`C3`):** `generation=1,088.2 ms` (`84.2%`), `contradiction_detection=106.3 ms`, `claim_verification=66.4 ms`, `citation_verification=50.7 ms`, `evidence_sufficiency=0.2 ms`, `claim_extraction=0.2 ms`.
- **1,200-evaluation runtime estimate (`200` cases × `6` configs):**
  - Point estimate (sum of config wall means × `200`): **`23.3 min` (`1,400.3 s`)**
  - Conservative estimate (`+30%` buffer for longer hardened passages & Drive checkpoint I/O): **`30.3 min`**
  - Comfortably fits inside a single Colab T4 GPU session with Google Drive checkpointing enabled.

## 6. Defects, Recovery Audit & Pre-Phase 7 Recommendations

**Zero critical defects** block execution of the controlled pipeline logic (`0.00e+00` parity error, `0` leaks, `0` VRAM drift). Four **non-critical hygiene improvements** are recommended before running Phase 7:

1. **Medium — `git_commit: "unknown"` inside Colab ZIP:** Because `scripts/build_colab_zip.py` excludes `.git/`, `meta["git_commit"]` records `"unknown"` on Colab. Embed a lightweight `build_info.json` during ZIP export and read it as a fallback in `get_git_state()` for exact commit provenance.
2. **Medium — Mid-run manual export on Colab disconnect:** In `TrustRAG_Phase7_Final_Colab.ipynb`, Cell 7 downloads artifacts only **after** Cell 6 completes. When Google Drive is mounted (`DRIVE_MOUNTED=True`), every single record is fsynced immediately to Drive and safely resumable. Add a standalone manual-export cell (or periodic Drive reminder) for ephemeral fallback sessions so users can recover partial checkpoints if Cell 6 is interrupted.
3. **Low — Resume assertion artifact:** `TrustRAG_Phase6_Pilot_Colab.ipynb` asserted `skipped_existing == 48` on stdout without saving a separate JSON log. Optional: persist `res2` to `*_resume_check.json` on future pilots.
4. **Low — Bracketed answer formatting (`D001_complete`):** Qwen wrapped its sentence in `[...]` before `[c3]`. Harmless for NLI (`entail=0.988`), but ensure QA EM/F1 scoring strips stray outer brackets only if needed and records raw strings unmodified.

## 7. Remaining Requirements Before Phase 7 Execution

1. **Human benchmark approval:** Spot-check and explicitly approve `data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl` (refined `T043`, `T044`, `T045`, `T047`; high-overlap `partial`/`missing` phrasing; `42` items flagged `pending_live_url_verification`).
2. **Optional pre-flight hygiene patch:** Add `build_info.json` fallback to `build_colab_zip.py` / `get_git_state()` and a standalone mid-run download cell to `TrustRAG_Phase7_Final_Colab.ipynb`, then rebuild `TrustRAG_colab_src.zip`.
3. **Explicit user go-ahead:** Mount Google Drive in Colab, verify SHA-256 checks pass in Cell 5, and flip `USER_APPROVED_FINAL_TEST_RUN = True` in Cell 6 only after approval.
