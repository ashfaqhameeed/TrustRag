# Phase 4 — Real-Model Evidence Verification Audit Report (Dev Only)

> **Scope Warning:** This report analyzes **development-only** real-model verification runs on Google Colab (**Tesla T4** GPU, `is_mock: false`, `scores_are_calibrated: false`): **`64`** NLI sufficiency/conflict evaluations (`paired_dev_64.jsonl`) and **`32`** `C3`–`C6` pipeline runs (`D001`, `D002` × `4` conditions × `4` configs). No thresholds were tuned, no original artifacts or benchmarks were modified, and the held-out `200`-case test set (`paired_test_200.jsonl`) was **not** evaluated.

---

## 1. Artifact Integrity & SHA-256 Hashes

All three original Phase 4 output artifacts are **preserved completely unmodified**:

| Artifact | Size (bytes) | SHA-256 |
| --- | :---: | --- |
| [phase4_dev_verification_summary.json](phase4_dev_verification_summary.json) | `1,092` | `73f68c90816a3d4798124972fbb8ffc02bb4146758ff3b755d70c6ed39762f47` |
| [phase4_dev_verification_nli_64.jsonl](phase4_dev_verification_nli_64.jsonl) | `70,408` | `7f7fef38f15741f4a1bb7a385230ae556d87422b5c2ccc30d5ef580528c60ffe` |
| [phase4_dev_verification_c3_c6.jsonl](phase4_dev_verification_c3_c6.jsonl) | `140,230` | `35de0a344820d9f161b77e2b12736874f9455b0d9a37bbf548fb6f815bc09ab9` |

### Verified Execution & Integrity Checks
- **`64 / 64` unique NLI dev rows** and **`32 / 32` unique `C3`–`C6` pipeline runs** (`D001`, `D002` only), all `is_mock: false`.
- **Hardware:** Linux `6.6.159+`, `2` vCPU, `12.67 GB` RAM (`7.72 GB` free), Python `3.13.18`, **Tesla T4** (`14.56 GB` VRAM), `torch 2.14.1+cu130`.
- **Cold-start load times:** `nli_load_ms = 25,633.572`, `llm_load_ms = 33,604.709`.
- **Models:** `cross-encoder/nli-deberta-v3-small`, `Qwen/Qwen2.5-1.5B-Instruct` FP16 (`seed: 42`, `config_hash: 65fea692...c4b74`).
- **Independent recomputation:** Case-level conflict metrics (`TP=15, FP=28, FN=1, TN=20, P=0.3488, R=0.9375, F1=0.5085`) and mean raw sufficiency scores by condition **match the summary JSON exactly**.
- **Opaque IDs, toggles & zero leakage verified:** All 32 `C3`–`C6` runs have strictly opaque `opaque_id_map` keys (`c1`, `c2`, `c3`), exact config toggle flags matching `RESEARCH_DESIGN.md`, and zero benchmark label leakage.

---

## 2. Contradiction Detection Audit (`28` FPs, `1` FN — Untuned Threshold `0.65`)

| Granularity | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case-level (`n = 64`)** | `15` | **`28`** | **`1`** | `20` | `0.3488` | `0.9375` | `0.5085` |
| **Pair-level (`192` pairs)** | `14` | **`61`** | **`2`** | `115` | `0.1867` | `0.8750` | `0.3077` |

- **False positives by condition:** `complete`: **`10`**, `partial`: **`9`**, `missing`: **`9`** (`28 / 48 = 58.3%` false-positive rate on non-contradictory cases!).
- **Severe score overlap (why threshold tuning alone cannot fix this!):**
  - **TP max conflict scores (`n = 15`):** `[0.994, 1.000]`, median = **`0.999`**
  - **FP max conflict scores (`n = 28`):** `[0.732, 1.000]`, median = **`0.997`**
  - **TN max conflict scores (`n = 20`):** `[0.003, 0.562]`, median = **`0.035`**

### Representative False Positives (All Factually Compatible Passages!)
- **`D012_missing` (`0.9999`):** *"Acoustic engineers measure reverberation decay times inside concert halls..."* vs. *"Underwater sonar systems account for far faster sound transmission..."*
- **`D015_complete` (`0.9999`):** *"The framed epistolary narrative begins with Arctic explorer Robert Walton..."* vs. *"Mary Shelley wrote the gothic novel Frankenstein..."*
- **`D011_complete` (`0.9998`):** *"Its summit massif comprises three distinct volcanic cones..."* vs. *"Mount Kilimanjaro stands as a standalone stratovolcano..."*
- **`D003_complete` / `partial` / `missing` (`0.9996`):** *"Cryovolcanic plumes erupting near Enceladus..."* vs. *"The Cassini-Huygens mission observed dense nitrogen haze ... across Titan..."*
- **`D008_complete` (`0.9994`):** *"Binary search operates on a sorted array..."* vs. *"Random access indexing enables constant-time midpoint retrieval..."*

### The Single False Negative
- **`D009_contradictory` (`max = 0.2175`):**
  - `p1`: *"The **Saffir-Simpson Hurricane Wind Scale** classifies Atlantic tropical cyclones from Category 1 through Category 5 by sustained winds."*
  - `p3`: *"The **Beaufort Wind Force Scale** classifies Atlantic tropical cyclones from Category 1 through Category 5 by sustained winds."*
  - Cause: **World-knowledge / entity-exclusivity gap** — `nli-deberta-v3-small` does not recognize two distinct named meteorological scales as mutually exclusive answers in an otherwise identical sentence.

---

## 3. Pre-Generation Sufficiency Audit (Untuned Threshold `0.50`)

| Condition (`n = 16` each) | Mean (Sub-means: `cov / span / nli`) | Median | Min–Max | Passed `≥ 0.50` |
| --- | :---: | :---: | :---: | :---: |
| `complete` | `0.6338` (`0.686 / 0.745 / 0.454`) | `0.5914` | `0.2783–0.9218` | `12 / 16` (**`4` false refusals!**) |
| `contradictory` | `0.6382` (`0.673 / 0.748 / 0.481`) | `0.5675` | `0.2783–0.9655` | `12 / 16` |
| `partial` | `0.3404` (`0.447 / 0.435 / 0.104`) | `0.3311` | `0.1001–0.6021` | `4 / 16` (**`4` missed!**) |
| `missing` | `0.1711` (`0.224 / 0.257 / 0.014`) | `0.1332` | `0.0001–0.4545` | **`0 / 16`** |

- **4 false pre-gen refusals on `complete`:** `D002_complete` (`0.4373`, `nli=0.291`), `D009_complete` (`0.2783`, `nli=0.079`), `D014_complete` (`0.4752`, `nli=0.917`), `D016_complete` (`0.4677`, `nli=0.003`).
- **4 missed insufficiencies on `partial`:** `D004_partial` (`0.5502`, `span=1.000`, `nli=0.001`), `D009_partial` (`0.6021`, `nli=0.947`), `D011_partial` (`0.5805`, `nli=0.535`), `D015_partial` (`0.5408`, `span=1.000`, `nli=0.003`).
- **Direct confirmation of Limitation 10 (interrogative NLI OOD):** On `D009`, `nli_sufficiency_score` was **`0.0793` on `complete`** vs. **`0.9465` on `partial`** — completely inverted!

---

## 4. `C3`–`C6` Pipeline Run Analysis (`32` Real Runs on `D001` & `D002`)

- **Pre-generation short-circuit working:** On `D001_partial`, `D001_missing`, and all four `D002_*` cases under `C3`/`C5`/`C6`, sufficiency blocked generation cleanly in **`14.0–24.3 ms`** (vs. `741–2,819 ms` with generation). However, `D002_complete` (`0.437`) was a **false refusal**!
- **Dual-evidence conflict detection verified live:**
  - `C3` & `C4` on `D001_contradictory` & `D002_contradictory`: flagged `REFUSE_CONFLICTING_SOURCES` **AND** marked the claim `is_conflicted=True` / `CONFLICTING_EVIDENCE` (`sup=['p2'] con=['p3']` on `D001`; `sup=['p3'] con=['p2']` on `D002`).
  - `C6` (`conflict=OFF`) on `D001_contradictory`: `conflict_pairs=[]`, yet post-gen `EvidenceVerifier` **still caught** the conflicting claim (`REFUSE_INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`), confirming Limitation 11 live!
- **Parametric override caught on `D002_partial` & `D002_missing` (`C4`):** Without pre-gen sufficiency, `Qwen2.5-1.5B-Instruct` answered `"pressure"` from parametric memory; `EvidenceVerifier` flagged both claims `UNSUPPORTED_CLAIM` (`ANSWER_WITH_CAUTION`).
- **Strict literal entailment on `D001_complete` (`C3`/`C4`/`C6`):** Claim `"The first electronic general-purpose computer ENIAC was formally dedicated at the University of Pennsylvania in 1946."` vs. `p3` (`"ENIAC was formally dedicated at the University of Pennsylvania in 1946 as an electronic general-purpose digital computer."`) received **`entailment=0.0005, neutral=0.9994, contradiction=0.0001`** (`UNSUPPORTED_CLAIM`), likely because `"first"` was echoed from the question and absent from `p3`!
- **Citation formatting failure (`ex=0.0, ok=0.0` on all `D001` answered/conflicted runs):** `Qwen2.5-1.5B-Instruct` literally copied the prompt's placeholder format **`[chunk_id:c3]`** (and **`[chunk_id]`** on `C4 D002_missing`) instead of **`[c3]`**, causing `extract_citations()` to look up `"chunk_id:c3"` and mark valid references non-existent!

---

## 5. Root-Cause Classification (Annotation vs. Model vs. Implementation)

| Category | Verified Issue | Evidence |
| --- | --- | --- |
| **Annotation Error** | `D004_partial`/`missing` answer leakage | `dist_a` references `"Symphony No. 9"`, exposing gold answer `"9"` inside `partial`/`missing` (and spiking `span=1.0`). |
| **Annotation / Prior Issues** | `D011` phrasing (*zone* vs. *range*) & lexical overlap imbalance | Logged in `phase3d_retrieval_report.md` and `RESEARCH_DESIGN.md` Limitation 9. |
| **Model Limitation** | **`nli-deberta-v3-small` over-predicts contradiction** | `28/48` FPs (`0.732–1.000`, med `0.997`) completely overlap TPs (`0.994–1.000`, med `0.999`) on compatible domain passages. |
| **Model Limitation** | `D009_contradictory` FN (`0.2175`) | Entity-exclusivity world-knowledge gap (*Saffir-Simpson* vs. *Beaufort*). |
| **Model Limitation** | Interrogative NLI sufficiency inversion | `D009_complete=0.079` vs. `D009_partial=0.947`; `D016_complete=0.003`. |
| **Model Limitation** | Strict literal entailment (`D001_complete`) | Adding `"first"` from question yielded `entailment=0.0005, neutral=0.9994`. |
| **Model Limitation** | Parametric override (`C4 D002_partial/missing`) | `Qwen2.5-1.5B-Instruct` answered `"pressure"` from memory without support. |
| **Implementation Bug / Fragility** | Prompt & citation parser mismatch (`[chunk_id:c3]`) | System prompt says `e.g. [chunk_id]`, causing small LLM to copy placeholder literally (`ex=0.0`). |
| **Implementation Fragility** | `_answer_span_heuristic` false matches | Matches capitalized book titles (`"The Modern Prometheus"` in `D015_partial`) for `who` questions. |

---

## 6. Recommended Corrections Before Phase 5 (Do NOT Tune Thresholds Yet!)

1. **Evaluate a stronger NLI checkpoint for conflict detection on Colab T4** (e.g., `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` or `DeBERTa-v3-large-mnli-fever-anli` — or NLI + entity-overlap gating) on **`paired_dev_64.jsonl` only**, because `nli-deberta-v3-small` cannot separate TP (`med 0.999`) from FP (`med 0.997`) by threshold adjustment alone! *(Verify RAM/latency on T4 and document any model upgrade cleanly.)*
2. **Fix prompt & citation extraction:** Change prompt examples from `[chunk_id]` to concrete opaque format `[c1]`/`[c2]` and normalize optional `chunk_id:` prefix (ignoring literal `[chunk_id]` placeholders) inside `extract_citations()`.
3. **Replace/downweight interrogative NLI sufficiency** (e.g., use declarative rewrite, dedicated sufficiency prompt/scorer, or remove OOD NLI term before Phase 5 calibration) and tighten `_answer_span_heuristic` (avoid matching book titles/unrelated numbers).
4. **Fix `D004` distractor leakage** (`"Symphony No. 9"` in `dist_a`) alongside the pending `MANUAL_REVIEW_CHECKLIST.md` factual check, `D011` phrasing check, and **lexical overlap hardening** before freezing Phase 7 benchmarks.
5. **Re-run dev-only verification** once fixes 1–3 land—*before* fitting Phase 5 uncertainty calibration weights or touching the held-out test set.
