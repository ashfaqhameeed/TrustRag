# TrustRAG — Phase 4C Real-Model Dev `v1.1` Verification Report

**Date:** 2026-12-25  
**Repository Commit Audited From:** `997fb1e`  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 (`14.56 GB` VRAM), `12.67 GB` RAM (`7.65 GB` available at start), Python `3.13.18`, PyTorch `2.14.1+cu130`, `CUDA=True`  
**Models Used:**
- Generator: `Qwen/Qwen2.5-1.5B-Instruct` (`FP16` on T4; load time `50,163.3 ms`)
- NLI Verifier: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (**provisional leading candidate**, NOT finalized; load time `14,877.0 ms`)  
**Benchmark:** `data/benchmarks/dev/paired_dev_64_v1_1.jsonl` (`64` dev-only sufficiency evaluations; `20` diagnostic cases `D001`/`D004`/`D009`/`D011`/`D014` × `6` configs = `120` genuine pipeline runs; held-out `paired_test_200.jsonl` **NOT** loaded or executed)  
**Flags:** `is_mock: false`, `seed: 42`, `use_nli_sufficiency: false`, `scores_are_calibrated: false`, untuned thresholds (`sufficiency=0.50`, `entailment=0.60`, `contradiction=0.65`)

---

## 1. Artifact Integrity & SHA-256 Hashes

All three Phase 4C artifacts passed structural validation (`64` dev-only sufficiency rows, `120` non-mock `C1`–`C6` rows, `0` opaque-ID leaks, `0` interrogative NLI invocations, `scores_are_calibrated: false`) and are preserved untouched:

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `experiments/artifacts/phase4c_dev_v1_1_summary.json` | 5,794 | `d5eebf5995c32963a1ccc2f523b4bd0a20e0dfd31e40be49774141155f915abc` |
| `experiments/artifacts/phase4c_dev_v1_1_sufficiency_64.jsonl` | 34,122 | `f0dd087eb03dfb17494613d548ae8fd70433d464d0f84c0fbdef339a8e0a74c0` |
| `experiments/artifacts/phase4c_dev_v1_1_c1_c6.jsonl` | 258,766 | `ce58c9c9e60362cb3155ff2a09f533b9af8dbd5c64c80237216e669d16050337` |

All **14 prior protected artifacts and benchmark files** (`phase2c`, `phase3`, `phase3d`, `phase4`, `phase4b`, `paired_test_200.jsonl`, `paired_dev_64.jsonl` v1.0) matched their recorded SHA-256 hashes with **`0` mismatches**.

Peak GPU memory during Stage B (LLM FP16 + DeBERTa-Large loaded concurrently): **`3,813.33 MB` allocated** (`3,990.0 MB` reserved; ~26.2% of T4 VRAM), process RSS **`4,268.96 MB`**.

---

## 2. Stage A — 64-Case Dev `v1.1` Evidence Sufficiency Audit (`use_nli_sufficiency=False`)

Independently recomputed metrics matched `phase4c_dev_v1_1_summary.json` **exactly** across all four conditions:

| Condition | Count | Sufficient | Insufficient | Sufficient Rate | Mean Score | Min | Max | Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `complete` | 16 | 13 | 3 | 0.8125 | 0.7122 | 0.2857 | 1.0000 | Yes |
| `partial` | 16 | 6 | 10 | 0.3750 | 0.4135 | 0.1375 | 0.7800 | Yes |
| `missing` | 16 | 1 | 15 | 0.0625 | 0.2111 | 0.0000 | 0.5600 | Yes |
| `contradictory` | 16 | 13 | 3 | 0.8125 | 0.7072 | 0.2857 | 1.0000 | Yes |

### Investigation of `D009`, `D011`, `D014` False-Insufficient `complete` Cases & `D015_missing`

1. **`D009_complete` (`score=0.3636`, `insufficient`) vs. `D009_partial` (`0.4545`, `insufficient`):**  
   Question: *"Which meteorological scale classifies tropical cyclone intensity in the Atlantic basin into five categories?"*  
   Because `_answer_span_heuristic` has no dedicated `"scale"`/`"category"` detector, it falls back to **exact unlemmatized question-token overlap**. `D009_complete` uses *"cyclones"* and *"Category 1 through Category 5"* (missing exact tokens `"cyclone"`, `"five"`, `"categories"`, `"basin"` → `4/11 = 0.3636`), whereas `D009_partial` literally contains `"basin"` and `"five"` (`5/11 = 0.4545`).
2. **`D011_complete` (`score=0.4000`, `insufficient`) vs. `D011_partial` (`0.6000`, `sufficient`):**  
   Same exact-token fallback on *"In which mountain range is Mount Kilimanjaro located?"*, compounded by the flagged `D011` phrasing nuance (*"East African Rift zone"* vs. *"mountain range"*). Note also that when `D011_complete` reached conflict detection in `C4`, `DeBERTa-v3-large` falsely flagged a conflict (`max_raw_contradiction = 0.992`).
3. **`D014_complete` (`score=0.2857`, `insufficient`):**  
   Question: *"Which two major oceans are connected directly by the Panama Canal?"*  
   Passage uses *"connects the Atlantic Ocean and the Pacific Ocean"*, missing exact question tokens `"two"`, `"major"`, `"oceans"`, `"connected"`, `"directly"` (`2/7 = 0.2857`).
4. **`D015_missing` (`score=0.5600`, `sufficient`, `cov=0.20, span=1.00`):**  
   Question: *"Who authored the 1818 gothic novel Frankenstein?"*  
   The tightened `_has_plausible_person_name` heuristic rejected *"The Modern Prometheus"*, **but** `D015_missing` legitimately mentions Arctic explorer **`"Robert Walton"`**, triggering `answer_span = 1.0` even though Robert Walton is a fictional character, not the author!
5. **`D004` (`v1.1` fix verified):** Cleanly separated (`complete=0.8625`, `partial=0.3438`, `missing=0.2063`, `contradictory=0.7937`).

---

## 3. Stage B — Independent Recomputation of `C1`–`C6` Runs (`n = 20` per config)

Each configuration evaluated `5` `complete`, `5` `partial`, `5` `missing`, and `5` `contradictory` cases (`15` should-abstain, `5` should-answer):

| Config | Abstained | Justified TP | False Refusal FP | Missed Refusal FN | Answered `complete` TN | Refusal P / R / F1 | Mean / Med Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `C1_conventional_rag` | 0/20 (0%) | 0 | 0 | 15 | 5 | 0.0000 / 0.0000 / 0.0000 | 918.5 / 809.4 |
| `C2_prompt_abstention_rag` | 2/20 (10%) | 2 | 0 | 13 | 5 | 1.0000 / 0.1333 / 0.2353 | 1,500.3 / 1,324.4 |
| **`C3_trustrag_full`** | **17/20 (85%)** | 14 | **3** | 1 | 2 | 0.8235 / 0.9333 / 0.8750 | 413.5 / 0.1 |
| `C4_no_evidence_sufficiency` | 7/20 (35%) | 6 | 1 | 9 | 4 | 0.8571 / 0.4000 / 0.5455 | 1,687.2 / 1,510.4 |
| **`C5_no_claim_verification`** | **17/20 (85%)** | 14 | **3** | 1 | 2 | 0.8235 / 0.9333 / 0.8750 | 418.5 / 0.1 |
| **`C6_no_contradiction_detection`** | **17/20 (85%)** | 14 | **3** | 1 | 2 | 0.8235 / 0.9333 / 0.8750 | 378.8 / 0.1 |

### Refusal Causes Breakdown (Why `C3`, `C5`, and `C6` Hit `85%` Abstention!)

| Config | Pre-Gen Insufficiency | Inter-Source Conflict | Claim Contradicted | Prompt Abstention | Answered (`ANSWER` / `CAUTION`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `C1` | 0 | 0 | 0 | 0 | 20 (`20` / `0`) |
| `C2` | 0 | 0 | 0 | 2 (`D001_partial`, `D001_missing`) | 18 (`18` / `0`) |
| `C3` | **14 (70%)** | 3 (`D001`, `D004`, `D011`) | 0 | 0 | 3 (`2` / `1`) |
| `C4` | 0 | **5** (`D001/04/09/11` contra + `D011` complete FP) | 0 | 2 (`D001_partial`, `D001_missing`) | 13 (`5` / **`8`**) |
| `C5` | **14 (70%)** | 3 (`D001`, `D004`, `D011`) | 0 | 0 | 3 (`3` / `0`) |
| `C6` | **14 (70%)** | 0 | 3 (`D001`, `D004`, `D011`) | 0 | 3 (`2` / `1`) |

**Key takeaway on the `85%` abstention rate:** The high headline refusal `F1 = 0.8750` on `C3`/`C5`/`C6` is **misleadingly inflated by the hard pre-generation sufficiency gate (`threshold=0.50`)**, which short-circuited **`14 / 20` (`70%`)** cases *before* the generator or NLI verifier ever ran — causing **`60%` false refusal on `complete` (`3/5`: `D009`, `D011`, `D014`)** and masking the differences between `C3`, `C5`, and `C6` (only `3` answered cases remained!). In contrast, `C4` (`no_evidence_sufficiency`) ran all 20 cases and showed the real behavior of the LLM and NLI verifier:
- `C4` confirmed **small-LLM parametric hallucination** (matching `arXiv:2608.22228`): under `D004`/`D009`/`D011`/`D014` `partial` and `missing`, `Qwen2.5-1.5B-Instruct` frequently gave *factually right* answers from parametric memory while citing irrelevant passages (`[c1]`/`[c3]`).
- **`C4`'s NLI claim verifier caught `7/8` of those unsupported guesses**, flagging them `ANSWER_WITH_CAUTION` (`17/28` claims unsupported, `4/28` contradicted, `7/28` supported)! Only `D011_partial` (*"Mount Kilimanjaro is located in the African mountain range. [c1]"*) slipped through as `ANSWER`, along with `D014_contradictory` (the known Phase 4B DeBERTa-Large FN).
- `C6` (`no_contradiction_detection`) confirmed live **dual-evidence interaction**: without inter-source conflict detection, `D001`/`D004`/`D011` `contradictory` were still refused via post-generation `claim_contradicted` (`REFUSE_INSUFFICIENT_EVIDENCE`).

---

## 4. Citation Verification Audit & Newly Discovered `claim_extractor` Bug

### Concrete `[c1]`/`[c2]` Prompt Fix: Verified Working!

| Config | Rows With Raw Gen | Exact `[cN]` Format | Prefixed (`[chunk_id:cN]`) | Literal Placeholders (`[chunk_id]`) | Invalid IDs | Uncited | Refusal Cited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1` | 20 | **19/20 (95%)** | **0** | **0** | 1 (`[3]`) | 0 | 0 |
| `C2` | 20 | 16/20 | **0** | **0** | 1 (`[cb]`) | 3 | 0 |
| `C3` | 20 (6 gen) | 5/6 | **0** | **0** | 1 (`[cb]`) | 14 (pre-gen) | 3 |
| `C4` | 20 | 16/20 | **0** | **0** | 1 (`[cb]`) | 3 | 5 |
| `C5` | 20 (6 gen) | 5/6 | **0** | **0** | 1 (`[cb]`) | 14 (pre-gen) | 3 |
| `C6` | 20 (6 gen) | 5/6 | **0** | **0** | 1 (`[cb]`) | 14 (pre-gen) | 3 |

- **`0`** `[chunk_id]` literal placeholders and **`0`** `[chunk_id:cN]` prefixed tags across all **`120`** runs!
- **`0`** opaque ID leaks across all **`120`** runs!
- Minor small-LLM typos remaining: `[3]` on `C1 D001_complete` and `[cb]` on `C2`–`C6 D001_contradictory`.

### Verified Implementation Bug Discovered in `claim_extractor.py` (Fix Before Phase 5!)
While auditing `num_citations_checked`, **16 of 19** cited `C3`–`C6` answers reported **`num_citations_checked == 0`** even though `cited_chunk_ids` was non-empty (e.g., `"... 'Ode to Joy' for soloists and chorus. [c1]"`).  
**Root cause:** Line 42 of `src/trustrag/verification/claim_extractor.py`:
```python
parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|\n+", protected)
```
The `\[` inside the lookahead splits sentences **between the trailing period `.` and `[c1]`**, stranding `[c1]` in its own fragment which `_strip_citations()` then drops as empty! Removing `\[` from the split lookahead (or attaching standalone bracket-only segments to the preceding sentence) must be fixed **before** Phase 5 calibration and Phase 7 evaluation so `CitationVerifier` sees every trailing inline citation.

---

## 5. Notebook Contract Fixes Completed

Fixed both runtime errors discovered during Colab execution in [TrustRAG_Phase4C_Colab.ipynb](file:///D:/TrustRAG/notebooks/TrustRAG_Phase4C_Colab.ipynb):
1. `from trustrag.generation.transformers_client import TransformersLLMClient` → **`from trustrag.generation.llm_client import TransformersClient`**
2. `dtype=cfg.generation.dtype` → **`torch_dtype=cfg.generation.dtype`**

Added [test_notebook_contracts.py](file:///D:/TrustRAG/tests/unit/test_notebook_contracts.py), which parses every code cell in both `TrustRAG_Phase4B_Colab.ipynb` and `TrustRAG_Phase4C_Colab.ipynb`, genuinely imports every `trustrag.*` symbol, verifies attribute existence, and binds every direct call against `inspect.signature()`.

---

## 6. Recommendations for Phase 5 (Uncertainty Calibration & Refusal Policy)

1. **Fix `claim_extractor._split_sentences()` BEFORE Phase 5** (with regression tests for trailing `. [c1]` and multi-sentence citation attachment).
2. **Replace the hard binary pre-generation sufficiency gate (`score < 0.50 → immediate refuse`)** with a **soft continuous uncertainty signal** (inside the composite estimator) *or* a much better-recalled gate calibrated via question-grouped dev CV — preventing `60%` false refusals on `complete` (`D009`, `D011`, `D014`) and ensuring `contradictory` cases actually reach conflict detection.
3. **Add lightweight lemmatization / embedding similarity** (e.g., existing `BAAI/bge-small-en-v1.5` cosine signal, without interrogative NLI) or lower-weight lexical coverage so inflectional mismatches (`cyclones` vs `cyclone`, `connected` vs `connects`) stop causing false insufficiency.
4. **Test bidirectional contradiction aggregation (`min` / `mean` vs `max`)** inside Phase 5 question-grouped CV on `paired_dev_64_v1_1.jsonl` (Phase 4B showed `13/16` Large FPs were one-way!).
5. **Treat `ANSWER_WITH_CAUTION` vs `ANSWER` explicitly in calibration & selective prediction:** Phase 4C proved `C4`'s claim verifier separates grounded answers from unsupported parametric guesses (`7/8` caught!) — ideal input for continuous risk–coverage curves and `AURC` instead of coarse binary abstention alone.
6. **Keep `configs/default.yaml` / `configs/colab.yaml` thresholds untuned until Phase 5 grouped CV**, and complete manual benchmark verification (`D011` phrasing nuance, lexical overlap hardening) before Phase 7 test freeze.
