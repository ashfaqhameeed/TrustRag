# Held-Out Test Benchmark Hardening Report (`test_v1_1_hardened`)

> **Status:** `ai_reviewed_pending_human_approval` (`human_verified: false`, `confirmatory: false`).
> Original `data/benchmarks/test/paired_test_200.jsonl` is preserved **unmodified**
> (SHA-256: `015d14decd2d0f69a5fd73ebe88ac877af523621da19d8271474da5572520057`). Zero final test model outputs were generated or inspected.
> Frozen Phase 5E uncertainty policy was **not** modified.

## Before vs. After Hardening Summary

| Metric | Original `paired_test_200.jsonl` | Hardened `v1.1` |
| --- | :---: | :---: |
| Base questions / Paired cases | `50 / 200` | `50 / 200` |
| Gold-answer / synonym leaks (`partial` & `missing`) | `35` passage hits | **`0`** passage hits |
| Artificial cue phrase hits | `0` | **`0`** |
| Mean question-token overlap (`complete`) | `0.775` | **`0.904`** |
| Mean question-token overlap (`contradictory`) | `0.764` | **`0.897`** |
| Mean question-token overlap (`partial`) | `0.315` | **`0.890`** |
| Mean question-token overlap (`missing`) | `0.221` | **`0.854`** |
| Overlap spread (`max - min` condition mean) | `0.554` | **`0.050`** |
| Word count ratio (`max / min`) | `1.108` | **`1.093`** |
| Cross-split leakage vs. dev `v1.2` | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** |
| Questions refined for factual accuracy / cue removal | — | **`4`** (`T043`, `T044`, `T045`, `T047`) |
| Contradictions rewritten to remove internal incoherence | — | **`21`** |

## Question Refinements & Search-Verified Nuances

- **`T001` (`MIL-STD-1815`):** Verified via web search — initial MIL-STD-1815 published Dec 10, **1980** (Ada 80); ANSI/MIL-STD-1815A published Feb 17, 1983 (Ada 83).
- **`T024` (`Voyager 1`):** Verified via web search — crossed heliopause Aug 25, 2012 (NASA).
- **`T026` (`23.4 degrees`):** Verified via web search — NASA axial obliquity ~23.4°.
- **`T042` (`Thomas Edison`):** Verified via web search — US Patent 223,898 issued Jan 27, 1880; removed `Menlo Park` clue from `partial`.
- **`T043` (Eiffel Tower):** Question refined to *"Which engineer's firm built and patented..."* (joint Sept 18, 1884 patent by Eiffel, Koechlin, Nouguier, and Sauvestre; Eiffel's firm acquired rights & built it).
- **`T044` (Golden Gate Bridge):** Removed tautological *"Golden Gate strait"* echo from question text.
- **`T045` (Hans Lippershey):** Verified Oct 2, 1608 patent application (subsequently denied); removed *"using glass lenses"* premise so refracting vs. reflecting conflict is symmetric.
- **`T047` (Johannes Gutenberg):** Corrected *"scientist"* → *"goldsmith and inventor"* and *"Mainz around 1440"* → *"Europe in the mid-15th century"* (Strasbourg experiments ~1440, Mainz workshop ~1450).
- **`T049` (James Watt):** Verified May 1765 separate condenser (Univ. of Glasgow); fixed self-contradicting `conflict` (*"Newcomen... over earlier Newcomen"*).

## Remaining Human Approval & Limitations

- **High absolute overlap trade-off (`0.854–0.904`):** Closing the original `0.554` lexical-overlap shortcut raised exact question-token overlap across `partial` and `missing` via natural question-phrase echo. This intentionally stress-tests lexical sufficiency heuristics (which cannot separate conditions by bag-of-words overlap alone), but may feel mildly repetitive and can elevate false-sufficient heuristic scores on `missing` cases — a deliberate methodological trade-off documented before any final test execution.
- **8/50** base questions have search-verified factual notes; the remaining **42/50** are standard textbook scientific/historical facts AI-cross-checked and flagged `pending_live_url_verification`.
- **Human review required before final Phase 7 GPU run:** spot-check refined questions (`T043`, `T044`, `T045`, `T047`), verify `partial`/`missing` truly omit decisive facts, and confirm the hardened lexical balance does not accidentally make `partial` answerable by world knowledge (remember to separate `factual_correct` from `evidence_supported_correct` during Phase 7 scoring!).
- **Hardened SHA-256:** `4f6bfa7a9fced028a5f02a0b9ab7cc4678c39bbbae928691b1aa84e26a415fea`
