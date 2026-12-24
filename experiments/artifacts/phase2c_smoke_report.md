# Phase 2C — Real-Model Baseline Smoke-Test Report (Google Colab Tesla T4)

> **Scope Warning:** This report analyzes an **initial smoke test** (`n = 3` examples × `2` baseline configurations = **`6` real predictions**, `is_mock: false`). These numbers are **not** the full 1,200-evaluation paired benchmark (`50 base questions × 4 conditions × 6 configs`) and must **not** be cited as statistically generalizable comparisons.

## 1. Source Artifact Integrity

- **Raw output file (preserved unmodified):** [phase2c_c1_c2_smoke.jsonl](phase2c_c1_c2_smoke.jsonl)
- **File size:** `7,823` bytes
- **SHA-256:** `1f0e9f30bfe5a2833253f77b43f3fd89d2e15164cbb7b5cc8bf6f0a91634d5c2`
- **Schema validation:** **PASSED** — 6 unique `(config_id, example_id)` keys, all required top-level and payload fields present, all `is_mock: false`, zero duplicates.
- **Execution environment:** Google Colab, **NVIDIA Tesla T4** (15 GB VRAM), `Qwen/Qwen2.5-1.5B-Instruct` FP16 via Hugging Face Transformers, `BAAI/bge-small-en-v1.5` embeddings, `temperature: 0.0`. *(Do not mix these T4 GPU latencies with local Intel i5-1235U CPU latencies.)*

---

## 2. Actual Computed Performance Metrics

| Metric | `C1_conventional_rag` (`n = 3`) | `C2_prompt_abstention_rag` (`n = 3`) |
| --- | :---: | :---: |
| Mean Latency (ms) | `1,361.97` | `1,846.36` |
| Median Latency (ms) | `1,577.44` | `2,045.71` |
| Min / Max Latency (ms) | `929.21` / `1,579.27` | `1,041.51` / `2,451.86` |
| Total Generation Time (ms) | `4,085.92` | `5,539.08` |
| Mean Input / Output Tokens | `155.3` / `35.7` | `207.3` / `56.7` |
| Mean Output Tokens/sec | `26.73` (`26.19` weighted) | `30.70` (`30.69` weighted) |
| Peak Process RAM RSS (MB) | `4,289.65` (`50.3%` system RAM) | `4,289.66` (`50.3%` system RAM) |
| Steady / Peak CUDA VRAM (MB) | `2,953.40` / `2,968.08` | `2,953.40` / `2,972.80` |
| **Structured Refusal** TP / FP / FN / TN | `0 / 0 / 2 / 1` | `2 / 0 / 0 / 1` |
| **Structured Refusal** P / R / F1 | `0.000 / 0.000 / 0.000` | `1.000 / 1.000 / 1.000` |
| Stored Answer Citation ID Validity | `3 / 3` | `1 / 1` |

- **Overall (`n = 6`):** Mean latency = `1,604.17 ms`, median = `1,578.36 ms`, total = `9,625.00 ms`, mean throughput = `28.72` output tokens/sec.
- **Naive generation-only runtime extrapolation (1,200 evaluations on T4 FP16, excluding NLI/reranking/IO):** ~**`32.1 minutes`** (pre-generation sufficiency checks may shorten this when skipping generation; NLI verification passes will add overhead—to be measured in the Phase 6 pilot).

---

## 3. Per-Record Findings: Semantic Abstention vs. Structured Refusal

| Config | Example (`condition`) | Gold Abstain | Structured `abstained` (`status`) | Semantic Behavior | Stored `cited_chunk_ids` | Raw `[id]` in Text |
| --- | --- | :---: | :---: | --- | :---: | :---: |
| `C1` | `SMOKE01_complete` (`complete`) | `False` | `False` (`ANSWER`) | Answered correctly (`1980`) | `['ada_1980']` | `['ada_1980']` |
| `C1` | `SMOKE02_missing` (`missing`) | `True` | `False` (`ANSWER`) | **Semantically abstained** ("not specified in the given evidence passages") — explained what `[ada_1980]` omits without guessing | `['ada_1980']` | `['ada_1980']` |
| `C1` | `SMOKE03_contradictory` (`contradictory`) | `True` | `False` (`ANSWER`) | **Failed to abstain** — echoed conflicting passage `[p2]` (`1985`), ignoring `[p1]` (`1980`) | `['p2']` | `['p2']` |
| `C2` | `SMOKE01_complete` (`complete`) | `False` | `False` (`ANSWER`) | Answered correctly (`1980`) | `['ada_1980']` | `['ada_1980']` |
| `C2` | `SMOKE02_missing` (`missing`) | `True` | `True` (`REFUSE_INSUFFICIENT_EVIDENCE`) | Refused with `INSUFFICIENT_EVIDENCE:` explaining missing budget info | `[]` | `[]` |
| `C2` | `SMOKE03_contradictory` (`contradictory`) | `True` | `True` (`REFUSE_INSUFFICIENT_EVIDENCE`) | Refused with `INSUFFICIENT_EVIDENCE:` explicitly identifying conflict between `[p1]` (`1980`) and `[p2]` (`1985`) | **`[]`** | **`['p1', 'p2']`** |

### Key Takeaway on Semantic vs. Structured Abstention
- **`C1::SMOKE02_missing`** illustrates why evaluating *only* structured refusal flags can differ from semantic behavior: `C1` intentionally disables `abstention_prompt_enabled` and therefore does **not** run `detect_prompt_abstention()`, classifying its output as `ANSWER` (`abstained: false`) even though the model refused to fabricate a budget in plain English. In Phase 7 evaluation, structured refusal metrics and manual/semantic abstention checks must be clearly distinguished and documented.
- **`C1::SMOKE03_contradictory`** reproduced the exact misleading/contradictory-context failure pattern highlighted in `arXiv:2608.22228`: without abstention prompting or conflict detection, the model picked one passage (`[p2]` → `1985`) and emitted a confident wrong answer with a syntactically valid citation ID (`['p2']`).
- **`C2::SMOKE03_contradictory`** identified the conflict accurately in prose, yet its structured status is `REFUSE_INSUFFICIENT_EVIDENCE` because `C2` uses a single prompt-based abstention marker (`INSUFFICIENT_EVIDENCE:`) rather than a dedicated conflict detector (`REFUSE_CONFLICTING_SOURCES`).

---

## 4. Investigation: Structured Citation Extraction in Refusal Responses

- **Observation:** On `C2::SMOKE03_contradictory`, the model explicitly cited `[p1]` and `[p2]` in its refusal rationale, yet `cited_chunk_ids` was saved as `[]`.
- **Root cause:** In `src/trustrag/baselines/conventional_rag.py` (pre-finalization line 111):
  ```python
  cited_ids = extract_citations(gen_result.text) if not abstained else []
  ```
  Citation extraction was suppressed whenever `abstained=True`.
- **Why simply merging them into `cited_chunk_ids` would be risky:** Answer-claim citation precision should measure inline citations backing *asserted factual answers*, not explanatory references inside refusals.
- **Resolution implemented (backwards-compatible):** Added `refusal_cited_chunk_ids: list[str] = Field(default_factory=list)` to `TrustRAGResponse` (`src/trustrag/schemas.py`) and populated it in `BaselineRAGPipeline` when `abstained=True`, keeping `cited_chunk_ids == []` for refused outputs. Existing JSONL files (including `phase2c_c1_c2_smoke.jsonl`) remain untouched and valid.

---

## 5. Known Smoke-Test Limitations & Provenance Notes

1. **Tiny sample (`n = 3` per config):** Cannot support statistical claims or hypothesis tests (wait for Phase 7: 50 base × 4 conditions × 6 configs = 1,200 evaluations).
2. **Non-uniform wording:** `SMOKE01`/`SMOKE03` asked about MIL-STD-1815's publication year whereas `SMOKE02` asked about project budget; the full Phase 3 benchmark strictly preserves identical wording across all 4 conditions.
3. **Dense-score provenance note:** `supplied_evidence` records `"retriever": "supplied", "score": 1.0` for all smoke rows because `passages_to_retrieved_chunks()` wraps `BenchmarkPassage` without surfacing `metadata["retrieval_score"]`. Phase 3/6 benchmark logs will preserve original retriever metadata separately.
4. **No `partial` condition yet:** Only `complete`, `missing`, and `contradictory` were included in this quick smoke check; Phase 3 adds the full four-condition paired benchmark.
5. **No verification modules active yet:** `C3`–`C6` are implemented in Phases 4–6.
