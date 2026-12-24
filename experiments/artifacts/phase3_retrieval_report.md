# Phase 3 — Real-Model Retrieval & Reranking Verification Report (Dev Only)

> **Scope & Provisional Data Warning:** This report analyzes an **initial development-only retrieval verification run** (`16` dev queries × `4` retrieval configurations = **`64` real evaluations**, `is_mock: false`) executed on Google Colab (**Tesla T4** GPU, `96`-chunk `dev_retrieval_corpus.jsonl`). All underlying benchmark annotations remain **`provisional_pending_manual_review`**, and the held-out `200`-case test set (`paired_test_200.jsonl`) was **not** evaluated. **Do not generalize these preliminary findings**—especially given the `chunk_id` collision bug uncovered during this audit (Section 4).

---

## 1. Artifact Validation & Integrity Hashes

Both original experimental artifacts are **preserved completely unmodified**:

| Artifact | Size (bytes) | SHA-256 |
| --- | :---: | --- |
| [phase3_dev_retrieval_raw.json](phase3_dev_retrieval_raw.json) | `22,111` | `efbeba56d4fbdfcc26b923c17265281929b6f16c2d09e8ff52a9d0daace48c73` |
| [phase3_dev_retrieval_summary.json](phase3_dev_retrieval_summary.json) | `6,687` | `83675902c69381d6c409f4fdd3c15d5fcf244f9d44a34398c066910b3018e39d` |

### Verified Execution & Scope Checks
- **Total retrieval evaluations:** **`64 / 64`** (`16` queries × `4` configurations).
- **Exact query identifiers:** `D001`–`D016` present in exact order inside all four raw arrays (`dense`, `bm25`, `hybrid`, `rerank`).
- **Configuration mapping:** `dense` → `dense_bge_faiss`, `bm25` → `sparse_bm25`, `hybrid` → `hybrid_rrf`, `rerank` → `hybrid_rrf_rerank`.
- **Non-mock execution:** `is_mock: false` (`split: "dev_only"`, `seed: 42`, `config_hash: 65fea692...c4b74`).
- **Models & backend:** `BAAI/bge-small-en-v1.5` (`dense_backend: "faiss"`), `BM25Okapi(k1=1.5, b=0.75)`, RRF (`k=60`), `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Cloud hardware:** Linux `6.6.159+`, `2` logical CPUs, `12.67 GB` RAM (`10.35 GB` free), Python `3.13.18`, **Tesla T4** (`14.56 GB` VRAM), **`torch 2.14.1+cu130`**, `cuda_available: true`.
- **Independent metric recomputation:** All recomputed `MRR`, `Recall@1/3/5`, `Precision@1/3/5`, `MRR@1/3/5`, `NDCG@1/3/5`, and latency summaries (`mean`, `median`, `p95`, `min`, `max`) match `phase3_dev_retrieval_summary.json` **exactly** (`ALL_METRICS_EXACT_MATCH: True`).

---

## 2. Method Comparison (All 16 Dev Queries, Raw + Reported)

| Method | MRR | R@1 | R@3 | R@5 | P@3 | NDCG@3 | NDCG@5 | Mean Lat. (ms) | Median Lat. (ms) | p95 / Max Lat. (ms) | Warm Mean excl. `D001` (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bge_faiss` | `0.8750` | `0.7500` | `1.0000` | `1.0000` | `0.3333` | `0.9077` | `0.9077` | `19.717` | `12.078` | `110.960` | `19.252` (`13.634` excl. max) |
| `sparse_bm25` | `0.8958` | `0.8125` | `1.0000` | `1.0000` | `0.3333` | `0.9226` | `0.9226` | **`0.527`** | **`0.545`** | **`0.644`** | **`0.526`** |
| **`hybrid_rrf`** | **`0.9271`** | **`0.8750`** | **`1.0000`** | **`1.0000`** | **`0.3333`** | **`0.9457`** | **`0.9457`** | `13.373` | `12.582` | `22.630` | `13.346` |
| `hybrid_rrf_rerank` | `0.8615` | `0.8125` | `0.8750` | `1.0000` | `0.2917` | `0.8438` | `0.8948` | `259.969` | `23.137` | `3,801.401` | `23.873` |

### Headline Observations
- **`hybrid_rrf` achieved the highest observed `MRR` (`0.9271`) and `Recall@1` (`0.8750`)** on this 16-query dev slice, while also attaining `Recall@3 = 1.0000` and `NDCG@5 = 0.9457` at `13.373 ms` mean latency (`12.582 ms` median).
- **`hybrid_rrf_rerank` reduced `Recall@3` from `1.000` to `0.875`** (also lowering `MRR` from `0.9271` to `0.8615` and `Recall@1` from `0.8750` to `0.8125`) and **increased mean latency from `13.373 ms` (~`13.4 ms`) to `259.969 ms` (~`260 ms`)** — though the mean spike is dominated by a single cold-start outlier on `D001` (Section 5).
- **`sparse_bm25`** ran ~`25×` faster than `hybrid_rrf` (`0.527 ms` mean) and slightly edged `dense_bge_faiss` on this dev slice (`MRR 0.8958` vs. `0.8750`), consistent with exact term-overlap favorability in short factual dev passages.

---

## 3. Per-Query Relevant Evidence Rankings (1-Based Deduped Rank)

| QID | `relevant_id` | Collided in Corpus? | Dense | BM25 | Hybrid RRF | Rerank | Hybrid → Rerank | Rerank Lat. (ms) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D001` | `dev_D001_p3` | No | `1` | `1` | `1` | `1` | `0` | **`3,801.401`** (cold start) |
| `D002` | `dev_D002_p3` | No | `1` | `3` | `1` | `1` | `0` | `24.712` |
| `D003` | `dev_D003_p1` | Yes (×2) | `1` | `1` | `1` | `1` | `0` | `23.259` |
| `D004` | `dev_D004_p1` | Yes (×3) | `1` | `1` | `1` | `1` | `0` | `22.846` |
| `D005` | `dev_D005_p1` | Yes (×2) | `1` | `1` | `1` | `1` | `0` | `22.063` |
| `D006` | `dev_D006_p2` | No | `1` | `1` | `1` | `1` | `0` | `22.630` |
| `D007` | `dev_D007_p3` | Yes (×2) | `1` | `1` | `1` | `1` | `0` | `24.095` |
| **`D008`** | **`dev_D008_p2`** | **Yes (×2)** | `2` | `2` | **`3`** | **`4`** | **`-1` (regress)** | `23.101` |
| `D009` | `dev_D009_p1` | No | `1` | `2` | `1` | `1` | `0` | `23.174` |
| **`D010`** | **`dev_D010_p1`** | **Yes (×3)** | `2` | `1` | **`1`** | **`3`** | **`-2` (regress)** | `34.243` |
| `D011` | `dev_D011_p2` | Yes (×2) | `1` | `1` | `1` | `1` | `0` | `22.989` |
| **`D012`** | **`dev_D012_p2`** | **Yes (×3)** | `2` | `1` | **`1`** | **`5`** | **`-4` (regress)** | `23.606` |
| `D013` | `dev_D013_p1` | Yes (×3) | `1` | `1` | `1` | `1` | `0` | `22.852` |
| **`D014`** | **`dev_D014_p3`** | **Yes (×2)** | `1` | `1` | **`2`** | **`1`** | **`+1` (improve)** | `24.089` |
| `D015` | `dev_D015_p3` | No | `1` | `1` | `1` | `1` | `0` | `21.746` |
| `D016` | `dev_D016_p2` | No | `2` | `1` | `1` | `1` | `0` | `22.696` |

### Top-5 Lists Where Reranking Changed Rank
- **`D008`** (`3 → 4`, pushed out of top-3):
  - `hybrid[:5]`: `['dev_D008_p1', 'dev_D008_p3', 'dev_D008_p2', 'dev_D002_p2', 'dev_D007_p2']`
  - `rerank[:5]`: `['dev_D008_p3', 'dev_D008_p1', 'dev_D002_p1', 'dev_D008_p2', 'dev_D016_p3']`
- **`D010`** (`1 → 3`):
  - `hybrid[:5]`: `['dev_D010_p1', 'dev_D010_p2', 'dev_D010_p3', 'dev_D003_p1', 'dev_D002_p1']`
  - `rerank[:5]`: `['dev_D010_p3', 'dev_D010_p2', 'dev_D010_p1', 'dev_D002_p1', 'dev_D006_p3']`
- **`D012`** (`1 → 5`, pushed out of top-3):
  - `hybrid[:5]`: `['dev_D012_p2', 'dev_D012_p1', 'dev_D010_p1', 'dev_D003_p1', 'dev_D002_p1']`
  - `rerank[:5]`: `['dev_D012_p3', 'dev_D010_p3', 'dev_D012_p1', 'dev_D010_p1', 'dev_D012_p2']`
- **`D014`** (`2 → 1`, improved):
  - `hybrid[:5]`: `['dev_D014_p2', 'dev_D014_p3', 'dev_D005_p3', 'dev_D004_p1', 'dev_D010_p3']`
  - `rerank[:5]`: `['dev_D014_p3', 'dev_D014_p2', 'dev_D005_p3', 'dev_D004_p1', 'dev_D012_p3']`

---

## 4. Major Root-Cause Discovery: Duplicate `chunk_id` Collisions in `dev_retrieval_corpus.jsonl`

### Verified Facts
1. **`dev_retrieval_corpus.jsonl` has `96` chunks but only `48` unique `chunk_id`s (`33` duplicated IDs).**
   - In `build_retrieval_corpus_from_examples()` (`src/trustrag/evaluation/benchmark_validator.py`), IDs were formatted as `f"{ex.split}_{ex.base_question_id}_{p.passage_id}"`. Because `p1`/`p2`/`p3` are shuffled independently per condition, **different passages** across `complete`, `partial`, `missing`, and `contradictory` received the **exact same `chunk_id`**.
2. **`10 / 16` queries have their `relevant_id` colliding with non-supporting passages** (`D003`, `D004`, `D005`, `D007`, `D008`, `D010`, `D011`, `D012`, `D013`, `D014`).
3. **Every single query where reranking altered rank (`D008`, `D010`, `D012`, `D014`) is one of those collided IDs:**
   - `dev_D008_p2` maps to **both** `[complete, supp=True]` (*"Binary search operates on a sorted array..."*) **and** `[missing, supp=False]` (*"Linear scanning checks entries sequentially..."*).
   - `dev_D010_p1` maps to **3** texts: `[complete, supp=True]` (*"approximate refractive index of 1.33"*), `[partial, supp=False]`, **and** `[missing, supp=False]` (*"Optical dispersion..."*).
   - `dev_D012_p2` maps to **3** texts: `[complete, supp=True]` (*"343 meters per second"*), `[partial, supp=False]`, **and** `[missing, supp=False]` (*"Acoustic engineers measure reverberation decay times..."*).
   - `dev_D014_p3` maps to **2** texts: `[complete, supp=True]` (*"connects the Atlantic Ocean and the Pacific Ocean"*) **and** `[partial, supp=False]`.
4. **Confirmed code impact:** `HybridRetriever.search_with_telemetry()` builds `dense_map = {h.chunk.chunk_id: h for h in dense_hits}` and `sparse_map = {h.chunk.chunk_id: h for h in sparse_hits}`. Duplicate `chunk_id`s inside `dense_hits` / `sparse_hits` silently overwrite earlier entries with later (lower-ranked) passages sharing the same ID!

### Verified Finding vs. Unverified Hypothesis
- **Verified:** All 3 reranking regressions (`D008`, `D010`, `D012`) occurred on collided IDs, duplicate `chunk_id`s visibly appear inside `raw["dense"]` and `raw["bm25"]`, and `HybridRetriever` overwrites collisions inside dicts keyed by `chunk_id`.
- **Possible explanation (not directly logged in `raw.json`):** Because `phase3_dev_retrieval_raw.json` records `retrieved_ids` rather than full candidate texts, we cannot *prove* from the JSON alone which exact overwritten text was passed to `CrossEncoderReranker` for `D008`, `D010`, and `D012`—nor can we fully rule out genuine cross-encoder misranking (e.g., `ms-marco-MiniLM-L-6-v2` favoring a distracting passage or `D012`'s cross-topic `dev_D010_p3`).
- **Required fix before next retrieval experiment:** Include `origin_condition` or a content hash inside `build_retrieval_corpus_from_examples()` (e.g., `f"{ex.split}_{ex.base_question_id}_{ex.condition}_{p.passage_id}"`), add a **unique-`chunk_id` assertion** to `benchmark_validator.py`, regenerate `dev_retrieval_corpus.jsonl`, and re-run Phase 3 dev retrieval verification.

---

## 5. Latency Outlier, Cold-Start & Timing Methodology Audit

| Method | Mean (All 16) | Median | Max (Query) | Mean Excl. `D001` | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| `dense_bge_faiss` | `19.717 ms` | `12.078 ms` | `110.960 ms` (`D002`) | `19.252 ms` (`13.634` excl. max) | `D001` = `26.685 ms`; `D003`–`D016` = `11.428–19.850 ms` |
| `sparse_bm25` | `0.527 ms` | `0.545 ms` | `0.644 ms` (`D008`) | `0.526 ms` | Negligible variance (`0.328–0.644 ms`) |
| `hybrid_rrf` | `13.373 ms` | `12.582 ms` | `22.630 ms` (`D010`) | `13.346 ms` | Stable (`12.046–22.630 ms`) |
| `hybrid_rrf_rerank` | `259.969 ms` | `23.137 ms` | **`3,801.401 ms` (`D001`)** | **`23.873 ms`** | `D002`–`D016` = `21.746–34.243 ms` |

### Verified Findings vs. Possible Explanations
- **Verified (`hybrid_rrf_rerank` cold-start on `D001`):** `CrossEncoderReranker` loads its weights lazily inside `score_pairs()` on the **first** call (`D001`) rather than during a warmup step before timing. Therefore, `D001`'s **`3,801.401 ms`** (~**`164×`** the `23.137 ms` median) includes model loading / initialization overhead and inflates mean latency from **`23.873 ms` (warm)** to **`259.969 ms`**.
- **Verified (timing methodology):** The notebook measured per-query latency with `time.perf_counter()` **without** calling `torch.cuda.synchronize()` around retrieval/reranking calls, and did not run a warmup query prior to timing.
- **Unverified possible explanations (`dense_bge_faiss` `D002` = `110.960 ms`):** Because `dense.build_index()` had already loaded `BAAI/bge-small-en-v1.5` and encoded all 96 chunks before the loop, `D002`'s spike is **not** model loading; plausible explanations include transient Colab CPU/GPU scheduling jitter, CUDA kernel caching, or background container contention—unconfirmed without profiler traces.

---

## 6. Limitations of the 16-Query Provisional Development Dataset

1. **Tiny sample size (`n = 16` queries):** One query moves `Recall@K` by `±6.25` percentage points (`1 / 16`)! Differences between `dense`, `bm25`, `hybrid_rrf`, and `hybrid_rrf_rerank` are **not** statistically significant and must **not** be generalized to larger corpora or the held-out test set.
2. **Corpus `chunk_id` collision bug (`33` duplicates / `10` collided `relevant_id`s):** Materially confounds `hybrid_rrf` and `hybrid_rrf_rerank` metrics on this dev run (Section 4).
3. **Provisional annotations:** All `264` records (`64` dev + `200` test) remain `provisional_pending_manual_review`.
4. **Lexical overlap imbalance:** As flagged in `RESEARCH_DESIGN.md` (Limitation 9), exact question-token overlap is lower on `partial`/`missing` than `complete`/`contradictory`, which can artificially favor lexical methods (`BM25`).
5. **Single supporting passage per query (`|rel| = 1`):** Notice `Precision@3` ceiling is `0.3333` and `Precision@5` ceiling is `0.2000`; multi-document retrieval behavior is untested here.
6. **Hardware scope:** Colab T4 GPU latencies (`0.5–34 ms` warm) are **not** comparable to local Intel i5-1235U CPU latencies.
