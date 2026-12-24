# Phase 3D — Corrected Real-Model Retrieval & Timing Report (Dev Only)

> **Supersedes:** [phase3_retrieval_report.md](phase3_retrieval_report.md) (original Phase 3 run archived unmodified at commit `759bae5`, affected by `chunk_id` collisions and un-warmed reranker timing).
>
> **Scope Warning:** This report analyzes **`64` genuine development-only evaluations** (`16` dev queries `D001`–`D016` × `4` retrieval configurations, `is_mock: false`) executed on Google Colab (**Tesla T4** GPU) over the rebuilt collision-free `96`-chunk `dev_retrieval_corpus.jsonl`. All underlying benchmark annotations remain **`provisional_pending_manual_review`**, and the held-out `200`-case test set (`paired_test_200.jsonl`) was **not** evaluated or tuned on. Do **not** generalize these preliminary `n = 16` dev findings.

---

## 1. Artifact Validation & Integrity Hashes

All three original Phase 3D output files are **preserved completely unmodified**:

| Artifact | Size (bytes) | SHA-256 |
| --- | :---: | --- |
| [phase3d_dev_retrieval_summary.json](phase3d_dev_retrieval_summary.json) | `3,915` | `d6f9545b874e210e69ee1bbada219a039810b1e1c42f493afdd2c9642473c857` |
| [phase3d_dev_retrieval_raw.json](phase3d_dev_retrieval_raw.json) | `33,379` | `19ef9b25e0b2b2a9fddffaee9de764971f02c1af9cdde13a34c631e2a16a4ec5` |
| [phase3d_dev_retrieval_provenance.jsonl](phase3d_dev_retrieval_provenance.jsonl) | `76,358` | `ec7c218bebb39a1070a1b6ca9d2cbdd9517d9e467d70bb9d1e0b99da40db0d0f` |

### Verified Integrity Checks
- **`64 / 64` evaluations:** `D001`–`D016` present in exact order across `dense`, `bm25`, `hybrid`, `rerank`.
- **Non-mock dev-only run:** `is_mock: false`, `split: "dev_only"`, `seed: 42`, `config_hash: 65fea692...c4b74`.
- **Zero ID collisions:** `96` corpus chunks, **`96` unique `chunk_id`s**, `0` duplicate IDs inside any raw result list or provenance record.
- **Verified relevance mappings:** **`16 / 16`** queries map exclusively to `is_supporting == True` chunks matching each query's `base_question_id`.
- **Provenance verified:** `16 / 16` JSONL rows match exact corpus text, `origin_condition`, and candidate subset relationships.
- **Hardware:** Linux `6.6.159+`, `2` vCPU, `12.67 GB` RAM (`10.22 GB` free), Python `3.13.18`, **Tesla T4** (`14.56 GB` VRAM), **`torch 2.14.1+cu130`**, `cuda_available: true`, `dense_backend: "faiss"`.
- **Independent recomputation:** All recomputed `MRR`, `Recall@1/3/5`, `Precision@1/3/5`, `MRR@1/3/5`, `NDCG@1/3/5`, and latency summaries match `phase3d_dev_retrieval_summary.json` **exactly** (`ALL_METRICS_EXACT_MATCH: True`).

---

## 2. Cold-Start vs. Warm Performance Comparison

### Cold-Start & Warm-Up Overhead (Excluded from Per-Query Means)

| Stage | Elapsed (ms) |
| --- | :---: |
| `embedder_load_ms` (`BAAI/bge-small-en-v1.5`) | `27,167.121` |
| `index_build_ms` (`96` chunks, FAISS + BM25) | `958.163` |
| `retrieval_warmup_ms` | `36.578` |
| `reranker_load_ms` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | `3,693.477` |
| `reranker_warmup_ms` | `33.035` |

### Warm Retrieval Metrics (`n = 16` Dev Queries, `torch.cuda.synchronize()`)

| Method | MRR | R@1 | R@3 | R@5 | P@3 | NDCG@3 | NDCG@5 | Warm Mean (ms) | Median (ms) | p95 / Max (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bge_faiss` | `0.8125` | `0.6250` | `1.0000` | `1.0000` | `0.3333` | `0.8616` | `0.8616` | `18.182` | `12.079` | `105.708` |
| `sparse_bm25` | `0.8125` | `0.6875` | `1.0000` | `1.0000` | `0.3333` | `0.8601` | `0.8601` | **`0.495`** | **`0.473`** | **`0.848`** |
| **`hybrid_rrf`** | **`0.8750`** | **`0.7500`** | **`1.0000`** | **`1.0000`** | **`0.3333`** | **`0.9077`** | **`0.9077`** | `13.427` | `12.633` | `20.044` |
| `hybrid_rrf_rerank` | `0.7083` | `0.4375` | `1.0000` | `1.0000` | `0.3333` | `0.7842` | `0.7842` | `28.707` | `27.124` | `34.452` |

- **Timing scope check:** `hybrid_rrf_rerank.latency_ms` equals end-to-end **`hybrid_ms + rerank_only_ms`** (`max |sum - total| = 0.001 ms`), where **`rerank_only_latency_ms`** averaged **`15.280 ms`** (`median = 14.464 ms`, `min = 13.819 ms`, `max = 21.164 ms`). Eliminating lazy cold-start loading dropped the rerank outlier from **`3,801.401 ms`** (archived Phase 3) to **`34.452 ms` max end-to-end**.
- **Repeated `D002` dense latency outlier:** `dense_bge_faiss` spiked to **`105.708 ms`** on `D002` (vs. `11.489–14.x ms` on all other 15 queries; mean excl. `D002` = **`12.347 ms`**). The same `D002` query spiked to `110.960 ms` in the archived Phase 3 run. Because `embedder.load()`, `build_index()`, and warm-up all ran beforehand, this is **not** model loading; exact cause remains unverified without kernel/host traces (plausibly transient CUDA/scheduler jitter or input-tokenization path behavior).

---

## 3. Root-Cause Investigation: Why Reranking Reduced `Recall@1` (`0.7500` → `0.4375`)

### Key Verified Finding: Contradictory Passages Outscored True Supporting Passages
- **`Recall@3` and `Recall@5` stayed `1.0000` across all 4 methods**, and in **`14 / 16` queries**, **both** the `complete` and `contradictory` passages appeared inside the reranker's **top-2**!
- After reranking, the **top-1 winner** across the 16 queries was:
  - **`contradictory` (false passage): `9 / 16`**
  - **`complete` (true supporting passage): `7 / 16`**
- Every single **`Recall@1` loss** (`7` queries: `D001`, `D003`, `D004`, `D009`, `D010`, `D015`, `D016`) plus `D011` (`2 → 3`) and `D007` (stayed `2`) was caused by a **near-identical `contradictory` passage beating the `complete` passage by a tiny positive relevance logit margin** (`Δ = +0.005` to `+0.220` in the 7 `R@1` losses!):

| QID | Hybrid → Rerank | `contradictory` Top-1 Score (False Fact) | `complete` Score (True Fact) | Gap (`Δ`) |
| --- | :---: | :---: | :---: | :---: |
| `D001` | `1 → 2` | `+8.6889` (*dedicated ... in **1951***) | `+8.6841` (*dedicated ... in **1946***) | `+0.0048` |
| `D003` | `1 → 2` | `+8.2058` (***Enceladus** is the largest...*) | `+7.9858` (***Titan** is the largest...*) | `+0.2200` |
| `D004` | `1 → 2` | `+9.2527` (*completed **12** symphonies...*) | `+9.2211` (*completed **9** symphonies...*) | `+0.0316` |
| `D009` | `1 → 2` | `+7.2653` (***Beaufort Wind Force Scale***) | `+7.1697` (***Saffir-Simpson Hurricane Wind Scale***) | `+0.0956` |
| `D010` | `1 → 2` | `+10.3220` (*refractive index of **1.52***) | `+10.2512` (*refractive index of **1.33***) | `+0.0708` |
| `D011` | `2 → 3` | `+8.5122` (*Atlas Mountains **range**...*) | `+6.8266` (*East African Rift **zone**...*; `partial` = `+7.0435`) | `+1.6856` |
| `D015` | `1 → 2` | `+10.0086` (***Bram Stoker** wrote Frankenstein*) | `+9.8230` (***Mary Shelley** wrote Frankenstein*) | `+0.1856` |
| `D016` | `1 → 2` | `+9.2918` (*letter I ... stands for **Indexing***) | `+9.1160` (*letter I ... stands for **Isolation***) | `+0.1758` |

*(In contrast, `D002` improved `2 → 1` and `D008` improved `2 → 1`, where `complete` beat `contradictory` narrowly: `D008` `+7.8865` vs. `+7.7681`.)*

### Scientific Interpretation (Verified Mechanism)
1. **Relevance ≠ factual truthfulness:** `cross-encoder/ms-marco-MiniLM-L-6-v2` is trained to score **topical query–passage relevance**, not factual correctness or inter-passage consistency. Because each `contradictory` passage uses nearly the **exact same sentence template** as the `complete` passage (swapping only one entity, year, or number), the reranker assigns **high positive logits (`+7` to `+10`) to both** and pushes unrelated distractors down to **`-2` to `-10`**.
2. **Annotation / phrasing nuance caught (`D011`):** `D011` asks *"In which mountain **range** is Mount Kilimanjaro located?"*. Its `complete` passage describes the *"East African Rift **zone**"* (geologically a rift zone/system, not strictly a single mountain range), whereas the `contradictory` passage uses the exact word *"Atlas Mountains **range**"*—producing the largest score gap (`+1.6856`). Flagged for manual review in [MANUAL_REVIEW_CHECKLIST.md](../../data/benchmarks/MANUAL_REVIEW_CHECKLIST.md).
3. **Strong motivation for Phase 4:** This real T4 evidence demonstrates empirically why **retrieval + relevance reranking alone cannot guard against contradictory evidence**—even when `Recall@3 = 1.000`, a top-1 consumer receives a false conflicting passage `9/16` times here! Downstream **inter-source contradiction detection (Phase 4)** is directly motivated.

---

## 4. Decision on Methods & Limitations

- **All four retrieval methods retained unmodified** (`dense_bge_faiss`, `sparse_bm25`, `hybrid_rrf`, `hybrid_rrf_rerank`) with **no tuning on the held-out test set** (`paired_test_200.jsonl`).
- **Limitations:**
  1. Small sample (`n = 16` dev queries; each query moves `Recall@1` by `±6.25 pp`).
  2. Provisional annotations (`provisional_pending_manual_review`) including the `D011` wording nuance (*zone* vs. *range*).
  3. Lexical overlap imbalance across benchmark conditions remains pending manual hardening (`RESEARCH_DESIGN.md`, Limitation 9).
  4. Corpus construction puts identical-template `contradictory` passages alongside `complete` passages, making `R@1` uniquely sensitive to arbitrary tie-breaking by relevance models (whereas `R@3 = 1.000` confirms complete recall).
  5. Single supporting passage per query (`|rel| = 1`) caps `P@3` at `0.3333` and `P@5` at `0.2000`.
  6. Colab T4 GPU latencies are not comparable to local Intel i5-1235U CPU latencies.
