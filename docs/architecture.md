# TrustRAG System Architecture

## 1. Architectural Goals

TrustRAG is designed for **controlled empirical comparison**, not merely end-to-end demo execution. Its architecture separates:

1. **Fixed-context ablation pipeline** (primary study: 50 base questions × 4 evidence conditions × 6 configurations = 1,200 evaluations) where supplied evidence, question text, generator settings, and seed are held identical.
2. **Adaptive retrieval pipeline** (separate evaluation track) where retrieval interacts dynamically with uncertainty signals.
3. **Sequential CPU-friendly model lifecycle** so only one heavy neural model occupies RAM at a time on an 8 GB, CPU-only Windows machine.
4. **Runtime cache enforcement** applying `D:\TrustRAG_cache\*` environment variables during installation, Ollama startup, and Python execution *before* ML libraries initialize.
5. **Checkpointing and resumption** for long-running local or optional Google Colab experiments.

---

## 2. Controlled Fixed-Context Pipeline (Configs 1–6)

All six configurations receive the exact same `(base_question_id, condition, question, supplied_passages)` record during controlled benchmarking. Module toggles enable/disable mechanisms cleanly without duplicating pipeline code:

```mermaid
flowchart TD
    IN["Fixed Input: Question + Supplied Passages"] --> CFG{"Experiment Config"}

    CFG -- "Config 1: Conventional RAG" --> G_STD["Generator (Standard Grounded Prompt)"]
    CFG -- "Config 2: Prompt-Based Abstention" --> G_ABS["Generator (Explicit Abstention Prompt)"]

    CFG -- "Configs 3–6: TrustRAG Variants" --> ES{"Evidence Sufficiency Check (on: 3,5,6 / off: 4)"}
    ES -- "Insufficient & Policy Stops" --> REF_ES["Refuse: Insufficient Evidence"]
    ES -- "Proceed" --> CD{"Contradiction Detection (on: 3,4,5 / off: 6)"}
    CD --> G_TR["Generator (Citation-Constrained Prompt)"]
    G_TR --> CE["Claim Extractor + Citation Check"]
    CE --> CV{"Claim Verification NLI (on: 3,4,6 / off: 5)"}
    CV --> UE["Composite Uncertainty Estimator"]
    CD --> UE
    ES --> UE
    UE --> CAL["Dev-Calibrated Confidence"]
    CAL --> POL{"Refusal Policy"}
    POL -- "Accept" --> ANS["Answer + Citations + Uncertainty"]
    POL -- "Abstain" --> REF["Structured Refusal + Trigger Attribution"]
```

### Configuration Toggle Matrix

| ID | Configuration Name | Abstention Prompt | Pre-Gen Evidence Sufficiency | Claim Verification (NLI) | Contradiction Detection (NLI) | Uncertainty / Refusal Policy | Adaptive Retrieval |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_conventional_rag` | Conventional RAG | Off | Off | Off | Off | Off | Off |
| `C2_prompt_abstention_rag` | Prompt-based abstention RAG | On | Off | Off | Off | Off (prompt only) | Off |
| `C3_trustrag_full` | Full TrustRAG | On | **On** | **On** | **On** | On | Off |
| `C4_no_evidence_sufficiency` | TrustRAG w/o evidence sufficiency | On | **Off** | On | On | On | Off |
| `C5_no_claim_verification` | TrustRAG w/o claim verification | On | On | **Off** | On | On | Off |
| `C6_no_contradiction_detection` | TrustRAG w/o contradiction detection | On | On | On | **Off** | On | Off |

> **Ablation hygiene:** When a verification module is toggled **off**, its signal is excluded and remaining active uncertainty weights are renormalized using the dev-calibrated policy for that configuration (never silently replaced with zero, which would distort refusal thresholds).

---

## 3. Separate Adaptive Retrieval Pipeline (Secondary Track)

Evaluated **separately** from the 1,200 fixed-context ablations to avoid confounding retrieval changes with verification behavior:

```mermaid
flowchart LR
    Q["Query"] --> RET["Hybrid Retrieval (Dense FAISS + BM25)"]
    RET --> RR["Cross-Encoder Reranker"]
    RR --> CORE["TrustRAG Verification & Uncertainty"]
    CORE --> DEC{"Uncertainty > Threshold & Rounds Left?"}
    DEC -- "Yes" --> EXP["Expand top-k / Reweight / Reformulate Query"]
    EXP --> RET
    DEC -- "No" --> OUT["Final Answer or Refusal + Round Trace"]
```

---

## 4. Hardware-Aware Sequential Model Loading

Target local host: Intel Core i5-1235U, 8 GB RAM, Intel UHD integrated graphics (CUDA unavailable, CPU-only PyTorch).

To avoid OS paging and out-of-memory errors, heavy models are **never held simultaneously in RAM**:

```text
Stage 1 (Retrieval track only): Load BAAI/bge-small-en-v1.5 -> Encode -> Unload & GC
Stage 2 (Retrieval track only): Load cross-encoder/ms-marco-MiniLM-L-6-v2 -> Rerank -> Unload & GC
Stage 3 (TrustRAG C3,C5,C6):    Load cross-encoder/nli-deberta-v3-small -> Sufficiency/Conflict -> Unload & GC
Stage 4 (All configs):          Call Ollama qwen2.5:1.5b (keep_alive tuned / unload after batch)
Stage 5 (TrustRAG C3,C4,C6):    Load cross-encoder/nli-deberta-v3-small -> Claim/Citation NLI -> Unload & GC
```

**Optimization for batched experiments:** When running many examples per configuration, the runner can execute **stage-batched passes** (e.g., run Stage 3 across the 200 items, unload NLI, run Stage 4 generation across the 200 items, release Ollama model via `keep_alive: 0`, run Stage 5 claim verification across the 200 items), cutting model reload overhead while keeping peak RAM low. Exact choice (per-query vs. stage-batched) will be validated in the pilot ([docs/pilot_plan.md](pilot_plan.md)).

**Optional Google Colab execution:** Identical YAML configs, model IDs, seeds, and JSONL benchmark files can run on Colab if local CPU latency or 8 GB RAM proves prohibitive, with hardware metadata logged in every output manifest.

---

## 5. Runtime Cache Environment Enforcement

All cache directories live on `D:` to preserve `C:` disk space:

| Variable | Path | Consumer |
| --- | --- | --- |
| `HF_HOME` | `D:\TrustRAG_cache\huggingface` | Hugging Face Hub, `transformers`, `sentence-transformers` |
| `OLLAMA_MODELS` | `D:\TrustRAG_cache\ollama_models` | Ollama daemon/server |
| `PIP_CACHE_DIR` | `D:\TrustRAG_cache\pip` | `pip` package downloads |
| `TMP` / `TEMP` | `D:\TrustRAG_cache\tmp` | Python, pip, archive extraction, temporary files |

**Enforcement layers (Phase 2B implementation):**
1. **Shell layer (`scripts/set_session_env.ps1`):** Sets process-scoped environment variables (`$env:HF_HOME`, etc.) and creates directories if missing—never modifying permanent Windows user/system variables.
2. **Python pre-import layer (`src/trustrag/utils/env.py`):** Called at the very top of CLI/experiment entrypoints **before** importing `torch`, `transformers`, `sentence_transformers`, or `huggingface_hub`. Loads `.env`, sets defaults if unset, and logs resolved paths so every run artifact proves where caches lived.
3. **Ollama startup:** Pass `OLLAMA_MODELS=D:\TrustRAG_cache\ollama_models` in the PowerShell session launching `ollama serve`.

---

## 6. Checkpointing, Resumption & Testing Boundary

- **Checkpointing:** Each completed `(config_id, example_id)` evaluation appends atomically to a run JSONL checkpoint file under `experiments/results/<run_id>/`.
- **Resumption:** On restart with `--resume`, the runner validates config hash, git commit (warn on mismatch), and seed; skips completed `(config_id, example_id)` keys; and continues safely.
- **Software testing vs. research runs:** A mock LLM client is permitted **only** inside unit/integration tests (`tests/`). Experiment runners enforce `allow_mock=false` and refuse to write mock outputs into experiment artifact directories.

---

## 7. Core Module Responsibilities

| Package | Responsibility | Key Files |
| --- | --- | --- |
| `utils/` | Runtime env/cache bootstrap, logging, seeding, RAM/latency profiler, atomic JSONL checkpointing | `env.py` (Phase 2B), `__init__.py` |
| `document_processing/` | Load TXT/MD/PDF/DOCX/HTML; deterministic chunking with metadata | `loaders.py`, `chunker.py` |
| `retrieval/` | Dense FAISS (with NumPy fallback), BM25 (`rank-bm25`, JSONL persistence), hybrid RRF/weighted fusion, lazy cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`), adaptive loop | `dense.py`, `sparse.py`, `hybrid.py`, `reranker.py`, `adaptive.py` |
| `generation/` | Ollama client (`qwen2.5:1.5b`), test-only mock client, standard & abstention prompts | `llm_client.py`, `generator.py` |
| `verification/` | Shared lazy NLI backend + leakage guard (`nli_backend.py`), pre-gen evidence sufficiency, atomic claim extraction, NLI claim verification & hallucination risk labels, symmetric pairwise conflict detection, citation existence/relevance/entailment checks | `nli_backend.py`, `evidence_sufficiency.py`, `claim_extractor.py`, `evidence_verifier.py`, `conflict_detector.py`, `citation_verifier.py` |
| `uncertainty/` | Active-signal uncertainty estimator, dev-split calibration (Brier/ECE), selective refusal policy | `estimator.py`, `calibration.py`, `refusal.py` |
| `baselines/` | Config 1 (Conventional RAG) & Config 2 (Prompt-based abstention RAG) | `__init__.py` (expand in Phase 2B) |
| `evaluation/` | Paired benchmark validator/leakage/cue auditor, retrieval metrics (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, latency), future QA/faithfulness/calibration/bootstrap metrics | `benchmark_validator.py`, `metrics.py`, `evaluator.py` |
| `ui/` | Streamlit research demo (Phase 8) | `app.py` |

---

## 8. Planned Data Contracts (`src/trustrag/schemas.py`)

- `Document`, `Chunk`, `RetrievedChunk` (preserves `rank`, `dense_score`/`dense_rank`, `sparse_score`/`sparse_rank`, `fused_score`, `reranker_score`, and `provenance` distinguishing `controlled_supplied_evidence` vs. `end_to_end_retrieval`)
- `EvidenceCondition`: literal `"complete" | "partial" | "missing" | "contradictory"`
- `BenchmarkExample`: `example_id`, `base_question_id`, `split` (`"dev" | "test"`), `condition`, `question`, `supplied_passages`, `gold_answer`, `evidence_supported_answer`, `should_abstain`, `conflict_pairs_gold`, `cue_metadata`
- `EvidenceSufficiencyResult`: sufficiency score, coverage/answer-presence/NLI sub-scores, flag, latency
- `Claim`, `ClaimVerification`: claim text, cited chunk IDs, entailment/neutral/contradiction probabilities, status (`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`), citation valid flag
- `ConflictPair`: chunk A/B IDs, contradiction score, snippets
- `UncertaintyEstimate`: active signal scores, raw composite score, dev-calibrated confidence, active weight map, attribution
- `TrustRAGResponse`: `config_id`, `example_id`, `base_question_id`, `condition`, status (`ANSWER`, `ANSWER_WITH_CAUTION`, `REFUSE_INSUFFICIENT_EVIDENCE`, `REFUSE_CONFLICTING_SOURCES`), final answer or refusal explanation, `cited_chunk_ids` (answer citations only), `refusal_cited_chunk_ids` (citations inside refusal rationale), claim verifications (`unsupported_flag`, `hallucination_risk_label`, `scores_are_calibrated=False`), conflicts, citation verifications, `verification_summary`, sufficiency result, uncertainty estimate (Phase 5), adaptive round trace, stage latencies, peak RAM MB, optional CUDA VRAM fields
- `ExperimentManifest`: run ID, git commit, timestamp, seed, resolved config hash, hardware spec, cache paths, model IDs, `is_mock: bool` (must be `false` for research runs)
