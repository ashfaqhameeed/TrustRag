# TrustRAG Implementation Roadmap

Project: **TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation**

Active repository: `D:\TrustRAG` (legacy C-drive working copy is frozen and must not be modified).

---

## Phase 1 — Project Foundation & Architecture (Completed)
**Goal:** Establish a reproducible, modular repository without premature implementation.

- [x] Verify working directory, `venv` (Python 3.12.6), and Git installation
- [x] Create modular folder hierarchy for all research components
- [x] Initialize local Git repository (`75e8528`)
- [x] Author initial `.gitignore`, `.env.example`, `requirements.txt`, `configs/default.yaml`
- [x] Author initial `README.md`, `docs/architecture.md`, `experiments/README.md`, and `ROADMAP.md`
- [x] Complete D-drive repository relocation and cache path commit (`95cf52f`)

**Exit criteria:** Clean, committed D-drive repository structure.

---

## Phase 2A — Research Methodology & Hardware Configuration Upgrade (Completed)
**Goal:** Align the repository with a rigorous, falsifiable, hardware-aware evaluation protocol *before* installing packages or writing pipeline code.

- [x] Define project title, primary research question, and falsifiable hypotheses (non-novelty framed)
- [x] Verify related work references (`arXiv:2608.22228`, `arXiv:2609.37469`) before citing
- [x] Author [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) covering paired stress testing (50 × 4 = 200 test cases), dev/test leakage prevention, 6 configurations (1,200 evaluations), separate adaptive retrieval track, metrics, paired bootstrap CIs, factual vs. evidence-supported correctness, limitations, and optional Colab execution
- [x] Update `README.md`, `docs/architecture.md`, `configs/default.yaml`, `.env.example`, `.gitignore`, `experiments/README.md`, and `ROADMAP.md`
- [x] Create hardware-aware CPU-only dependency installation plan ([docs/installation_plan.md](docs/installation_plan.md)) with runtime D-drive cache enforcement
- [x] Create pilot benchmark plan ([docs/pilot_plan.md](docs/pilot_plan.md)) to measure speed, RAM, cache usage, and quality before full execution
- [x] Create blank manual failure-analysis template for ~30 failed cases ([experiments/templates/](experiments/templates/))
- [x] Committed locally (`fe90ce5`)

**Exit criteria:** Approved research design, hardware/cache plan, and Phase 2B implementation plan.

---

## Phase 2B — Environment Bootstrap, Cache Enforcement & Core Baseline (Completed)
**Goal:** Install CPU-only dependencies safely with D-drive cache enforcement, stand up core schemas/config/utils, and build a tested Conventional RAG + Prompt-Based Abstention baseline.

**Completed Work (Verified 2026-12-24):**
- [x] **Session-scoped cache enforcement:** `scripts/set_session_env.ps1` and `src/trustrag/utils/env.py` (`bootstrap_cache_env`, `assert_caches_under_root`) enforcing `D:\TrustRAG_cache\*` with zero permanent OS changes.
- [x] **Dependencies installed in `D:\TrustRAG\venv` (Python 3.12.6, 70 packages):** Locked in [experiments/artifacts/pip_freeze_phase2b.txt](experiments/artifacts/pip_freeze_phase2b.txt).
  - Verified CPU-only PyTorch: **`torch==2.16.0+cpu`**, **`torch.cuda.is_available() == False`**.
  - Verified retrieval/NLP/baseline stack including **`faiss-cpu==1.16.1`**, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `rank-bm25==0.2.2`, `nltk==3.10.4`, `httpx==0.29.0`, `ollama==0.6.5`, `psutil==7.2.2`, `pytest==9.2.0`, `ruff==0.17.8`.
  - Deferred: `streamlit` (Phase 8), `accelerate`, `matplotlib`/`seaborn` (Phase 7), `datasets`/`mlflow`/`ragas`.
  - Cache & disk snapshot after install: `D:\TrustRAG_cache\pip` = 275.69 MB; `huggingface`, `ollama_models`, `tmp` = **0 MB** (no models downloaded); `venv` = 1.27 GB; `C:` free = 17.54 GB; `D:` free = 58.41 GB.
- [x] **Core config, schemas & utilities:** `src/trustrag/config.py` (YAML + env overrides + 6-config presets `C1`–`C6` with `adaptive_retrieval.enabled = False`), `src/trustrag/schemas.py`, `src/trustrag/utils/logging_utils.py`, `seeding.py`, `profiling.py`, and atomic fsynced `checkpoint.py`.
- [x] **Document processing & dense retrieval:** `loaders.py` (TXT/MD/PDF/DOCX/HTML), `chunker.py` (fixed/recursive), and `dense.py` (lazy `SentenceTransformerEmbedder` with `unload()` + `DenseRetriever` with `faiss-cpu` and exact NumPy cosine fallback).
- [x] **LLM clients & controlled baselines (`C1` & `C2`):** `llm_client.py` (`OllamaClient` + strictly test-only `MockLLMClient` + `assert_not_mock_for_experiment` guard), `generator.py` (standard vs. abstention prompts, citation/abstention parsers), and `src/trustrag/baselines/conventional_rag.py`.
- [x] **Automated tests & lint (`pyproject.toml` configured):** **`pytest -v`: `17 passed in 8.15s`**; **`ruff check src tests`: `All checks passed!`** (all tests use offline deterministic fixtures and test-only mocking; zero fabricated results).

**Not done yet (by design, awaiting separate approval):**
- [ ] Local Ollama application installation and pulling `qwen2.5:1.5b` into `D:\TrustRAG_cache\ollama_models`
- [ ] Downloading Hugging Face models into `D:\TrustRAG_cache\huggingface`

**Pre-restart note:** Live free RAM before restart was tight (`0.57–0.88 GB / 7.69 GB`). Restarting the laptop to clear background memory before real model loading is recommended.

**Exit criteria:** Met — clean committed codebase, CPU-only PyTorch & FAISS verified, D-drive cache isolation verified, and passing unit/integration tests.

---

## Phase 2C — Google Colab Integration (Completed)
**Goal:** Enable reproducible GPU execution on Google Colab (Tesla T4, 15 GB VRAM, `torch==2.14.1+cu130`, 12.67 GB RAM) while preserving local CPU/Ollama support, Git history, tests, and the exact Phase 2A research methodology.

**Completed Work (Verified 2026-12-24):**
- [x] **Portability across Windows & Colab Linux:** Updated `src/trustrag/utils/env.py` and `src/trustrag/config.py` to detect OS/Colab automatically and remap Windows `D:/` cache paths safely beneath Linux/Google Drive roots without creating literal `D:` folders.
- [x] **HF Transformers CUDA FP16 backend:** Added lazy `TransformersClient` (`Qwen/Qwen2.5-1.5B-Instruct`, FP16 on CUDA, chat template formatting, prompt-token slicing, deterministic `do_sample=False` decoding at `temperature=0.0`, `unload()`) and `create_llm_client()` factory while keeping `OllamaClient` and test-only `MockLLMClient`.
- [x] **GPU VRAM telemetry:** Extended `src/trustrag/utils/profiling.py`, `src/trustrag/schemas.py` (`StageTelemetry`), and `BaselineRAGPipeline` with safe optional CUDA memory reporting (`gpu_name`, `cuda_mem_allocated_mb`, `cuda_max_mem_allocated_mb`).
- [x] **Colab configuration:** Added [configs/colab.yaml](configs/colab.yaml) preserving all 6 experimental configurations, 50 base test questions, 200 paired cases, 1,200 planned evaluations, and `adaptive_retrieval.enabled: false`.
- [x] **Executable Colab notebook:** Created [notebooks/TrustRAG_Colab.ipynb](notebooks/TrustRAG_Colab.ipynb) preserving Colab's existing CUDA PyTorch via pip constraint pinning, mounting Google Drive for persistent checkpoints/results, running offline `pytest`, and executing real `C1`/`C2` baseline smoke tests (answerable, unanswerable, contradictory) with `Qwen/Qwen2.5-1.5B-Instruct` FP16 + `BAAI/bge-small-en-v1.5`.
- [x] **Portable source ZIP exporter:** Added [scripts/build_colab_zip.py](scripts/build_colab_zip.py) exporting `D:\TrustRAG_exports\TrustRAG_colab_src.zip` (excluding `.git`, `.env`, credentials, `venv`, caches, raw data, results, and model weights).
- [x] **Offline local tests & docs:** Expanded offline unit tests covering portability, `configs/colab.yaml`, `TransformersClient` (mocked HF classes, zero downloads), ZIP exclusions, and notebook cell validity; updated `README.md` and `.gitignore`.

**Completed Real-Model Smoke Test & Finalization (Verified 2026-12-24):**
- [x] Executed real `C1`/`C2` smoke tests in Google Colab (**Tesla T4**, `Qwen/Qwen2.5-1.5B-Instruct` FP16 + `BAAI/bge-small-en-v1.5`, `is_mock: false`); untouched raw outputs saved at [experiments/artifacts/phase2c_c1_c2_smoke.jsonl](experiments/artifacts/phase2c_c1_c2_smoke.jsonl) (SHA-256 `1f0e9f30bfe5a2833253f77b43f3fd89d2e15164cbb7b5cc8bf6f0a91634d5c2`).
- [x] Computed actual metrics and documented findings (semantic vs. structured abstention, `C1` choosing `[p2]` under contradiction, `refusal_cited_chunk_ids` separation from answer `cited_chunk_ids`) in [experiments/artifacts/phase2c_smoke_report.md](experiments/artifacts/phase2c_smoke_report.md).
- [x] Added backwards-compatible `refusal_cited_chunk_ids` field on `TrustRAGResponse` and populated it in `BaselineRAGPipeline` when `abstained=True` (keeping `cited_chunk_ids == []` for answered-claim precision).
- [x] Fixed cross-platform tests (`test_checkpoint_and_profiling.py` environment-aware CUDA check; `test_env_and_config.py` isolating `TRUSTRAG_*` env overrides).
- [x] Updated [notebooks/TrustRAG_Colab.ipynb](notebooks/TrustRAG_Colab.ipynb) with Google Drive auth fallback, ephemeral-storage warnings, `refusal_cited_chunk_ids` logging/display, and manual browser download helper.

**Exit criteria:** Met — real T4 smoke test validated and preserved, cross-platform tests fixed, notebook fallback hardened, report finalized, and ZIP rebuilt. **Approval required before starting Phase 3.**

---

## Phase 3 — Paired Benchmark Construction, Hybrid Retrieval & Reranking (Local Complete — Colab Pending Approval)
**Goal:** Construct the leak-free dev and paired test benchmarks, and build sparse/hybrid/reranking retrieval for the separate end-to-end retrieval track.

**Completed Local Implementation (Verified 2026-12-25):**
- [x] **Paired benchmark datasets (provisional):** Built via `scripts/build_paired_benchmark.py` (`seed=42`) from disjoint topic definitions (`scripts/benchmark_data_dev.py`, `scripts/benchmark_data_test.py`):
  - **Dev split:** `data/benchmarks/dev/paired_dev_64.jsonl` (`16` base × `4` = `64` cases) + separate `dev_retrieval_corpus.jsonl` (`96` chunks, `16` queries).
  - **Test split:** `data/benchmarks/test/paired_test_200.jsonl` (`50` base × `4` = `200` cases; held out strictly for Phase 7).
  - All `264` records marked **`annotation_status: "provisional_pending_manual_review"`**.
- [x] **Benchmark validator:** Implemented `src/trustrag/evaluation/benchmark_validator.py` auditing completeness, identical wording, near-duplicate detection, cross-split leakage, provenance, uniform passage counts (`3`), word balance (`1.044` dev / `1.108` test), balanced slot positions, and whole-word artificial cue phrase scanning (`0` hits). Saved [data/benchmarks/validation_report.json](data/benchmarks/validation_report.json) and [data/benchmarks/README.md](data/benchmarks/README.md).
- [x] **BM25 sparse retrieval:** Implemented `src/trustrag/retrieval/sparse.py` (`BM25Okapi`, safe JSONL/JSON save/load, no pickle).
- [x] **Hybrid retrieval (RRF / weighted):** Implemented `src/trustrag/retrieval/hybrid.py` combining `DenseRetriever` (`BAAI/bge-small-en-v1.5` + FAISS/NumPy) and `BM25Retriever`, preserving `dense_score`, `dense_rank`, `sparse_score`, `sparse_rank`, `fused_score`, final `rank`, and merged `provenance`.
- [x] **Cross-encoder reranker:** Implemented `src/trustrag/retrieval/reranker.py` (lazy `cross-encoder/ms-marco-MiniLM-L-6-v2`, injectable test backend, toggleable `enabled`, sequential `unload()`, preserving upstream scores & pre-rerank rank).
- [x] **Retrieval metrics:** Implemented `Recall@K`, `Precision@K`, `MRR`, `NDCG@K` (binary & graded), latency summaries, and `evaluate_retrieval_run()` in `src/trustrag/evaluation/metrics.py`.
- [x] **Provenance & mode separation:** Extended `RetrievedChunk` in `schemas.py` and `passages_to_retrieved_chunks()` so controlled `supplied` experiments remain strictly distinct from `end_to_end_retrieval` experiments.
- [x] **Phase 3 Colab notebook:** Created [notebooks/TrustRAG_Phase3_Colab.ipynb](notebooks/TrustRAG_Phase3_Colab.ipynb) (dev-only retrieval verification, CUDA PyTorch preserved, Drive fallback + manual download helper).

**Pending Manual Review & Approval:**
- [ ] Manual factual check, `partial`-vs-`complete` boundary check, contradiction check, and **lexical overlap hardening** (`partial`/`missing` currently have lower question-token overlap than `complete`/`contradictory` — see [data/benchmarks/README.md](data/benchmarks/README.md)) before changing `annotation_status` to `manually_reviewed`.
- [ ] User approval to run [notebooks/TrustRAG_Phase3_Colab.ipynb](notebooks/TrustRAG_Phase3_Colab.ipynb) on Google Colab T4 GPU for real `BGE` + `BM25` + `RRF` + `MiniLM` dev retrieval verification.

**Exit criteria:** Local code, benchmarks, validator, notebook, ZIP, and offline tests passing; original Phase 3 run archived (`759bae5`, labeled affected by `chunk_id` collisions).

---

## Phase 3D — Retrieval Integrity & Timing Correction (Local Complete — Colab Pending Execution)
**Goal:** Eliminate `chunk_id` collisions, enforce fail-fast duplicate validation across all retrieval modules, and separate cold-start vs. warm GPU latency before re-running dev retrieval verification.

**Completed Local Work (2026-12-25):**
- [x] **Archived unmodified original Phase 3 run (`759bae5`):** Preserved `phase3_dev_retrieval_raw.json`, `phase3_dev_retrieval_summary.json`, and `phase3_retrieval_report.md` untouched, explicitly labeled as affected by `chunk_id` collisions and un-warmed reranker timing.
- [x] **Deterministic globally unique `chunk_id`s:** Updated `build_retrieval_corpus_from_examples()` (`src/trustrag/evaluation/benchmark_validator.py`) to prioritize `complete` passages first, embed `origin_condition` + SHA-1 content hash in every ID, preserve `origin_conditions`/`source_ids` provenance, and add `validate_retrieval_corpus()`.
- [x] **Rebuilt dev retrieval corpus only:** `scripts/rebuild_dev_retrieval_corpus.py` regenerated `dev_retrieval_corpus.jsonl` (`96` chunks, **`96` unique IDs**), `dev_retrieval_queries.jsonl` (`16` queries, **`16` verified supporting mappings**), and `dev_retrieval_corpus_validation.json` (`valid: true`). Held-out `paired_test_200.jsonl` and `paired_dev_64.jsonl` verified untouched by SHA-256.
- [x] **Fail-fast duplicate detection:** Added `src/trustrag/retrieval/validation.py` (`assert_unique_chunk_ids`, `assert_unique_retrieved_chunk_ids`) enforced in `DenseRetriever` (`build_index`/`load`), `BM25Retriever` (`build_index`), `HybridRetriever` (`build_index` + upstream hits inside `search_with_telemetry`), and `CrossEncoderReranker` (`rerank_with_telemetry`).
- [x] **Corrected timing API & Colab notebook:** Added explicit `.load()` on `SentenceTransformerEmbedder` and `CrossEncoderReranker`; created [notebooks/TrustRAG_Phase3D_Colab.ipynb](notebooks/TrustRAG_Phase3D_Colab.ipynb) using explicit `.load()`, warm-up passes, `torch.cuda.synchronize()`, full candidate provenance JSONL logging, and **new `phase3d_` output filenames** (Drive fallback + manual download retained, dev-only scope).
- [x] **Regression tests:** Added `tests/unit/test_retrieval_integrity.py` covering corpus uniqueness, slot disambiguation, fail-fast duplicate rejection, explicit `.load()`, provenance preservation, and Phase 3D notebook safety.

**Completed Real-Model T4 Verification & Audit (2026-12-25):**
- [x] Executed [notebooks/TrustRAG_Phase3D_Colab.ipynb](notebooks/TrustRAG_Phase3D_Colab.ipynb) on Google Colab (**Tesla T4**, `torch 2.14.1+cu130`, `is_mock: false`); preserved unmodified `phase3d_dev_retrieval_summary.json`, `phase3d_dev_retrieval_raw.json`, and `phase3d_dev_retrieval_provenance.jsonl` (`64 / 64` dev evals, `96` unique IDs, `16 / 16` verified mappings, exact independent recomputation match).
- [x] Documented findings in [experiments/artifacts/phase3d_retrieval_report.md](experiments/artifacts/phase3d_retrieval_report.md): `hybrid_rrf` achieved highest `MRR` (`0.8750`) & `R@1` (`0.7500`); `hybrid_rrf_rerank` kept `R@3 = 1.0000` (warm end-to-end `28.707 ms` vs. `13.427 ms` hybrid; cold-start separated) while dropping `R@1` to `0.4375` because `9 / 16` top-1 winners were near-identical `contradictory` passages (relevance ≠ truthfulness!), directly motivating Phase 4 conflict detection. Flagged `D011` phrasing nuance (*zone* vs. *range*) for manual review.
- [x] Retained all four retrieval methods unmodified with zero test-set tuning; held-out `paired_test_200.jsonl` untouched.

**Still Pending Before Phase 7 Freeze:**
- [ ] Complete manual benchmark factual verification & lexical overlap hardening ([data/benchmarks/MANUAL_REVIEW_CHECKLIST.md](data/benchmarks/MANUAL_REVIEW_CHECKLIST.md)).

**Exit criteria:** Met — clean collision-free T4 dev retrieval & timing verified, audited, and documented. **Stopped before Phase 4 pending user approval.**

---

## Phase 4 — Evidence Sufficiency, Claim Verification, Conflict & Citation Checks (Local Complete — Colab Pending Approval)
**Goal:** Implement the modular verification components toggled across Configs 3–6.

**Completed Local Implementation (2026-12-25):**
- [x] **Shared configurable NLI backend & leakage guard (`src/trustrag/verification/nli_backend.py`):** Lazy `HuggingFaceNLIBackend` (`cross-encoder/nli-deberta-v3-small`, dynamic `id2label` resolution, explicit `.load()`/`.unload()`, raw scores tagged `scores_are_calibrated=False`), test-only `MockNLIBackend` with runtime guard, and `sanitize_chunks_for_model()`.
- [x] **Pre-generation evidence sufficiency (`evidence_sufficiency.py`):** Question-content coverage, heuristic answer-span signal, and optional raw NLI premise-question score (adapting RINSE concepts without claiming novelty; active in `C3`, `C5`, `C6`).
- [x] **Atomic claim extraction (`claim_extractor.py`):** Deterministic splitter protecting abbreviations, decimals, and initials; splits simple compound factual clauses; preserves inline `[chunk_id]` tags; skips abstention markers.
- [x] **NLI claim verification & hallucination indicators (`evidence_verifier.py`):** `SUPPORTED` / `UNSUPPORTED` / `CONTRADICTED` verdicts, `unsupported_flag`, `hallucination_risk_label`, explicitly distinguishing **evidence support** from **real-world factual truth** (active in `C3`, `C4`, `C6`).
- [x] **Pairwise inter-source contradiction detection (`conflict_detector.py`):** Symmetric NLI scoring across all passage pairs with snippets and explanations (active in `C3`, `C4`, `C5`).
- [x] **Citation verification (`citation_verifier.py`):** Existence, lexical relevance, and (when claim NLI enabled) claim-to-cited-chunk entailment check catching invalid IDs and mis-citations.
- [x] **6-config pipeline integration (`src/trustrag/pipeline.py` & `schemas.py`):** `TrustRAGPipeline` wires `C1`–`C6` identically to `RESEARCH_DESIGN.md`, strips all benchmark labels/metadata (`strip_benchmark_labels`), emits structured `VerificationSummary`, and short-circuits pre-gen insufficiency on `C3`/`C5`/`C6`.
- [x] **Separate Phase 4 Colab notebook:** [notebooks/TrustRAG_Phase4_Colab.ipynb](notebooks/TrustRAG_Phase4_Colab.ipynb) (dev-only `paired_dev_64.jsonl`, CUDA PyTorch preserved, explicit `.load()` + warm-up + `torch.cuda.synchronize()`, Drive fallback, manual export, new `phase4_` output filenames).

**Completed Real-Model T4 Dev Audit (2026-12-25):**
- [x] Executed [notebooks/TrustRAG_Phase4_Colab.ipynb](notebooks/TrustRAG_Phase4_Colab.ipynb) on Google Colab (**Tesla T4**, `is_mock: false`, `scores_are_calibrated: false`); preserved unmodified `phase4_dev_verification_summary.json`, `phase4_dev_verification_nli_64.jsonl` (`64` rows), and `phase4_dev_verification_c3_c6.jsonl` (`32` runs on `D001`/`D002`).
- [x] Audited findings in [experiments/artifacts/phase4_verification_report.md](experiments/artifacts/phase4_verification_report.md): verified exact metric recomputation, opaque ID isolation, toggles, and dual-evidence conflict detection (`CONFLICTING_EVIDENCE` confirmed live on `C3`/`C4`/`C6`). **Key issues identified before Phase 5:** `nli-deberta-v3-small` produced `28/48` contradiction FPs (`med 0.997` vs TP `med 0.999` — cannot be fixed by threshold tuning alone!) and `1` FN (`D009`); `[chunk_id:c3]` literal placeholder echoing broke citation parsing (`ex=0.0`); `D009` inverted interrogative NLI sufficiency (`0.079` complete vs `0.947` partial); `D004_partial`/`missing` distractor leaked `"Symphony No. 9"`.

**Exit criteria:** Met — real T4 audit completed, documented, and preserved unmodified.

---

## Phase 4B — Verification Reliability Correction & Exploratory NLI Audit (Completed)
**Goal:** Resolve the citation formatting bug, interrogative NLI sufficiency issue, `D004` distractor leak, and run an exploratory dev-only comparison of stronger NLI checkpoints before Phase 5 calibration.

**Completed Local Work (2026-12-25):**
- [x] **Citation prompts & parser fixed (`src/trustrag/generation/generator.py`):** Replaced literal `[chunk_id]` prompt placeholders with concrete opaque examples (`[c1]`, `[c2]`); `extract_citations()` now normalizes optional `chunk_id:`/`passage_id:`/`doc_id:`/`source_id:` prefixes and rejects bare literal placeholders.
- [x] **Evidence sufficiency hardened (`evidence_sufficiency.py`, `config.py`, `pipeline.py`):** Isolated/disabled interrogative NLI scoring by default (`use_nli_sufficiency=False`) and tightened `_answer_span_heuristic` (rejects `"The Modern Prometheus"` for `who` and catalog identifiers like `No. 9` / `ISO 216` for `how many`).
- [x] **Versioned dev benchmark `v1.1` (original `v1.0` preserved untouched):** Created `data/benchmarks/dev/paired_dev_64_v1_1.jsonl` + `dev_v1_1_changelog.json` via `scripts/create_dev_benchmark_v1_1.py` fixing `D004` `"Symphony No. 9"` answer leak and flagging `D011` (`D011_zone_vs_range_wording_nuance`). All cases stay `provisional_pending_manual_review`.
- [x] **Configurable NLI comparison & sanity checks (`src/trustrag/verification/nli_comparison.py`):** Verified exact HF IDs (`cross-encoder/nli-deberta-v3-small`, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) + `id2label` mappings, 6 declarative label/direction sanity checks, case-level + pair-level P/R/F1/AUROC, latency, and RAM/VRAM logging. Marked exploratory only (question-grouped dev validation reserved for Phase 5).
- [x] **Notebook & regression tests:** Created [notebooks/TrustRAG_Phase4B_Colab.ipynb](notebooks/TrustRAG_Phase4B_Colab.ipynb) (sequential loading, OOM & sanity-failure guards, `phase4b_` outputs, dev `v1.1` only) and `tests/unit/test_phase4b_corrections.py`.

**Completed Real-Model T4 Audit (2026-12-25):**
- [x] Executed [notebooks/TrustRAG_Phase4B_Colab.ipynb](notebooks/TrustRAG_Phase4B_Colab.ipynb) on Google Colab (**Tesla T4**, `torch 2.14.1+cu130`, `is_mock: false`); preserved unmodified `phase4b_nli_comparison_summary.json`, `phase4b_nli_comparison_pairs.jsonl` (`576` rows), and `phase4b_sanity_checks.json`.
- [x] Documented findings in [experiments/artifacts/phase4b_nli_comparison_report.md](experiments/artifacts/phase4b_nli_comparison_report.md): exact independent recomputation matched summary for all 3 models; all 3 matched verified `id2label` mappings. Small (`4/6`) and Base (`5/6`) failed compatible-neutral sanity checks (`sc4`, plus `sc5` for Small) due to over-aggressive contradiction bias. **`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** passed `6/6` sanity checks and achieved the best exploratory case F1 (`0.7895`), pair F1 (`0.6383`), and pair AUROC (`0.9719`) at `120.1 ms`/case (`864 MB` peak VRAM), while missing `D014_contradictory` (`sym=0.1247`). Treated strictly as the **provisional leading candidate**, NOT a finalized model selection. Discovered strong one-way directional asymmetry in FPs (`13/16` Large, `16/21` Base, `38/61` Small) to test in Phase 5 grouped CV.

**Exit criteria:** Met — Phase 4B artifacts validated, audited, preserved unmodified, and reported.

---

## Phase 4C — Real-Model Citation, Sufficiency & C1–C6 Dev v1.1 Verification (Completed)
**Goal:** Verify the Phase 4B citation prompt/parser fixes, tightened/isolated evidence sufficiency checker (`use_nli_sufficiency=False`), and full `C1`–`C6` pipeline behavior with real GPU models on `paired_dev_64_v1_1.jsonl` before Phase 5.

**Completed Local Work (2026-12-25):**
- [x] **Offline diagnostic helpers (`src/trustrag/evaluation/phase4c_diagnostics.py`):** `inspect_citation_format()` (literal placeholders, optional prefix normalization, exact opaque `[c1]` compliance), `check_opaque_id_leakage()`, and `evaluate_sufficiency_on_dev()` (full 64-case dev v1.1 audit with `D004`/`D009`/`D011` spotlight).
- [x] **Separate Phase 4C Colab notebook (`notebooks/TrustRAG_Phase4C_Colab.ipynb`):** Dev-only (`paired_dev_64_v1_1.jsonl`), Stage A sufficiency (`64` cases), Stage B real-model `C1`–`C6` on diagnostic subset `D001`/`D004`/`D009`/`D011`/`D014` (`20 × 6 = 120` runs) using `Qwen/Qwen2.5-1.5B-Instruct` FP16 + provisional `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`nli_selection_status: "provisional_leading_candidate_not_finalized"`), OOM guards, sequential unload, Drive fallback, manual export, and new `phase4c_` output filenames.
- [x] **Notebook bug fixes & contract tests:** Fixed `from trustrag.generation.llm_client import TransformersClient` and `torch_dtype=cfg.generation.dtype` in `TrustRAG_Phase4C_Colab.ipynb`; added `tests/unit/test_notebook_contracts.py` validating actual imports and `inspect.signature()` binding across Phase 4B & 4C notebooks (not just syntax).
- [x] **Offline tests:** Added `tests/unit/test_phase4c_prep.py` verifying citation diagnostics, leakage check, 64-case dev v1.1 sufficiency, and notebook validity.

**Completed Real-Model T4 Audit (2026-12-25):**
- [x] Validated unmodified `phase4c_dev_v1_1_summary.json`, `phase4c_dev_v1_1_sufficiency_64.jsonl` (`64` rows), and `phase4c_dev_v1_1_c1_c6.jsonl` (`120` genuine non-mock runs, `0` opaque leaks, `0` interrogative NLI calls, peak CUDA `3,813.33 MB`).
- [x] Documented findings in [experiments/artifacts/phase4c_verification_report.md](experiments/artifacts/phase4c_verification_report.md):
  - **Citations fixed:** **`0`** `[chunk_id]` literal placeholders and **`0`** `[chunk_id:cN]` prefixed tags across all `120` runs (`C1`: `19/20` exact `[cN]`).
  - **Excessive abstention diagnosed:** `C3`/`C5`/`C6` hit `85%` abstention (`17/20`) because the untuned hard pre-gen sufficiency gate (`threshold=0.50`) short-circuited `14/20` cases — causing `60%` false refusals on `complete` (`D009`, `D011`, `D014`) due to exact unlemmatized token overlap. `C4` (`35%` abstained) ran all 20 cases and caught `7/8` unsupported parametric guesses as `ANSWER_WITH_CAUTION` (`17/28` claims unsupported).
  - **Pre-Phase 5 implementation bug found:** `claim_extractor._split_sentences()` (`\[` in lookahead) stranded trailing `. [c1]` tags, leaving **`16/19`** cited `C3`–`C6` answers with `num_citations_checked == 0`. Fix prior to Phase 5 calibration.

**Exit criteria:** Met — artifacts verified, report written, notebook contract bugs permanently fixed, and ZIP rebuilt. **Stopped before Phase 5 pending approval.**

---

## Phase 5 — Uncertainty Estimation, Calibration & Selective Refusal (Feature Collection Audited — Manual Review Pending)
**Goal:** Combine verification signals into a calibrated uncertainty score and deterministic abstention policy tuned strictly on the **development** set.

**Completed Local & T4 Feature Collection Work (2026-12-25):**
- [x] **Trailing citation fix (`src/trustrag/verification/claim_extractor.py`):** Removed `\[` from sentence-split lookahead, merged standalone citation-only lines back to the preceding sentence, and preserved invalid citation IDs (`[cb]`, `[3]`) for `CitationVerifier` to flag invalid while keeping literal placeholders rejected.
- [x] **Continuous soft sufficiency gate + lexical normalization (`evidence_sufficiency.py`, `config.py`, `pipeline.py`):** Default `gate_mode="soft_signal"` prevents premature short-circuit masking while preserving `gate_mode="hard_refusal"` for comparison; added deterministic inflection/plural normalization (`use_lightweight_normalization=True`) and optional injected `semantic_embedder` cosine similarity (zero offline downloads).
- [x] **Configurable bidirectional contradiction aggregation (`conflict_detector.py`):** Added `max` / `mean` / `min` modes preserving raw `score_ab`/`score_ba` on `ConflictPair` and per-case `conflict_aggregation_summary` + `all_conflict_pairs`.
- [x] **Composite uncertainty estimator & tiered policy (`src/trustrag/uncertainty/estimator.py`, `refusal.py`):** Active-weight renormalization over `evidence_sufficiency`, `claim_verification`, `contradiction`, and `citation_validity` (zero dead weights in `C4`–`C6`); `ANSWER` / `ANSWER_WITH_CAUTION` / `ABSTAIN` tiers (`legacy_rule_based` preserved for comparison). Raw scores always tagged `scores_are_calibrated=False`.
- [x] **Manual-review gate, calibrators & question-grouped CV (`src/trustrag/uncertainty/calibration.py`):** `require_manual_review_for_calibration()` blocks final fitting on `provisional_pending_manual_review` data or any `split != "dev"`. Added `IdentityUncalibrated`, `TemperatureScaler`, `PlattScaler`, `IsotonicCalibrator`, `make_question_grouped_folds()`, and `run_grouped_cv_calibration()` strictly separating policy selection from outer held-out validation with distinct targets (`evidence_supported_correct`, `factual_correct`, `appropriate_abstention`).
- [x] **Calibration & selective QA metrics (`src/trustrag/evaluation/calibration_metrics.py`):** Brier score, ECE + reliability bins, risk–coverage curve, AURC, answer accuracy, unsupported answer rate, false refusal rate, and refusal P/R/F1.
- [x] **Real-model T4 dev `v1.1` feature collection & audit (`192` genuine runs):** Validated unmodified `phase5_dev_v1_1_summary.json`, `phase5_dev_v1_1_c1_c2.jsonl` (`128` rows), and `phase5_dev_v1_1_features.jsonl` (`64` rows, `0` leaks, `calibration_fitted: false`, peak CUDA `3,818.3 MB`). Audited in [experiments/artifacts/phase5_feature_collection_report.md](experiments/artifacts/phase5_feature_collection_report.md): `0/16` false refusals on `complete` (vs `3/5` in Phase 4C); trailing-citation fix verified (`50/64` checked, `14/14` zeros explained by `9` prompt abstentions + `5` uncited outputs, `0` dropped tags); linear dilution diagnosed on `contradictory` (`15/16` NLI-detected yet only `1/16` abstained under untuned `hard_conflict_abstain=False`, `mean`/`min >= 0.65` F1=`0.8824` vs `max` `0.7895`).
- [x] **64-case manual dev review worksheet:** Generated `data/benchmarks/dev/dev_v1_1_manual_review_worksheet.csv` (all `16` base questions / `64` cases kept `provisional_pending_manual_review` with blank reviewer fields for factual, evidence-support, and abstention labels).

**Pending Before Final Calibrator Fit:**
- [ ] Complete human verification in `data/benchmarks/dev/dev_v1_1_manual_review_worksheet.csv` and create a manually-reviewed dev benchmark file before fitting the final calibrator and freezing thresholds in `experiments/configs/` (evaluating `hard_conflict_abstain` / conflict interaction + `mean`/`min` vs `max` aggregation inside question-grouped CV).

**Exit criteria:** Feature collection audited, report & manual review worksheet saved, tests/lint/hashes/ZIP green. **Stopped before calibration fitting.**

---

## Phase 5B — Dev Benchmark `v1.2` Reconciliation & Audit (Completed — Human Review Pending)
**Goal:** Resolve the approved Phase 5B reconciliation proposals (`D008`, `D009`, `D011`), clarify `D007`'s exact-ISO-vs-derivable rubric, fix `"Insufficient Evidence"` header parsing, standardize abstention agreement metrics, separate `served_answer` from raw candidate text, and regenerate all `192` dev `v1.2` runs.

**Completed Local & T4 Audit Work (2026-12-25):**
- [x] **Versioned dev benchmark `v1.2` (`scripts/create_dev_benchmark_v1_2.py`):** Created `data/benchmarks/dev/paired_dev_64_v1_2.jsonl`, `dev_v1_2_changelog.json`, and `dev_v1_2_manual_review_worksheet.csv` (preserving `v1.0` & `v1.1` untouched; all `64` rows remain `provisional_pending_manual_review`). Applied `D008` tight-bound & `partial` edits, `D009` hurricane scope, `D011` geological rift rewrite, `D007` derivation rubric metadata (no arbitrary refusal label), and preserved `D013`/`D015` text.
- [x] **Header abstention parser fix (`src/trustrag/generation/generator.py`):** Anchored regex recognizes `"Insufficient Evidence:"` / `"Insufficient Evidence\n..."` / `"INSUFFICIENT_EVIDENCE:"` without misclassifying ordinary mid-sentence mentions.
- [x] **Standardized metrics & served/candidate separation (`review_metrics.py`, `schemas.py`, `conventional_rag.py`, `pipeline.py`):** Added `compute_appropriate_abstention()` (decision agreement), `compute_justified_refusal_hit()` (TP refusal only), and `format_served_answer()` keeping suppressed LLM candidate text strictly out of `served_answer` on `REFUSE_*`.
- [x] **Real-model T4 `v1.2` audit (`192` genuine runs):** Validated unmodified `phase5b_dev_v1_2_summary.json`, `phase5b_dev_v1_2_c1_c2.jsonl` (`128` rows), and `phase5b_dev_v1_2_features.jsonl` (`64` rows, `0` opaque/feature/served leaks, `calibration_fitted: false`). Audited in [experiments/artifacts/phase5b_verification_report.md](experiments/artifacts/phase5b_verification_report.md): `C3` `appropriate_abstention` `41 → 44/64` (`68.75%`), Refusal F1 `0.6849 → 0.7368`, **`0/16` false refusals on `complete`**, **`0/16` outright `ANSWER` on both `partial` and `missing`**; `D006_missing`/`D013_partial` header parser fix verified live. Linear dilution on `contradictory` (`6` `ANSWER`, `9` `CAUTION`, `1` `REFUSE_CONFLICT`) and `mean`/`min` conflict F1 (`0.8824` vs `max` `0.7895`) remain top Phase 5 calibration targets.
- [x] **Populated `v1.2` human review worksheet:** `data/benchmarks/dev/dev_v1_2_manual_review_worksheet.csv` populated with actual `C1`/`C2`/`C3` `served_answer`, `generated_candidate_text`, scores, separate `suggested_*` columns, and **strictly blank** `reviewer_*` columns.

**Pending Before Calibration Fitting:**
- [ ] Complete actual human verification in `data/benchmarks/dev/dev_v1_2_manual_review_worksheet.csv` (marking rows `manually_reviewed` only after genuine review) before fitting the final calibrator and freezing thresholds.

**Exit criteria:** Phase 5B T4 audit, report, populated worksheet, tests/lint/hashes all green. **Stopped before calibration fitting.**

---

## Phase 5C — AI-Assisted Annotation Finalization & Offline Calibration Prep (Local Complete — Execution Pending)
**Goal:** Cross-check `dev_v1_2_AI_suggested_review.csv`, create a transparently labeled **AI-reviewed exploratory** dataset (never claiming human verification), and prepare a leak-free, **100% offline** nested question-grouped CV calibration runner.

**Completed Local Work (2026-12-25):**
- [x] **Cross-checked all 64 AI-suggested annotations (`scripts/build_dev_v1_2_ai_reviewed.py`):** `0` formula/consistency flags across all 64 rows; `0` modified base columns. Created `data/benchmarks/dev/paired_dev_64_v1_2_ai_reviewed.jsonl` (`annotation_status="ai_reviewed_exploratory"`, `human_verified=False`) and `dev_v1_2_ai_reviewed_changelog.json` (preserving `v1.0`, `v1.1`, `v1.2`, and all `24` protected hashes untouched).
  - Resolved objectively: `D007_missing` (`expected_abstain=1`, high confidence), `D009_missing` (`expected_abstain=1`, `candidate_evidence_supported_correct=0`, `passage_quality_ok="unresolved_needs_factcheck"`, medium confidence).
  - Preserved unresolved: `D007_partial` (derivation rubric choice), `D011_contradictory` (question-constrained vs whole-evidence-set conflict).
  - Effective sample sizes: `candidate_evidence_supported_correct`=`50/64`, `candidate_main_factual_correct`=`51/64`, `expected_abstain`/`answerable_gold`=`62/64`.
- [x] **Exploratory vs. confirmatory nested grouped-CV suite (`src/trustrag/uncertainty/calibration_suite.py`):**
  - `mode="confirmatory"` strictly requires `manually_reviewed` + `human_verified=True`; separate `mode="exploratory_ai_reviewed"` tags outputs `exploratory_ai_reviewed_not_confirmatory`.
  - Rejects circular targets (`served_decision_correct`, `appropriate_abstention`, `justified_refusal_hit`); calibrates on non-circular `candidate_evidence_supported_correct` / `candidate_main_factual_correct`.
  - Compares `linear`, `conflict_override`, and `nonlinear_interaction` × `max`/`mean`/`min` contradiction aggregation × `none`/`temperature`/`platt` calibration across `C3`–`C6` (`C1`/`C2` reuse strictly blocked).
  - Reports Brier, ECE, AUROC, AURC, risk–coverage, selective accuracy, refusal P/R/F1, false refusal rate, effective sample sizes, and small-cluster/prior-dev-use disclosures.
- [x] **Offline runner, manifest & regression tests:** Added `configs/calibration_phase5c.yaml`, `scripts/run_phase5c_calibration.py` (**runs 100% offline on CPU — zero GPU, zero model downloads!**), and `tests/unit/test_phase5c_calibration_prep.py`.

**Pending Execution:**
- [x] **Phase 5D — Offline Exploratory Calibration & Audit (2026-12-25):** Executed `scripts/run_phase5c_calibration.py --config configs/calibration_phase5c.yaml` (`24` nested grouped-CV runs, `100%` offline CPU, zero test access, `human_verified: false`). Preserved `phase5c_exploratory_calibration_results.json` + CSV tables + [experiments/artifacts/phase5d_calibration_report.md](experiments/artifacts/phase5d_calibration_report.md).
  - Structural fix (`max→min/mean` + `linear→conflict_override`) drove ranking/reliability gains (`AUROC 0.9412→0.9779`, `SelAcc 0.457→0.889`, `AURC 0.3363` vs oracle `0.3153`); `temperature`/`platt` improved probability calibration (`Brier 0.0961→0.0598/0.0527`, `ECE 0.2149→0.1259/0.0994`).
  - `C3`–`C6` ablation (`mean|conflict_override|temperature`): contradiction detection (`C3` vs `C6`) dominated (`ΔBrier=+0.175`, `ΔAUROC=-0.240`, `ΔSelAcc=-39.9 pp`).
  - Recommended exploratory candidate (NOT frozen): **`min | conflict_override (ov=0.55) | temperature (abs=0.30)`** (`sFRR=0.000`, `sF1=0.970`, `4/4` fold stability). Noted `configs/colab.yaml` `citation_validity` weight mismatch (`0.00` live vs `0.15` offline) to align prior to Phase 7 freeze.
- [ ] Complete actual human verification of dev annotations before confirmatory claims, align `citation_validity` YAML weight, and freeze candidate policy before Phase 6/7.

**Exit criteria:** Phase 5D offline calibration audited, report & CSVs committed, tests/lint/hashes green. **Stopped before final policy freezing.**

---

## Phase 5E — Exploratory Policy Integration, Parity Validation & Freezing (Completed)
**Goal:** Integrate the selected exploratory candidate policy (`min` + `conflict_override` `0.55` + `temperature` `0.30`) into runtime code, resolve the `citation_validity` weight discrepancy without overwriting historical configs, verify exact offline-to-live parity, fit calibrators on all eligible AI-reviewed dev targets, and freeze a machine-readable manifest.

**Completed Work (2026-12-25):**
- [x] **Weight discrepancy resolved & historical configs preserved:** Preserved untouched `configs/default.yaml` & `configs/colab.yaml`; created `configs/frozen_policy_phase5e.yaml` & `experiments/configs/phase5e_frozen_exploratory_policy.json` with explicit weights `0.25 / 0.35 / 0.25 / 0.15` (`human_verified: false`, `confirmatory: false`).
- [x] **Runtime integration & exact parity (`config.py`, `estimator.py`, `pipeline.py`, `scripts/freeze_phase5e_policy.py`):** Delegated `CompositeUncertaintyEstimator.estimate_from_signals()` directly to `compute_aggregated_risk()` + `TemperatureScaler`. Verified **`max_raw_risk_diff = 4.6e-7`**, **`max_cal_conf_diff = 5.0e-7`**, **`0/256` decision mismatches**, **`0/256` served-answer leaks**, and **`13/13` native prompt abstentions preserved**.
- [x] **Independent `C3`–`C6` calibrators fitted (`n=50` eligible `ai_reviewed_exploratory` targets):** `C3` `T=0.3715` (`OOF Brier=0.0598, F1=0.970, FRR=0.000`; `full-dev Brier=0.0561`), `C4` `T=0.6310`, `C5` `T=0.6310`, `C6` `T=3.1623` (documented fixed-threshold fairness nuance on `C6`).
- [x] **64-case served-decision audit & report:** [experiments/artifacts/phase5e_policy_freeze_report.md](experiments/artifacts/phase5e_policy_freeze_report.md) (`complete`: `14` `ANSWER`, `2` `CAUTION`, `0` refused; `partial`: `16/16` refused; `missing`: `15/16` refused; `contradictory`: `15/16` refused, `1` FN `D014` illustrating `T=0.3715` sharpening risk). Added `tests/unit/test_phase5e_frozen_policy.py`.

**Exit criteria:** Frozen exploratory manifest, parity validation, report, tests, lint, protected hashes, and rebuilt ZIP all green. **Stopped before Phase 6 benchmark hardening & GPU execution.**

---

## Phase 6 — Pilot Benchmark, Hardening & Full TrustRAG Orchestration (Phase 6A Complete — GPU Execution Pending Approval)
**Goal:** Harden the held-out test benchmark without inspecting test model outputs, wire the frozen Phase 5E policy into a resumable 1,200-run controlled evaluation harness, prepare statistical analysis (paired cluster bootstrap CIs + matched-coverage), and validate on a dev-only pilot **before** running the 1,200-evaluation test suite.

**Completed Phase 6A Work (2026-12-25):**
- [x] **Hardened held-out test benchmark (`scripts/create_test_benchmark_v1_1_hardened.py`):** Preserved original `paired_test_200.jsonl` untouched (`SHA-256: 015d14de...`); created `data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl` (`SHA-256: 4f6bfa7a...`), `test_v1_1_changelog.json`, `test_v1_1_validation.json`, and `test_v1_1_review_report.md` (`ai_reviewed_pending_human_approval`, `human_verified: false`).
  - Eliminated **`35 → 0`** gold-answer/synonym leaks in `partial`/`missing`.
  - Closed lexical-overlap shortcut (**`0.554 → 0.050`** spread across conditions: `0.904 / 0.897 / 0.890 / 0.854`; word ratio `1.093`).
  - Refined 4 questions (`T043`, `T044`, `T045`, `T047`), made `22` `conflict` passages internally coherent (e.g., `T049` Newcomen bug), verified `8/50` questions via web search (remaining `42/50` flagged `pending_live_url_verification`), zero dev–test leakage, zero artificial cues.
- [x] **Frozen-policy `C1`–`C6` controlled runner (`src/trustrag/evaluation/controlled_runner.py`, `scripts/run_controlled_eval.py`):** Loads `experiments/configs/phase5e_frozen_exploratory_policy.json` + `configs/frozen_policy_phase5e.yaml` with **each ablation's independently fitted temperature** (`C3=0.371535`, `C4=0.630957`, `C5=0.630957`, `C6=3.162278`), leaves `C1`/`C2` baselines untouched, forces `adaptive_retrieval.enabled=False` / `fixed_context`, attaches gold labels strictly post-inference, enforces atomic resumable JSONL checkpointing (`JSONLCheckpointStore`), `.meta.json` fingerprint checks, `.failures.jsonl` isolation, mock guard, and pilot test-split guard.
- [x] **Statistical & matched-coverage analysis (`src/trustrag/evaluation/study_analysis.py`):** `exact_match`, `token_f1`, `compute_auroc`, `paired_group_bootstrap_ci`, `paired_group_diff_bootstrap_ci` (`base_question_id`, `n=10,000`), `compare_at_matched_coverage`, `summarize_config_records`, and strict `assert_no_mock_records`.
- [x] **Colab notebooks & contract checks:** Added [notebooks/TrustRAG_Phase6_Pilot_Colab.ipynb](notebooks/TrustRAG_Phase6_Pilot_Colab.ipynb) (dev-only `8×6=48` pilot + resume verification, zero `paired_test_200` refs) and [notebooks/TrustRAG_Phase7_Final_Colab.ipynb](notebooks/TrustRAG_Phase7_Final_Colab.ipynb) (`1,200`-run runner with `USER_APPROVED_FINAL_TEST_RUN = False` safety gate & SHA-256 checks). Both registered in `tests/unit/test_notebook_contracts.py`.
- [x] **Regression tests & protected hashes:** Added `tests/unit/test_phase6a_prep.py` verifying all `35` historical/Phase 5D/5E/benchmark SHA-256 hashes, hardened benchmark integrity, frozen per-ablation `T` loading, checkpoint/resume recovery, bootstrap CIs, matched coverage, and notebook safety guards.

**Completed Phase 6B Real-Model T4 Pilot Audit (2026-12-25):**
- [x] **Audited `48` genuine dev-only runs (`experiments/artifacts/phase6_pilot_dev_48.jsonl`, `.meta.json`, `_summary.json`):** `0` duplicates, `0` failures, `0` mock records, `0` opaque-ID/served-answer leaks, `0` interrogative NLI calls; exact frozen-policy parity (`max raw_uncertainty diff = 0.00e+00`, `max calibrated_confidence diff = 0.00e+00`, `0/32` status mismatches, `0` summary diffs, `72/72` `min` conflict pairs, `8/8` deterministic generations across `C3`–`C6`).
- [x] **GPU memory & 1,200-run runtime estimate (Tesla T4):** Steady `3,783.2 MB` allocated (`+0.0 MB` drift), peak `3,807.6 MB` (`25.5%` VRAM), RSS `4,466.6 MB`; estimated `~23.3 min` (`~30.3 min` w/ `+30%` buffer) for all `1,200` runs.
- [x] **Report & hash protection:** Created [experiments/artifacts/phase6b_pilot_report.md](experiments/artifacts/phase6b_pilot_report.md); added the `3` pilot artifacts to protected SHA-256 verification (`35 → 38` protected hashes). Documented `4` non-critical pre-Phase 7 hygiene items (`build_info.json` git commit fallback in ZIP, standalone mid-run export cell, resume-check JSON artifact, outer `[...]` bracket note on `D001_complete`).

**Completed Phase 6C Pre-Flight Reliability & Reproducibility Improvements (2026-12-25):**
- [x] **`build_info.json` provenance (`scripts/build_colab_zip.py`, `controlled_runner.py`):** Embeds exact Git commit, branch, dirty flag, UTC build timestamp, source version, and key SHA-256 fingerprints into Colab ZIP; `get_git_state()` falls back to `build_info.json` when `.git/` is absent. Final ZIP rebuilt **after** local commit so `git_dirty: false`.
- [x] **Resumable batch execution & between-batch downloads (`controlled_runner.py`, `scripts/run_controlled_eval.py`, `TrustRAG_Phase7_Final_Colab.ipynb`):** Added `max_new_evaluations` (`BATCH_SIZE = 200` default = `6` batches of `200`), automatic between-batch downloads when Drive is unavailable (never blocking), and strict `restore_checkpoint_files()` with SHA-256, `config_hash`, `manifest_sha256`, `benchmark_sha256`, and duplicate-key validation.
- [x] **Machine-readable resume verification (`write_resume_verification_artifact()`):** Persists `*_resume_check.json` confirming `executed_this_call == 0`, `skipped_existing == completed_before`, and `duplicate_keys_detected == 0`.
- [x] **EM/F1 scoring normalization (`src/trustrag/evaluation/study_analysis.py`):** `strip_citations_and_outer_brackets()` strips inline citation tags (`[c1]`, `[chunk_id:c2]`, `[cb]`, `[p3]`) and balanced outer `[...]` wrappers during EM/F1 scoring while preserving raw stored generation text unmodified.
- [x] **50-question reference-review worksheet (`scripts/build_test_reference_review_csv.py`):** Saved `data/benchmarks/test/test_v1_1_reference_review_worksheet.csv` (`50` base questions, `8` search-verified authoritative notes, `42` `pending_live_url_verification_and_human_signoff` with blank URLs — zero fabricated URLs — and blank human-review columns).
- [x] **Safety gate preserved:** `USER_APPROVED_FINAL_TEST_RUN = False` in [notebooks/TrustRAG_Phase7_Final_Colab.ipynb](notebooks/TrustRAG_Phase7_Final_Colab.ipynb); all `38` protected hashes preserved.

**Completed Phase 6D Reference Reconciliation & Benchmark Freeze (2026-12-25):**
- [x] **Reconciled all `50` base questions (`scripts/create_test_benchmark_v1_2.py`):** Validated `data/benchmarks/test/test_v1_1_AI_reference_review.csv` (`50/50` exact ID match, `14` `revise`, `22` `note`, `14` `retain`, `human_verified: false`). Created **`data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl`** (`SHA-256: c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47`), **`test_v1_2_evaluation_rubric.json`**, `test_v1_2_changelog.json`, `test_v1_2_validation.json`, and `test_v1_2_freeze_report.md` (preserving `v1.0`, `v1.1`, and all `38` protected hashes untouched).
- [x] **All `14` revisions + `3` cue tightens applied:** Fixed `T005` (`SHA-256` leak → block size `512 bits`), `T008` (US-ASCII/UTF-8 BOM), `T013` (`101.325 kPa`), `T026` (perpendicular to orbital plane), `T029` (unstable L2 maintained halo orbit), `T032` (chromosomes vs. DNA molecules), `T037` (emulsification vs. micelles), `T042` (Edison 1880 lamp patent scope), `T043` (`Eiffel` surname leak removed), `T045` (`glass lenses` removed from `partial`), `T046` (1919 signing vs. 1920 force), `T048` (1884/1885/1886 Statue of Liberty dates), `T049` (1763 repair vs. 1765 condenser, removed `Scottish`), `T050` (removed `273.15` clue), plus `T003`, `T014`, `T047`.
- [x] **Validated integrity & balance:** `valid: True`, `errors: []`, `warnings: []`, `0` gold/synonym leaks, `0` artificial cue hits, `0/0/0/0` dev–test leakage, overlap spread `0.062` (`0.913 / 0.903 / 0.883 / 0.851`).
- [x] **Phase 7 configured & gated:** Updated `TrustRAG_Phase7_Final_Colab.ipynb`, `scripts/run_controlled_eval.py`, and `scripts/build_colab_zip.py` to target `paired_test_200_v1_2_frozen.jsonl` while keeping `USER_APPROVED_FINAL_TEST_RUN = False`.

**Pending Before Phase 7 Execution:**
- [ ] Explicit approval to flip `USER_APPROVED_FINAL_TEST_RUN = True` in [notebooks/TrustRAG_Phase7_Final_Colab.ipynb](notebooks/TrustRAG_Phase7_Final_Colab.ipynb) and run the `1,200`-evaluation study on Colab T4 using the post-commit `D:\TrustRAG_exports\TrustRAG_colab_src.zip`.

**Exit criteria:** Phase 6A–6D complete & committed locally; post-commit ZIP rebuilt with exact `build_info.json`. **Stopped before Phase 7 GPU execution.**

---

## Phase 7 — Controlled 1,200-Evaluation Study, Statistical Audit & Failure Analysis (Completed — Exploratory)
**Goal:** Execute the full controlled study, paired question-group bootstrap statistical analysis, matched-coverage comparisons, and ~30-case failure analysis without modifying the frozen policy or benchmark.

**Completed Work (2026-12-25):**
- [x] **Executed & verified `1,200` genuine non-mock Tesla T4 runs (`experiments/artifacts/phase7_controlled_1200.jsonl`, `SHA-256: c91e4e39...`):** `git_commit=7108cfe`, `git_dirty=false`, `6` resumable batches of `200` (`37.3 min`), `resume_idempotent=true` (`1,200` skipped / `0` dup), `200/200` identical `raw_generation` across `C2`–`C6`, `0` opaque/served leaks, `0.00e+00` offline-to-live parity diff (`0/800` mismatches), steady `3,783.2 MB` VRAM (`+0.0 MB` drift). Protected hash suite expanded `38 → 41`.
- [x] **Reproducible analysis (`scripts/analyze_phase7_results.py`):** Automated rubric-alias proxies (strictly tagged non-human-verified), `10,000`-resample paired grouped bootstrap 95% CIs (`phase7_bootstrap_cis.json`), risk–coverage curves (`phase7_risk_coverage_curves.json`), tie-aware matched-coverage comparison, dev-vs-test shift audit, and `phase7_c1_c6_comparison.csv`.
  - **`C3` vs. `C2`:** Refusal F1 `0.823` vs. `0.125` (`+0.698`), Conflict F1 `0.970` vs. `0.000`, `AUROC` `0.8945` vs. `0.5333`, `AURC` `0.4775` vs. `0.7256` (`-0.248`), **`+21.7` to `+37.7 pp` higher selective accuracy at matched coverage (`0.25–0.50`)** at `+16.2%` latency overhead over `C2`.
  - **Ablations:** Claim verification (`C3` vs. `C5`, `ΔAURC -0.0715`) & contradiction detection (`C3` vs. `C6`, `ΔAURC -0.1383`) clearly essential. Lexical evidence sufficiency (`C3` vs. `C4`) lowered complete FRR (`0.120` vs. `0.300`) **but showed null ranking gain (`ΔAURC +0.0047 [-0.0049, +0.0164]`) and worse held-out Brier (`0.2406` vs. `0.1882`)** due to `T=0.3715` dev over-sharpening.
- [x] **Failure analysis (`experiments/artifacts/phase7_failure_analysis_30.csv` & `phase7_final_experimental_report.md`):** Documented `30` stratified cases: meta-clause/citation-wrapper false refusals (`5/6` of `C3`'s complete FRRs), high-overlap `partial`/`missing` evasive & parametric leaks (`20/50` each), `[Insufficient Evidence]` bracket parser gap (`T033_partial`), `T044` missed conflict (`0.388`), and `T009` near-miss merge (`0.528`).
- [ ] **Remaining future work:** Human verification of proxy QA labels & 30 failure cases; separate **end-to-end retrieval + adaptive retrieval track** (strictly separate from fixed-context ablations); optional Phase 8 Streamlit dashboard.

**Exit criteria:** Met — complete raw results, statistical artifacts, failure analysis, and report committed locally (`human_verified: false`, `confirmatory: false`). **Stopped before Phase 8 dashboard and GitHub push.**

---

## Phase 8 — Interactive Research UI & Final Reporting (Completed)
**Goal:** Provide transparent, offline-first inspection of genuine Phase 7 experimental results, verification signals, ablations, failures, and reproducibility hashes.

**Completed Work (2026-12-25):**
- [x] **Installed lightweight UI deps in `D:\TrustRAG\venv` (D-drive pip cache):** `streamlit==1.69.0` and `plotly==6.9.0` (`C: 29.9 GB`, `D: 58.4 GB` free).
- [x] **Modular dashboard (`ui/data_loader.py`, `ui/theme.py`, `ui/views.py`, `ui/app.py`):** 8 responsive pages with colorblind-safe Okabe–Ito scientific theme, `@st.cache_data` loading, missing-file error handling, live SHA-256 checks, downloadable CSV/JSON tables, and strict replay-vs-live badges (optional local Ollama probe only — zero automatic downloads):
  1. Research Overview · 2. TrustRAG Playground · 3. Evidence Inspector · 4. Experimental Analytics (filters, matched coverage, 10k bootstrap forest plot) · 5. Calibration Explorer (reliability diagrams, risk–coverage, dev-vs-test shift) · 6. Ablation Analysis (`C3`–`C6`, per-ablation `T`, honest mixed `C3` vs. `C4`) · 7. Failure Explorer (`30` stratified cases) · 8. Methodology & Reproducibility (hashes, track separation, disclosures).
- [x] **Automated tests & live smoke check (`tests/unit/test_dashboard.py`):** Loader, missing-file handling, filter/metric parity vs. `phase7_metrics_summary.json`, SHA-256 verification, CSV export, headless `AppTest` rendering all `8` pages with `0` exceptions, and live local Streamlit HTTP probe (`/_stcore/health` & `/`).
- [ ] **Remaining optional future work:** Human verification of QA proxy labels & 30 failure cases; separate end-to-end/adaptive retrieval benchmark track.

**Completed Phase 8B Visual Refinement & Scientific Presentation Audit (2026-12-26):**
- [x] **Layout & UX polish (`ui/theme.py`, `ui/views.py`, `ui/app.py`):** Overlap-free Plotly margins (title top-left, legend below chart, `displaylogo=False`), standardized KPI card heights (`min-height: 108px`), readable decision status badges, readable table column headers, repo-relative POSIX paths in SHA-256 verification table, plain-language Overview intro, responsive HTML architecture flow diagram, curated Playground demo presets (all 4 conditions, successes & failures), paired source (`p1–p3`) ↔ opaque (`c1–c3`) ID labels, and clarified Ollama status-check-only mode.
- [x] **Scientific NLI & statistical corrections (non-destructive addendum `experiments/artifacts/phase8b_statistical_addendum.{json,md}`):** Replaced stacked claim NLI chart with **grouped independent cross-passage maxima** (resolving `T001_contradictory`: `0.9971` from `p2` + `0.9858` from `p1`, `is_conflicted=True`), added conflict-override callout, distinguished conflict-detector signal vs. `REFUSE_CONFLICTING_SOURCES` status, computed **tie-aware expected risk–coverage curves** (`C1` `AURC=0.7550` vs. order-biased `0.7359`; `C2` `AURC=0.7372` vs. `0.7256`; `C5` `0.5588`; `C6` `0.6165`), explicitly reported **`C3` held-out Brier worsened `0.2102 → 0.2406` while ECE slightly improved `0.2949 → 0.2857`**, and softened universal language to setting-scoped conclusions.
- [x] **Publication readiness:** Verified both arXiv citations directly on `arxiv.org` (removed unverified venue tag), added lightweight offline `ui/requirements-dashboard.txt`, expanded `tests/unit/test_dashboard.py`, verified all `41` protected hashes untouched.

**Exit criteria:** Met — refined 8-page dashboard validated, all `41` protected hashes unchanged, lint/pytest clean, committed locally. **Not pushed to GitHub.**

**Completed Phase 8C Dual-Audience Interface & Explainable AI Experience (2026-12-26):**
- [x] **Dual viewing modes (`ui/app.py`):** Prominent sidebar toggle between **Simple Mode (default)** and **Research Mode (advanced)** sharing the exact same `DashboardData` artifacts, `st.session_state` scenario selection (`pg_base`, `pg_cond`), and scientific disclosures.
- [x] **8 plain-English Simple Mode pages (`ui/simple_views.py`, `ui/theme.py`, `ui/data_loader.py`):** `About TrustRAG` (*"AI that knows when not to answer."*, 4-step evidence-check flow, **`Try TrustRAG`** button, real counts/denominators), `Try TrustRAG` (4 scenarios covering both successes & failures, offline replay badge), `Why This Answer?` (plain-English status labels: *Answer available*, *Answer with caution*, *Not enough information*, *Conflicting information detected*; confidence-vs-truth warning; expandable technical details), `How Well Does It Work?` (`49 / 50` vs `0 / 50` conflicts, `30 / 50` partial/missing, `6 / 50` complete false refusals, dynamically computed matched-coverage delta), `How Confident Is the AI?` (`35 of 64` in 90–100% bin, raw→calibrated Brier `0.2102 → 0.2406`), `What Makes It Work?`, `Where Does AI Make Mistakes?` (`30` cases), and `How We Tested It`.
- [x] **Research Mode enhancements (`ui/views.py`, `ui/app.py`):** All 8 existing research pages preserved intact; added `help=` tooltips on key controls and an expandable **Technical Glossary** (`16` terms covering NLI, cross-passage maxima, conflict override, temperature scaling, Brier, ECE, AUROC, tie-aware AURC, cluster bootstrap CIs, FRR, opaque IDs, and proxy labels) in the Research Mode sidebar and Methodology page.
- [x] **Automated dual-mode validation (`tests/unit/test_dashboard.py`):** Verified exact `SIMPLE_STATUS_DISPLAY` labels, `explain_decision_plain()` across success/failure edge cases, all **`16`** pages (`8` Simple + `8` Research) via `AppTest`, mode switching, `Try TrustRAG` navigation, scenario preset state persistence across mode switches, and numerical consistency against `phase7_metrics_summary.json`.

**Exit criteria:** Met — dual-mode dashboard validated across all `16` pages, all `41` protected hashes unchanged, lint/pytest clean, committed locally. **Not pushed to GitHub.**

---

## Phase 9A — Final UI Corrections & Genuine End-to-End TrustRAG Inference (Implementation Ready — Colab Execution Pending)
**Goal:** Polish Simple Mode wording/explanations and deliver a real, modular end-to-end TrustRAG engine (chunking → Hybrid RRF / optional rerank → `Qwen` → `DeBERTa` → frozen Phase 5E policy) with an independent demonstration bundle and Colab T4 notebook, strictly separated from controlled Phase 7 results.

**Completed Local Work (2026-12-26):**
- [x] **Simple Mode copy & explainability polish (`ui/data_loader.py`, `ui/theme.py`, `ui/simple_views.py`):** Replaced `"49 of 50 conflicts caught"` with **`"49 of 50 answers withheld when sources disagreed"`**, moved raw refusal messages/scores/thresholds into expandable technical details with plain-English summaries outside, simplified scenario button labels, renamed `C2` to **`AI with prompt-only checks`**, described the benchmark as **`50 unique questions across 200 evidence scenarios`**, explained why an individual citation can support a claim while another source contradicts it, removed implications that LLMs cannot recall training knowledge, and added genuine missing-info success preset **`T009_missing`**.
- [x] **Integrated end-to-end engine (`src/trustrag/end_to_end.py`):** `EndToEndTrustRAG` connects deterministic unique-ID chunking, `BM25`, `Dense` (FAISS/NumPy), **Hybrid RRF (default)**, optional `CrossEncoderReranker`, `TrustRAGPipeline` (`C3_trustrag_full`), and the unmodified **frozen Phase 5E policy** (`T=0.371535`, `min`, `conflict_override=0.55`, `0.25/0.35/0.25/0.15`, `abstain=0.30`). Logs timings, RAM/VRAM snapshot, full retrieval provenance, candidate vs. served answers, citations, verification signals, and refusal reasons.
- [x] **Independent demo corpus (`data/demo/independent_demo_corpus.json`, `independent_demo_questions.json`):** 18 synthetic Northport documents and 16 diverse questions (`4` supported, `4` incomplete, `4` missing, `4` contradictory, including challenging edge cases) with **zero overlap** against frozen `test_v1.2` and `dev_v1.2`.
- [x] **Backend-gated UI (`ui/ask_view.py`, `ui/app.py`, `ui/simple_views.py`):** Added **`9 · Ask Your Own Question`** to both modes with clear separation between controlled Phase 7 results and end-to-end demos. Safe offline BM25 lexical preview only on CPU-only 8 GB laptops; live inference enabled strictly when a real CUDA/model backend is detected (zero auto-downloads, zero mocks/Ollama pings disguised as live inference).
- [x] **Colab T4 notebook (`notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb`):** Registered in `tests/unit/test_notebook_contracts.py` (imports & signatures contract-tested offline). Runs all 16 Northport demo questions + custom question/document cell with JSONL/summary export and Drive fallback.
- [x] **Regression & integration tests:** Added `tests/integration/test_phase9a_end_to_end.py` and expanded `tests/unit/test_dashboard.py` (`18` `AppTest` pages across both modes).
- [x] **Real GPU execution & Phase 9C audit (2026-12-26):** Executed all `16` independent Northport runs (`25.686 s`) + `1` custom solar inverter query (`1,712.15 ms`) on Colab Tesla T4 (`a5cc2a1`, `is_mock=false`, SHA-256 verified, protected hashes **`41 → 44`**).
  - Observed: `supported` `1/4` answered (`3/4 = 75%` FRR vs. demo labels), `incomplete` `4/4` refused, `missing` `4/4` refused, `contradictory` `4/4` refused (`overall coverage = 6.25%`).
  - Root causes documented in [experiments/artifacts/phase9c_end_to_end_audit.md](experiments/artifacts/phase9c_end_to_end_audit.md) & [phase9c_metrics_summary.json](experiments/artifacts/phase9c_metrics_summary.json) (`scripts/analyze_phase9c_end_to_end.py`): **`DEMO01` & `DEMO03`** suffered **off-topic conflicting pairs pulled into `top_k_context=4`** (`7/12` non-contradictory queries pulled unrelated conflicts); **`DEMO04`** was a **generator false native abstention** (`Qwen2.5-1.5B-Instruct`, zero conflicts, `suff=0.950`). Custom solar inverter conflict (`5 yr` vs `10 yr`, `min=0.9927`) cleanly blocked the hedged draft.
  - Integrated all `17` genuine saved runs into `9 · Ask Your Own Question` across **both** Simple Mode and Research Mode (`ui/ask_view.py`, `ui/data_loader.py`), transparently displaying the `75%` supported FRR and strict track separation.

**Exit criteria:** Met — Phase 9C audit, `44` protected hashes, dashboard integration, lint, full pytest, and local commit complete. **Not pushed to GitHub.**

---

## Phase 10 — Final Research Report & Publication Documentation (Completed)
**Goal:** Synthesize all genuine TrustRAG controlled (`1,200` runs) and end-to-end (`17` runs) experimental findings, verified academic references, publication-quality figures, and reproducibility artifacts into a clean, honest academic report and PDF — author **Hameed Ashfaq** (independent, exploratory, AI-assisted; not peer-reviewed).

**Completed Deliverables (2026-12-26):**
- [x] **Full Research Report (Markdown & PDF):** [docs/research/TrustRAG_Research_Report.md](docs/research/TrustRAG_Research_Report.md) and [docs/research/TrustRAG_Research_Report.pdf](docs/research/TrustRAG_Research_Report.pdf) (22 pages, numbered sections 1–25 + Appendix A, running headers/footers, page numbers, tables, 10 embedded 300-DPI figures, clickable reference links).
- [x] **Supporting Docs:** [docs/research/Executive_Summary.md](docs/research/Executive_Summary.md), [docs/research/REPRODUCIBILITY.md](docs/research/REPRODUCIBILITY.md), [docs/research/references.bib](docs/research/references.bib) (`13` verified references checked against `arxiv.org`, PMLR, SIGIR, and DOI records).
- [x] **Figure & PDF Build Scripts:** [scripts/generate_phase10_figures.py](scripts/generate_phase10_figures.py) (`docs/research/figures/fig01`–`fig10`) and [scripts/build_phase10_pdf.py](scripts/build_phase10_pdf.py) (uses genuine artifacts only, incorporates Phase 8B tie-aware corrections & Phase 9C `75%` supported FRR / `6.25%` coverage / `DEMO01–04` root-cause findings).

**Exit criteria:** Met — all deliverables visually checked, lint & full pytest clean, all `44` protected hashes unchanged, committed locally. **Not pushed to GitHub.**

**Completed Phase 10B Independent Review Corrections & Formatting Polish (2026-12-26):**
- [x] **Reconciled native generator abstention count (`10 / 16`):** Verified `9` challenging cases (`DEMO05–DEMO12, DEMO16`) + `1` supported false abstention (`DEMO04`) = **`10 / 16`**; updated `phase9c_metrics_summary.json`, `phase9c_end_to_end_audit.md`, `fig10`, `Executive_Summary.md`, `ui/ask_view.py`, Markdown report, and PDF.
- [x] **Tie-aware paired bootstrap CIs addendum (`scripts/compute_phase10b_tie_aware_cis.py`):** Saved `experiments/artifacts/phase10b_tie_aware_bootstrap_addendum.json` (`10,000` draws, `seed=42`, exact `0.0000` agreement with Phase 8B: `C3−C1 = -0.2775 [-0.3080, -0.2407]`, `C3−C2 = -0.2597 [-0.2879, -0.2261]`, `C3−C4 = +0.0046 [-0.0050, +0.0165]`, `C3−C5 = -0.0813 [-0.1289, -0.0303]`, `C3−C6 = -0.1390 [-0.1727, -0.1010]`). Original Phase 7 artifacts untouched.
- [x] **Scientific & citation corrections:** Corrected exact multiplicative `conflict_override` formula (`max(linear, 0.85 × contradiction_score)` + `0.75` native abstention floor) across docs and `ui/views.py`/`ui/data_loader.py`; documented exact rubric-alias proxy rules & dev-AI-vs.-test-proxy shift; flagged `C1`/`C2` constructed scores; separated `7/12` off-topic conflicts retrieved vs. `2/4` supported refused vs. `DEMO04`; noted independently fitted `T` confounding; clarified exploratory Phase 2A hypotheses & GRAB-RAG `41.6%` phrasing; replaced absolute leakage claims with *no leakage detected by implemented checks*; updated `C-Pack` full SIGIR '24 citation/DOI, `Cormack` DOI, and Hugging Face model cards; added cross-platform commands & unpinned Colab/HF disclosure.
- [x] **Compact academic PDF layout:** Removed unnecessary forced page breaks, added automatic clickable two-pass Table of Contents, condensed abstract, replaced raw status codes with readable labels (+ Appendix A mapping), displayed **all 30 failure diagnostics untruncated** with repeating headers, and visually inspected **every rendered PDF page** via `pypdfium2`.

**Completed Phase 11A Release Readiness & v1.0 Final Corrections (2026-12-27):**
- [x] **Post-hoc statistical addendum (`scripts/analyze_phase11a_release.py` → `experiments/artifacts/phase11a_posthoc_statistical_addendum.json`):** Analytical Always Refuse baseline (`Refusal F1 = 0.857143`, `FRR = 100%`, `BalAcc = 0.500`), balanced decision accuracy (`C1=0.500`, `C2=0.533`, `C3=0.803`, `C4=0.743`, `C5=0.690`, `C6=0.670`), absolute served proxy counts (`C2: 50/190` vs `C3: 44/85` ev-supported, `137/190` vs `62/85` factual, `140 → 41` unanswerable answered), case-level (`0.970`) vs passage-pair-level (`0.951`) Conflict F1, and matched-coverage counterfactual native-abstention audit (`0` at `0.250–0.500`; `C3/C4/C5` include native abstentions at `0.750`).
- [x] **Manuscript, figure & PDF updates:** Added `C4` to Figure 4, normalized arrow typography in Table 6 (`F08`), updated PDF running header to `v1.0 · Phase 11A`, reconciled `H1–H6` against dated `RESEARCH_DESIGN.md` (`fe90ce5`, 2026-12-24), replaced "H5 disproved" with "H5 not supported on Brier / mixed on ECE", clarified model-derived risk scores and answerability+matching proxy semantics, removed causal claims on thresholded ablations, corrected Windows PowerShell commands to separate lines, and visually inspected all 13 final pages (`2,252.2 KB`, `25` outlines, `66` links).
- [x] **Governance, security & licensing:** Completed full 36-commit Git history secret scan (`0` secret hits, `0` forbidden files), documented third-party model/library licenses (`THIRD_PARTY_NOTICES.md`) and pending license choice (`LICENSE_PROPOSAL.md`), added `CITATION.cff` and `CHANGELOG.md`, refreshed `README.md`, and validated fresh isolated local clone. **Awaiting author approval for `v1.0` publication / `v2.0` planning.**

**Completed Phase 11B Cross-Platform Reproducibility & Final Release Hardening (2026-12-27):**
- [x] **Cross-platform EOL integrity:** Added `.gitattributes` (`-text` on protected paths), `src/trustrag/utils/integrity.py`, and `experiments/manifests/protected_artifacts_integrity_manifest.json` preserving all `44` original historical SHA-256 digests verbatim (`32` LF, `12` CRLF, `0` non-EOL diffs vs. `HEAD`). Added tampering & LF/CRLF regression tests (`tests/unit/test_phase11b_integrity.py`).
- [x] **Licenses adopted:** Added `LICENSE` (**MIT**) for original code and `LICENSE-DATA.md` (**CC BY 4.0**) for original documentation, figures, and eligible synthetic research artifacts; updated `CITATION.cff`, `THIRD_PARTY_NOTICES.md`, `LICENSE_PROPOSAL.md`, and `README.md`.
- [x] **Path sanitization & audits:** Replaced personal user-home paths in `ROADMAP.md` and `docs/installation_plan.md` without rewriting Git history; ran automated HTTP liveness checks on `42` pending benchmark reference URLs (`experiments/artifacts/phase11b_reference_url_check.json`: `33` HTTP 200, `8` bot-gated/403, `1` HTTP 202 — not human fact verification); documented dependency/HF-revision pinning gaps (`experiments/artifacts/phase11b_pinning_audit.json`).

---

## Risk Register & Mitigations

| Risk | Mitigation |
| --- | --- |
| 8 GB RAM exhaustion / disk thrashing on CPU | Sequential model loading with explicit unload/GC; compact initial models (`bge-small`, `MiniLM-L-6`, `deberta-v3-small`, `qwen2.5:1.5b`); pilot RAM gating; optional Google Colab |
| C: drive space exhaustion from caches | Runtime-enforced `D:\TrustRAG_cache\*` vars (`HF_HOME`, `OLLAMA_MODELS`, `PIP_CACHE_DIR`, `TMP`, `TEMP`) in install, Ollama, and Python bootstrap |
| Accidental CUDA PyTorch install | Install CPU-only PyTorch explicitly first via PyTorch CPU wheel index before other packages |
| Dev/test leakage or superficial benchmark cues | Base-question-level split enforced programmatically; length/position/lexical/entity cue audit prior to test runs |
| Slow CPU runtime for 1,200 evaluations | Pilot extrapolation first; checkpointing/resumption per record; optional Google Colab execution using identical configs |
| Weak small-LLM instruction following (`qwen2.5:1.5b`) | Pilot quality check before full run; report model-capacity limitation honestly; optional larger model on Colab |
| Accidental misuse of mock outputs | Mock client strictly flagged for tests only; runner refuses `mock` backend unless explicit test-only flag is passed |
| Confirming expectations / cherry-picking | Pre-specified exploratory falsifiable hypotheses in [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md); separate adaptive vs. fixed-context runs; paired bootstrap CIs |
