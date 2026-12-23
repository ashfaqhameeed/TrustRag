# TrustRAG Implementation Roadmap

Project: **TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation**

Active repository: `D:\TrustRAG` (legacy `C:\Users\mdabd\TrustRAG` is frozen and must not be modified).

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

## Phase 2A — Research Methodology & Hardware Configuration Upgrade (Current — Completed)
**Goal:** Align the repository with a rigorous, falsifiable, hardware-aware evaluation protocol *before* installing packages or writing pipeline code.

- [x] Define project title, primary research question, and falsifiable hypotheses (non-novelty framed)
- [x] Verify related work references (`arXiv:2608.22228`, `arXiv:2609.37469`) before citing
- [x] Author [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) covering paired stress testing (50 × 4 = 200 test cases), dev/test leakage prevention, 6 configurations (1,200 evaluations), separate adaptive retrieval track, metrics, paired bootstrap CIs, factual vs. evidence-supported correctness, limitations, and optional Colab execution
- [x] Update `README.md`, `docs/architecture.md`, `configs/default.yaml`, `.env.example`, `.gitignore`, `experiments/README.md`, and `ROADMAP.md`
- [x] Create hardware-aware CPU-only dependency installation plan ([docs/installation_plan.md](docs/installation_plan.md)) with runtime D-drive cache enforcement
- [x] Create pilot benchmark plan ([docs/pilot_plan.md](docs/pilot_plan.md)) to measure speed, RAM, cache usage, and quality before full execution
- [x] Create blank manual failure-analysis template for ~30 failed cases ([experiments/templates/](experiments/templates/))
- [x] Keep dependencies uninstalled, models/Ollama un-downloaded, permanent OS settings untouched, and zero fabricated results

**Exit criteria:** Reviewed and approved research design, hardware/cache plan, and Phase 2B implementation plan. **Approval required before starting Phase 2B.**

---

## Phase 2B — Environment Bootstrap, Cache Enforcement & Core Baseline (Pending Approval)
**Goal:** Install CPU-only dependencies safely with D-drive cache enforcement, stand up core schemas/config/utils, and build a tested Conventional RAG + Prompt-Based Abstention baseline.

**Detailed Implementation Plan:**
1. **Session-scoped cache enforcement:** Add `scripts/set_session_env.ps1` (process-scoped `HF_HOME`, `OLLAMA_MODELS`, `PIP_CACHE_DIR`, `TMP`, `TEMP`—no permanent OS edits) and `src/trustrag/utils/env.py` (loads `.env` and enforces/verifies cache env vars *before* any ML imports).
2. **Approved dependency installation:** Execute [docs/installation_plan.md](docs/installation_plan.md) step-by-step in `D:\TrustRAG\venv`:
   - Install **CPU-only PyTorch** first (`--index-url https://download.pytorch.org/whl/cpu`).
   - Install core, retrieval, NLP, testing, and HTTP/Ollama Python packages with `PIP_CACHE_DIR`, `TMP`, and `TEMP` directed to `D:\TrustRAG_cache`.
   - Record installed exact versions (`pip freeze`) in `experiments/artifacts/` (or lock reference).
   - Verify `torch.cuda.is_available() == False`, cache paths resolve to `D:\TrustRAG_cache\*`, and `faiss-cpu` imports cleanly on Python 3.12.
3. **Configuration, schemas, and utilities:**
   - `src/trustrag/config.py` (Pydantic config loading `configs/default.yaml` + `.env` overrides + ablation configuration presets for all 6 configs).
   - `src/trustrag/schemas.py` (`Document`, `Chunk`, `RetrievedChunk`, `BenchmarkExample`, `EvidenceCondition`, `Claim`, `ClaimVerification`, `ConflictPair`, `EvidenceSufficiencyResult`, `UncertaintyEstimate`, `TrustRAGResponse`, `ExperimentRecord`, `CheckpointState`).
   - `src/trustrag/utils/` (structured logging, deterministic seeding, hardware/RAM profiler helper, atomic JSONL checkpoint writer & resumer).
4. **Document processing:** `loaders.py` (TXT/MD/PDF/DOCX/HTML) and `chunker.py` (fixed/recursive chunking with deterministic IDs & metadata).
5. **Sequential local model wrapper & dense retrieval:**
   - Model lifecycle manager ensuring one heavy model occupies RAM at a time with explicit unload + `gc.collect()`.
   - `src/trustrag/retrieval/dense.py` (`BAAI/bge-small-en-v1.5` + `faiss-cpu` with index save/load and NumPy cosine fallback).
6. **Generation layer & baseline configs (Configs 1 & 2):**
   - `src/trustrag/generation/llm_client.py` (Ollama adapter targeting `qwen2.5:1.5b` + explicit test-only mock client gated against experimental runs).
   - `src/trustrag/generation/generator.py` (standard grounded prompt and explicit prompt-based abstention prompt).
   - `src/trustrag/baselines/` implementing **Config 1: Conventional RAG** and **Config 2: Prompt-Based Abstention RAG** over fixed supplied contexts and retrieved contexts.
7. **Unit tests (mock-based software verification only):** Tests for env/cache enforcement, config loading, checkpoint/resume round-trip, loaders/chunkers, dense index save/load, and Config 1 & 2 smoke paths.
8. **Optional local Ollama setup (only when separately approved):** Verify `ollama` binary and pull `qwen2.5:1.5b` with `OLLAMA_MODELS=D:\TrustRAG_cache\ollama_models`.

**Exit criteria:** Passing unit tests, verified CPU-only PyTorch and D-drive cache enforcement, reproducible checkpoint/resume test, and runnable Config 1 & Config 2 code (plus optional live Ollama smoke check).

---

## Phase 3 — Paired Benchmark Construction, Hybrid Retrieval & Reranking
**Goal:** Construct the leak-free dev and paired test benchmarks, and build sparse/hybrid/reranking retrieval for the separate adaptive/retrieval track.

**Tasks:**
1. Create **separate development set** (e.g., 15–20 base questions × 4 conditions = 60–80 cases) for threshold tuning and calibration, plus **50 base test questions × 4 conditions = 200 paired test cases** (`complete`, `partial`, `missing`, `contradictory`).
2. Enforce identical question wording across all 4 conditions, control superficial cues (passage count, length, lexical overlap, position, entity salience), and verify zero base-question overlap between dev and test sets.
3. Track lightweight benchmark annotations and manifests in Git under `data/benchmarks/`; exclude bulky source corpora.
4. Implement `src/trustrag/retrieval/sparse.py` (BM25), `hybrid.py` (RRF / weighted fusion), and `reranker.py` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), with sequential load/unload support.
5. Add retrieval metrics (`Recall@k`, `MRR`, `nDCG@k`).

**Exit criteria:** Audited, leak-free dev/test benchmark manifests with cue-control audit; tested hybrid + reranker modules.

---

## Phase 4 — Evidence Sufficiency, Claim Verification, Conflict & Citation Checks
**Goal:** Implement the modular verification components toggled across Configs 3–6.

**Tasks:**
1. Implement **pre-generation evidence sufficiency checker** (coverage of question aspects, explicit answer-span/support signal, NLI/cross-encoder sufficiency score—explicitly referencing RINSE concepts without claiming novelty).
2. Implement `claim_extractor.py` (deterministic sentence/clause splitting baseline + optional local decomposition).
3. Implement `evidence_verifier.py` (`cross-encoder/nli-deberta-v3-small`, batched CPU scoring for claim–chunk entailment/neutral/contradiction).
4. Implement `conflict_detector.py` (pairwise NLI contradiction scoring across supplied/retrieved passages with severity aggregation).
5. Implement `citation_verifier.py` (inline chunk ID existence check + claim-to-cited-chunk entailment check).
6. Add labeled unit-test fixtures covering supported, unsupported, mis-cited, partial, missing, and contradictory cases.

**Exit criteria:** Independently toggleable verification modules (`evidence_sufficiency`, `claim_verification`, `contradiction_detection`) with passing unit tests.

---

## Phase 5 — Uncertainty Estimation, Calibration & Selective Refusal
**Goal:** Combine verification signals into a calibrated uncertainty score and deterministic abstention policy tuned strictly on the **development** set.

**Tasks:**
1. Implement `src/trustrag/uncertainty/estimator.py` (modular signals aligned with active verification toggles so ablations remove signals cleanly rather than leaving dead weight).
2. Implement `src/trustrag/uncertainty/calibration.py` (temperature / Platt / isotonic scaling fit strictly on dev split; Brier score, ECE, reliability diagrams).
3. Implement `src/trustrag/uncertainty/refusal.py` (`ANSWER`, `ANSWER_WITH_CAUTION`, `REFUSE_INSUFFICIENT_EVIDENCE`, `REFUSE_CONFLICTING_SOURCES` with explicit signal attribution).
4. Freeze dev-tuned thresholds and weights in a versioned manifest under `experiments/configs/` before touching the test set.

**Exit criteria:** Calibrated uncertainty estimator and frozen refusal thresholds validated on dev split only.

---

## Phase 6 — Pilot Benchmark & Full TrustRAG Orchestration
**Goal:** Validate actual hardware feasibility, latency, RAM, and output quality on a dev-set pilot **before** running the 1,200-evaluation test suite.

**Tasks:**
1. Implement `src/trustrag/pipeline.py` supporting both **fixed-context ablation mode** (Configs 1–6, identical supplied evidence) and **adaptive retrieval mode** (`adaptive.py`, separate evaluation track).
2. Implement checkpointing & resumption per `(config_id, example_id)` with atomic JSONL writes.
3. Execute [docs/pilot_plan.md](docs/pilot_plan.md) on a **dev-set subset** (never test set): measure stage-by-stage latency, peak RAM, cache footprint, interrupt/resume correctness, and qualitative output quality.
4. Decide **Proceed locally** vs. **Adjust parameters/models** vs. **Run heavy batches on optional Google Colab**.

**Exit criteria:** Logged pilot report with measured CPU/RAM/latency numbers and explicit go/adjust decision before full test run.

---

## Phase 7 — Controlled 1,200-Evaluation Study, Separate Adaptive Track & Analysis
**Goal:** Execute the full controlled study, statistical analysis, and manual failure analysis.

**Tasks:**
1. Implement `src/trustrag/evaluation/metrics.py`:
   - Factual correctness vs. evidence-supported correctness (reported separately!)
   - Answer accuracy (EM, Token F1, rubric-verified label)
   - Unsupported claim rate & citation correctness
   - Refusal precision, recall, F1 (by condition)
   - Contradiction detection F1
   - Calibration: Brier score, ECE
   - Selective QA: Risk–coverage curve, AURC
   - Efficiency: median/p95 latency, peak RAM, stage breakdown
2. Implement **paired bootstrap CIs grouped by `base_question_id`** (e.g., 10,000 resamples).
3. Run the **1,200 fixed-context test evaluations** (50 base × 4 conditions × 6 configs) with checkpointing/resumption, recording configs, seeds, model IDs, git commit, hardware specs, and raw predictions.
4. Run the **separate adaptive retrieval experiment** (clearly separated table/section from fixed-context ablations).
5. Complete **manual failure analysis** on ~30 failed cases using [experiments/templates/failure_analysis_template.csv](experiments/templates/failure_analysis_template.csv).
6. Evaluate all falsifiable hypotheses objectively—report null, mixed, or unfavorable results transparently.

**Exit criteria:** Complete raw predictions, reproducible manifests, bootstrap CIs, plots, failure analysis, and documented limitations.

---

## Phase 8 — Interactive Research UI & Final Reporting
**Goal:** Provide transparent inspection of results and code hygiene.

**Tasks:**
1. Implement `ui/app.py` (Streamlit) displaying side-by-side outputs, evidence condition, claim verification badges, conflict alerts, uncertainty breakdown, and refusal rationale.
2. Polish final `README.md`, limitations, replication instructions, and optional Colab notebook.
3. Run `ruff` and `pytest` across repository.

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
| Confirming expectations / cherry-picking | Pre-registered falsifiable hypotheses in [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md); separate adaptive vs. fixed-context runs; paired bootstrap CIs |
