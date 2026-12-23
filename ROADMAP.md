# TrustRAG Implementation Roadmap

This roadmap organizes development into 8 incremental phases with explicit deliverables, evaluation checkpoints, and exit criteria. Each phase keeps the system runnable, testable, and comparable against the conventional RAG baseline.

---

## Phase 1 — Project Foundation & Architecture (Current — Completed)
**Goal:** Establish a reproducible, modular repository without premature implementation.

- [x] Verify working directory (`D:\TrustRAG`, relocated from `C:\Users\mdabd\TrustRAG`), fresh `venv` (Python 3.12.6), and Git installation
- [x] Create modular folder hierarchy for all research components
- [x] Initialize local Git repository
- [x] Author `.gitignore`, `.env.example`, `requirements.txt`, `configs/default.yaml`
- [x] Author `README.md`, `docs/architecture.md`, `experiments/README.md`, and `ROADMAP.md`
- [x] Propose free, open-source, local-first stack

**Exit criteria:** Clean repository structure, approved dependency list ready for Phase 2.

---

## Phase 2 — Environment Bootstrap & Conventional RAG Baseline
**Goal:** Stand up core schemas, document ingestion, local vector retrieval, local LLM generation, and a clean conventional RAG baseline.

**Tasks:**
1. Obtain approval and install core dependencies from `requirements.txt` into `venv`.
2. Verify local LLM execution (Ollama server + lightweight open-weights model, or HF Transformers fallback) and document hardware specs (CPU/RAM/GPU).
3. Implement `src/trustrag/config.py` (Pydantic config + `.env` overrides) and `src/trustrag/schemas.py` (`Document`, `Chunk`, `RetrievedChunk`, `Claim`, `VerificationResult`, `UncertaintyEstimate`, `TrustRAGResponse`).
4. Implement `src/trustrag/utils/` (structured logging, deterministic seed helper, lightweight JSON/disk cache).
5. Implement `src/trustrag/document_processing/` (`loaders.py` for PDF/TXT/MD/DOCX/HTML; `chunker.py` with fixed & recursive chunkers and rich metadata).
6. Implement `src/trustrag/retrieval/dense.py` using `sentence-transformers` + `faiss-cpu` with index save/load.
7. Implement `src/trustrag/generation/llm_client.py` (Ollama adapter + mocked client for tests) and `generator.py` (grounded prompting with chunk IDs).
8. Implement `src/trustrag/baselines/` (simple retrieve-then-generate conventional RAG baseline).
9. Add unit tests for loaders, chunkers, dense index round-trip, and baseline pipeline.

**Exit criteria:** Reproducible end-to-end Conventional RAG run over a small sample corpus with saved config/seed and passing unit tests.

---

## Phase 3 — Hybrid Retrieval & Reranking
**Goal:** Improve evidence recall and precision before adding verification.

**Tasks:**
1. Implement `src/trustrag/retrieval/sparse.py` (`rank-bm25` lexical retriever with index persistence).
2. Implement `src/trustrag/retrieval/hybrid.py` (Reciprocal Rank Fusion and configurable weighted score fusion).
3. Implement `src/trustrag/retrieval/reranker.py` (local cross-encoder reranking with `BAAI/bge-reranker-base` or lighter alternative).
4. Add semantic chunking option to `chunker.py` if ablation warrants it.
5. Add retrieval evaluation metrics (`Recall@k`, `MRR`, `nDCG@k`) to compare Dense vs. Sparse vs. Hybrid vs. Hybrid+Reranker.

**Exit criteria:** Retrieval ablation table logged in `experiments/results/` showing reproducible comparisons.

---

## Phase 4 — Evidence Verification, Conflict Detection & Citation Verification
**Goal:** Detect hallucinations, unsupported statements, broken citations, and contradictory evidence.

**Tasks:**
1. Implement `src/trustrag/verification/claim_extractor.py` (sentence/atomic claim decomposition with heuristic fallback and optional local LLM decomposition).
2. Implement `src/trustrag/verification/evidence_verifier.py` (batched NLI entailment/neutral/contradiction scoring per `(claim, chunk)` pair using local DeBERTa NLI model).
3. Implement `src/trustrag/verification/conflict_detector.py` (pairwise NLI contradiction matrix over top-k retrieved chunks with severity aggregation and conflicting snippet pairs).
4. Implement `src/trustrag/verification/citation_verifier.py` (parse inline `[doc_id]`/`[chunk_id]` tags, check existence/mapping, and verify entailment of cited claims by cited chunks).
5. Build a small, labeled unit-test fixture set covering supported, unsupported, hallucinated, mis-cited, and mutually contradicting passages.

**Exit criteria:** Claim-level verification reports, conflict alerts, and citation precision/recall working end-to-end with unit tests.

---

## Phase 5 — Uncertainty Estimation, Calibration & Intelligent Refusal
**Goal:** Quantify reliability rigorously and refuse to answer when evidence is inadequate or unreliable.

**Tasks:**
1. Implement `src/trustrag/uncertainty/estimator.py`:
   - Retrieval uncertainty (normalized similarity gap, top-k score variance/entropy, low coverage penalty)
   - Semantic/generation uncertainty (optional multi-sample self-consistency / embedding dispersion)
   - Verification uncertainty (fraction of unsupported/contradicted claims, minimum entailment margin)
   - Conflict uncertainty (aggregated inter-source contradiction score)
   - Configurable composite uncertainty score + per-signal attribution
2. Implement `src/trustrag/uncertainty/calibration.py`:
   - Held-out calibration fitting (temperature scaling, Platt scaling, isotonic regression)
   - Expected Calibration Error (ECE), Brier score, reliability diagram export
3. Implement `src/trustrag/uncertainty/refusal.py`:
   - Thresholded abstention policy (`ANSWER`, `ANSWER_WITH_CAUTION`, `REFUSE_INSUFFICIENT_EVIDENCE`, `REFUSE_CONFLICTING_SOURCES`)
   - Human-readable refusal explanations citing the exact triggering signals.

**Exit criteria:** Calibrated uncertainty estimator and deterministic refusal policy validated on synthetic/held-out QA splits (including unanswerable and conflicting queries).

---

## Phase 6 — Adaptive Retrieval & Full TrustRAG Orchestration
**Goal:** Close the loop so uncertainty triggers targeted retrieval before refusing or answering.

**Tasks:**
1. Implement `src/trustrag/retrieval/adaptive.py`:
   - Uncertainty-triggered retrieval loop bounded by `max_rounds`
   - Strategies: expand `top_k`, switch/reweight sparse vs. dense, query reformulation/decomposition via local LLM
   - Track per-round uncertainty trajectory and latency cost
2. Implement `src/trustrag/pipeline.py` integrating ingestion/retrieval → adaptive loop → generation → verification → conflict & citation checks → uncertainty → refusal/response.
3. Add latency/token/model-call telemetry per stage so accuracy–cost trade-offs are measurable.
4. Write end-to-end integration tests using mocked LLM/NLI components and a smoke test with real local models.

**Exit criteria:** Complete `TrustRAGPipeline` returning structured, inspectable `TrustRAGResponse` objects.

---

## Phase 7 — Benchmarking, Ablations & Comparative Evaluation
**Goal:** Rigorously compare TrustRAG against Conventional RAG using public, free benchmark datasets and controlled ablations.

**Candidate Public Benchmarks (free, local-downloadable):**
- **Answerable multi-hop / factoid QA:** HotpotQA (distractor dev subset), Natural Questions (subset), or SQuAD v2 (contains unanswerable questions!)
- **Faithfulness / hallucination detection:** HaluEval (QA subset) or FEVER-style verification subset
- **Conflicting sources:** Curated synthetic/modified contradiction test set derived from public QA passages (clearly documented as synthetic)

**Tasks:**
1. Implement `src/trustrag/evaluation/metrics.py`:
   - Answer quality: Exact Match, Token F1
   - Retrieval: Recall@k, MRR, nDCG@k
   - Faithfulness & grounding: Supported-claim ratio, Citation Precision/Recall
   - Conflict detection: Precision, Recall, F1
   - Uncertainty & hallucination detection: AUROC, AUPRC, ECE, Brier score
   - Selective QA & refusal: Risk-Coverage curve, AURC, Refusal Precision/Recall/F1
   - Efficiency: Median/p95 latency per query, adaptive rounds triggered
2. Implement `src/trustrag/evaluation/evaluator.py` and `experiments/scripts/` runners saving JSON/CSV outputs + plots.
3. Execute controlled ablations (keeping corpus, seed, and LLM fixed):
   - A0: Conventional Dense RAG baseline
   - A1: + Hybrid retrieval & reranking
   - A2: + Claim/NLI verification & citation checks
   - A3: + Conflict detection
   - A4: + Calibrated uncertainty & selective refusal
   - A5: + Adaptive retrieval (full TrustRAG)
4. Generate plots (reliability diagrams, risk-coverage curves, ablation bar charts) strictly from logged runs.

**Exit criteria:** Reproducible experiment logs, summary tables, error analysis, and failure-mode documentation.

---

## Phase 8 — Interactive Research UI & Documentation Polish
**Goal:** Build a transparent research demo and prepare final reporting assets.

**Tasks:**
1. Implement `ui/app.py` (Streamlit):
   - Local document upload & index build panel
   - Side-by-side Conventional RAG vs. TrustRAG view
   - Highlighted inline citations with linked source snippets
   - Claim-level verification badges (`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`)
   - Inter-source conflict alert panel
   - Uncertainty signal breakdown chart + refusal reason display
   - Adaptive retrieval round trace
2. Document setup, CLI usage, reproduction commands, and known limitations in `README.md`.
3. Run final code quality checks (`ruff`, `pytest`).

---

## Risk Register & Mitigations

| Risk | Mitigation |
| --- | --- |
| Windows CPU-only / limited VRAM slows NLI or LLM | Use compact quantized Ollama models (`1.5B–3B`), small embedding models (`bge-small`), batched NLI inference, and disk caching |
| `faiss-cpu` / `torch` wheel conflicts on Python 3.12 | Pin compatible ranges, verify in `venv` step-by-step during Phase 2, keep `chromadb` / NumPy cosine fallback option |
| LLM-judge evaluation requires expensive APIs | Rely on local NLI cross-encoders + deterministic metrics (`EM`, `F1`, `AUROC`, `ECE`, `AURC`) rather than paid judges |
| Uncalibrated heuristic weights misclassify refusal | Fit calibration strictly on a held-out validation split before reporting test-set AURC/ECE |
| Circularity in using the same model to generate and verify | Separate generation (causal LLM via Ollama) from verification (independent DeBERTa NLI encoder) |
