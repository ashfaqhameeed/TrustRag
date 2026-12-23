# TrustRAG System Architecture

## 1. High-Level Pipeline

TrustRAG wraps evidence retrieval and generation with explicit verification, conflict detection, uncertainty estimation, adaptive retrieval, and calibrated refusal—while exposing a clean Conventional RAG baseline under the same interface for controlled experiments.

```mermaid
flowchart TD
    Q["User Query"] --> R["Hybrid Retrieval (Dense FAISS + Sparse BM25)"]
    R --> RR["Cross-Encoder Reranker"]
    RR --> CD["Inter-Source Conflict Detector (Pairwise NLI)"]
    CD --> G["Grounded Generator (Local LLM w/ Citations)"]
    G --> CE["Atomic Claim Extractor"]
    CE --> EV["Evidence Verifier (Claim-Chunk NLI)"]
    CE --> CV["Citation Verifier (ID & Entailment)"]
    RR --> UE["Composite Uncertainty Estimator"]
    CD --> UE
    EV --> UE
    CV --> UE
    G --> UE
    UE --> CAL["Confidence Calibration"]
    CAL --> AR{"Uncertainty > Threshold & Rounds Left?"}
    AR -- "Yes" --> REF_Q["Adaptive Retrieval / Query Reformulation"]
    REF_Q --> R
    AR -- "No" --> POL{"Refusal Policy"}
    POL -- "Sufficient & Consistent" --> ANS["Verified Answer + Citations + Uncertainty"]
    POL -- "Weak / Conflicting" --> REFUSE["Intelligent Refusal + Explanation"]
```

## 2. Conventional RAG Baseline Flow

For fair comparison, `src/trustrag/baselines/` implements a standard pipeline sharing the exact same corpus, chunks, embedding model, and generator:

```text
Query -> Dense Retrieval (top-k) -> LLM Generation -> Raw Answer
```

## 3. Core Module Responsibilities

| Package | Responsibility | Key Interfaces |
| --- | --- | --- |
| `document_processing/` | Load PDF/TXT/MD/DOCX/HTML, normalize text, chunk with source/page/offset metadata | `loaders.py`, `chunker.py` |
| `retrieval/` | Dense FAISS search, BM25 sparse search, RRF/weighted fusion, cross-encoder reranking, adaptive loop | `dense.py`, `sparse.py`, `hybrid.py`, `reranker.py`, `adaptive.py` |
| `generation/` | Local LLM adapters (Ollama / HF Transformers) and citation-constrained prompt construction | `llm_client.py`, `generator.py` |
| `verification/` | Atomic claim splitting, NLI claim-evidence entailment, inter-source contradiction detection, citation verification | `claim_extractor.py`, `evidence_verifier.py`, `conflict_detector.py`, `citation_verifier.py` |
| `uncertainty/` | Multi-signal uncertainty estimation, held-out calibration (ECE/temperature/Platt/isotonic), selective refusal policy | `estimator.py`, `calibration.py`, `refusal.py` |
| `baselines/` | Conventional RAG baseline for controlled evaluation | `__init__.py` (to expand in Phase 2) |
| `evaluation/` | Standard QA, retrieval, faithfulness, calibration, and selective QA metrics + experiment harness | `metrics.py`, `evaluator.py` |
| `utils/` | Logging, deterministic seeding, disk caching | `__init__.py` (to expand in Phase 2) |
| `ui/` | Streamlit side-by-side interactive demo | `app.py` |

## 4. Planned Data Contracts (`src/trustrag/schemas.py`)

Planned Pydantic models for clean separation across modules:

- `Document`: raw text, document ID, source path/URI, format, metadata
- `Chunk`: chunk ID, document ID, text, chunk index, page/section metadata
- `RetrievedChunk`: `Chunk`, retriever source (`dense`/`sparse`/`hybrid`), raw score, fused score, reranker score
- `Claim`: claim ID, text, source sentence index, cited chunk IDs
- `ClaimVerification`: `Claim`, best supporting chunk, entailment/neutral/contradiction probabilities, status (`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`), citation valid flag
- `ConflictPair`: chunk A ID, chunk B ID, contradiction score, short snippets
- `UncertaintyEstimate`: component scores (`retrieval`, `semantic`, `nli_verification`, `conflict`), raw composite score, calibrated confidence, risk attribution
- `TrustRAGResponse`: query, final status (`ANSWER`, `ANSWER_WITH_CAUTION`, `REFUSE_INSUFFICIENT_EVIDENCE`, `REFUSE_CONFLICTING_SOURCES`), answer or refusal explanation, citations, claim verifications, conflict pairs, uncertainty estimate, adaptive round trace, stage latencies

## 5. Design Principles

1. **Local-first & zero mandatory cost:** No proprietary LLM APIs or paid vector databases required.
2. **Independent verification:** Use a dedicated NLI encoder rather than relying solely on the generator to critique itself.
3. **Config-driven ablations:** Every defense mechanism (hybrid search, reranking, NLI check, conflict check, adaptive retrieval, refusal) can be toggled via YAML for clean ablation studies.
4. **Honest uncertainty:** Calibration parameters are fit on held-out validation splits and evaluated with proper scoring rules (`Brier`, `ECE`) and selective prediction curves (`AURC`).
