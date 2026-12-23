# TrustRAG: An Uncertainty-Aware Retrieval-Augmented Generation Framework for Reliable Question Answering

> **Status:** Phase 1 Complete (Architecture, Scaffolding, and Roadmap). Application implementation and dependency installation have not started yet.

TrustRAG is a modular, research-oriented, local-first Retrieval-Augmented Generation (RAG) framework designed to improve factual reliability and transparency in question answering. It extends conventional RAG with evidence verification, inter-source conflict detection, citation verification, calibrated uncertainty estimation, adaptive retrieval, and selective refusal when evidence is insufficient.

## Research Objectives

- **Hallucination detection and mitigation:** Decompose generated answers into atomic claims and verify each claim against retrieved evidence via Natural Language Inference (NLI).
- **Evidence-based answer verification:** Compute claim-level and answer-level entailment support ratios.
- **Uncertainty estimation:** Combine retrieval quality, generation consistency/semantic dispersion, NLI verification risk, and conflict severity into a calibrated uncertainty score.
- **Conflicting source detection:** Identify pairwise contradictions across retrieved passages before committing to a single claim.
- **Citation verification:** Validate that inline citations exist, map to valid chunks, and actually entail the statements citing them.
- **Adaptive retrieval:** Trigger bounded re-retrieval or query reformulation when initial evidence coverage is weak or uncertainty is high.
- **Intelligent refusal:** Abstain transparently with structured explanations when evidence is insufficient, unverifiable, or irreconcilably conflicting.
- **Controlled baseline comparison:** Evaluate TrustRAG side-by-side against a conventional dense RAG baseline under identical corpora, prompts, and local models.

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the full data-flow diagram, module contracts, and uncertainty/refusal design.

```text
TrustRAG/
├── configs/                 # Default YAML pipeline configuration
├── data/                    # Local corpora, processed chunks, benchmarks, indices (gitignored)
├── docs/                    # Architecture & research design notes
├── experiments/             # Reproducible ablation configs, scripts, and gitignored results
├── scripts/                 # Future CLI helper scripts (ingestion, index build)
├── src/trustrag/
│   ├── baselines/           # Conventional RAG baseline
│   ├── document_processing/ # Loaders and chunkers
│   ├── retrieval/           # Dense, sparse (BM25), hybrid, reranking, adaptive retrieval
│   ├── generation/          # Local LLM backends (Ollama / Transformers) & grounded prompting
│   ├── verification/        # Claim extraction, NLI verification, conflict & citation checks
│   ├── uncertainty/         # Composite uncertainty, calibration, and refusal policy
│   ├── evaluation/          # Metrics and benchmark comparison harness
│   ├── utils/               # Logging, seeding, caching helpers
│   ├── config.py
│   ├── schemas.py
│   └── pipeline.py
├── tests/                   # Unit and integration tests
├── ui/                      # Streamlit research interface
├── .env.example             # Local environment variable template (no secrets)
├── .gitignore
├── requirements.txt         # Open-source, local-first dependencies (not yet installed)
└── ROADMAP.md               # Detailed phased implementation plan
```

## Proposed Open-Source, Local-First Stack

All core tools are free, open-source, and run locally on Windows + Python 3.12 (no paid APIs required):

| Layer | Library / Tool | Purpose |
| --- | --- | --- |
| Core & Config | `pydantic`, `pyyaml`, `python-dotenv`, `numpy`, `scipy`, `pandas`, `scikit-learn` | Validation, config, metrics, calibration |
| Document Processing | `pypdf`, `python-docx`, `beautifulsoup4`, `lxml` | Multi-format ingestion and cleaning |
| Embeddings & Retrieval | `sentence-transformers`, `faiss-cpu`, `rank-bm25` | Dense vectors, local index, BM25 sparse retrieval |
| Reranking & NLI | `transformers`, `torch`, `accelerate` | Local cross-encoder reranking & DeBERTa NLI models |
| Local LLM Generation | `ollama`, `httpx` (optional HF `transformers`) | Local open-weights LLM inference (e.g., Llama 3.2 3B) |
| NLP / Splitting | `nltk` | Sentence segmentation & claim preprocessing |
| Visualization | `matplotlib`, `seaborn` | Reliability diagrams, risk-coverage & ablation plots |
| Research UI | `streamlit` | Interactive side-by-side RAG vs. TrustRAG demo |
| Quality & Testing | `pytest`, `ruff` | Unit/integration testing and linting |

Default candidate local Hugging Face models (configurable in `.env` and `configs/default.yaml`):
- **Embeddings:** `BAAI/bge-small-en-v1.5`
- **Reranker:** `BAAI/bge-reranker-base`
- **NLI Verifier / Conflict Detector:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- **Generator (via Ollama):** `llama3.2:3b` (or smaller local model such as `qwen2.5:1.5b` on CPU-constrained hardware)

## Environment Setup (Verified)

- OS: Windows
- Existing virtual environment: `venv\` (Python `3.12.6`, `pip 26.3.1`, isolated system site-packages)
- Git: `2.55.0.windows.5`

Activate the existing virtual environment in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Copy the environment template for local configuration:

```powershell
Copy-Item .env.example .env
```

> **Note on dependencies:** Dependencies in `requirements.txt` have **not** been installed yet. Review and approve before running:
> ```powershell
> .\venv\Scripts\pip.exe install -r requirements.txt
> ```

## Roadmap

See [ROADMAP.md](ROADMAP.md) for detailed milestones, deliverables, exit criteria, and ablation experiments from Phase 1 through Phase 8.

## Reproducibility & Research Integrity

- No API keys or secrets are stored in the repository.
- Experimental outputs are kept under `experiments/results/` (gitignored) with fixed seeds and versioned configs.
- No benchmark or experimental results are reported until actual evaluation runs are executed and logged.
