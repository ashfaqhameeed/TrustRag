# TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation

> **Status:** Phase 1 & Phase 2A Complete (Architecture, Scaffolding, Research Methodology, and Hardware Configuration). Dependencies are **not** installed, models are **not** downloaded, and no experimental results exist yet. Awaiting approval before Phase 2B.

TrustRAG is a modular, research-oriented, local-first framework for the **controlled empirical evaluation** of evidence verification, contradiction detection, and uncertainty-aware abstention in Retrieval-Augmented Generation (RAG).

**Important Framing:** TrustRAG does **not** claim that evidence verification, NLI checking, hybrid retrieval, reranking, contradiction detection, or abstention are novel inventions. Its contribution is a controlled, reproducible, paired stress-test evaluation under hardware-constrained local deployment, measuring reliability improvements alongside accuracy, coverage, and computational trade-offs—and remaining open to negative or mixed findings.

## Primary Research Question

> **Which verification mechanisms improve RAG reliability under different evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?**

## Related Research

- Setiawan, Y. A. (2026). *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.* arXiv:2608.22228 ([HTML](https://arxiv.org/html/2608.22228)) — AACL-IJCNLP 2026. Introduces GRAB-RAG (paired supportive, degraded, missing, and misleading contexts) and demonstrates that small frozen models (3.8B–8B) often abstain on missing evidence yet fail to abstain under misleading context, frequently echoing planted incorrect entities.
- Chen, S., Hua, P., & Xiao, Y. (2026). *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.* arXiv:2609.37469 ([PDF](https://arxiv.org/pdf/2609.37469)). Introduces RINSE, a local pre-generation evidence-sufficiency scoring approach combining question-aspect coverage, answer-span presence, and collective passage sufficiency checks.

See [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) for verified summaries, design alignment, differences, and non-novelty disclosures.

## Study Design Snapshot

- **Paired evidence stress testing:** **50 base test questions × 4 evidence conditions** (`complete`, `partial`, `missing`, `contradictory`) = **200 paired test cases**, preserving question wording and controlling superficial cues across conditions.
- **Leakage prevention:** A separate **development set** is used for threshold tuning and confidence calibration, split strictly at the **base-question level**.
- **Six experimental configurations (1,200 fixed-context test evaluations):**
  1. Conventional RAG
  2. Prompt-based abstention RAG
  3. Full TrustRAG
  4. TrustRAG without evidence sufficiency checking
  5. TrustRAG without claim verification
  6. TrustRAG without contradiction detection
- **Separate adaptive retrieval track:** Evaluated independently from fixed-context ablations so evidence-manipulation effects and retrieval effects are not confounded.
- **Rigorous evaluation:** Distinguishes **factual correctness** from **evidence-supported correctness**; reports answer accuracy, unsupported claim rate, refusal precision/recall, citation correctness, contradiction detection F1, Brier score, ECE, risk–coverage curves, AURC, latency, paired bootstrap CIs grouped by base question, and manual failure analysis (~30 failed cases).
- **Falsifiable hypotheses:** Explicitly specifies outcomes that would disprove benefits of each verification mechanism.

Full protocol: [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md).

## Repository Layout

```text
TrustRAG/
├── configs/
│   └── default.yaml                 # Hardware-aware defaults & ablation toggles (untuned)
├── data/
│   ├── raw/                         # Large source corpora (gitignored)
│   ├── processed/                   # Processed corpora/chunks (gitignored)
│   ├── indices/                     # FAISS / BM25 binary indices (gitignored)
│   └── benchmarks/                  # Lightweight dev/test annotations tracked; large blobs ignored
├── docs/
│   ├── architecture.md              # Pipeline, 6-config toggle design, memory & cache design
│   ├── installation_plan.md         # CPU-only, cache-enforced dependency install plan
│   └── pilot_plan.md                # Pre-benchmark pilot speed/RAM/quality plan
├── experiments/
│   ├── configs/                     # Versioned YAML run manifests (tracked)
│   ├── scripts/                     # Evaluation & ablation runners (tracked; Phase 7)
│   ├── templates/                   # Manual failure-analysis template (~30 cases, tracked)
│   ├── artifacts/                   # Lightweight reproducible run metadata/summaries (tracked)
│   └── results/                     # Checkpoints, bulky logs, scratch plots (gitignored)
├── scripts/                         # CLI & session-env helpers (Phase 2B+)
├── src/trustrag/                    # Modular Python package (scaffolding)
├── tests/                           # Unit & integration tests (mock LLM allowed here only)
├── ui/                              # Streamlit research demo (Phase 8)
├── .env.example                     # D-drive cache & model template (no secrets)
├── .gitignore                       # Tracks annotations/code/artifacts; excludes weights/caches
├── RESEARCH_DESIGN.md               # Full methodology, hypotheses, metrics & limitations
├── requirements.txt                 # Open-source dependencies (not yet installed)
└── ROADMAP.md                       # Phased plan (Phase 1, 2A complete; Phase 2B pending approval)
```

## Hardware & Development Configuration

Sole active repository: **`D:\TrustRAG`** (do **not** modify the legacy `C:\Users\mdabd\TrustRAG` directory).

| Setting | Value |
| --- | --- |
| Project Directory | `D:\TrustRAG` |
| Virtual Environment | `D:\TrustRAG\venv` (Python `3.12.6`) |
| Processor | Intel Core i5-1235U |
| System RAM | 8 GB |
| GPU / CUDA | Intel UHD integrated graphics / **CUDA unavailable** (CPU-only PyTorch) |
| Hugging Face Cache | `D:\TrustRAG_cache\huggingface` (`HF_HOME`) |
| Ollama Models | `D:\TrustRAG_cache\ollama_models` (`OLLAMA_MODELS`) |
| pip Cache | `D:\TrustRAG_cache\pip` (`PIP_CACHE_DIR`) |
| Temporary Files | `D:\TrustRAG_cache\tmp` (`TMP`, `TEMP`) |

Cache variables must be **applied at runtime** (process-scoped during installation, Ollama startup, and Python execution prior to ML imports)—not merely documented in `.env.example`. See [docs/installation_plan.md](docs/installation_plan.md) and [docs/architecture.md](docs/architecture.md).

## Initial Model Selection (Hardware-Aware, Subject to Pilot)

| Role | Initial Model | Notes |
| --- | --- | --- |
| Embeddings | `BAAI/bge-small-en-v1.5` | Compact local embedding model |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Lightweight CPU cross-encoder |
| NLI Verifier / Conflict Detector | `cross-encoder/nli-deberta-v3-small` | Compact NLI encoder for sequential CPU use |
| Generator (via Ollama) | `qwen2.5:1.5b` | Fits 8 GB RAM alongside OS & sequential models |

Models are loaded **sequentially** (unloaded between stages) to stay within 8 GB RAM. Experiment runners will support **checkpointing and resumption**. Optional **Google Colab** execution is documented for heavier runs (e.g., sensitivity studies or larger generators).

## Planning & Design Documents

- [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) — Research questions, verified related work, hypotheses, benchmark design, metrics, statistics, limitations
- [docs/architecture.md](docs/architecture.md) — System flows for all 6 configurations, adaptive track, sequential loading, cache enforcement
- [docs/installation_plan.md](docs/installation_plan.md) — Staged CPU-only PyTorch & dependency installation plan (not yet executed)
- [docs/pilot_plan.md](docs/pilot_plan.md) — Pilot benchmark plan for speed, memory, cache size, and quality before full 1,200-run study
- [ROADMAP.md](ROADMAP.md) — Phased implementation plan including Phase 2B approval gate
- [experiments/templates/failure_analysis_template.csv](experiments/templates/failure_analysis_template.csv) — Blank template for manual analysis of ~30 failed cases

## Environment Notes

- Copy `.env.example` to `.env` for local overrides (`.env` is gitignored).
- **Do not run `pip install -r requirements.txt` directly** before reading [docs/installation_plan.md](docs/installation_plan.md), because plain `torch` may install CUDA packages on some configurations.
- **No dependencies, models, or Ollama have been installed yet**, and no permanent system settings have been modified.

## Reproducibility & Research Integrity

- Mock generation is restricted strictly to **software unit/integration testing** and must **never** be represented as experimental findings.
- No API keys, credentials, virtual environments, large datasets, caches, or model weights are tracked in Git.
- Lightweight benchmark annotations, evaluation scripts, failure-analysis templates, and reproducible experiment metadata/manifests are tracked in Git.
- No benchmark metrics or experimental findings are reported until real runs complete and are logged.
