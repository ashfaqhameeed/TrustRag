# TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation

> **Status:** Phase 1–10B complete. Reviewed, publication-quality research report ([docs/research/TrustRAG_Research_Report.pdf](docs/research/TrustRAG_Research_Report.pdf) & [.md](docs/research/TrustRAG_Research_Report.md)), executive summary ([docs/research/Executive_Summary.md](docs/research/Executive_Summary.md)), reproducibility guide ([docs/research/REPRODUCIBILITY.md](docs/research/REPRODUCIBILITY.md)), verified BibTeX (`16` entries incl. model cards & DOIs: [docs/research/references.bib](docs/research/references.bib)), tie-aware bootstrap addendum ([phase10b_tie_aware_bootstrap_addendum.json](experiments/artifacts/phase10b_tie_aware_bootstrap_addendum.json)), and `10` publication-quality figures (`docs/research/figures/`) built from the genuine **`1,200`** Phase 7 Tesla T4 runs and **`17`** Phase 9A end-to-end runs (`10/16` native generator abstentions reconciled). All **`44`** protected SHA-256 hashes preserved; independent exploratory AI-assisted research (`human_verified: false`, `confirmatory: false`, not peer-reviewed).

### Launch the Dual-Mode Dashboard (Offline · No GPU or API Keys Required)

```powershell
cd D:\TrustRAG
# Lightweight dashboard-only install (optional if venv already exists; zero model downloads):
pip install -r ui\requirements-dashboard.txt
D:\TrustRAG\venv\Scripts\streamlit.exe run ui\app.py
```

Default local URL: `http://localhost:8501` — opens in **Simple Mode** (*"AI that knows when not to answer."*) with a prominent sidebar switch to **Research Mode**. Both modes share the exact same underlying artifacts, saved-example replay, scenario selection, Plotly visualizations, CSV/JSON downloads, and live SHA-256 verification.

TrustRAG is a modular, research-oriented, local-first framework for the **controlled empirical evaluation** of evidence verification, contradiction detection, and uncertainty-aware abstention in Retrieval-Augmented Generation (RAG).

**Important Framing:** TrustRAG does **not** claim that evidence verification, NLI checking, hybrid retrieval, reranking, contradiction detection, or abstention are novel inventions. Its contribution is a controlled, reproducible, paired stress-test evaluation under hardware-constrained local deployment, measuring reliability improvements alongside accuracy, coverage, and computational trade-offs—and remaining open to negative or mixed findings.

## Primary Research Question

> **Which verification mechanisms improve RAG reliability under different evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?**

## Related Research

- Setiawan, Yohanes Andre. *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.* `arXiv:2608.22228` ([ABS](https://arxiv.org/abs/2608.22228), `cs.IR`). Introduces GRAB-RAG (paired supportive, degraded, missing, and misleading contexts) and shows that small frozen models (3.8B–8B) often abstain on missing evidence yet answer 41.6% of misleading questions (with 63% echoing the planted wrong entity).
- Chen, Suting, Hua, Peichun, & Xiao, Yunming. *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.* `arXiv:2609.37469` ([ABS](https://arxiv.org/abs/2609.37469)). Introduces RINSE, a local pre-generation evidence-sufficiency scoring approach combining question-aspect coverage, answer-span presence, and collective passage sufficiency checks.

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
│   ├── default.yaml                 # Local Windows CPU-only defaults (untuned)
│   └── colab.yaml                   # Google Colab T4 FP16 defaults (identical study matrix)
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
├── notebooks/
│   ├── TrustRAG_Colab.ipynb         # Phase 2C T4 notebook (real C1/C2 smoke tests)
│   ├── TrustRAG_Phase3_Colab.ipynb  # Original Phase 3 T4 notebook (archived run: chunk_id collision issue)
│   ├── TrustRAG_Phase3D_Colab.ipynb # Corrected Phase 3D T4 notebook (unique IDs, warmup, CUDA sync, provenance)
│   ├── TrustRAG_Phase4_Colab.ipynb  # Phase 4 T4 notebook (dev-only NLI verification & C3-C6 smoke)
│   ├── TrustRAG_Phase4B_Colab.ipynb # Phase 4B T4 notebook (sequential 3-model NLI comparison, dev v1.1)
│   ├── TrustRAG_Phase4C_Colab.ipynb # Phase 4C T4 notebook (citations, sufficiency & C1-C6, dev v1.1)
│   ├── TrustRAG_Phase5_Colab.ipynb  # Phase 5 T4 notebook (unmasked 64-case dev v1.1 feature collection)
│   ├── TrustRAG_Phase5B_Colab.ipynb # Phase 5B T4 notebook (192 dev v1.2 regeneration runs)
│   ├── TrustRAG_Phase6_Pilot_Colab.ipynb # Phase 6 dev-only pilot notebook (48 runs, test split forbidden)
│   ├── TrustRAG_Phase7_Final_Colab.ipynb # Phase 7 final 1,200-run notebook (completed on T4)
│   └── TrustRAG_Phase9A_EndToEnd_Colab.ipynb # Phase 9A genuine end-to-end T4 demo (custom docs/questions)
├── scripts/                         # Session env & Colab ZIP export helpers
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

## Cloud Execution Workflow (Google Colab Tesla T4 GPU)

For GPU-accelerated runs (verified: Tesla T4 15 GB VRAM, CUDA available, PyTorch `2.14.1+cu130`, 12.67 GB RAM), TrustRAG provides a portable HF Transformers backend (`Qwen/Qwen2.5-1.5B-Instruct` FP16) alongside the local Ollama backend:

1. **Export portable source ZIP (excludes `.git`, `.env`, credentials, `venv`, caches, weights):**
   ```powershell
   & D:\TrustRAG\venv\Scripts\python.exe scripts\build_colab_zip.py
   ```
   Produces `D:\TrustRAG_exports\TrustRAG_colab_src.zip`.
2. **Open [notebooks/TrustRAG_Colab.ipynb](notebooks/TrustRAG_Colab.ipynb) in Google Colab** (`Runtime → Change runtime type → T4 GPU`).
3. **Run Cells 1–9 sequentially:** verifies CUDA PyTorch, mounts Google Drive (with automatic fallback to temporary `/content/TrustRAG_runs` if Drive auth fails), uploads & extracts the ZIP, installs only missing cloud deps while pinning Colab's existing CUDA PyTorch, runs offline `pytest`, loads `Qwen/Qwen2.5-1.5B-Instruct` (FP16) + `BAAI/bge-small-en-v1.5`, runs real `C1`/`C2` baseline smoke tests (answerable, unanswerable, contradictory), logs answers/evidence/answer & refusal citations/latency/RAM/VRAM, and exports results (auto-downloading locally when running on temporary storage).
4. **Verified initial smoke test:** Real Tesla T4 results (`6` records, `is_mock=false`) are preserved untouched at [experiments/artifacts/phase2c_c1_c2_smoke.jsonl](experiments/artifacts/phase2c_c1_c2_smoke.jsonl) and analyzed in [experiments/artifacts/phase2c_smoke_report.md](experiments/artifacts/phase2c_smoke_report.md).
5. **Methodology parity:** [configs/colab.yaml](configs/colab.yaml) preserves the exact 6 configurations, 50 base test questions, 200 paired test cases, 1,200 planned evaluations, and `adaptive_retrieval.enabled: false`. Never mix Colab GPU latency with local CPU latency inside the same comparison table.

## Planning & Design Documents

- [data/benchmarks/README.md](data/benchmarks/README.md) — Provisional paired dev (`64`) & test (`200`) benchmarks, validation metrics, and mandatory manual-review checklist
- [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) — Research questions, verified related work, hypotheses, benchmark design, metrics, statistics, limitations
- [docs/architecture.md](docs/architecture.md) — System flows for all 6 configurations, adaptive track, retrieval provenance, sequential loading, cache enforcement
- [docs/installation_plan.md](docs/installation_plan.md) — Staged CPU-only PyTorch & dependency installation plan
- [docs/pilot_plan.md](docs/pilot_plan.md) — Pilot benchmark plan for speed, memory, cache size, and quality before full 1,200-run study
- [ROADMAP.md](ROADMAP.md) — Phased implementation plan (Phase 1–3 local complete; Phase 3 Colab run pending approval)
- [experiments/templates/failure_analysis_template.csv](experiments/templates/failure_analysis_template.csv) — Blank template for manual analysis of ~30 failed cases

## Environment Notes

- Local environment (`D:\TrustRAG\venv`) has CPU-only PyTorch (`2.16.0+cpu`, `CUDA: False`) and `faiss-cpu` (`1.16.1`) installed; see [experiments/artifacts/pip_freeze_phase2b.txt](experiments/artifacts/pip_freeze_phase2b.txt).
- Local commands must dot-source [scripts/set_session_env.ps1](scripts/set_session_env.ps1) so caches stay on `D:\TrustRAG_cache\*`.
- Copy `.env.example` to `.env` for local overrides (`.env` is gitignored).
- Local model weights and Ollama are **not** installed locally; no permanent system settings have been modified.

## Reproducibility & Research Integrity

- Mock generation is restricted strictly to **software unit/integration testing** and must **never** be represented as experimental findings.
- No API keys, credentials, virtual environments, large datasets, caches, or model weights are tracked in Git.
- Lightweight benchmark annotations, evaluation scripts, failure-analysis templates, and reproducible experiment metadata/manifests are tracked in Git.
- No benchmark metrics or experimental findings are reported until real runs complete and are logged.
