# TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation

[![Launch Interactive Dashboard](https://img.shields.io/badge/Streamlit-Launch%20Interactive%20Dashboard-0F766E?logo=streamlit&logoColor=white)](https://trustrag-research.streamlit.app/)

> **Launch Interactive Dashboard:** [https://trustrag-research.streamlit.app/](https://trustrag-research.streamlit.app/) — *18-view dual-audience dashboard (`Simple Mode` + `Research Mode`). The public cloud app supports **saved experimental replay** (`1,200` controlled T4 runs + `17` end-to-end/custom T4 runs) and a lightweight **keyword-only BM25 retrieval preview** — it does **not** run unrestricted live AI inference.*

> **Independent Exploratory Research Prototype (`v1.0.0-exploratory`) · Not Peer-Reviewed · `human_verified=false` · `confirmatory=false`**  
> AI assistants contributed to software implementation, benchmark drafting and reconciliation, automated rubric-proxy scoring, failure triage notes, figure generation, and manuscript editing under the author's direction. TrustRAG does **not** claim novelty, competitive superiority, zero hallucinations, guaranteed truth, or production readiness.

## Quick Links

- **Public Dashboard:** [Launch Interactive Dashboard](https://trustrag-research.streamlit.app/) · [Deployment Guide](docs/streamlit_deployment.md)
- **GitHub Repository:** [github.com/ashfaqhameeed/TrustRag](https://github.com/ashfaqhameeed/TrustRag) (`v1.0.0-exploratory` at `9e8144a`)
- **Research Report:** [PDF (13 pages, camera-ready)](docs/research/TrustRAG_Research_Report.pdf) · [Markdown](docs/research/TrustRAG_Research_Report.md) · [Executive Summary](docs/research/Executive_Summary.md)
- **Reproducibility & Citations:** [REPRODUCIBILITY.md](docs/research/REPRODUCIBILITY.md) · [references.bib](docs/research/references.bib) (`16` verified entries) · [CITATION.cff](CITATION.cff)
- **Release Governance:** [CHANGELOG.md](CHANGELOG.md) · [LICENSE (MIT)](LICENSE) · [LICENSE-DATA.md (CC BY 4.0)](LICENSE-DATA.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [Integrity Manifest](experiments/manifests/protected_artifacts_integrity_manifest.json)
- **Design & Architecture:** [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) · [docs/architecture.md](docs/architecture.md) · [ROADMAP.md](ROADMAP.md)

## What Was Evaluated

1. **Controlled Fixed-Context Study (Phase 7):** **`1,200`** genuine non-mock Google Colab Tesla T4 runs (`Qwen/Qwen2.5-1.5B-Instruct` FP16 + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`): **50 unique questions × 4 paired evidence conditions** (`complete`, `partial`, `missing`, `contradictory`) **× 6 configurations (`C1`–`C6`)**.
2. **Independent End-to-End & Custom Runs (Phase 9A / 9C):** **`17`** genuine non-mock Tesla T4 runs (`16` queries on an unrelated 18-document synthetic *Northport* corpus using Hybrid RRF `BAAI/bge-small-en-v1.5` + `BM25`, plus `1` custom solar inverter warranty conflict query).
3. **Integrity:** **`44`** SHA-256-protected artifacts enforced by `pytest`, `0` opaque-ID or served-answer refusal leaks detected by implemented checks, and `0.00e+00` offline-to-live policy parity diff across `800` `C3`–`C6` runs.

## Headline Findings (Genuine, Balanced & Unfiltered)

- **Controlled reliability gains over prompt-only checks (`C2`):** Full TrustRAG (`C3`) raised Refusal F1 from `0.125` to **`0.823`**, withheld **`49 of 50 (98%)`** contradictory-source answers vs. **`0 of 50 (0%)`** for `C2`, improved Conflict F1 (`0.970` case-level / `0.951` passage-pair-level), and reduced tie-aware AURC from `0.7372` (constructed binary `C2` score) to **`0.4775`** (`ΔAURC = -0.2597 [-0.2879, -0.2261]`, `10,000` paired question-group bootstrap draws) for **`+292.5 ms` (`+16.2%`)** mean Tesla T4 latency.
- **Always Refuse baseline & Balanced Decision Accuracy (Phase 11A post-hoc addendum):** Because `150/200 (75%)` scenarios require abstention, an analytical **Always Refuse** baseline achieves **`Refusal F1 = 0.857143`** (`FRR = 100%`, `0` answers served, selective accuracy undefined, `Balanced Accuracy = 0.500`). Balanced decision accuracy (`0.5 × [(1−FRR) + Refusal Recall]`) places **`C3` highest at `0.803`** (`C4=0.743`, `C5=0.690`, `C6=0.670`, `C2=0.533`, `C1=0.500`).
- **Coverage & absolute utility trade-off:** `C3` answered **`85/200 (42.5%)`** scenarios (vs. `190/200` / `95.0%` for `C2`), blocking `99` defective-context answers (`140 → 41`) while reducing served **automated evidence-supported proxy-correct** answers from **`50/190` to `44/85` (`−6`)** and served **factual-alias proxy-correct** answers from **`137/190` to `62/85` (`−75`)**, with **`6/50 (12.0%)`** complete-evidence false refusals.
- **Calibration limitation (`H5` not supported on Brier / mixed on ECE):** Dev-fitted temperature sharpening (`T = 0.3715`, `n = 50` AI-reviewed dev targets) **worsened held-out `C3` Brier from `0.2102` (raw) to `0.2406` (`+0.0304`)**, while ECE improved marginally (`0.2949 → 0.2857`). Outputs are **model-derived risk scores**, not reliable probabilities of truth.
- **Mixed ablations & confounding:** Lexical evidence sufficiency (`C3` vs. `C4`) showed null ranking gain (tie-aware `ΔAURC = +0.0046 [-0.0050, +0.0165]`) and worse Brier (`0.2406` vs. `0.1882`). Independently fitted temperatures (`C3–C6`) confound causal interpretations of threshold-dependent ablation differences.
- **End-to-end reality check (`n = 16` independent queries):** Overall coverage collapsed to **`6.25%` (`1/16`)**, and **three of four supported end-to-end questions were wrongly refused (`75.0%` FRR)**: **two** (`DEMO01`, `DEMO03`) from off-topic conflicting pairs pulled into `top_k_context=4` (`7/12` non-contradictory queries retrieved an unrelated conflict), and **one** (`DEMO04`) from false native generator abstention. Overall, **`10 of 16`** demonstrations involved native generator abstention (`9` challenging + `DEMO04`).

## Key Limitations (Must Read Before Interpreting Results)

- **Small synthetic benchmarks** (`50` controlled base questions; `16` Northport demo queries) — exploratory scale, not broad domain validation.
- **Automated correctness proxies (`human_verified=false`):** Raw Phase 7 JSONL retains `factual_correct: null` and `evidence_supported_correct: null`. Proxy metrics substantially combine answerability discrimination with rubric-alias matching — **not** independently human-verified factual accuracy or hallucination rates.
- **No independent human validation or peer review:** Benchmark reviews, AI-assisted failure notes, and dev calibration targets have not been signed off by independent human annotators.
- **Known unpatched software weaknesses:** Unconditional pairwise conflict checks lack question scoping (causing off-topic refusals in end-to-end retrieval); anchored abstention regex misses bracketed `[Insufficient Evidence]` (`T033_partial`); verbose meta-clauses (*"This can be inferred from [c2]"*) tripped `5/6` of `C3`'s complete-evidence false refusals (`F02–F06`).
- **Unpinned cloud metadata:** Colab `transformers`/`sentence-transformers` wheel versions and Hugging Face model-commit SHAs were not captured in the historical run metadata JSON files.

## Launch the Offline Dual-Mode Dashboard (No GPU or API Keys Required)

Install lightweight dashboard-only dependencies (zero PyTorch/model downloads):

```powershell
# Windows PowerShell (from repository root)
pip install -r ui\requirements-dashboard.txt
.\venv\Scripts\python.exe -m pytest -v
.\venv\Scripts\streamlit.exe run ui\app.py
```

```bash
# Linux / macOS (from repository root)
pip install -r ui/requirements-dashboard.txt
pytest -v
streamlit run ui/app.py
```

Default URL: `http://localhost:8501`. The dashboard opens in **Simple Mode** (*"AI that knows when not to answer."*) with a sidebar switch to **Research Mode**. Page **9 · Ask Your Own Question** strictly separates: (1) **saved experimental replay** (`1,200` controlled runs + `17` genuine T4 end-to-end/custom runs), (2) a lightweight **keyword-only BM25 preview** (no LLM/NLI), and (3) **backend-gated live inference** (disabled unless a real compatible backend is available; never substitutes mocks or downloads heavy models locally).

## Cloud GPU Reproduction (Google Colab Tesla T4)

- Controlled 1,200-run evaluation: [notebooks/TrustRAG_Phase7_Final_Colab.ipynb](notebooks/TrustRAG_Phase7_Final_Colab.ipynb) (`USER_APPROVED_FINAL_TEST_RUN = False` safety gate).
- Independent end-to-end live demo: [notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb](notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb).
- Export portable source ZIP (excludes `.git`, `.env`, credentials, `venv`, caches, weights):
  ```powershell
  .\venv\Scripts\python.exe scripts\build_colab_zip.py
  ```

Never mix Colab Tesla T4 latency with local CPU latency. See [docs/research/REPRODUCIBILITY.md](docs/research/REPRODUCIBILITY.md) for full cross-platform commands and SHA-256 digests.

## Related Research & Non-Novelty Statement

TrustRAG does **not** claim to invent RAG, hybrid retrieval, RRF, NLI verification, contradiction detection, or selective abstention. Core related work:

- Setiawan, Y. A. (2026). *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.* `arXiv:2608.22228` ([ABS](https://arxiv.org/abs/2608.22228)).
- Chen, S., Hua, P., & Xiao, Y. (2026). *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.* `arXiv:2609.37469` ([ABS](https://arxiv.org/abs/2609.37469)).

Full bibliography: [docs/research/references.bib](docs/research/references.bib).

## Repository Layout

```text
TrustRAG/
├── configs/                # Local CPU, Colab T4, calibration & frozen Phase 5E YAML configs
├── data/                   # Paired dev/test benchmarks + independent Northport demo corpus
├── docs/                   # Architecture, design plans, research report PDF/MD & 10 figures
├── experiments/            # Frozen manifests, templates & verified Phase 2C–11A artifacts
├── notebooks/              # Reproducible Google Colab T4 notebooks (outputs cleared)
├── scripts/                # Analysis, bootstrap, figure, PDF & ZIP export scripts
├── src/trustrag/           # Modular retrieval, generation, verification & uncertainty package
├── tests/                  # 121+ automated offline unit & integration tests (44 SHA-256 guards)
└── ui/                     # Offline-first dual-audience Streamlit + Plotly dashboard
```

*Note:* Local development targets a Windows 11 CPU-only laptop (8 GB RAM) with caches redirected to `D:\TrustRAG_cache\*` via `scripts\set_session_env.ps1`. Mock LLM/NLI backends are restricted strictly to automated software tests.
