# Third-Party Notices & Attribution

TrustRAG does **not** redistribute pretrained model weights, cached datasets, or virtual environments inside this repository. Users downloading third-party models or installing Python packages remain bound by each upstream provider's license and acceptable-use terms.

## 1. Pretrained Models (Downloaded Externally — Not Bundled)

| Model Identifier | Role | Upstream License (HF Hub metadata, verified 2026-12-27) | Upstream Attribution / Data Caveat |
| --- | --- | --- | --- |
| `Qwen/Qwen2.5-1.5B-Instruct` | Generator (Colab T4 FP16) | **Apache License 2.0** | Alibaba Cloud / Qwen Team (`arXiv:2412.15115`). |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Primary NLI verifier & contradiction detector | **MIT License** | Moritz Laurer (`arXiv:2312.17543`), built on Microsoft DeBERTaV3 (`arXiv:2111.09543`). **Unresolved commercial caveat:** verify upstream training-corpus terms (`MNLI`, `FEVER`, `ANLI`, `LingNLI`, `WANLI`) before commercial deployment. |
| `BAAI/bge-small-en-v1.5` | Dense retrieval embeddings | **MIT License** | Beijing Academy of Artificial Intelligence (`C-Pack`, SIGIR '24). |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Optional reranker (OFF in Phase 9A default) | **Apache License 2.0** | Sentence-Transformers / Microsoft. **Caveat:** MS MARCO dataset terms restrict certain uses upstream; review before commercial redistribution. |
| `cross-encoder/nli-deberta-v3-small` | Local/baseline NLI model (Phase 4–4B only) | **Apache License 2.0** | Sentence-Transformers. Same upstream NLI dataset caveat applies. |

## 2. Core Python Dependencies (Not Bundled)

All verified core dependencies use permissive open-source licenses:
- **Apache-2.0:** `torch` (`Apache-2.0` + LLVM exception), `transformers`, `sentence-transformers`, `rank-bm25`, `streamlit`, `nltk`
- **MIT:** `faiss-cpu`, `pydantic`, `pyyaml`, `plotly`, `pytest`, `ruff`, `ollama`
- **BSD-3-Clause / PSF-like:** `numpy` (BSD-3/0BSD/MIT/Zlib/CC0), `pandas`, `scipy`, `scikit-learn`, `httpx`, `reportlab`, `pypdf`, `pypdfium2` (`BSD-3/Apache-2.0`), `python-dotenv`, `matplotlib` (PSF-based Matplotlib license)

See `requirements.txt` and `ui/requirements-dashboard.txt` for version constraints.

## 3. Benchmark & Demo Source Passage Provenance

- **Controlled dev/test benchmarks (`data/benchmarks/`):** Original compact synthetic factual and stress-test passages authored/reconciled during TrustRAG development with AI assistance (`human_verified: false`). No external copyrighted benchmark datasets (e.g., Natural Questions, HotpotQA, Wikipedia bulk dumps) are bundled inside the repository. Note that individual factual test items reference general encyclopedic facts alongside AI-suggested reference URLs listed inside `data/benchmarks/test/test_v1_1_reference_review_worksheet.csv`.
- **Independent end-to-end demo corpus (`data/demo/`):** Fully fictional synthetic *Northport* documents and the *Model S-400* solar inverter query created solely for Phase 9A qualitative evaluation.
- **Automated URL vs. human factual verification:** In Phase 11B, automated HTTP reachability checks were run on the `42` previously pending benchmark reference URLs (see `experiments/artifacts/phase11b_reference_url_check.json`). Automated HTTP reachability checks **do not** constitute human factual verification; all `50` test items remain `human_verified=false` pending human sign-off.

## 4. Academic Method Attribution (Non-Novelty Notice)

TrustRAG evaluates established ideas from the published literature — notably Lewis et al. (2020, RAG), Setiawan (2026, GRAB-RAG), Chen, Hua & Xiao (2026, RINSE), Robertson & Zaragoza (2009, BM25), Cormack et al. (2009, RRF), Guo et al. (2017, temperature scaling), and Geifman & El-Yaniv (2017, selective classification). See `docs/research/references.bib`.
