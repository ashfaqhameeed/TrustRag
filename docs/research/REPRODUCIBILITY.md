# TrustRAG Reproducibility Guide

This guide documents exact commands, environment details, frozen parameters, and SHA-256 checksums needed to reproduce the TrustRAG analysis, figures, dashboard, and tests offline — plus how to rerun GPU stages on Google Colab Tesla T4.

---

## 1. Environments

- **Local Development Host (Windows 11, CPU-only):** `D:\TrustRAG\venv` (Python `3.12.6`), Intel Core i5-1235U, `8 GB` RAM (no CUDA). Caches enforced under `D:\TrustRAG_cache\*` (`HF_HOME`, `OLLAMA_MODELS`, `PIP_CACHE_DIR`, `TMP`, `TEMP`) via `scripts/set_session_env.ps1`.
- **Cloud GPU Host (Google Colab Tesla T4):** `14.56 GB` VRAM, `12.67 GB` RAM, `PyTorch 2.14.1+cu130`, `seed = 42`.
- **Model Identifiers:**
  - Generator: `Qwen/Qwen2.5-1.5B-Instruct` (`FP16`, `temperature=0.0`, `max_tokens=256`)
  - NLI Verifier: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
  - Embeddings: `BAAI/bge-small-en-v1.5`
  - Optional Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (OFF in Phase 9A default runs)

## 2. Frozen Phase 5E Exploratory Policy

- Config: `configs/frozen_policy_phase5e.yaml`
- Manifest: `experiments/configs/phase5e_frozen_exploratory_policy.json` (`SHA-256: a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0`)
- Weights (sum `1.00`): `evidence_sufficiency=0.25`, `claim_verification=0.35`, `contradiction=0.25`, `citation_validity=0.15`
- **Conflict aggregation & exact override formula (`calibration_suite.py`):** bidirectional `min` · `conflict_override_threshold=0.55` · `conflict_override_floor=0.85` applied **multiplicatively**: `risk = max(linear_risk, 0.85 × contradiction_score)` when `contradiction_score >= 0.55`. When `prompt_abstained=True`, `risk = max(risk, 0.75)`.
- **Calibration:** temperature scaling, `caution_threshold=0.20`, `calibrated_abstain_threshold=0.30`
- **Independently fitted dev temperatures (`n=50` eligible AI-reviewed dev targets):** `C3=0.371535`, `C4=0.630957`, `C5=0.630957`, `C6=3.162278`

## 2b. Dependency & Model Revision Disclosure

- **Colab T4 run metadata recorded:** `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `Tesla T4 (14.56 GB VRAM)`. Cloud wheel versions for `transformers`, `sentence-transformers`, `rank-bm25`, and Hugging Face model-commit SHA revisions were **not pinned** in the run metadata JSON files (disclosed explicitly rather than fabricated).
- **Local Windows `D:\TrustRAG\venv` (`Python 3.12.6`, CPU-only) recorded versions:** `torch==2.16.0+cpu`, `faiss-cpu==1.16.1`, `rank-bm25==0.2.2`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `pydantic==2.14.4`, `pyyaml==6.0.5`, `httpx==0.29.0`, `numpy==2.5.5`, `pandas==3.1.2`, `streamlit==1.69.0`, `plotly==6.9.0`, `matplotlib==3.11.2`, `reportlab==5.2.0`, `pypdf==7.4.2`, `pypdfium2==5.16.0`, `pytest==9.2.0`, `ruff==0.17.8`.

## 3. Offline Verification & Regeneration Commands

### Cross-Platform Commands (Linux / macOS)

```bash
# Offline dashboard, lint, tests & PDF rebuild from repository root
ruff check src tests scripts ui
pytest -v
python scripts/analyze_phase7_results.py
python scripts/build_phase8b_addendum.py
python scripts/analyze_phase9c_end_to_end.py
python scripts/compute_phase10b_tie_aware_cis.py
python scripts/generate_phase10_figures.py
python scripts/build_phase10_pdf.py
streamlit run ui/app.py
```

### Windows PowerShell (from repository root)

```powershell
# Lint + complete offline test suite (includes all 44 SHA-256 artifact checks)
.\venv\Scripts\ruff.exe check src tests scripts ui
.\venv\Scripts\python.exe -m pytest -v

# Regenerate statistical analysis & addenda (read-only over raw artifacts)
.\venv\Scripts\python.exe scripts\analyze_phase7_results.py
.\venv\Scripts\python.exe scripts\build_phase8b_addendum.py
.\venv\Scripts\python.exe scripts\analyze_phase9c_end_to_end.py
.\venv\Scripts\python.exe scripts\compute_phase10b_tie_aware_cis.py
.\venv\Scripts\python.exe scripts\analyze_phase11a_release.py

# Regenerate publication figures & research report PDF
.\venv\Scripts\python.exe scripts\generate_phase10_figures.py
.\venv\Scripts\python.exe scripts\build_phase10_pdf.py

# Launch offline dual-audience dashboard (no GPU or API keys required)
.\venv\Scripts\streamlit.exe run ui\app.py
```

## 4. Key Provenance Checksums & Cross-Platform EOL Policy

Repository `.gitattributes` disables automatic EOL conversion (`-text`) on all protected artifacts, frozen benchmarks, and frozen policy manifests. All **`44`** original historical SHA-256 digests are preserved verbatim alongside canonical LF-normalized digests in `experiments/manifests/protected_artifacts_integrity_manifest.json` (`32` historically LF, `12` historically CRLF, `0` non-EOL content diffs). Verification helpers live in `src/trustrag/utils/integrity.py` and are enforced in `tests/unit/test_phase6a_prep.py` and `tests/unit/test_phase11b_integrity.py` (any substantive 1-byte or whitespace edit fails verification).

| Artifact | SHA-256 |
| --- | --- |
| `experiments/artifacts/phase7_controlled_1200.jsonl` | `c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499` |
| `experiments/artifacts/phase7_controlled_1200.jsonl.meta.json` | `5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60` |
| `experiments/artifacts/phase7_controlled_1200_resume_check.json` | `18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f` |
| `experiments/configs/phase5e_frozen_exploratory_policy.json` | `a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0` |
| `data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl` | `c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47` |
| `experiments/artifacts/phase9a_end_to_end_demo_16.jsonl` | `e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020` |
| `experiments/artifacts/phase9a_end_to_end_demo_16_summary.json` | `856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d` |
| `experiments/artifacts/phase9a_custom_query_result.json` | `43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84` |

## 5. Key Git Commits (Local History)

- `7108cfe` — Provenance fix before Phase 7 (`git_dirty: false` recorded inside `phase7_controlled_1200.jsonl.meta.json`)
- `f3050c5` — Phase 7B/7C controlled statistical audit & 30-case failure analysis
- `ebf1785` — Phase 8B visual refinement, grouped NLI fix & tie-aware RC addendum
- `51a7c6c` — Phase 8C dual-audience Simple/Research modes & glossary
- `a5cc2a1` — Phase 9A Simple Mode corrections, end-to-end engine, Northport demo & Colab notebook
- `07b690a` — Phase 9C end-to-end audit of 17 genuine T4 runs & 44 protected hashes

## 6. Colab Notebook Execution

- Controlled 1,200-run evaluation: `notebooks/TrustRAG_Phase7_Final_Colab.ipynb` (`USER_APPROVED_FINAL_TEST_RUN = False` safety gate).
- Independent end-to-end live demo: `notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb` (`D:\TrustRAG_exports\TrustRAG_colab_src.zip`).
