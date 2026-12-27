# TrustRAG v1.0 — Streamlit Community Cloud Deployment Guide

**Official Public Dashboard:** [https://trustrag-research.streamlit.app/](https://trustrag-research.streamlit.app/)  
**GitHub Repository:** [https://github.com/ashfaqhameeed/TrustRag](https://github.com/ashfaqhameeed/TrustRag) *(frozen `v1.0.0-exploratory` tag: `9e8144a`)*

This guide documents the deployed **18-view TrustRAG dual-audience dashboard** (`Simple Mode` + `Research Mode`) on **Streamlit Community Cloud** as a lightweight, CPU-only app — with **zero GPU dependencies, zero model downloads, and zero API keys**.

> **Scope disclosure:** The public dashboard supports **saved experimental replay** (`1,200` controlled T4 runs + `17` end-to-end/custom T4 runs) and a lightweight **keyword-only BM25 retrieval preview** — it does **not** support unrestricted live AI inference (LLM/NLI generation is gated off on CPU-only cloud hosts).

## Actual Streamlit Community Cloud Settings

| Setting | Value |
| --- | --- |
| **Public URL** | `https://trustrag-research.streamlit.app/` |
| **Repository** | `https://github.com/ashfaqhameeed/TrustRag` |
| **Branch** | `main` |
| **Main file path** | `ui/app.py` |
| **Cloud Python runtime** | **`3.14`** *(actual deployed Streamlit Community Cloud environment)* |
| **Local dev / CI Python** | `3.12.6` *(see `docs/research/REPRODUCIBILITY.md`)* |
| **Dependencies file** | `ui/requirements.txt` *(same directory as `ui/app.py`; lightweight only)* |
| **Streamlit config** | `.streamlit/config.toml` *(headless, XSRF protection, light theme, telemetry disabled)* |
| **Secrets** | **None required** |

> **Important dependency precedence note:** Root `requirements.txt` is intentionally preserved for full local/Colab ML experiments (`torch`, `transformers`, `sentence-transformers`, `faiss-cpu`). Official Streamlit Community Cloud docs support placing `requirements.txt` beside the main app file (`ui/requirements.txt`). If a particular build log appears to install root `requirements.txt` instead (slow builds / large memory usage), verify `ui/requirements.txt` is selected or deploy from a dedicated lightweight deployment branch with `ui/requirements.txt` promoted at root — **without** altering the frozen `v1.0.0-exploratory` tag (`9e8144a`).

## What Works on Public Cloud (No GPU / No Downloads)

- **All 18 views preserved:** 9 Simple Mode views + 9 Research Mode views, reading verified repository-relative artifacts directly from `experiments/artifacts/`, `experiments/configs/`, `experiments/manifests/`, `data/benchmarks/`, and `data/demo/`.
- **Three clearly separated modes inside `Ask Your Own Question`:**
  1. **Saved Experimental Replay (offline):** `1,200` controlled fixed-context Phase 7 runs + `17` genuine Phase 9A T4 end-to-end/custom runs.
  2. **Keyword-Only BM25 Preview (lightweight CPU):** Local `rank-bm25` lexical preview only — explicitly **not** LLM/NLI verification.
  3. **Live Backend Inference (gated):** Disabled on CPU-only Streamlit Cloud (`torch`/CUDA absent). Never downloads heavy models or substitutes mock outputs.
- **Artifact integrity:** `verify_artifact_integrity()` verifies key artifacts using exact bytes + canonical LF digests (`experiments/manifests/protected_artifacts_integrity_manifest.json`), compatible with Linux LF checkouts.

## Local Smoke-Test Commands

```bash
# Linux / macOS
pip install -r ui/requirements.txt
streamlit run ui/app.py
```

```powershell
# Windows PowerShell (from repository root)
.\venv\Scripts\python.exe -m pytest tests\unit\test_dashboard.py -v
.\venv\Scripts\streamlit.exe run ui\app.py
```
