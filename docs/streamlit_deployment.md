# TrustRAG v1.0 — Streamlit Community Cloud Deployment Guide

This guide covers deploying the existing **18-view TrustRAG dual-audience dashboard** (`Simple Mode` + `Research Mode`) on **Streamlit Community Cloud** as a lightweight, CPU-only, offline artifact-replay app — with **zero GPU dependencies, zero model downloads, and zero API keys**.

## Exact Streamlit Community Cloud Settings

| Setting | Value |
| --- | --- |
| **Repository** | `https://github.com/ashfaqhameeed/TrustRag` |
| **Branch** | `main` (or the commit/branch containing Phase 12 deployment files) |
| **Main file path** | `ui/app.py` |
| **Python version** *(Advanced settings)* | `3.12` |
| **Dependencies file** | `ui/requirements.txt` *(same directory as `ui/app.py`; lightweight only)* |
| **Streamlit config** | `.streamlit/config.toml` *(headless, light theme, telemetry disabled)* |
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
