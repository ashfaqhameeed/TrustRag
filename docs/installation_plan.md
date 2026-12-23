# Hardware-Aware Dependency Installation Plan (Not Yet Executed)

> **Status:** Plan only — **no packages, models, or Ollama binaries have been installed yet.** Execute only after Phase 2B approval.

## 1. Target Hardware & Storage Constraints

| Item | Specification |
| --- | --- |
| Repository | `D:\TrustRAG` (sole active repo; do not modify `C:\Users\mdabd\TrustRAG`) |
| Virtual Environment | `D:\TrustRAG\venv` (Python `3.12.6`) |
| Processor | Intel Core i5-1235U |
| System RAM | 8 GB |
| GPU / CUDA | Intel UHD integrated graphics / **CUDA unavailable** |
| Hugging Face Cache (`HF_HOME`) | `D:\TrustRAG_cache\huggingface` |
| Ollama Models (`OLLAMA_MODELS`) | `D:\TrustRAG_cache\ollama_models` |
| pip Cache (`PIP_CACHE_DIR`) | `D:\TrustRAG_cache\pip` |
| Temp Files (`TMP`, `TEMP`) | `D:\TrustRAG_cache\tmp` |

**Rule:** Do **not** modify permanent Windows user/system environment variables. Apply cache variables **process-scoped** in each PowerShell session (and via `src/trustrag/utils/env.py` in Phase 2B before importing ML libraries).

---

## 2. Step 0 — Apply & Verify Session-Scoped Cache Variables

Run in the PowerShell session **before any `pip`, `python`, or `ollama` command**:

```powershell
$env:HF_HOME       = "D:\TrustRAG_cache\huggingface"
$env:OLLAMA_MODELS = "D:\TrustRAG_cache\ollama_models"
$env:PIP_CACHE_DIR = "D:\TrustRAG_cache\pip"
$env:TMP           = "D:\TrustRAG_cache\tmp"
$env:TEMP          = "D:\TrustRAG_cache\tmp"

# Confirm directories exist (already created; safe to verify)
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:OLLAMA_MODELS, $env:PIP_CACHE_DIR, $env:TMP | Out-Null

# Verify values in current session
Get-Item Env:HF_HOME, Env:OLLAMA_MODELS, Env:PIP_CACHE_DIR, Env:TMP, Env:TEMP
```

In Phase 2B, this exact block will live in `scripts/set_session_env.ps1` and be mirrored by `src/trustrag/utils/env.py` (executed prior to any `torch`/`transformers`/`huggingface_hub` import).

---

## 3. Staged Package Installation (CPU-Only PyTorch First!)

> **Critical:** Do **not** run plain `pip install -r requirements.txt` first. Plain `torch` may download multi-GB CUDA wheels on some setups. Install **CPU-only PyTorch** explicitly first!

Always invoke `D:\TrustRAG\venv\Scripts\python.exe -m pip` (after setting the session variables in Step 0).

### Stage A — Core Config, Data, Testing & Quality (Light)
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -m pip install `
  "python-dotenv>=1.0.1" "pydantic>=2.7,<3.0" "pyyaml>=6.0.1" "tqdm>=4.66" `
  "numpy>=1.26,<3.0" "scipy>=1.13" "pandas>=2.2" "scikit-learn>=1.5" `
  "pytest>=8.2" "ruff>=0.5"
```

### Stage B — CPU-Only PyTorch (Saves ~2 GB Disk & Bandwidth)
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -m pip install `
  torch --index-url https://download.pytorch.org/whl/cpu
```
Verify immediately that CUDA is not bundled/active:
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
```
Expected: CPU wheel version (e.g., `+cpu`) and `cuda: False`.

### Stage C — Retrieval, Reranking, NLI & NLP (Local CPU)
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -m pip install `
  "transformers>=4.42" "sentence-transformers>=3.0" "rank-bm25>=0.2.2" "nltk>=3.8.1"
```
Then install `faiss-cpu` separately so Python 3.12 / Windows wheel availability is checked cleanly:
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -m pip install "faiss-cpu>=1.8"
```
- **Fallback if `faiss-cpu` wheel fails on Windows Python 3.12:** Use an exact NumPy L2-normalized cosine similarity index (already completely adequate for small corpora of hundreds to low thousands of chunks) and log the fallback in `experiments/artifacts/`.
- **Optional (defer if unneeded to save RAM/disk):** `accelerate` is generally unnecessary for pure CPU inference with small models (`bge-small`, `MiniLM-L-6`, `nli-deberta-v3-small`).

### Stage D — Document Processing, Local LLM Client & Plotting
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -m pip install `
  "pypdf>=4.2" "python-docx>=1.1" "beautifulsoup4>=4.12" "lxml>=5.2" `
  "httpx>=0.27" "ollama>=0.3" `
  "matplotlib>=3.9" "seaborn>=0.13"
```

### Stage E — Deferred / Optional Packages
| Package | When to Install | Reason to Defer |
| --- | --- | --- |
| `streamlit>=1.36` | Phase 8 (UI) | Keeps Phase 2B–7 environment slim |
| `accelerate` | Only if HF Transformers generator fallback is used | Ollama handles generation |
| `psutil` | Recommended lightweight addition in Phase 2B | Reliable peak RSS RAM logging during pilot |
| `datasets` / `mlflow` / `ragas` | Not required initially | Heavy dependencies; `ragas` assumes LLM judge |

### Stage F — Lock Installed Versions
Record exact versions (without installing anything new) to a tracked artifact:
```powershell
& D:\TrustRAG\venv\Scripts\python.exe -m pip freeze > D:\TrustRAG\experiments\artifacts\pip_freeze_phase2b.txt
```

---

## 4. Ollama Setup Plan (Separate User Approval Required)

1. Install Ollama for Windows (user-driven installer; **not** run automatically).
2. Always launch the Ollama server in a session where `OLLAMA_MODELS` points to `D:\TrustRAG_cache\ollama_models` (and `TMP`/`TEMP` point to `D:\TrustRAG_cache\tmp`):
   ```powershell
   $env:OLLAMA_MODELS = "D:\TrustRAG_cache\ollama_models"
   $env:TMP           = "D:\TrustRAG_cache\tmp"
   $env:TEMP          = "D:\TrustRAG_cache\tmp"
   ollama serve
   ```
   *(Note: If Ollama installs as a Windows tray background app, stop the tray app or ensure its process environment uses `D:\TrustRAG_cache\ollama_models` before pulling—otherwise it will default to `%USERPROFILE%\.ollama\models` on `C:`! Check actual directory growth on `D:\TrustRAG_cache\ollama_models` during the pull.)*
3. Pull the initial hardware-aware generator (~1 GB quantized):
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
4. Verify model list & digest (record exact digest in run manifests):
   ```powershell
   ollama list
   ```
5. Use `keep_alive: "0"` (or unload via API after each stage batch) so `qwen2.5:1.5b` frees RAM before NLI verification loads.

---

## 5. Initial Local Model Footprint Estimate (Approximate Planning Figures)

> These are rough planning estimates to check free space on `D:` before downloading—exact measured sizes must be recorded during the pilot.

| Model | Role | Approx. Download / Disk | Sequential CPU RAM Concern |
| --- | --- | :---: | --- |
| `BAAI/bge-small-en-v1.5` | Embeddings | ~0.13 GB | Very low |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | ~0.09 GB | Very low |
| `cross-encoder/nli-deberta-v3-small` | NLI verifier & conflict detector | ~0.18–0.55 GB | Moderate (load alone, batch size 8) |
| `qwen2.5:1.5b` (Ollama quantized) | Generator | ~1.0 GB | Moderate (~1.5–2.5 GB active RAM w/ context) |
| CPU-only PyTorch + core Python libs | Runtime | ~1.0–1.5 GB | — |

Recommended headroom before starting Phase 2B downloads: **≥ 10 GB free on `D:`** and **≥ 2 GB free on `C:`** (check exact free space via `Get-PSDrive C,D` at install time).

---

## 6. Post-Install Verification Checklist (Phase 2B Exit Gate)

- [ ] `torch.cuda.is_available()` is `False` (CPU-only wheel confirmed)
- [ ] `HF_HOME`, `OLLAMA_MODELS`, `PIP_CACHE_DIR`, `TMP`, `TEMP` all resolve to `D:\TrustRAG_cache\*` in both shell and Python (`src/trustrag/utils/env.py`)
- [ ] `C:\Users\mdabd\.cache\huggingface` and `C:\Users\mdabd\.ollama` did **not** grow during downloads
- [ ] `faiss-cpu` imports (or NumPy fallback selected & documented)
- [ ] `pip freeze` saved to `experiments/artifacts/`
- [ ] All unit tests (mock client only, clearly marked test-only) pass

---

## 7. Optional Google Colab Fallback Path

If local pilot measurements show unacceptable latency or RAM pressure on 8 GB RAM:
1. Run the **same** YAML config, frozen benchmark JSONL files, seed (`42`), and model IDs in a Colab notebook (CPU or free T4 GPU).
2. Store Colab outputs with `execution_backend: colab` and exact Colab hardware metadata (`nvidia-smi` / CPU / RAM).
3. **Do not** mix local CPU latency and Colab latency inside a single table; report them separately.
4. Optional larger-model sensitivity runs (e.g., comparing `qwen2.5:1.5b` against a larger frozen model) belong cleanly in a separate Colab sensitivity section.
