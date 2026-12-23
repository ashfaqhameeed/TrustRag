# Pilot Experiment Plan (Pre-Benchmark Feasibility & Quality Check)

> **Status:** Plan only — **not yet executed.** Zero measured numbers exist yet. Run strictly **after** Phase 2B–5 modules are implemented and **before** running the 1,200 fixed-context test evaluations.

## 1. Objectives

1. Measure **actual** CPU inference latency (per stage and per example) on Intel Core i5-1235U.
2. Measure **actual** peak RAM (RSS) and check for Windows paging/thrashing on 8 GB RAM while using **sequential model loading**.
3. Measure **actual** disk usage across `D:\TrustRAG_cache\huggingface`, `D:\TrustRAG_cache\ollama_models`, `D:\TrustRAG_cache\pip`, and `D:\TrustRAG_cache\tmp` (confirming `C:` is untouched).
4. Check qualitative output quality of `qwen2.5:1.5b`, `cross-encoder/nli-deberta-v3-small`, and (for retrieval track) `BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`.
5. Validate **checkpointing and resumption** end-to-end (simulated mid-run stop + clean resume with zero duplicate or corrupted rows).
6. Extrapolate total runtime for the full **1,200 fixed-context test evaluations** and decide **Proceed locally** vs. **Adjust** vs. **Run heavy batches on optional Google Colab**.

**Strict leakage rule:** Pilot runs use **only the development set**—never any of the 50 base test questions (200 test cases).

---

## 2. Pilot Slice Design

### Sub-stage 1 — Smoke Slice (Sanity & Memory)
- **2 base dev questions × 4 conditions = 8 dev cases**
- Run `C1_conventional_rag`, `C2_prompt_abstention_rag`, and `C3_trustrag_full` (24 evaluations).
- Verify sequential unload actually releases RAM before the next heavy stage loads.
- Verify no mock client is active (`is_mock: false`).

### Sub-stage 2 — Timing & Quality Slice
- **8–10 base dev questions × 4 conditions = 32–40 dev cases**
- Run across all **6 configurations** (192–240 evaluations) *only if* Sub-stage 1 clears RAM and basic speed gates.
  *(If Sub-stage 1 shows very slow NLI/generation per example, cap Sub-stage 2 at `C1`, `C2`, and `C3` = 96–120 evaluations first, or reduce `max_tokens` / switch to stage-batched loading.)*
- Separate quick check for the **adaptive retrieval** components (`bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`) on 5 dev queries to confirm RAM/latency overhead before Phase 7.

---

## 3. Measurements to Record (Raw Logs Under `experiments/results/pilot/`)

| Category | Metric | How Measured |
| --- | --- | --- |
| **Runtime** | Model load time (s), unload time (s) | Wall-clock timers around load/unload calls |
| **Latency** | Stage p50 / p95 (ms/example): sufficiency, conflict, generation, claim NLI, citation check | Per-example structured JSONL timings |
| **Memory** | Baseline OS RAM, peak process RSS (MB), peak system RAM %, Ollama RSS | `psutil` sampler (or PowerShell `Get-Process` / Task Manager snapshot) |
| **Swap / Stability** | Any OOM, freeze, or severe slowdown across batches | Manual + log flag |
| **Disk / Cache** | Folder sizes of `D:\TrustRAG_cache\*` and verification `C:` cache did not grow | `Get-ChildItem` recursive size sum |
| **Throughput** | Generated tokens/sec (`qwen2.5:1.5b`) and NLI pairs/sec (`nli-deberta-v3-small`) | Ollama response metadata + timer |
| **Output Quality** | Manual review of 12–16 pilot outputs (3–4 per condition): format compliance, inline citation IDs, refusal phrasing, NLI entailment/contradiction sanity | Qualitative checklist |
| **Resumption** | Kill after N rows, restart with `--resume`, verify row count and hashes | Automated check |

---

## 4. Runtime Extrapolation Formula (1,200 Fixed-Context Evaluations)

After Sub-stage 2, estimate total wall-clock time for the full 1,200-evaluation study using **stage-batched** execution (loading each model once per stage batch rather than once per query):

```text
T_estimated ≈
  T_gen(total_generations)             # up to 1,200 calls (fewer if C3/C5/C6 abstain pre-gen)
  + T_nli_sufficiency(600 cases)       # C3, C5, C6 (200 each; sharable across configs if cached!)
  + T_nli_conflict(600 cases)          # C3, C4, C5 (200 each; sharable across configs if cached!)
  + T_nli_claims(answered in C3,C4,C6) # depends on avg claims/answer × supplied passages
  + T_overhead(model loads + IO)
```

*(Note: Because `C3`–`C6` receive **identical** `(question, supplied_passages)` inputs, pre-generation evidence sufficiency and pairwise conflict NLI scores can be computed **once per 200 test cases** and deterministically reused across configs that enable them—reducing redundant CPU work by 3× while preserving identical outputs! Record both raw per-config logical latency and wall-clock cached time.)*

---

## 5. Pre-Specified Decision Gates

| Check | Green (Proceed Locally) | Yellow (Adjust & Re-pilot) | Red (Escalate to Colab) |
| --- | --- | --- | --- |
| **Peak System RAM** | ≤ 6.5 GB / 8 GB (no thrashing) | 6.5–7.3 GB (lower batch size, force `keep_alive: "0"`, close background apps) | > 7.3 GB or OOM / OS stall |
| **Estimated 1,200-Run Time** | ≤ 2.5 hours total (checkpointed) | 2.5–6 hours (cache shared pre-gen NLI, reduce `max_tokens` to 160–192, run overnight in resumable chunks) | > 6 hours (run on optional Google Colab with identical configs/seeds) |
| **Generator Format Quality (`qwen2.5:1.5b`)** | ≥ 80% valid, coherent responses & citation tags | 50–80% (tighten prompt template/parser on dev set) | < 50% (document limitation; evaluate alternate small Ollama model or Colab-hosted 3B/7B model) |
| **NLI Sanity (`nli-deberta-v3-small`)** | Clearly separates obvious `complete` entailments vs. obvious `contradictory` pairs on dev | Threshold-sensitive (tune on full dev set) | Near-random on dev pairs (test alternate compact NLI checkpoint before test run) |
| **Cache Isolation** | 100% of downloads inside `D:\TrustRAG_cache\*` | Minor temp spill | Fix env enforcement **before** proceeding |
| **Checkpoint / Resume** | Exact 1:1 row recovery, zero duplicates | Minor bug fixed & re-tested | Fix **before** proceeding |

---

## 6. Pilot Exit Deliverable

Write a concise pilot report artifact (`experiments/artifacts/pilot_report.md` — **no placeholders filled beforehand**) containing:
- Measured hardware/RAM/cache/latency tables with exact timestamps and git commit
- Exact Ollama model digest & HF model revisions
- Extrapolated 1,200-run runtime estimate
- Qualitative failure notes from the 12–16 inspected dev outputs
- Explicit decision: **Proceed locally** / **Proceed locally with adjustments** / **Move full run to optional Colab**

Remember: **Never** tune parameters on the test set and **never** include mock outputs in the pilot report.
