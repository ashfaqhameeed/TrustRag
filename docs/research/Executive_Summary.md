# Executive Summary — TrustRAG

**Title:** TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation  
**Author:** Hameed Ashfaq  
**Status:** Independent, exploratory, AI-assisted research prototype (not peer-reviewed; `human_verified=false`, `confirmatory=false`)

---

## Core Question

> Which verification mechanisms improve RAG reliability under different evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?

## What Was Evaluated

1. **Controlled Fixed-Context Benchmark (Phase 7):** **1,200** genuine non-mock evaluations on Google Colab Tesla T4 (`Qwen/Qwen2.5-1.5B-Instruct` FP16 + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`): **50 unique questions across 200 paired evidence scenarios** (`complete`, `partial`, `missing`, `contradictory`) × **6 configurations (`C1`–`C6`)**. Statistical uncertainty was quantified using **10,000-resample paired question-group bootstrap 95% confidence intervals**.
2. **Independent End-to-End Live Demonstration (Phase 9A / 9C):** **16** separate qualitative queries over an unrelated 18-document synthetic corpus (*Northport*) using Hybrid RRF retrieval (`BAAI/bge-small-en-v1.5` + `BM25`), plus **1** custom conflicting solar inverter warranty query (`5 years` vs. `10 years`).
3. **Engineering & Reproducibility:** **121** passing automated tests, **44** SHA-256-protected artifact/benchmark hashes, zero opaque-ID or served-answer refusal leaks, exact offline-to-live policy parity (`0.00e+00` diff across 800 ablation runs), and an offline-first dual-mode Streamlit + Plotly dashboard (**Simple Mode** + **Research Mode** + backend-gated **Ask Your Own Question**).

## Headline Findings (Genuine & Balanced)

- **Substantial gains over prompt-only checks under fixed context:** Full TrustRAG (`C3`) improved Refusal F1 from `0.125` (`C2`, AI with prompt-only checks) to **`0.823`** (`+0.698`), withheld **`49 of 50 (98%)`** conflicting-source answers versus **`0 of 50 (0%)`** for `C2`, and outperformed `C2` by **`+21.7` to `+37.7 pp`** in automated evidence-supported selective accuracy at matched coverage (`0.250–0.500`; tie-aware `ΔAURC = -0.2597 [-0.2879, -0.2261]`), adding **`+292.5 ms` (`+16.2%`)** mean latency over `C2`.
- **Clear coverage trade-off:** `C3` answered **`85 of 200 (42.5%)`** scenarios overall (vs. `190 of 200` / `95.0%` for `C2`) and falsely refused **`6 of 50 (12.0%)`** complete-evidence scenarios — `5` of which stemmed from verbose meta-clauses (e.g., *"This can be inferred from [c2]"*) tripping claim/citation checks.
- **Mixed & unfavorable controlled findings:**
  - **Calibration worsened on held-out test:** Dev-fitted temperature sharpening (`T = 0.3715`, `n = 50` AI-reviewed dev targets) degraded `C3` held-out Brier score from **`0.2102` (raw) to `0.2406` (`+0.0304`)**, while ECE improved slightly (`0.2949 → 0.2857`).
  - **Evidence sufficiency ablation (`C3` vs. `C4`) was mixed:** Keeping lexical evidence sufficiency lowered complete FRR (`0.120` vs. `0.300`), yet yielded **no ranking gain** (tie-aware `ΔAURC = +0.0046 [-0.0050, +0.0165]`) and worse held-out Brier (`0.2406` vs. `0.1882`). Independently fitted temperatures (`C3–C6`) can confound threshold-dependent ablation comparisons.
  - **Claim verification (`C3` vs. `C5`) and contradiction detection (`C3` vs. `C6`)** showed strong benefits in this experimental setting (tie-aware `AURC`: `0.4775` vs. `0.5588` and `0.6165`; `ΔAURC = -0.0813` and `-0.1390`).
- **Sobering end-to-end reality check (Phase 9C, `n = 16`):** Overall coverage dropped to **`6.25%` (`1 / 16`)** with **`75.0%` (`3 / 4`)** supported false refusals. That `75%` FRR had **two distinct causes**: **two** supported scenarios (`DEMO01`, `DEMO03`) were refused because **unrelated conflicting document pairs entered `top_k_context=4`** (across all non-contradictory queries, `7 of 12` retrieved an off-topic conflict), whereas **`DEMO04`** was a **separate false native abstention by `Qwen2.5-1.5B-Instruct`**. Crucially, **`10 of 16`** demonstrations were natively abstained by the generator (`9` challenging cases `DEMO05–DEMO12, DEMO16` + `1` supported false abstention `DEMO04`) — refusal alone does not prove verification accuracy. On the custom solar inverter query, TrustRAG blocked the hedged `5 yr` vs. `10 yr` draft in **`1.712 s`** (`min contradiction = 0.9927`, `raw_risk = 0.85 × 0.9927 = 0.8438`).

## Key Disclosures

TrustRAG is an **independent, exploratory research prototype** built with AI-assisted coding, benchmark preparation, and analysis. All correctness/calibration targets in Phase 7 use **automated rubric-alias proxies** (`human_verified=false`, `confirmatory=false`). TrustRAG does **not** eliminate hallucinations, guarantee factual truth, outperform all existing systems, or claim production readiness.

Full report: [TrustRAG_Research_Report.md](TrustRAG_Research_Report.md) · PDF: [TrustRAG_Research_Report.pdf](TrustRAG_Research_Report.pdf) · Reproducibility: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
