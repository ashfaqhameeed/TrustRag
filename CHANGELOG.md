# Changelog — TrustRAG

All notable milestones of this independent exploratory research prototype are recorded below. Commit hashes refer to the local `main` branch (`D:\TrustRAG`).

## [1.0.0-exploratory] — Phase 11A Release Readiness (2026-12-27)

### Added
- Post-hoc statistical analysis script (`scripts/analyze_phase11a_release.py`) and artifact (`experiments/artifacts/phase11a_posthoc_statistical_addendum.json`): analytical Always Refuse baseline (`Refusal F1 = 0.857143`, `BalAcc = 0.500`), balanced decision accuracy (`C3 = 0.803`), absolute served answer counts (`C2: 50/190` vs `C3: 44/85` automated evidence-supported proxy), case-level (`0.970`) vs passage-pair-level (`0.951`) Conflict F1, and matched-coverage counterfactual native-abstention audit.
- Release-readiness documentation: `CITATION.cff`, `CHANGELOG.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE_PROPOSAL.md`, and refreshed `README.md`.

### Changed
- Added `C4_no_evidence_sufficiency` to Figure 4 (`fig04_condition_abstention.png`) so all six configurations (`C1`–`C6`) appear together.
- Qualified `H1`–`H6` against dated Git history (`RESEARCH_DESIGN.md` at `fe90ce5`, 2026-12-24), replaced "H5 disproved" with "H5 not supported on Brier / mixed on ECE", clarified model-derived risk scores and answerability+matching proxy semantics, removed causal interpretations of thresholded ablation differences, and fixed Windows PowerShell commands to separate invocations.
- Normalized arrow typography (`→`) in Table 6 (`F08`) and rebuilt `docs/research/TrustRAG_Research_Report.pdf` with full visual verification.

## [0.10.1] — Phase 10B Manuscript Corrections (`c134d1c`)
- Reconciled Phase 9A native generator abstentions to `10/16` (`9` challenging + `DEMO04`).
- Computed Phase 10B tie-aware paired question-group bootstrap 95% CIs (`phase10b_tie_aware_bootstrap_addendum.json`).
- Corrected exact multiplicative `conflict_override` formula (`0.85 × contradiction_score` when `>= 0.55`).
- Verified and expanded `docs/research/references.bib` to 16 entries (incl. full C-Pack SIGIR '24 authors/DOI, Cormack DOI, and HF model cards).
- Compacted PDF to 13 camera-ready pages with clickable two-pass TOC, untruncated 30-case failure table, and readable status labels.

## [0.10.0] — Phase 10 Research Report (`3add5b4`)
- Created `docs/research/TrustRAG_Research_Report.{md,pdf}`, `Executive_Summary.md`, `REPRODUCIBILITY.md`, `references.bib`, and 10 300-DPI figures.

## [0.9.0] — Phase 9A & 9C End-to-End Pipeline & Audit (`a5cc2a1`, `07b690a`)
- Implemented integrated end-to-end engine (`src/trustrag/end_to_end.py`), independent 18-doc/16-query *Northport* corpus (`data/demo/`), backend-gated `Ask Your Own Question` dashboard view, and Colab T4 notebook.
- Audited 17 genuine T4 runs (`6.25%` coverage, `75%` / `3/4` supported false refusal rate) and expanded SHA-256 protection to `44` artifacts.

## [0.8.0] — Phase 8, 8B & 8C Dual-Audience Dashboard (`d153f36`, `ebf1785`, `51a7c6c`)
- Built offline-first Streamlit + Plotly dashboard (`ui/app.py`) with Simple Mode (default) and Research Mode, grouped NLI bars, tie-aware risk–coverage addendum (`phase8b_statistical_addendum.json`), and glossary.

## [0.7.0] — Phase 7 Final Controlled Study (`7108cfe`, `f3050c5`)
- Executed `1,200` genuine non-mock Tesla T4 evaluations (`50 × 4 × 6`, `git_dirty=false`, `resume_idempotent=true`).
- Completed paired question-group bootstrap CIs (`10,000` draws), matched-coverage comparisons, and 30-case stratified failure sample (`phase7_failure_analysis_30.csv`).

## [0.6.0] — Phase 6A–6D Hardening, Pilot & Benchmark Freeze (`c47c32c`, `6b3c961`, `7bec1a0`, `ba7c507`)
- Hardened and froze `paired_test_200_v1_2_frozen.jsonl` and `test_v1_2_evaluation_rubric.json`, verified 48-run dev pilot, added `build_info.json` provenance export, and repaired non-Git ZIP re-export.

## [0.5.0] — Phase 5–5E Calibration & Policy Freeze (`ad941fa`, `e3035c9`, `c08e3e7`, `5aedca5`, `1422d52`, `912b08d`, `bcde9f6`)
- Implemented `soft_signal` sufficiency, continuous uncertainty aggregation, nested question-grouped CV, AI-assisted dev `v1.2` reconciliation, exploratory calibration suite, and frozen policy manifest (`phase5e_frozen_exploratory_policy.json`).

## [0.4.0] — Phase 4–4C Verification Modules (`37c38e1`, `b15e267`, `e439226`, `997fb1e`, `a174190`)
- Implemented sufficiency, atomic claim extraction, NLI claim/citation verification, bidirectional contradiction detection, opaque model-facing IDs, and 3-model exploratory NLI comparison on Tesla T4.

## [0.3.0] — Phase 3 & 3D Paired Benchmarks & Hybrid Retrieval (`0137228`, `759bae5`, `f7a6d94`, `6daf62a`)
- Built paired dev (`64`) and test (`200`) benchmarks, BM25, Hybrid RRF, cross-encoder reranker, unique chunk-ID integrity guards, and CUDA-synchronized warm latency profiling.

## [0.1.0–0.2.0] — Phase 1–2C Scaffolding, Baselines & Colab Integration (`fe90ce5`, `f87ccd0`, `cb3bcbb`)
- Established research methodology (`RESEARCH_DESIGN.md`), CPU-only local D-drive environment, FAISS/NumPy dense retrieval, C1/C2 baselines, Ollama & HF Transformers backends, and first real Tesla T4 smoke test.
