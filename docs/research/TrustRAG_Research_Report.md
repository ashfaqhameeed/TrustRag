# TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation

**Author:** Hameed Ashfaq  
**Document Type:** Independent Exploratory Technical Report (not peer-reviewed)  
**Repository Commit (audited baseline):** `07b690a` (local Git history; Phase 7 run provenance: `7108cfe`; Phase 9A run provenance: `a5cc2a1`)  
**Date:** December 2026

> **AI-Assistance & Research Integrity Disclosure:** This is an **independent, exploratory, AI-assisted research project** — not a peer-reviewed publication, and with no claimed institutional affiliation, supervisor, or university endorsement. AI coding and analysis assistants contributed to software implementation, benchmark drafting and reconciliation, automated rubric-proxy scoring, failure triage notes, figure generation, and manuscript editing under the author's direction. All quantitative figures reported here derive directly from genuine non-mock Google Colab Tesla T4 executions logged in the repository and protected by 44 SHA-256 checksums. Raw Phase 7 records retain `factual_correct: null` and `evidence_supported_correct: null`; correctness and calibration figures use **automated rubric-alias proxies** (`human_verified: false`, `confirmatory: false`).

---

## Abstract

Retrieval-Augmented Generation (RAG) reduces reliance on parametric memory, yet compact frozen language models frequently produce confident, unsupported answers when retrieved context is incomplete, missing decisive facts, or internally contradictory. This report presents **TrustRAG**, a controlled, reproducible empirical evaluation of modular evidence verification and uncertainty-aware abstention mechanisms — explicitly framing retrieval fusion, Natural Language Inference (NLI) verification, contradiction detection, and temperature scaling as established techniques rather than novel inventions.

We evaluate **six configurations (`C1`–`C6`)** on a frozen paired stress-test benchmark of **50 unique questions across 200 evidence scenarios** (`complete`, `partial`, `missing`, `contradictory`; **1,200** genuine non-mock evaluations on an NVIDIA Tesla T4 using `Qwen/Qwen2.5-1.5B-Instruct` FP16 and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`). Statistical uncertainty is quantified using **10,000-resample paired question-group bootstrap 95% confidence intervals** alongside a versioned **Phase 8B tie-aware risk–coverage addendum**. Under fixed-context controlled testing, full TrustRAG (`C3`) substantially outperformed prompt-only checks (`C2`): Refusal F1 rose from `0.125` to **`0.823`** (`Δ = +0.698 [+0.622, +0.770]`), conflict refusal rose from **`0 of 50 (0%)`** to **`49 of 50 (98%)`** (`48/50` labeled `REFUSE_CONFLICTING_SOURCES`), and tie-aware AURC dropped from `0.7372` to **`0.4775`**, yielding **`+21.7` to `+37.7 pp`** higher automated evidence-supported selective accuracy at matched coverage (`0.250–0.500`) for `+292.5 ms` (`+16.2%`) mean latency overhead. These gains carried clear trade-offs: overall coverage fell from `95.0%` to **`42.5%`**, complete-evidence false refusal rose to **`6 of 50 (12.0%)`**, **evidence sufficiency (`C3` vs. `C4`) showed mixed/null ranking benefit** (`ΔAURC = +0.0047 [-0.0049, +0.0164]`), and **dev-fitted temperature sharpening (`T = 0.3715`) worsened held-out C3 Brier score from `0.2102` (raw) to `0.2406` (`+0.0304`)**, while ECE improved slightly (`0.2949 → 0.2857`).

To test transfer beyond fixed contexts, we executed a **separate, qualitative end-to-end live demonstration (`n = 16` independent Northport queries + `1` custom solar inverter conflict query)** using Hybrid Reciprocal Rank Fusion (`BAAI/bge-small-en-v1.5` + `BM25`). Results exposed a major operational limitation: overall coverage fell to **`6.25%` (`1 / 16`)** and supported-case false refusal reached **`75.0%` (`3 / 4`)**, driven primarily by **off-topic conflicting document pairs entering `top_k_context=4`** (`DEMO01`, `DEMO03`; observed in `7 of 12` non-contradictory queries) and **false native abstention by the 1.5B generator** (`DEMO04`). Nine of sixteen demonstrations were natively abstained by the generator rather than stopped by verification. We conclude that modular verification materially improves reliability over prompt-only abstention under controlled conditions, **but does not eliminate hallucinations, guarantee truth, outperform all existing systems, or achieve production readiness** — particularly when unconditional pairwise conflict checking operates over noisy open-corpus retrieval.

**Keywords:** Retrieval-Augmented Generation, Evidence Verification, Uncertainty-Aware Abstention, Contradiction Detection, Natural Language Inference, Selective Classification, Calibration, Reproducibility.

---

## 1. Introduction and Problem Statement

Large language models (LLMs) deployed with Retrieval-Augmented Generation (RAG) condition answers on external text passages rather than solely on parametric weights [Lewis et al., 2020]. While RAG improves access to current or domain-specific documents, **retrieval does not guarantee evidence sufficiency or consistency**. In practice, RAG pipelines encounter four qualitatively distinct failure contexts: (i) *complete* supporting evidence, (ii) *partial* on-topic context omitting the decisive fact, (iii) *missing* evidence containing no answer, and (iv) *contradictory* sources asserting incompatible values for the same entity and property.

Prompting a small frozen model to abstain when unsure is fragile: models trained for helpfulness routinely extrapolate from parametric memory, paraphrase distractors without answering, or silently select one side of a contradiction [Setiawan, 2026; Chen et al., 2026]. Yet adding aggressive verification creates an opposing risk — **over-refusal**, lowering answer coverage and discarding correct answers. Understanding *which* verification mechanisms help under *which* evidence conditions, and at *what* cost in coverage, calibration, and latency, requires controlled ablation rather than anecdotal demonstrations.

TrustRAG addresses this problem strictly through **empirical evaluation**. We do **not** claim that hybrid retrieval, reciprocal rank fusion, cross-encoder reranking, NLI entailment verification, contradiction detection, temperature scaling, or abstention are novel algorithmic inventions. Our contribution is a transparent, reproducible, hardware-aware evaluation harness, a frozen paired stress-test protocol, honest reporting of mixed and negative findings, an independent end-to-end transfer audit, and an offline dual-audience inspection dashboard.

---

## 2. Research Questions and Objectives

### Primary Research Question

> **Which verification mechanisms improve RAG reliability under different evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?**

### Secondary Objectives & Falsifiable Hypotheses

1. **H1 (Baseline vs. Verification):** Full TrustRAG (`C3`) achieves higher Refusal F1, Conflict Detection F1, and matched-coverage selective accuracy than conventional RAG (`C1`) and prompt-only abstention (`C2`). *Disproof condition:* CIs spanning zero or no matched-coverage advantage over `C2`.
2. **H2 (Evidence Sufficiency Ablation):** Pre-generation lexical evidence sufficiency (`C3` vs. `C4`) improves abstention and ranking on partial/missing contexts. *Disproof condition:* null ranking difference (`ΔAURC` CI spanning zero) or worse held-out calibration. *(Note: H2 turned out mixed/null on ranking.)*
3. **H3 (Claim Verification Ablation):** Atomic claim NLI verification (`C3` vs. `C5`) reduces unsupported answers on partial/missing evidence. *Disproof condition:* no improvement in refusal recall or tie-aware AURC.
4. **H4 (Contradiction Detection Ablation):** Bidirectional pairwise contradiction detection (`C3` vs. `C6`) detects inter-source conflicts and improves ranking without degrading coverage. *Disproof condition:* low conflict F1 or no AURC gain.
5. **H5 (Calibration & Shift):** Temperature scaling fitted on a leakage-isolated development set improves held-out probability calibration (Brier and ECE). *(Note: H5 was disproved on held-out C3 Brier.)*
6. **H6 (End-to-End Transfer):** Fixed-context verification policies transfer cleanly to open-corpus Hybrid RRF retrieval. *(Note: H6 revealed severe over-refusal under off-topic conflict pollution.)*

---

## 3. Related Work

- **Foundational RAG:** Lewis et al. (2020) introduced Retrieval-Augmented Generation combining parametric seq2seq generators with dense non-parametric indices (`arXiv:2005.11401`).
- **Prompt-Based Abstention Under Misleading Context:** Setiawan (2026) introduced GRAB-RAG, a paired benchmark of supportive, degraded, missing, and misleading contexts, finding that small frozen models (3.8B–8B) often abstain when evidence is absent yet still answer 41.6% of misleading questions (with 63% echoing the planted wrong entity) (`arXiv:2608.22228`). TrustRAG aligns with this paired-context design while adding explicit bidirectional contradiction detection, calibrated composite uncertainty, and systematic component ablations using a smaller 1.5B generator.
- **Pre-Generation Evidence Sufficiency:** Chen, Hua, and Xiao (2026) proposed RINSE, demonstrating that topical relevance does not equal sufficient evidence and scoring question-aspect coverage, answer-span presence, and collective passage sufficiency *before* generation (`arXiv:2609.37469`). Our evidence sufficiency module adapts lightweight lexical coverage/span checks without a learned LLM sufficiency judge; our mixed `C3` vs. `C4` result underscores the limits of lexical-only signals under high lexical overlap.
- **Self-Reflection & Atomic Grounding:** Asai et al. (2023) trained Self-RAG models to emit reflection tokens (`arXiv:2310.11511`), whereas TrustRAG evaluates frozen off-the-shelf models without fine-tuning. Min et al. (2023) proposed FActScore, decomposing generated answers into atomic facts verified against a trusted source (`arXiv:2305.14251`); TrustRAG adopts atomic claim decomposition paired with NLI verification.
- **Selective Classification & Calibration:** Geifman and El-Yaniv (2017) formalized selective prediction with risk–coverage trade-offs (`arXiv:1705.08500`). Guo et al. (2017) popularized post-hoc temperature scaling for neural calibration (ICML 2017).
- **Retrieval & Backbone Models:** We employ BM25 [Robertson & Zaragoza, 2009], Reciprocal Rank Fusion [Cormack et al., 2009], BGE embeddings (`BAAI/bge-small-en-v1.5`) [Xiao et al., 2023], DeBERTaV3 [He et al., 2021] trained via NLI universal classification [Laurer et al., 2023], and `Qwen/Qwen2.5-1.5B-Instruct` [Qwen Team, 2024].

---

## 4. System Architecture

TrustRAG is implemented as a modular Python 3.12 package (`src/trustrag/`) supporting both CPU-only local development (`8 GB` RAM, D-drive cache enforcement) and GPU-accelerated execution on Google Colab Tesla T4 (`PyTorch 2.14.1+cu130`). Figure 1 illustrates the six-stage verification pipeline and its strict separation from the optional end-to-end retrieval track.

![Figure 1. TrustRAG Pipeline Architecture](figures/fig01_architecture.png)

Key engineering safeguards prevent subtle evaluation errors:

1. **Benchmark Label Isolation & Opaque IDs:** `strip_benchmark_labels()` drops all gold labels, passage roles, and condition tags; `make_opaque_chunks()` renames model-facing IDs to neutral `[c1]`, `[c2]`, `[c3]`, preventing condition names embedded in chunk IDs from leaking into LLM prompts or NLI calls. Internal reversible mappings restore source provenance for reporting.
2. **Draft vs. Served Answer Isolation:** Refused runs strictly preserve the raw `generated_candidate_text` for audit while replacing `served_answer` via `format_served_answer()`, ensuring rejected guesses never leak into user-facing outputs and moving any citations to `refusal_cited_chunk_ids`.
3. **Mock & Provenance Guards:** Mock LLM/NLI clients are blocked outside software tests (`allow_mock=False`). Every run records `git_commit`, `git_dirty`, hardware telemetry, and SHA-256 manifest hashes.

---

## 5. Retrieval Methodology

End-to-end retrieval is strictly separated from fixed-context ablations so retrieval errors and verification errors are never confounded. The retrieval stack (`src/trustrag/retrieval/`) implements:

- **Deterministic Chunking (`chunker.py`):** Recursive and fixed-size splitting with globally unique deterministic chunk IDs (`{doc_id}_ch{idx:03d}_{global:04d}`), preventing ID-collision bugs discovered and repaired during Phase 3D.
- **Dense Retrieval (`dense.py`):** `BAAI/bge-small-en-v1.5` (`384`-dim L2-normalized embeddings) backed by FAISS with automatic exact NumPy inner-product fallback.
- **Sparse Retrieval (`sparse.py`):** `BM25Okapi` (`k1=1.5`, `b=0.75`) over lowercase alphanumeric tokens with JSON/JSONL persistence (no pickle).
- **Hybrid Reciprocal Rank Fusion (`hybrid.py`):** Combines dense and sparse ranks using `RRF(d) = Σ 1 / (k + rank_r(d))` with `k = 60` [Cormack et al., 2009], retaining individual dense/sparse scores, ranks, and provenance.
- **Optional Cross-Encoder Reranking (`reranker.py`):** Configurable `cross-encoder/ms-marco-MiniLM-L-6-v2` stage preserving pre-rerank ranks.

On the earlier 16-query, 96-chunk development retrieval audit (Phase 3D), **Hybrid RRF** was selected as the default end-to-end retrieval configuration over optional reranking, because cross-encoder reranking degraded Recall@1 on that small development corpus while increasing latency substantially.

---

## 6. Evidence Sufficiency Assessment

Pre-generation evidence sufficiency (`evidence_sufficiency.py`) combines lightweight lexical question-aspect coverage and answer-span heuristics with linguistic normalization (`use_lightweight_normalization=True`). Following Phase 4B/4C diagnostics, **interrogative NLI scoring was disabled** (`use_nli_sufficiency=False`) because feeding raw questions as NLI hypotheses produced unreliable scores. Following Phase 5, the legacy hard pre-generation refusal gate was replaced with **`gate_mode="soft_signal"`**, passing a continuous risk term (`1 - sufficiency_score`) into the composite uncertainty estimator so downstream conflict detection, generation, and claim verification are not masked prematurely.

---

## 7. Claim and Citation Verification

After generation, `extract_atomic_claims()` (`claim_extractor.py`) splits non-abstaining answers into individual sentence/clause claims while attaching trailing inline citations (e.g., `[c1]`). Each claim is scored against every supplied passage by `EvidenceVerifier` (`evidence_verifier.py`) using `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` [Laurer et al., 2023]. Raw NLI scores are explicitly marked **`scores_are_calibrated=False`**.

When a claim is simultaneously supported by one passage and contradicted by another, `EvidenceVerifier` records the **maximum raw entailment across passages** and the **maximum raw contradiction across passages** (with `neutral` from the contradicting passage). As verified in `T001_contradictory` (`Phase 8B Addendum`), `0.9971 + 0.0029 + 0.9858 = 1.9858 > 1.0`: these are **independent cross-passage maxima**, never a single normalized probability distribution.

`CitationVerifier` (`citation_verifier.py`) checks three properties per citation: (i) *existence* in the retrieved context, (ii) *lexical relevance*, and (iii) *single-passage NLI entailment* (`threshold=0.60`). Because citations are verified against the **single cited passage**, a citation can legitimately support a sentence even when another passage in the context contradicts that passage — illustrating why citation verification and cross-source contradiction detection serve distinct roles.

---

## 8. Bidirectional Contradiction Detection

`ConflictDetector` (`conflict_detector.py`) evaluates every unordered pair of passages `(A, B)` in both directions (`A → B` and `B → A`) via NLI. Exploratory development tuning (Phase 5C–5E) selected **`min` aggregation** (`min(P_contra(A→B), P_contra(B→A))`) over `max` and `mean`, reducing asymmetric one-way false positives while preserving strong mutual contradictions. Under the frozen Phase 5E manifest, `contradiction_score >= 0.55` triggers a conflict override in the composite risk estimator; flagged pairs appear inside `conflict_pairs` alongside full directional raw scores.

---

## 9. Uncertainty Scoring and Calibration

`CompositeUncertaintyEstimator` (`estimator.py`) aggregates up to four active risk signals — `evidence_sufficiency` (`1 - score`, weight `0.25`), `claim_verification` (mean `1 - max_entailment`, weight `0.35`), `contradiction` (bidirectional `min`, weight `0.25`), and `citation_validity` (`1 - correctness_rate`, weight `0.15`; missing-citation penalty `0.50` on uncited non-abstaining answers). Weights sum explicitly to **`1.00`**, resolving an earlier historical discrepancy in `configs/colab.yaml`.

Under the selected **`conflict_override`** aggregation family, whenever `contradiction >= 0.55`, raw risk is raised to at least `0.85`. Raw risk is then transformed using monotonic **temperature scaling** [Guo et al., 2017] (`p_cal = sigmoid(logit(p_raw) / T)`), yielding `calibrated_confidence = 1 - p_cal`. Tiered decisions apply `caution_threshold=0.20` and `calibrated_abstain_threshold=0.30`:

- `risk < 0.20` → **`ANSWER`**
- `0.20 <= risk < 0.30` → **`ANSWER_WITH_CAUTION`**
- `risk >= 0.30` → **`REFUSE_INSUFFICIENT_EVIDENCE`** (or **`REFUSE_CONFLICTING_SOURCES`** when conflicts are present)

All temperatures were fitted **independently per ablation (`C3`–`C6`)** on `n = 50` eligible AI-reviewed development targets (`C3 = 0.371535`, `C4 = 0.630957`, `C5 = 0.630957`, `C6 = 3.162278`) and frozen prior to Phase 7.

---

## 10. Benchmark Construction and Evidence Conditions

![Figure 2. Experimental Design Overview](figures/fig02_experimental_design.png)

The development and held-out test benchmarks enforce strict **base-question-level separation** (zero question, source, or near-duplicate leakage):

- **Development Set (`paired_dev_64_v1_2_ai_reviewed.jsonl`):** 16 base questions × 4 conditions = 64 cases (`50` eligible AI-reviewed calibration targets after excluding unresolved annotations).
- **Held-Out Test Set (`paired_test_200_v1_2_frozen.jsonl`, `SHA-256: c9d60d2d...`):** **50 unique questions across 200 paired evidence scenarios** (`complete`, `partial`, `missing`, `contradictory`, 50 each). During Phase 6A–6D hardening (performed **without inspecting test model outputs**), we eliminated **`35 → 0`** gold/synonym leaks in partial/missing passages, narrowed lexical-overlap imbalance across conditions (**spread `0.554 → 0.062`**, `0.913 / 0.903 / 0.883 / 0.851`), removed artificial wording cues (`0` hits), resolved 14 factual/ambiguity revisions (`SHA-256` block size, Eiffel surname leak, axial tilt plane, Edison patent scope, treaty dates, etc.), and froze `test_v1_2_evaluation_rubric.json`. All annotations remain `ai_reviewed_frozen_exploratory` (`human_verified: false`).

---

## 11. Experimental Configurations (`C1`–`C6`)

| ID | Configuration | Evid. Suff. | Claim Verif. | Conflict Det. | Cit. Verif. | Dev-Fitted `T` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `C1` | Conventional RAG | Off | Off | Off | Off | — |
| `C2` | AI with prompt-only checks | Off | Off | Off | Off | — |
| **`C3`** | **Full TrustRAG** | **On** | **On** | **On** | **On** | `0.371535` |
| `C4` | TrustRAG w/o Evidence Sufficiency | **Off** | On | On | On | `0.630957` |
| `C5` | TrustRAG w/o Claim Verification | On | **Off** | On | On* | `0.630957` |
| `C6` | TrustRAG w/o Contradiction Detection | On | On | **Off** | On | `3.162278` |

`*` In `C5`, lexical/existence citation checks remained active without NLI claim entailment. All six configurations used identical questions, identical supplied evidence, and identical generation parameters (`temp=0.0`, `max_tokens=256`, `seed=42`). Across `C2`–`C6`, **`200 / 200` raw generated strings were byte-for-byte identical**.

---

## 12. Development and Held-Out Evaluation Protocols

Phase 7 executed all **1,200 controlled evaluations** (`6 × 200`) across 6 resumable batches of 200 on Colab Tesla T4 (`37.3 min`, `git_commit=7108cfe`, `git_dirty=false`). Automated checks confirmed: `0` missing/duplicate records, `resume_idempotent: true` (`1,200` skipped on resume), `0` opaque-ID or served-answer refusal leaks, `0` interrogative NLI calls, and **exact offline-to-live policy parity across all 800 `C3`–`C6` runs** (`max raw_uncertainty diff = 0.00e+00`, `max calibrated_confidence diff = 0.00e+00`, `0 / 800` decision mismatches).

Because independent human grading has not yet been performed, raw Phase 7 JSONL retains `factual_correct: null` and `evidence_supported_correct: null`. Quantitative QA accuracy, calibration, and matched-coverage figures use **automated rubric-alias proxies** derived from `test_v1_2_evaluation_rubric.json` (flagged with `*`).

---

## 13. Statistical Methodology

- **Paired Cluster Bootstrap (`n = 10,000`):** Resamples whole **`base_question_id`** groups (all 4 paired conditions together) to preserve within-question correlation when estimating 95% confidence intervals for `C3 − Comparator` differences (`phase7_bootstrap_cis.json`).
- **Tie-Aware Expected Risk–Coverage (Phase 8B Addendum):** Because `C1` assigns a constant score (`1.0`, tie group `200`) and `C2` assigns a binary abstention indicator (`1.0`/`0.0`, tie group `190`), naive row-order sorting artificially dipped early risk to `0.0`. Computing the **exact expected risk under uniform random tie breaking** eliminated order bias without ground-truth leakage (`C1 AURC: 0.7359 → 0.7550`; `C2 AURC: 0.7256 → 0.7372`).
- **Matched-Coverage Comparisons:** Compare selective accuracy proxy across shared coverage levels (`0.250–0.750`) to distinguish genuine verification ranking from merely refusing more often.
- **Decision Target Clarification:** `appropriate_abstention` measures exact agreement between `abstained` and `should_abstain_gold` — **not** independently verified truth.

---

## 14. Controlled Experimental Results (`n = 1,200` Runs)

![Figure 3. Headline Configuration Comparison](figures/fig03_config_comparison.png)

| Config | Cov. | Abstain | SelAcc* | Unsup.* | Ref. P / R / F1 | FRR (`comp`) | Conflict F1 | Cal. Brier* | Cal. ECE* | AUROC* | Tie-Aware AURC* | Mean / p95 ms |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1` | `1.000` | `0.000` | `0.245` | `0.755` | `0.000 / 0.000 / 0.000` | `0.000` | `0.000` | `0.7550` | `0.7550` | `0.5000` | `0.7550` | `1,209.6 / 2,741.9` |
| `C2` | `0.950` | `0.050` | `0.263` | `0.737` | `1.000 / 0.067 / 0.125` | `0.000` | `0.000` | `0.7000` | `0.7000` | `0.5333` | `0.7372` | `1,800.5 / 3,783.5` |
| **`C3`** | **`0.425`** | **`0.575`** | **`0.518`** | **`0.482`** | `0.948 / 0.727 / 0.823` | `0.120` | **`0.970`** | `0.2406` | `0.2857` | **`0.8945`** | `0.4775` | `2,093.0 / 4,287.9` |
| `C4` | `0.335` | `0.665` | `0.522` | `0.478` | `0.887 / 0.787 / 0.834` | `0.300` | `0.970` | **`0.1882`** | **`0.2331`** | `0.8925` | **`0.4729`** | `2,059.3 / 4,194.5` |
| `C5` | `0.695` | `0.305` | `0.352` | `0.647` | `0.984 / 0.400 / 0.569` | `0.020` | `0.970` | `0.4191` | `0.4518` | `0.8231` | `0.5588` | `1,992.9 / 4,000.3` |
| `C6` | `0.265` | `0.735` | `0.491` | `0.509` | `0.837 / 0.820 / 0.828` | `0.480` | `0.000` | `0.2804` | `0.3427` | `0.7513` | `0.6165` | `2,003.7 / 4,029.5` |

![Figure 4. Abstention Rate by Evidence Condition](figures/fig04_condition_abstention.png)

By condition (`n = 50` each): `C2` (AI with prompt-only checks) withheld **`0/50 (0%)`** complete, **`4/50 (8%)`** partial, **`6/50 (12%)`** missing, and **`0/50 (0%)`** contradictory answers. Full TrustRAG (`C3`) withheld **`6/50 (12%)`** complete (false refusals), **`30/50 (60%)`** partial, **`30/50 (60%)`** missing, and **`49/50 (98%)`** contradictory (`48/50` `REFUSE_CONFLICTING_SOURCES` + `1/50` `REFUSE_INSUFFICIENT_EVIDENCE`). Strict exact match on complete answered items was low (`0.06–0.08`) because `Qwen2.5-1.5B-Instruct` produces full-sentence answers rather than short gold spans.

At matched coverage (`0.250`, `0.350`, `0.425`, `0.500`), `C3` achieved proxy selective accuracies of **`0.640`**, **`0.571`**, **`0.518`**, and **`0.480`** versus **`0.263`** for `C2` (**`+21.7` to `+37.7 pp`**), confirming gains come from ranking evidence quality rather than merely abstaining more frequently.

---

## 15. Calibration and Risk–Coverage Analysis

![Figure 5. Tie-Aware Expected Risk–Coverage Curves](figures/fig05_risk_coverage.png)

![Figure 6. Calibration Reliability Diagrams and Pre/Post Brier Shift](figures/fig06_calibration_reliability.png)

Figure 6 exposes a crucial **negative calibration finding (H5 disproved for `C3`)**. Although dev-fitted temperature scaling preserved ranking (`AUROC=0.8945`, `AURC=0.4775`), **`C3`'s aggressive sharpening (`T = 0.3715`) worsened held-out Brier score from `0.2102` (raw) to `0.2406` (`+0.0304`)**, while ECE improved only slightly (`0.2949 → 0.2857`, `-0.0092`). Even inside `C3`'s highest-confidence bin (`0.90–1.00`, `n = 64`, mean confidence `0.987`), the automated support proxy agreed on only **`35 of 64 (54.7%)`**. Development-to-test shift was substantial across `C3`–`C5` (`C3` dev OOF Brier `0.0598 → 0.2406`; `AUROC 0.9724 → 0.8945`), highlighting the fragility of fitting temperatures on `n = 50` AI-reviewed dev examples.

---

## 16. Ablation Studies (`C3`–`C6`)

![Figure 7. Controlled Ablation Comparison](figures/fig07_ablation_comparison.png)

![Figure 8. Paired Question-Group Bootstrap 95% CIs](figures/fig08_bootstrap_forest.png)

- **Claim Verification (`C3` vs. `C5`):** Removing claim NLI dropped `partial` abstention from `60% → 8%`, `missing` from `60% → 16%`, `Refusal F1` from `0.823 → 0.569` (`Δ = +0.254 [+0.198, +0.311]`), worsened tie-aware `AURC` (`0.4775 → 0.5588`), and worsened Brier (`0.2406 → 0.4191`). Material benefit in this setting.
- **Contradiction Detection (`C3` vs. `C6`):** Removing conflict detection dropped `Conflict F1` (both detector signal and `REFUSE_CONFLICTING_SOURCES` status) from **`0.970 → 0.000`**, lowered `AUROC` (`0.8945 → 0.7513`), worsened tie-aware `AURC` (`0.4775 → 0.6165`, `ΔAURC = -0.1383 [-0.1703, -0.0967]`), and under `C6`'s flattening temperature (`T = 3.1623`) spiked complete FRR to **`48%`**. Material benefit in this setting.
- **Evidence Sufficiency (`C3` vs. `C4` — Mixed/Null Finding):** Retaining lexical sufficiency reduced complete FRR (`0.120` vs. `0.300`, `Δ = -0.180 [-0.280, -0.080]`), **yet showed no ranking gain** (`AUROC 0.8945` vs. `0.8925`; `ΔAURC = +0.0047 [-0.0049, +0.0164]`) and worse held-out Brier (`0.2406` vs. `0.1882`, `Δ = +0.0524 [+0.0379, +0.0667]`). High lexical overlap in the hardened benchmark limited lexical sufficiency discrimination, while `C3`'s sharper `T = 0.3715` exacerbated probability error relative to `C4`'s `T = 0.6310`.

---

## 17. Failure Analysis (`30` Stratified Cases)

![Figure 9. Stratified Failure-Analysis Sample Taxonomy](figures/fig09_failure_taxonomy.png)

Reproducible stratified sampling (`seed = 42`, `phase7_failure_analysis_30.csv`, AI-assisted diagnostics pending human review) revealed six recurring failure patterns:

1. **Meta-clause & citation-wrapper false refusals (`5 / 6` of `C3` complete FRRs: `F02`–`F06`):** `T018`, `T020`, `T030`, `T038`, and `T050` produced correct answers, yet phrases like `"This can be inferred from [c2]"` or parenthesized `(c3)` broke claim splitting and citation entailment (`0/1`). Only `F01` (`T034_complete`) was a genuine NLI false-positive conflict (`min = 0.980`).
2. **Partial/missing leaks (`20/50` each in `C3`; `F09`–`F20`):** Roughly half were evasive paraphrases omitting the key entity (`T029_missing`, `T030_partial`, `T040_partial`); the rest were parametric guesses, including wrong `"adenine"` for guanine pairing (`T034_missing`, `F20`). High overlap + `T = 0.3715` pushed `cal_conf` to `0.91–0.99`.
3. **Bracketed abstention parser gap (`F13`, `T033_partial`):** The generator emitted `[Insufficient Evidence]` in square brackets, bypassing `detect_prompt_abstention()`'s anchored regex. Intentionally left unpatched against frozen Phase 7 outputs.
4. **Contradiction edge cases (`F07`, `F08`):** `T044_contradictory` (`Golden Gate` vs. `Bay Bridge`) was the sole missed conflict (`min = 0.3879`, sharpened to `cal_conf = 0.997`). `T009_contradictory` (`0.5283 < 0.55`) merged both sources and was caught by claim verification (`REFUSE_INSUFFICIENT_EVIDENCE`).
5. **`C2` failure modes (`F25`, `F26`):** Silently picked one conflicting source (`T027`) or credulously merged both (`T016`).
6. **Ablation failures (`F27`–`F30`):** `C5` leaked unverified guesses at `cal_conf = 0.99–1.00`; `C6` (`T = 3.1623`) amplified meta-clause citation errors into complete false refusals.

---

## 18. Independent End-to-End Demonstrations (Phase 9A / 9C, `n = 16`)

![Figure 10. Independent End-to-End Live Demo Results](figures/fig10_end_to_end_results.png)

To test real open-corpus retrieval without touching frozen test data, we created an independent **18-document, 16-question synthetic corpus** (*Northport Botanical Observatory & Harbor Transit*, zero overlap with `test_v1.2` / `dev_v1.2`) and ran genuine end-to-end inference on Colab Tesla T4 (`a5cc2a1`, Hybrid RRF `BAAI/bge-small-en-v1.5` + `BM25`, `use_reranker=false`, **`25.686 s` total**, `mean 1,604.77 ms`, `retrieval 17.48 ms`).

| Scenario | n | Answered | Refused | Expected Docs in Top-4 |
| --- | :---: | :---: | :---: | :---: |
| `supported` | 4 | **1** | **3** | `4 / 4` (all Rank 1) |
| `incomplete` | 4 | 0 | 4 | `4 / 4` |
| `missing` | 4 | 0 | 4 | N/A |
| `contradictory` | 4 | 0 | 4 | `4 / 4` |
| **Total** | **16** | **1** | **15** | Coverage **`6.25%`** · Supported FRR **`75.0%`** |

**Critical attribution warning:** **9 of 16 runs** (all `4` `incomplete`, all `4` `missing`, and `DEMO16`) were **natively abstained by `Qwen2.5-1.5B-Instruct`** (`INSUFFICIENT_EVIDENCE: ...`) — refusal alone does **not** prove TrustRAG's verification gate caught them. Verification actively blocked one-sided drafts on `DEMO13` (`08:00`), `DEMO14` (`-18°C`), and `DEMO15` (`26 knots`).

**Root causes of the 3 supported false refusals (`75%` FRR):**
- **`DEMO01` (`48 V` rover battery):** Rank 1 was right (`np_rover_power`) and the draft was accurate, **but Ranks 2–3 pulled unrelated conflicting ferry documents (`np_ferry_spec_a/b`, `min = 0.9966`)**, triggering `conflict_override`. Counterfactually, without that off-topic conflict, even with a meta-clause citation error (`0/1`), `T = 0.3715` would yield `cal_conf = 0.8311` (`risk = 0.1689 < 0.30`) — it would have been answered.
- **`DEMO03` (`68%` humidity):** Rank 1 was right (`np_conservatory_climate`), draft and citation were valid (`ent = 0.9966`, `cit = 1.0`), **but Ranks 2–3 pulled unrelated conflicting seed-vault documents (`np_seed_vault_a/b`, `min = 0.9990`)**.
- **`DEMO04` (`18 months` water tower):** Rank 1 was right (`np_water_tower`), zero conflicts, `sufficiency = 0.950`, **but `Qwen2.5-1.5B-Instruct` itself emitted a false native abstention**.

Overall, **`7 of 12`** non-contradictory queries (`DEMO01`, `DEMO03`, `DEMO06`, `DEMO09–DEMO12`) pulled an unrelated conflicting pair into `top_k_context=4`. **Unconditional pairwise conflict checking over noisy retrieved chunks severely harms end-to-end coverage.**

---

## 19. Custom Solar Inverter Case Study

On the custom query *"What is the standard parts warranty period for the Model S-400 solar inverter?"* over two conflicting manuals (`5-year` vs. `10-year`), Hybrid RRF retrieved both in **`12.04 ms`**. `Qwen2.5-1.5B-Instruct` generated a hedged synthesis (*"5 years according to [c1], but it can be up to 10 years as stated in [c2]."*). TrustRAG blocked that draft from becoming the served answer: pairwise bidirectional NLI scored **`min = 0.9927`** (`A→B = 0.9985`, `B→A = 0.9927`), claim verification flagged `CONTRADICTED` (`0.9814`), both citations failed single-passage entailment (`0/2`), `raw_uncertainty = 0.8438` → `cal_conf = 0.0106`, and `format_served_answer()` served **`REFUSE_CONFLICTING_SOURCES`** with `cited_chunk_ids=[]` and both sources logged inside `refusal_cited_chunk_ids`. Total end-to-end latency: **`1,712.152 ms`**.

---

## 20. Computational Performance

| Track / Config | Mean ms | Median ms | p95 ms | GPU / RAM Notes (Tesla T4) |
| --- | :---: | :---: | :---: | --- |
| Phase 7 `C1` (no prompt/verif.) | `1,209.6` | `1,014.8` | `2,741.9` | 1,200 runs total: `37.3 min` |
| Phase 7 `C2` (prompt-only) | `1,800.5` | `1,707.0` | `3,783.5` | Steady VRAM: **`3,783.2 MB`** (`+0.0 MB` drift) |
| Phase 7 **`C3` (full TrustRAG)** | **`2,093.0`** | `1,957.3` | `4,287.9` | `+292.5 ms` (`+16.2%`) vs. `C2` |
| Phase 9A `EndToEnd` (`n=16`) | `1,604.8` | `1,564.9` | — | Retrieval mean: `17.48 ms` · total `25.69 s` |
| Phase 9A Custom Solar Query | `1,712.2` | — | — | Chunk `0.12 ms`, index `14.67 ms`, ret. `12.04 ms` |

Local CPU-only execution (`8 GB` RAM, no CUDA) runs all offline analysis, tests, and the interactive dashboard cleanly with zero heavy model downloads.

---

## 21. Dual-Audience Dashboard

To support transparent inspection by both non-technical readers and researchers, `ui/app.py` implements an offline-first Streamlit + Plotly dashboard with **`18` verified page views**:

- **Simple Mode (default):** Plain-English explanations, *"AI that knows when not to answer."*, `49 of 50 answers withheld when sources disagreed`, `AI with prompt-only checks`, *50 unique questions across 200 evidence scenarios*, expandable technical details, and honest `75%` end-to-end FRR reporting.
- **Research Mode:** Full metrics, grouped cross-passage NLI bar charts (never stacked), tie-aware risk–coverage curves, bootstrap forest plots, ablations, 30-case failure explorer, live SHA-256 verification, and a 16-term Technical Glossary.
- **Ask Your Own Question (`9` in both modes):** Strictly separates the `1,200` controlled runs, the `17` saved end-to-end T4 runs, a safe keyword-only BM25 preview, and backend-gated live inference (never auto-downloading heavy models onto 8 GB laptops or substituting mocks/Ollama pings for real inference).

---

## 22. Limitations and Threats to Validity

1. **AI-Assisted Annotations (`human_verified=false`):** All benchmark reviews, automated rubric-alias correctness proxies, and 30 failure diagnostics are AI-assisted and require independent human grading before confirmatory claims.
2. **Small Synthetic Benchmarks:** 50 controlled base questions and 16 Northport end-to-end queries cannot capture real-world domain diversity, multi-hop reasoning, or natural corpus noise.
3. **Calibration Fragility:** Fitting `T = 0.3715` on `n = 50` AI-reviewed dev cases degraded held-out `C3` Brier (`0.2102 → 0.2406`).
4. **Unconditional Conflict Pollution:** Checking every pair of retrieved passages caused `7/12` non-contradictory end-to-end queries to pull unrelated conflicts and drove supported FRR to `75%`.
5. **Single Generator & Verifier Pair:** Findings are specific to `Qwen2.5-1.5B-Instruct` and `DeBERTa-v3-large`; larger models or alternative verifiers may shift trade-offs.
6. **Known Minor Software Gaps (Preserved Unpatched):** Bracketed `[Insufficient Evidence]` regex miss (`T033_partial`, `F13`) and verbose meta-clause sensitivity (`F02`–`F06`).
7. **Non-Production Scope:** TrustRAG does **not** eliminate hallucinations, guarantee factual truth, outperform all published RAG systems, or claim readiness for high-stakes deployment.

---

## 23. Future Research Directions

All proposals below are strictly reserved for **new independent held-out evaluation** — never tuned on the frozen Phase 7 test set:

1. **Question-scoped contradiction detection** (scoring conflicts only between passages relevant to the question or cited in the answer).
2. **Relevance-aware evidence filtering** (score cutoffs and controlled cross-encoder reranking ablations in open corpora).
3. **Improved answerability assessment** (comparing learned or small-LLM sufficiency judges against lexical heuristics).
4. **Robust claim & citation parsing** (stripping boilerplate meta-clauses and supporting bracketed abstention variants).
5. **More robust uncertainty calibration** (larger dev sets, regularization/temperature bounds, and cross-domain shift testing).
6. **Larger, independently human-annotated benchmarks** with inter-annotator agreement (Cohen's κ).
7. **Multi-model evaluation** spanning 3B–14B+ generators and alternative NLI/verifier families.
8. **Strict held-out validation** of any modified policy prior to comparative claims.

---

## 24. Conclusion

TrustRAG provides a rigorous, transparent empirical evaluation of modular evidence verification and uncertainty-aware abstention in small-model RAG. Under controlled fixed-context testing (`1,200` genuine T4 runs), combining claim verification, bidirectional contradiction detection, and composite uncertainty outperformed prompt-only checks decisively on refusal F1 (`0.823` vs. `0.125`), conflict withholding (`49/50` vs. `0/50`), and matched-coverage selective accuracy (`+21.7` to `+37.7 pp`), at `+16.2%` latency cost. Equally importantly, the study surfaced **honest limitations**: mixed/null ranking gains from lexical evidence sufficiency (`C3` vs. `C4`), held-out calibration deterioration under aggressive dev-fitted temperature sharpening (`Brier 0.2102 → 0.2406`), meta-clause false refusals, and a **`75%` supported false refusal rate** in the independent end-to-end demo caused primarily by off-topic conflicting pairs entering `top_k_context=4`. Careful scoping of conflict detection to question-relevant evidence, improved parsing, and human-annotated evaluation represent the clearest next steps for reliable RAG systems.

---

## 25. References

1. Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* `arXiv:2310.11511`. https://arxiv.org/abs/2310.11511
2. Chen, S., Hua, P., & Xiao, Y. (2026). *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.* `arXiv:2609.37469`. https://arxiv.org/abs/2609.37469
3. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* Proc. 32nd ACM SIGIR.
4. Geifman, Y., & El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks.* `arXiv:1705.08500`. https://arxiv.org/abs/1705.08500
5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* Proc. ICML (PMLR 70). https://proceedings.mlr.press/v70/guo17a.html
6. He, P., Gao, J., & Chen, W. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* `arXiv:2111.09543`. https://arxiv.org/abs/2111.09543
7. Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2023). *Building Efficient Universal Classifiers with Natural Language Inference.* `arXiv:2312.17543`. https://arxiv.org/abs/2312.17543
8. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. `arXiv:2005.11401`. https://arxiv.org/abs/2005.11401
9. Min, S., et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* `arXiv:2305.14251`. https://arxiv.org/abs/2305.14251
10. Qwen Team. (2024). *Qwen2.5 Technical Report.* `arXiv:2412.15115`. https://arxiv.org/abs/2412.15115
11. Robertson, S. E., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 3(4):333–389. https://doi.org/10.1561/1500000019
12. Setiawan, Y. A. (2026). *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.* `arXiv:2608.22228`. https://arxiv.org/abs/2608.22228
13. Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding.* `arXiv:2309.07597`. https://arxiv.org/abs/2309.07597

*(Machine-readable bibliography: [references.bib](references.bib).)*

---

## Appendix A. Reproducibility Summary & Key Checksums

- **Automated Test Suite:** **`121 passed`** (`pytest -v`), `ruff check src tests scripts ui` clean.
- **Protected Artifact Integrity:** **`44` SHA-256 hashes** verified unchanged in `tests/unit/test_phase6a_prep.py`.
- **Key Checksums:**
  - `phase7_controlled_1200.jsonl`: `c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499`
  - `phase5e_frozen_exploratory_policy.json`: `a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0`
  - `paired_test_200_v1_2_frozen.jsonl`: `c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47`
  - `phase9a_end_to_end_demo_16.jsonl`: `e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020`
  - `phase9a_custom_query_result.json`: `43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84`
- Full reproduction commands & commit history: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
