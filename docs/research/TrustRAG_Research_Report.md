# TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation

**Author:** Hameed Ashfaq  
**Document Type:** Independent Exploratory Technical Report (not peer-reviewed)  
**Repository Baseline Commit:** `c134d1c` (local Git history; Phase 7 run provenance: `7108cfe`; Phase 9A run provenance: `a5cc2a1`)  
**Version:** v1.0 Release-Readiness Revision (Phase 11A) · **Date:** December 2026

> **AI-Assistance & Research Integrity Disclosure:** This is an **independent, exploratory, AI-assisted research project** — not a peer-reviewed publication, with no claimed institutional affiliation, supervisor, or university endorsement. AI assistants contributed to software implementation, benchmark drafting and reconciliation, automated rubric-proxy scoring, failure triage notes, figure generation, and manuscript editing under the author's direction. All quantitative figures derive directly from genuine non-mock Google Colab Tesla T4 artifacts protected by 44 SHA-256 checksums. Raw Phase 7 records retain `factual_correct: null` and `evidence_supported_correct: null`; correctness and calibration figures use **automated rubric-alias proxies** (`human_verified: false`, `confirmatory: false`).

---

## Abstract

Retrieval-Augmented Generation (RAG) reduces reliance on parametric memory, yet compact frozen language models frequently answer when retrieved context is incomplete, missing decisive facts, or contradictory. **TrustRAG** provides a controlled, reproducible empirical evaluation of established verification and abstention techniques — hybrid retrieval, Reciprocal Rank Fusion (RRF), Natural Language Inference (NLI) checking, contradiction detection, and temperature scaling — without claiming them as novel inventions.

We evaluated **six configurations (`C1`–`C6`)** on **50 unique questions across 200 paired evidence scenarios** (`complete`, `partial`, `missing`, `contradictory`; **1,200** genuine Tesla T4 runs using `Qwen/Qwen2.5-1.5B-Instruct` FP16 and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`). Using **10,000-resample paired question-group bootstrap 95% CIs** and non-destructive tie-aware risk–coverage addenda (Phase 8B / 10B), full TrustRAG (`C3`) improved Refusal F1 from `0.125` (`C2`, AI with prompt-only checks) to **`0.823`**, withheld **`49 of 50 (98%)`** contradictory-source answers versus **`0 of 50 (0%)`** for `C2`, and reduced tie-aware AURC from `0.7372` (constructed binary `C2` baseline) to **`0.4775`** (`ΔAURC = -0.2597 [-0.2879, -0.2261]`) for `+292.5 ms` (`+16.2%`) mean latency. Trade-offs were substantial: overall coverage fell from `95.0%` to **`42.5%`**, complete-evidence false refusal reached **`6 of 50 (12.0%)`**, lexical evidence sufficiency (`C3` vs. `C4`) showed **null ranking gain** (tie-aware `ΔAURC = +0.0046 [-0.0050, +0.0165]`), and dev-fitted temperature sharpening (`T = 0.3715`) **worsened held-out `C3` Brier score from `0.2102` (raw) to `0.2406`** (`+0.0304`), while ECE improved slightly (`0.2949 → 0.2857`).

In a separate **qualitative end-to-end live demonstration (`n = 16` independent Northport queries + `1` custom solar inverter query)** using Hybrid RRF (`BAAI/bge-small-en-v1.5` + `BM25`), coverage dropped to **`6.25%` (`1/16`)**, and **three of four supported end-to-end questions were wrongly refused (`75.0%` FRR)**: two (`DEMO01`, `DEMO03`) caused by off-topic conflicting pairs entering `top_k_context=4`, and one (`DEMO04`) by false native generator abstention. Across all 16 demos, **`10 of 16`** involved native generator abstention (`9` challenging + `DEMO04`). All uncertainty outputs are **model-derived risk scores**, not reliable probabilities of truth. TrustRAG does not eliminate hallucinations, guarantee truth, outperform all existing systems, or claim production readiness.

**Keywords:** Retrieval-Augmented Generation, Evidence Verification, Uncertainty-Aware Abstention, Contradiction Detection, Natural Language Inference, Selective Classification, Calibration, Reproducibility.

---

## 1. Introduction and Problem Statement

RAG conditions generation on external passages rather than relying solely on parametric weights [Lewis et al., 2020], yet **topical retrieval does not guarantee evidence sufficiency or internal consistency**. Practical deployments encounter four distinct regimes: *complete* supporting evidence, *partial* on-topic context omitting the decisive fact, *missing* evidence containing no answer, and *contradictory* sources asserting incompatible values for the same entity and property.

Small frozen models instructed to abstain still struggle with misleading or conflicting context [Setiawan, 2026; Chen et al., 2026]. Conversely, aggressive verification causes **over-refusal**, lowering coverage and discarding valid answers. TrustRAG rigorously evaluates *which* mechanisms help under *which* conditions — and at *what* cost in coverage, calibration, and latency — without claiming existing retrieval, NLI, contradiction, or calibration methods as novel inventions.

---

## 2. Research Questions and Pre-Specified Exploratory Hypotheses

> **Primary Research Question:** Which verification mechanisms improve RAG reliability under different evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?

Dated Git history confirms `RESEARCH_DESIGN.md` Section 4 committed `H1`–`H6` at **`fe90ce5` (`2026-12-24T00:15:37+05:30`, Phase 2A)** — before Phase 7 held-out execution and audit (`f3050c5`, `2026-12-25T23:47:27+05:30`) — with identical wording across `fe90ce5..HEAD`. They remain **exploratory** (not formally preregistered confirmatory hypotheses), and minor metric/host adjustments are disclosed explicitly:

- **H1 (Prompt vs. Verification under Conflict):** Under `contradictory` evidence, prompt-only checks (`C2`) still answer frequently, while contradiction detection (`C3` vs. `C6`) lowers wrong-answer rate / raises conflict F1. *Observed:* Supported on controlled test (`C2`: `0/50` refused; `C3`: `49/50` withheld; case-level Conflict F1 `0.970`, pair-level `0.951`).
- **H2 (Evidence Sufficiency Value):** Originally formulated for refusal recall on `missing`/`partial` and early-abstention latency (`C3` vs. `C4`). *Observed:* Mixed / not supported on ranking or latency (`C3` lowered complete FRR `0.300 → 0.120`, yet tie-aware `ΔAURC = +0.0046 [-0.0050, +0.0165]` and `soft_signal` gating removed early-abstention generation savings).
- **H3 (Claim Verification & Grounding):** Originally formulated for unsupported claim rate and citation correctness (`C3` vs. `C5`). *Observed:* Supported in this experimental setting (tie-aware `ΔAURC = -0.0813 [-0.1289, -0.0303]`; citation NLI was disabled in `C5` alongside claim NLI).
- **H4 (Over-Refusal & Coverage Trade-off):** Full TrustRAG (`C3`) lowers selective risk and AURC vs. `C1`/`C2` at lower coverage. *Observed:* Supported (`C3` cov. `42.5%`, `FRR = 12.0%`), though absolute served proxy-correct answers fell `50 → 44` (`C2 → C3`).
- **H5 (Calibration Quality):** Originally formulated for both Brier score and ECE (`C3` vs. raw / ablations). *Observed:* **Not supported on Brier / mixed on ECE** — dev-fitted `T = 0.3715` worsened held-out `C3` Brier (`0.2102` raw → `0.2406` calibrated; `C4` achieved `0.1882`), while `C3` ECE improved slightly (`0.2949 → 0.2857`).
- **H6 (Compute Cost Trade-off):** Originally targeted **CPU** latency (`qwen2.5:1.5b` / `nli-deberta-v3-small`). *Observed (adapted to Colab Tesla T4 GPU):* `+292.5 ms` (`+16.2%`) mean overhead vs. `C2` (`2,093.0` vs. `1,800.5 ms`). Local 8 GB CPU latency for the full `1,200`-run suite was not benchmarked.

*Separate post-hoc exploratory question (Phase 9A/9C):* How cleanly does the frozen fixed-context policy transfer to open-corpus Hybrid RRF retrieval? *Observed:* Severe over-refusal (`6.25%` coverage, `75%` supported FRR) under off-topic conflict pollution.

---

## 3. Related Work

- **Foundational RAG:** Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020 (`arXiv:2005.11401`).
- **Prompt-Based Abstention (GRAB-RAG):** Setiawan (2026), `arXiv:2608.22228`, evaluated small frozen models (3.8B–8B) across supportive, degraded, missing, and misleading contexts. Under explicit abstention prompting, models still **answered `41.6%` of misleading-context questions** (with `63%` of those answers echoing the planted wrong entity verbatim — note: not every answered misleading question should automatically be conflated with an error without inspecting entity accuracy).
- **Pre-Generation Sufficiency (RINSE):** Chen, Hua, and Xiao (2026), `arXiv:2609.37469`, showed topical relevance ≠ sufficient evidence and combined aspect coverage, answer-span presence, and small-LLM collective sufficiency before generation. TrustRAG adapts lightweight lexical coverage/span heuristics without a learned LLM sufficiency judge.
- **Self-Reflection & Atomic Facts:** Asai et al. (2023), *Self-RAG* (`arXiv:2310.11511`); Min et al. (2023), *FActScore* (`arXiv:2305.14251`).
- **Selective Classification & Calibration:** Geifman and El-Yaniv (2017, `arXiv:1705.08500`); Guo et al. (2017, ICML / PMLR 70).
- **Backbones & Retrieval:** BM25 [Robertson & Zaragoza, 2009], RRF [Cormack et al., 2009, DOI `10.1145/1571941.1572114`], C-Pack / BGE embeddings [Xiao et al., 2024, SIGIR '24, DOI `10.1145/3626772.3657878`] (`BAAI/bge-small-en-v1.5`), DeBERTaV3 [He et al., 2021, `arXiv:2111.09543`], universal NLI [Laurer et al., 2023, `arXiv:2312.17543`] (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`), and `Qwen/Qwen2.5-1.5B-Instruct` [Qwen Team, 2024, `arXiv:2412.15115`].

---

## 4. System Architecture

![Figure 1. TrustRAG Pipeline Architecture](figures/fig01_architecture.png)

Engineering safeguards in `src/trustrag/` enforce:
1. **Leakage Checks & Opaque IDs:** `strip_benchmark_labels()` drops gold fields and passage roles; `make_opaque_chunks()` maps model-facing IDs to neutral `[c1]`, `[c2]`, `[c3]`, with reversible internal remapping. **No leakage was detected by the implemented checks** (`0` opaque-ID or served-answer refusal leaks across 1,200 runs).
2. **Draft vs. Served Isolation:** Refused runs preserve raw `generated_candidate_text` for audit while replacing `served_answer` via `format_served_answer()` and placing citations into `refusal_cited_chunk_ids`.
3. **Mock & Provenance Guards:** Mock LLM/NLI clients are rejected unless `allow_mock=True` strictly inside tests.

---

## 5. Retrieval Methodology (Separate End-to-End Track)

The retrieval stack (`src/trustrag/retrieval/`) is strictly separated from fixed-context ablations: deterministic recursive/fixed chunking with globally unique IDs (`{doc_id}_ch{idx:03d}_{global:04d}`), dense `BAAI/bge-small-en-v1.5` (FAISS with exact NumPy fallback), sparse `BM25Okapi` (`k1=1.5`, `b=0.75`), **Hybrid RRF** (`k=60`, default per Phase 3D dev findings), and optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking (OFF in Phase 9A defaults).

---

## 6. Evidence Sufficiency Assessment

`EvidenceSufficiencyChecker` (`evidence_sufficiency.py`) combines normalized lexical question-aspect coverage and answer-span heuristics (`use_lightweight_normalization=True`). Interrogative NLI scoring was disabled (`use_nli_sufficiency=False`) after Phase 4B/4C failures. Since Phase 5, `gate_mode="soft_signal"` passes continuous risk (`1 − score`) into composite uncertainty without prematurely short-circuiting downstream verification.

---

## 7. Claim and Citation Verification

`extract_atomic_claims()` splits non-abstaining drafts into atomic claim sentences attaching trailing `[cN]` tags. `EvidenceVerifier` scores each claim against every supplied passage via `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (raw uncalibrated scores). When a claim is supported by one passage and contradicted by another (`T001_contradictory`), it stores **independent cross-passage maxima** (`entailment=0.9971` from `p2`, `contradiction=0.9858` from `p1`, `neutral=0.0029`; sum `1.9858 > 1.0`) — plotted strictly as grouped bars.

`CitationVerifier` checks existence, lexical relevance, and **single-passage NLI entailment** (`threshold=0.60`). Thus, an individual citation can genuinely support a sentence repeating Source A even when Source B contradicts Source A.

---

## 8. Bidirectional Contradiction Detection

`ConflictDetector` evaluates unordered passage pairs `(A, B)` bidirectionally (`A→B`, `B→A`). Exploratory development selection chose **`min` aggregation** (`min(P_contra(A→B), P_contra(B→A))`) to suppress asymmetric one-way false positives. Pairs scoring `≥ 0.55` trigger the frozen conflict override.

---

## 9. Uncertainty Scoring and Calibration (Exact Implemented Formula)

`CompositeUncertaintyEstimator` delegates directly to `compute_aggregated_risk()` (`src/trustrag/uncertainty/calibration_suite.py`), combining active normalized weights (`evidence_sufficiency=0.25`, `claim_verification=0.35`, `contradiction=0.25`, `citation_validity=0.15`; missing-citation penalty `0.50`):

```text
r_linear = sum(w_i * s_i) / sum(w_i)              # active signals only
if family == "conflict_override" and s_conflict >= 0.55:
    r_raw = max(r_linear, 0.85 * s_conflict)      # multiplicative scaling!
else:
    r_raw = r_linear
if prompt_abstained:
    r_raw = max(r_raw, 0.75)
p_cal = sigmoid(logit(r_raw) / T);   cal_conf = 1 - p_cal
```

Notice the **multiplicative** scaling `0.85 * s_conflict` (not a constant flat `0.85` floor): for example, the solar inverter query (`s_conflict = 0.9927`) produced `r_raw = 0.85 × 0.9927 = 0.843795`; `DEMO01` (`0.9966`) produced `0.84711`; `DEMO03` (`0.9990`) produced `0.84915` — matching saved JSONL records to 6 decimal places. Tiered thresholds serve `ANSWER` (`risk < 0.20`), `ANSWER_WITH_CAUTION` (`0.20 ≤ risk < 0.30`), or `ABSTAIN` (`risk ≥ 0.30`). Independent dev-fitted temperatures (`n = 50` AI-reviewed dev targets): `C3=0.371535`, `C4=0.630957`, `C5=0.630957`, `C6=3.162278`.

---

## 10. Benchmark Construction and Automated Proxy Definitions

![Figure 2. Experimental Design Overview](figures/fig02_experimental_design.png)

- **Development Split (`paired_dev_64_v1_2_ai_reviewed.jsonl`):** 16 base questions × 4 = 64 cases (`50` eligible **AI-reviewed** calibration targets).
- **Held-Out Test Split (`paired_test_200_v1_2_frozen.jsonl`):** **50 unique questions across 200 paired evidence scenarios** (`complete`, `partial`, `missing`, `contradictory`, 50 each; lexical-overlap spread reduced `0.554 → 0.062`, `35 → 0` gold/synonym leaks in partial/missing, `0` detected cue hits, `0` detected dev/test overlaps).
- **Exact Automated Rubric-Alias Proxy Definitions (`scripts/analyze_phase7_results.py`):**
  - `rubric_alias_match(text, rubric)`: word-boundary match against declared aliases or numeric tolerances after stripping inline `[cN]` tags and balanced outer `[...]`.
  - **Candidate factual proxy:** `(not prompt_abstained) and rubric_alias_match(generated_candidate_text)` (`n=200` eligible per config).
  - **Candidate evidence-supported proxy (`proxy_candidate_evidence_supported_correct`):** `(condition == "complete") and cand_fact_ok` — used for threshold-free `Brier*`/`ECE*`/`AUROC*`/`AURC*`.
  - **Served unsupported-answer proxy:** `1 − (served_ev_supported / answered)` over answered outputs — **not** an independently human-verified hallucination rate!
  - **What `SelAcc*`, `AUROC*`, and `AURC*` actually measure:** Because only `complete`-evidence answers matching the rubric satisfy the automated evidence-support proxy, these metrics substantially reflect **answerability discrimination combined with rubric-alias matching**, not pure factual accuracy or verified hallucination rates. Uncertainty outputs are **model-derived risk scores**, not reliable probabilities of truth.
  - **Target-shift caveat:** Development calibration fitted `T` on **AI-reviewed** dev targets (`n = 50`), whereas held-out generalization was scored with **automated rubric-alias proxies** (`n = 200`). That target-definition difference partly confounds dev-vs.-test calibration shifts.

---

## 11. Experimental Configurations (`C1`–`C6`)

| ID | Configuration | Evid. Suff. | Claim NLI | Conflict Det. | Cit. Verif. | Dev-Fitted `T` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `C1` | Conventional RAG | Off | Off | Off | Off | Constructed (`1.0`) |
| `C2` | AI with prompt-only checks | Off | Off | Off | Off | Constructed (`0/1`) |
| **`C3`** | **Full TrustRAG** | **On** | **On** | **On** | **On** | `0.371535` |
| `C4` | TrustRAG w/o Evidence Sufficiency | **Off** | On | On | On | `0.630957` |
| `C5` | TrustRAG w/o Claim Verification | On | **Off** | On | Lex/Ex.* | `0.630957` |
| `C6` | TrustRAG w/o Contradiction Detection | On | On | **Off** | On | `3.162278` |

`*` `C5` kept citation existence/lexical checks active without NLI entailment. All `C2`–`C6` shared **`200/200` byte-identical raw generations**.

---

## 12. Evaluation Protocols & 13. Statistical Methodology

Phase 7 ran `1,200` evaluations in 6 resumable batches (`37.3 min`, Tesla T4, `git_commit=7108cfe`, `git_dirty=false`, `resume_idempotent=true`, `0.00e+00` offline-to-live parity diff across `800` `C3`–`C6` runs).

- **Constructed Baseline Scores:** `C1` (constant `1.0`, tie group `200`) and `C2` (binary `1.0` answered / `0.0` refused, tie group `190`) have **no native continuous confidence probabilities**.
- **Phase 8B Tie-Aware AURC + Phase 10B Tie-Aware Bootstrap (`10,000` cluster draws, `seed=42`):** Both the point estimates and paired question-group bootstrap 95% CIs were recomputed using **exact expected uniform random tie breaking** (`phase10b_tie_aware_bootstrap_addendum.json`, matching Phase 8B to `0.0000` across all 6 configs). Historical order-dependent Phase 7 CIs are preserved alongside corrected values for full transparency.

---

## 14. Controlled Experimental Results (`1,200` Runs)

![Figure 3. Headline Configuration Comparison](figures/fig03_config_comparison.png)
![Figure 4. Abstention Rate by Evidence Condition](figures/fig04_condition_abstention.png)

| Config | Cov. | Abstain | EvOk/Srv* | SelAcc* | Unsup.* | Ref. F1 | FRR (`comp`) | BalAcc | Conf. F1 (Case/Pair) | Cal. Brier* | Cal. ECE* | AUROC* | Tie-Aware AURC† | Mean ms |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Always Refuse* | `0.000` | `1.000` | `0 / 0` | `—` | `—` | **`0.857`** | `1.000` | `0.500` | `—` | `—` | `—` | `—` | `—` | `—` |
| `C1` | `1.000` | `0.000` | `49 / 200` | `0.245` | `0.755` | `0.000` | `0.000` | `0.500` | `0.000 / 0.000` | `0.7550` | `0.7550` | `0.5000` | `0.7550` | `1,209.6` |
| `C2` | `0.950` | `0.050` | `50 / 190` | `0.263` | `0.737` | `0.125` | `0.000` | `0.533` | `0.000 / 0.000` | `0.7000` | `0.7000` | `0.5333` | `0.7372` | `1,800.5` |
| **`C3`** | **`0.425`** | **`0.575`** | **`44 / 85`** | **`0.518`** | **`0.482`** | `0.823` | `0.120` | **`0.803`** | **`0.970 / 0.951`** | `0.2406` | `0.2857` | **`0.8945`** | `0.4775` | `2,093.0` |
| `C4` | `0.335` | `0.665` | `35 / 67` | `0.522` | `0.478` | `0.834` | `0.300` | `0.743` | `0.970 / 0.951` | **`0.1882`** | **`0.2331`** | `0.8925` | **`0.4729`** | `2,059.3` |
| `C5` | `0.695` | `0.305` | `49 / 139` | `0.352` | `0.647` | `0.569` | `0.020` | `0.690` | `0.970 / 0.951` | `0.4191` | `0.4518` | `0.8231` | `0.5588` | `1,992.9` |
| `C6` | `0.265` | `0.735` | `26 / 53` | `0.491` | `0.509` | `0.828` | `0.480` | `0.670` | `0.000 / 0.000` | `0.2804` | `0.3427` | `0.7513` | `0.6165` | `2,003.7` |

**Post-hoc Always Refuse Baseline, Balanced Accuracy & Absolute Utility ([phase11a_posthoc_statistical_addendum.json](../../experiments/artifacts/phase11a_posthoc_statistical_addendum.json)):**
- *Why Always Refuse beats `C3` on Refusal F1:* Because `150 of 200 (75%)` scenarios belong to the abstain class, an analytical Always Refuse baseline achieves **`Refusal P = 0.750`**, **`R = 1.000`**, and **`F1 = 0.857143`** (`FRR = 100%`, `0` answers served, selective accuracy undefined). **Balanced decision accuracy** — `0.5 × ((1 − FRR) + refusal_recall)` — corrects for this imbalance: `Always Refuse` and `C1` sit at chance (**`0.500`**), `C2` reaches **`0.533`**, and **`C3` leads at `0.803`** (`C4=0.743`, `C5=0.690`, `C6=0.670`).
- *Absolute answer utility trade-off (`C2` vs. `C3`):* `C3` blocked **`99`** defective-context answers (`140 → 41`), while reducing total served answers from `190` to `85` (`−105`), served **evidence-supported proxy-correct** answers from **`50/190` to `44/85` (`−6`)**, and served **factual-alias proxy-correct** answers from **`137/190` to `62/85` (`−75`, largely parametric guesses under partial/missing/contradictory evidence)**.
- *Exact Conflict F1 definition:* Phase 7's reported `0.970` (`TP=48, FP=1, FN=2`) is **case-level** binary detection (`condition == "contradictory"` vs. `has_conflict OR status == REFUSE_CONFLICTING_SOURCES`). Post-hoc **passage-pair-level** evaluation directly against `conflict_pairs_gold` yields **`0.9505`** (`TP=48, FP=3, FN=2, P=0.9412, R=0.9600`) for `C3`, `C4`, and `C5`. Note `ConflictDetector` uses `threshold=0.65` for `has_conflict`, whereas `CompositeUncertaintyEstimator` triggers its override at `0.55`.
- *Matched-coverage counterfactual native-abstention audit:* `matched_coverage_comparison()` ranks all `200` scenarios (including native prompt abstentions) by `confidence_for_eval`. Across `0.250–0.500` (`C3`: `0.640 / 0.571 / 0.518 / 0.480` vs. `C2`: `0.263`), **zero** native abstentions enter the top-`k` slice for any configuration. At `0.750` (`k=150`), however, `C3`, `C4`, and **`C5` (`6` native abstentions)** counterfactually include native abstentions (because `r_raw = 0.75` ranks above some high-conflict cases at `0.85 × s_conflict > 0.75`), and at `1.000` all non-`C1` configs include all `10`.

---

## 15. Calibration and Risk–Coverage Analysis

![Figure 5. Tie-Aware Expected Risk–Coverage Curves](figures/fig05_risk_coverage.png)
![Figure 6. Calibration Reliability Diagrams and Pre/Post Brier Shift](figures/fig06_calibration_reliability.png)

Dev-fitted temperature sharpening (`C3` `T = 0.3715`) **worsened held-out Brier from `0.2102` (raw) to `0.2406` (`+0.0304`)**, while ECE improved slightly (`0.2949 → 0.2857`). In `C3`'s `0.90–1.00` bin (`n = 64`), only **`35 of 64 (54.7%)`** matched the automated support proxy.

---

## 16. Ablation Studies & Corrected Tie-Aware Bootstrap CIs

![Figure 7. Controlled Ablation Comparison](figures/fig07_ablation_comparison.png)
![Figure 8. Paired Question-Group Bootstrap 95% CIs (Tie-Aware AURC)](figures/fig08_bootstrap_forest.png)

| Pair | `Δ` Refusal F1 | `Δ` FRR (`comp`) | `Δ` Tie-Aware AURC* (Phase 10B) | Historical Phase 7 `Δ` AURC* (order-dep.) |
| --- | :---: | :---: | :---: | :---: |
| `C3 − C1` | `+0.823 [+0.773, +0.869]` | `+0.120 [+0.040, +0.220]` | **`-0.2775 [-0.3080, -0.2407]`** | `-0.2584 [-0.2979, -0.2257]` |
| `C3 − C2` | `+0.698 [+0.622, +0.770]` | `+0.120 [+0.040, +0.220]` | **`-0.2597 [-0.2879, -0.2261]`** | `-0.2481 [-0.2748, -0.2108]` |
| `C3 − C4` | `-0.011 [-0.037, +0.013]` | `-0.180 [-0.280, -0.080]` | **`+0.0046 [-0.0050, +0.0165]`** | `+0.0047 [-0.0049, +0.0164]` |
| `C3 − C5` | `+0.254 [+0.198, +0.311]` | `+0.100 [+0.020, +0.200]` | **`-0.0813 [-0.1289, -0.0303]`** | `-0.0715 [-0.1252, -0.0282]` |
| `C3 − C6` | `-0.006 [-0.059, +0.046]` | `-0.360 [-0.500, -0.220]` | **`-0.1390 [-0.1727, -0.1010]`** | `-0.1383 [-0.1703, -0.0967]` |

**Confounding note:** Independently fitted temperatures (`C3=0.3715`, `C4=0.6310`, `C5=0.6310`, `C6=3.1623`) **confound causal interpretation of threshold-dependent ablation differences** (especially `FRR` and `Refusal F1` at the shared `0.30` cutoff — e.g., `C6`'s flattening `T = 3.1623` amplified complete `FRR` to `48%`). Do not attribute threshold-dependent differences solely to the ablated module; threshold-free `AUROC` and tie-aware `AURC` provide cleaner component comparisons.

---

## 17. Failure Analysis (`30` Stratified Cases)

![Figure 9. Stratified Failure-Analysis Sample Taxonomy](figures/fig09_failure_taxonomy.png)

Complete, untruncated diagnostic descriptions for all 30 stratified cases (`seed = 42`, AI-assisted diagnostics pending human review) appear in the companion PDF (`Table 6`) and [phase7_failure_analysis_30.csv](../../experiments/artifacts/phase7_failure_analysis_30.csv). Key patterns: meta-clause/citation-wrapper false refusals (`5/6` of `C3` complete FRRs: `F02–F06`), `partial`/`missing` leaks (`F09–F20`, incl. wrong `"adenine"` on `F20`), bracketed `[Insufficient Evidence]` regex miss (`F13`), sole missed contradiction `T044` (`F07`, `min=0.3879`), `C2` under contradiction (`F25`, `F26`), and ablation leaks/false refusals (`F27–F30`).

---

## 18. Independent End-to-End Demonstrations (Phase 9A / 9C, `n = 16`)

![Figure 10. Independent End-to-End Live Demo Results](figures/fig10_end_to_end_results.png)

Over the independent 18-document, 16-question *Northport* corpus (zero detected overlap with frozen `test_v1.2`), Hybrid RRF retrieved all `12/12` expected relevant docs in top-4 (`25.686 s` total, mean `1,604.8 ms`, retrieval `17.48 ms`). Overall coverage was **`6.25%` (`1/16`)** and supported FRR was **`75.0%` (`3/4`)**.

- **Exact native generator abstention count = `10 / 16`:** **`9` challenging cases** (`DEMO05–DEMO08` incomplete, `DEMO09–DEMO12` missing, `DEMO16` contradictory) **plus `1` supported false abstention (`DEMO04`)**. Refusal alone does **not** prove verification caught an error.
- **Exact attribution of the `3/4` (`75%`) supported false refusals (two distinct causes!):**
  - **`DEMO01` & `DEMO03` (`2/4`):** Refused due to **off-topic conflicting pairs pulled into `top_k_context=4`** (`np_ferry_spec_a/b`, `min=0.9966`; `np_seed_vault_a/b`, `min=0.9990`). Across all non-contradictory queries, **`7 of 12`** (`DEMO01`, `DEMO03`, `DEMO06`, `DEMO09–DEMO12`) *retrieved* an off-topic conflict — distinct from the **`2`** supported queries *actually refused* by it.
  - **`DEMO04` (`1/4`):** Separate **generator false native abstention** (`Qwen2.5-1.5B-Instruct`, zero conflicts, `sufficiency=0.950`).

TrustRAG's verification gate *actively blocked* one-sided conflicting drafts on **`DEMO13`, `DEMO14`, and `DEMO15`** (plus the solar inverter custom query).

---

## 19. Custom Solar Inverter Case Study

Query: *"What is the standard parts warranty period for the Model S-400 solar inverter?"* (`Manual A`: 5-year vs. `Bulletin B`: 10-year). Hybrid RRF retrieved both in `12.04 ms`. Draft: *"5 years according to [c1], but it can be up to 10 years as stated in [c2]."* Blocked by bidirectional NLI (`min=0.9927`, `raw_risk = 0.85 × 0.9927 = 0.8438`, `cal_conf = 0.0106`), claim check (`CONTRADICTED`, `0.9814`), and citations (`0/2` single-passage entailment). Served **`Conflicting information detected`** (`REFUSE_CONFLICTING_SOURCES`) in **`1,712.152 ms`**.

---

## 20. Computational Performance & 21. Dual-Audience Dashboard

Mean/median/p95 Tesla T4 latencies: `C1` `1,209.6 / 1,014.8 / 2,741.9 ms`, `C2` `1,800.5 / 1,707.0 / 3,783.5 ms`, `C3` `2,093.0 / 1,957.3 / 4,287.9 ms` (`+16.2%` vs. `C2`, steady `3,783.2 MB` VRAM, `+0.0 MB` drift), Phase 9A demo `1,604.8 ms` mean (`17.48 ms` retrieval), custom solar query `1,712.2 ms`.

The offline-first Streamlit + Plotly dashboard (`ui/app.py`) delivers **18 verified pages** across **Simple Mode (default)** and **Research Mode**, including page **`9 · Ask Your Own Question`** strictly separating controlled results, the 17 saved T4 runs (`10/16` native abstentions disclosed), keyword-only BM25 preview, and backend-gated live mode.

---

## 22. Limitations, 23. Future Work & 24. Conclusion

Limitations include AI-assisted labels (`human_verified=false`), small synthetic samples, automated-vs.-AI target shift, independently fitted `T` confounding thresholded ablations, calibration deterioration (`C3` Brier `0.2102 → 0.2406`), unconditional off-topic conflict pollution (`7/12` retrieved, `2/4` supported FRRs), `DEMO04` generator abstention, unpinned HF model commit SHAs, and unpatched minor regex/meta-clause quirks. Future directions (question-scoped conflict detection, relevance-aware filtering, learned answerability, better claim/citation parsing, bounded calibration, larger human-annotated multi-model benchmarks) remain strictly reserved for fresh held-out evaluation.

TrustRAG demonstrates meaningful reliability gains over prompt-only abstention under controlled fixed-context conditions while transparently surfacing calibration fragility, mixed lexical-sufficiency gains, and severe end-to-end over-refusal under noisy retrieval. **The independent 16-query demo had a 75% supported false refusal rate (3/4): two cases from off-topic conflicts and one from native generator abstention.** TrustRAG does not eliminate hallucinations, guarantee truth, outperform all existing systems, or claim production readiness.

---

## 25. References & Appendix A

See [references.bib](references.bib) (`16` verified entries including full C-Pack SIGIR '24 authors/DOI, Cormack DOI `10.1145/1571941.1572114`, and exact Hugging Face model cards) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) (cross-platform commands, exact local package versions, unpinned Colab/HF disclosure, and all 44 protected SHA-256 checksums).
