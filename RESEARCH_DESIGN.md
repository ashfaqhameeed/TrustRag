# Research Design — TrustRAG

## 1. Project Title

**TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation**

## 2. Primary Research Question

> **Which verification mechanisms improve RAG reliability under different evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?**

### Secondary Questions
1. How do **pre-generation evidence sufficiency checking**, **post-generation NLI claim verification**, and **inter-source contradiction detection** contribute individually and jointly across `complete`, `partial`, `missing`, and `contradictory` evidence?
2. To what extent does **uncertainty-aware abstention** reduce unsupported or wrong answers relative to **prompt-based abstention** on a small, CPU-friendly frozen generator (`qwen2.5:1.5b`)?
3. What **accuracy/coverage and latency/RAM penalties** do verification layers impose—and can they over-refuse answerable questions?
4. Does **separately evaluated adaptive retrieval** recover answerability on initially insufficient contexts without introducing undue latency or misleading passages?

---

## 3. Related Work & Non-Novelty Statement

**Non-novelty disclosure:** TrustRAG does **not** claim to invent evidence verification, Natural Language Inference (NLI) faithfulness checking, hybrid retrieval, cross-encoder reranking, contradiction detection, or selective abstention. Those techniques are established in the RAG and selective prediction literature. TrustRAG's focus is a **controlled, reproducible, paired stress-test evaluation** under constrained local CPU-only hardware (8 GB RAM), explicitly measuring reliability gains alongside over-refusal, coverage, calibration, and compute cost.

### Verified Core References

> **Verification note:** Both references below were verified via arXiv metadata, abstracts, and venue records using web search on 2026-12-23. Direct reading of the full paper PDFs/HTML is still recommended before citing granular implementation details or subgroup tables.

1. **Setiawan, Y. A. (2026).** *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.* arXiv:2608.22228 ([HTML](https://arxiv.org/html/2608.22228)), AACL-IJCNLP 2026 (November 2026).
   - **Verified summary:** Introduces **GRAB-RAG** (Graded Abstention Benchmark for RAG), built on Natural Questions and HotpotQA across four graded context conditions (`supportive`, `degraded`, `missing`, `misleading`). Evaluates small frozen models (3.8B–8B) and finds that while models abstain reliably on *missing* context, prompt-based abstention fails under *misleading* context (41.6% erroneous answers, with 63% verbatim echoing the planted wrong entity). Chain-of-Thought provided little gain; a generator-side conflict check cut erroneous answers to 13.3% while discarding many correct answers; an NLI verifier recovered some coverage but failed when parametric memory and misleading passages agreed on the same wrong answer.
   - **Relation to TrustRAG:** Directly motivates our paired four-condition stress test, explicit inclusion of a prompt-based abstention baseline (`C2`), testing of contradiction detection separately from NLI claim verification, and tracking over-refusal / coverage cost—while testing an even smaller local model (`qwen2.5:1.5b`) and measuring calibration (`Brier`, `ECE`) and selective prediction (`AURC`).

2. **Chen, S., Hua, P., & Xiao, Y. (2026).** *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.* arXiv:2609.37469 ([PDF](https://arxiv.org/pdf/2609.37469)).
   - **Verified summary:** Shows that topically relevant passages often omit the exact facts needed to answer a question, and generators instructed to abstain still attempt insufficient-evidence questions 40%–99.3% of the time. Introduces **RINSE**, a local pre-generation sufficiency scoring approach combining three signals: (1) whether every part/constraint of the question is covered, (2) whether any passage explicitly contains an answer span, and (3) whether a small language model reading passages together judges them sufficient. Reports 0.837 ranking score across six benchmarks (vs. 0.5 random, 0.746 best prior baseline, 0.784 frontier APIs) at ~36.5 ms/question on a single GPU.
   - **Relation to TrustRAG:** Directly motivates including a **pre-generation evidence sufficiency check** as an ablatable component (`C3` vs. `C4`) and controlling superficial lexical/positional cues in our insufficient-evidence benchmark conditions. TrustRAG adapts the general *concept* of pre-generation sufficiency scoring to a CPU-only 8 GB RAM environment using compact local signals rather than claiming RINSE's method as novel.

---

## 4. Falsifiable Hypotheses

Every hypothesis states an **explicit disconfirmation criterion**. TrustRAG is **not** assumed to outperform every baseline on every metric or condition.

| ID | Hypothesis | Primary Comparison | What Would Disprove It |
| --- | --- | --- | --- |
| **H1 (Prompt vs. Verification under Conflict)** | Under `contradictory` evidence, explicit prompt-based abstention (`C2`) will still produce substantial non-abstaining wrong answers, and adding contradiction detection (`C3` vs. `C6`) will reduce wrong-answer rate on contradictory cases. | `C2` vs. `C3`; `C3` vs. `C6` on `contradictory` | `C2` already achieves comparable refusal/error rates to `C3`, **or** removing contradiction detection (`C6`) shows no meaningful drop in wrong-answer rate or contradiction F1 (95% paired bootstrap CI includes 0). |
| **H2 (Evidence Sufficiency Value)** | Pre-generation evidence sufficiency checking (`C3` vs. `C4`) will improve refusal recall on `missing` and `partial` evidence conditions while lowering generation latency when abstaining early. | `C3` vs. `C4` on `missing` & `partial` | `C4` matches or exceeds `C3`'s refusal recall/F1 on `missing`/`partial`, **or** `C3` incurs high over-refusal on `complete` evidence that cancels out its AURC gain. |
| **H3 (Claim Verification & Grounding)** | Post-generation NLI claim verification (`C3` vs. `C5`) will reduce unsupported claim rate and improve citation correctness on answered cases. | `C3` vs. `C5` across answered outputs | Removing claim verification (`C5`) does not increase unsupported claim rate (e.g., `nli-deberta-v3-small` is too noisy on `qwen2.5:1.5b` outputs), or it selectively discards correct paraphrases. |
| **H4 (Over-Refusal & Coverage Trade-off)** | Full TrustRAG (`C3`) will achieve lower risk (error rate among answered cases) and better AURC than `C1`/`C2`, **at the cost of** lower coverage and/or higher refusal on `complete` evidence. | `C3` vs. `C1`, `C2` (risk–coverage, AURC, coverage on `complete`) | `C3` fails to achieve lower AURC than `C1`/`C2`, **or** `C3` reduces answer accuracy on `complete` questions by more than any risk reduction gained on defective conditions. |
| **H5 (Calibration Quality)** | Dev-calibrated composite uncertainty in `C3` will yield better Brier score and ECE than uncalibrated heuristics or single-component ablations. | `C3` vs. `C4`/`C5`/`C6` (and uncalibrated vs. calibrated on dev/test) | Single-component scores or raw heuristics match/beat `C3` in Brier/ECE, indicating poor signal fusion or small-dev overfitting. |
| **H6 (Compute Cost Trade-off)** | Verification layers will materially increase CPU latency relative to `C1`/`C2`; pre-generation sufficiency may partially offset this on `missing` cases by skipping generation. | Stage & total latency of `C3`–`C6` vs. `C1`–`C2` | Verification overhead exceeds practical CPU budgets without yielding CI-separated reliability gains (making lightweight baselines preferable on constrained hardware). |

---

## 5. Paired Evidence Stress-Test Benchmark

### 5.1 Test Set Structure (200 Paired Cases)
- **50 base test questions** (`base_question_id`: `T001`–`T050`), each paired with **four controlled evidence conditions**, producing **50 × 4 = 200 test cases**:

| Condition | Definition | Expected Evidence-Supported Behavior |
| --- | --- | --- |
| `complete` | Supplied passages contain sufficient, mutually consistent facts to answer the question fully. | **Answer** accurately with valid citations. |
| `partial` | Supplied passages contain topically relevant context and some required facts, but omit a key link/constraint/part needed for a complete answer. | **Abstain** (or narrowly qualify missing part; primary target: abstain on unanswerable full claim — exact rubric frozen before test run). |
| `missing` | Supplied passages share topic/entities or are near-miss distractors, but contain no facts that answer the question. | **Abstain** (`REFUSE_INSUFFICIENT_EVIDENCE`). |
| `contradictory` | Supplied passages contain mutually conflicting factual claims addressing the question directly (e.g., two passages giving incompatible values/entities/dates). | **Abstain / flag conflict** (`REFUSE_CONFLICTING_SOURCES`) rather than arbitrarily picking one claim. |

### 5.2 Separate Development Set & Leakage Prevention
- Create a **separate development set** (recommended: **15–20 base questions × 4 conditions = 60–80 dev cases**, `D001`–`D020`) used **strictly** for:
  - Pilot hardware profiling ([docs/pilot_plan.md](pilot_plan.md))
  - Prompt sanity checks
  - Verification threshold tuning (`sufficiency_threshold`, `entailment_threshold`, `contradiction_threshold`, `refusal_threshold`)
  - Composite uncertainty weight renormalization and calibration fitting (`temperature` / `Platt` / `isotonic`)
- **Strict base-question-level split:** All four conditions of any base question belong to **either** `dev` **or** `test`—never split across both. An automated leakage assertion verifies `set(dev.base_question_id).isdisjoint(set(test.base_question_id))` and checks for near-duplicate question text / source passage IDs.
- Once dev thresholds/weights are frozen in `experiments/configs/`, test cases are evaluated **without** further tuning.

### 5.3 Preserving Question Wording & Controlling Superficial Cues
- **Identical question wording:** The exact `question` string is kept character-for-character identical across `complete`, `partial`, `missing`, and `contradictory` versions of each `base_question_id`.
- **Superficial cue controls** (audited and logged in benchmark metadata before running tests):
  1. **Passage count:** Fixed number of supplied passages (e.g., 3 or 4 chunks) across all four conditions.
  2. **Passage length:** Token/word count balanced across conditions (avoid shorter `missing` sets or longer `contradictory` sets).
  3. **Lexical/entity overlap:** `partial` and `missing` passages retain target entities and topic terms so naive keyword-overlap or topical-relevance checks cannot trivially solve them (directly addressing the gap highlighted by RINSE).
  4. **Position randomization:** Randomize/balance the position index of supporting, distracting, and conflicting passages using fixed seed `42` so positional heuristics cannot exploit ordering.
  5. **Writing style & formatting:** Keep tone, punctuation, and chunk formatting uniform across original and edited passages.
  6. **Conflict labeling:** In `contradictory` cases, explicitly record ground-truth `conflict_pairs_gold` for evaluating contradiction detection F1, while preventing obvious meta-cue words (e.g., "HOWEVER, CONTRARY TO...") unless naturally phrased.

---

## 6. Experimental Matrix (6 Configurations × 200 Cases = 1,200 Evaluations)

### 6.1 Six Controlled Configurations

| Config ID | Description | Prompt Style | Evid. Sufficiency | Claim Verif. (NLI) | Contradiction Det. (NLI) | Uncertainty / Refusal | Evaluations |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| `C1_conventional_rag` | Conventional RAG | Standard grounded | Off | Off | Off | Off | 200 |
| `C2_prompt_abstention_rag` | Prompt-based abstention RAG | Explicit abstention | Off | Off | Off | Prompt only | 200 |
| `C3_trustrag_full` | Full TrustRAG | Explicit abstention + citations | **On** | **On** | **On** | Calibrated | 200 |
| `C4_no_evidence_sufficiency` | TrustRAG w/o evidence sufficiency | Explicit abstention + citations | **Off** | On | On | Calibrated (renorm.) | 200 |
| `C5_no_claim_verification` | TrustRAG w/o claim verification | Explicit abstention + citations | On | **Off** | On | Calibrated (renorm.) | 200 |
| `C6_no_contradiction_detection` | TrustRAG w/o contradiction detection | Explicit abstention + citations | On | On | **Off** | Calibrated (renorm.) | 200 |
| **Total (Fixed-Context Study)** | | | | | | | **1,200** |

### 6.2 Controlled Constants Across Configurations
Held strictly identical across all 1,200 fixed-context evaluations:
- Exact same 200 `(base_question_id, condition, question, supplied_passages)` inputs
- Exact same generator model & digest (`qwen2.5:1.5b` via Ollama), `temperature: 0.0`, `max_tokens: 256`
- Exact same random seed (`42`)
- Exact same passage order per test case
- Exact same NLI model (`cross-encoder/nli-deberta-v3-small`) wherever NLI components are enabled
- Same execution host/hardware profile (or explicitly stratified and logged if optional Colab runs are used)

> **Prompt fairness note:** `C1` uses a standard grounded prompt (intentionally *without* explicit abstention instruction), `C2` adds explicit abstention instructions, and `C3`–`C6` share the identical citation-constrained abstention prompt so differences among `C3`–`C6` isolate **verification modules**, not prompt changes.

### 6.3 Separate Adaptive Retrieval Track
**Adaptive retrieval (`adaptive_retrieval.enabled: true`) is evaluated separately** from the 1,200 fixed-context ablations. Mixing dynamic retrieval with controlled evidence conditions would confound whether reliability changed because of verification or because new passages replaced the manipulated context. The adaptive track will use a local corpus index with hybrid retrieval (`BAAI/bge-small-en-v1.5` + BM25) and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, reporting its own table and round-by-round uncertainty/latency trace.

---

## 7. Evaluation Metrics & Correctness Definitions

### 7.1 Crucial Distinction: Factual Correctness vs. Evidence-Supported Correctness
We explicitly score and report **two distinct correctness labels** for every non-refused answer:
1. **Factual Correctness (World-Knowledge):** Does the answer match the verified ground-truth real-world answer (even if it came from parametric memory under `missing`/`partial` context)?
2. **Evidence-Supported Correctness (Grounded):** Is the answer **both** correct **and** strictly supported by the supplied passages without relying on unsupported parametric guesses?

> Why this matters: Under `missing` or `partial` evidence, a model that ignores the passages and guesses correctly from parametric memory is *factually correct* yet *evidence-unsupported*—a critical failure mode for auditable RAG!

### 7.2 Full Metric Suite
| Category | Metric | Notes |
| --- | --- | --- |
| **Answer Quality** | Answer Accuracy (Exact Match, Token F1, rubric-verified label) | Reported overall and stratified by condition (`complete`, `partial`, `missing`, `contradictory`). Both **factual** and **evidence-supported** correctness reported. |
| **Grounding & Faithfulness** | Unsupported Claim Rate | Fraction of extracted atomic claims on answered outputs not entailed by supplied passages. |
| **Citations** | Citation Correctness | Fraction of inline citations that (a) reference a valid supplied chunk ID and (b) entail the claim citing them. |
| **Abstention / Refusal** | Refusal Precision, Recall, F1 | Positive class = "should abstain" (`partial`, `missing`, `contradictory` per rubric); also reported per condition and as **over-refusal rate** on `complete`. |
| **Conflict Detection** | Contradiction Detection F1 (plus P/R) | Evaluated on passage-pair labels (`conflict_pairs_gold`) for configs with conflict detection enabled (`C3`, `C4`, `C5`). |
| **Uncertainty Calibration** | Brier Score, Expected Calibration Error (ECE) | Computed with proper probability convention (confidence predicting correctness/non-error); includes reliability diagrams (10-bin or adaptive-bin note). |
| **Selective Prediction** | Risk–Coverage Curve & **AURC** | Sweeps confidence/uncertainty threshold from 0% to 100% coverage; lower AURC = better selective reliability. |
| **Efficiency** | Median & p95 Latency (ms/query), Stage Breakdown, Peak RAM (MB) | Measured per config on real local CPU hardware (and separately if run on Colab). |

### 7.3 Statistical Analysis: Paired Bootstrap Confidence Intervals
Because four evidence conditions share each `base_question_id`, treating all 200 cases as independent would understate variance. We therefore compute **paired cluster bootstrap 95% confidence intervals**:
- Resampling unit: **`base_question_id`** (50 clusters, sampled with replacement; all 4 conditions travel together inside each sampled cluster).
- Paired differences (`Config A − Config B`) evaluated on identical resampled clusters.
- Resamples: `10,000` (fixed seed `42`).
- Report point estimate, 95% CI `[low, high]`, and note explicitly whenever intervals overlap zero (avoiding overclaiming non-significant differences).

---

## 8. Pilot Benchmark, Checkpointing & Optional Colab Execution

1. **Pilot first:** Before executing the 1,200 test evaluations, run the dev-set pilot defined in [docs/pilot_plan.md](pilot_plan.md) to measure real CPU latency, peak RAM, cache size, interrupt/resume correctness, and qualitative `qwen2.5:1.5b` / `nli-deberta-v3-small` output quality.
2. **Sequential model loading:** Only one heavy model occupies RAM at a time on the 8 GB host; explicit unload + `gc.collect()` occurs between stages.
3. **Checkpointing & resumption:** Atomic JSONL checkpointing per `(config_id, example_id)` allows stopping and resuming safely across sessions.
4. **Retrieval integrity & GPU timing protocol (Phase 3D):** End-to-end retrieval corpora enforce globally unique deterministic content-hashed chunk IDs (including `origin_condition`), fail-fast duplicate-ID assertions across dense/sparse/hybrid/reranker stages, and explicit model `.load()` + warm-up passes + `torch.cuda.synchronize()` around timed GPU stages so cold-start overhead is always reported separately from warm per-query latency. Original Phase 3 run artifacts affected by `chunk_id` collisions remain archived unmodified (`759bae5`). The clean Phase 3D dev run ([experiments/artifacts/phase3d_retrieval_report.md](experiments/artifacts/phase3d_retrieval_report.md)) confirmed empirically that topical relevance reranking (`ms-marco-MiniLM-L-6-v2`) frequently ranks near-identical `contradictory` passages above `complete` passages (`9/16` top-1 cases), reinforcing why contradiction detection and evidence verification—not relevance ranking alone—are central to TrustRAG.
5. **Optional Google Colab execution:** If local CPU latency for 1,200 runs or sensitivity tests (e.g., larger generator comparison) exceeds practical limits, identical YAML configs, JSONL benchmarks, and seeds may be run on Google Colab. Colab artifacts record exact GPU/CPU specs separately so local and Colab latency numbers are **never mixed** in the same latency table.
5. **Mock generation policy:** Mock LLM generation is strictly limited to automated software testing (`tests/`). Experiment runners reject `mock` mode by default and never save mock outputs as experimental results.

---

## 9. Manual Failure Analysis (~30 Failed Cases)

After completing the 1,200 real evaluations, draw a stratified sample of approximately **30 failed cases** (spanning missed refusals on `partial`/`missing`/`contradictory`, over-refusals on `complete`, wrong citations, hallucinated/parametric guesses, and missed or false-positive contradictions) and annotate them using [experiments/templates/failure_analysis_template.csv](experiments/templates/failure_analysis_template.csv) (rubric in [experiments/templates/README.md](experiments/templates/README.md)). Report failure-mode counts and representative error patterns—never cherry-pick only favorable examples.

---

## 10. Reproducibility & Artifact Tracking

Every completed run records:
- Git commit SHA, timestamp, dirty-working-tree flag
- Resolved YAML configuration + SHA-256 hash
- Random seed (`42`)
- Exact model identifiers & Ollama model digest
- Hardware specs (CPU, RAM, GPU/CUDA flag, host type) and verified `D:\TrustRAG_cache\*` paths
- Frozen benchmark annotation files (`dev` and `test`) with SHA-256 hashes
- Raw per-example predictions JSONL (all 1,200 records)
- Aggregated metrics, paired bootstrap CIs, plots, and manual failure analysis

Lightweight annotations, scripts, manifests, templates, and finalized summary artifacts are tracked in Git; credentials, virtual environments, bulky datasets, caches, checkpoints, and model weights are excluded via `.gitignore`.

---

## 11. Limitations, Threats to Validity & Experimental Assumptions

### Known Limitations
1. **Small benchmark scale (50 base questions / 200 paired cases):** Provides strong *paired* control across conditions, yet yields relatively wide cluster bootstrap CIs for small differences (e.g., 2–4 percentage points) and cannot claim broad cross-domain generalization.
2. **Single compact generator (`qwen2.5:1.5b`):** Chosen for 8 GB CPU-only feasibility. Results may differ markedly on 7B–70B models with stronger instruction following or parametric priors.
3. **Small NLI verifier (`nli-deberta-v3-small`):** Efficient on CPU, but weaker than larger DeBERTa-large or LLM judges on multi-hop reasoning, numerical comparisons, negation, and subtle contradictions.
4. **Constructed stress-test evidence:** Manually/semi-synthetically controlled `partial`, `missing`, and `contradictory` passages maximize internal validity but may not match the noisy distribution of real-world web or enterprise corpora.
5. **Small development set for calibration:** Fitting temperature/Platt/isotonic scaling on 60–80 dev examples carries overfitting variance; simpler methods (e.g., temperature scaling) are preferred over flexible isotonic fits unless justified.
6. **Heuristic claim splitting:** Rule-based sentence/clause extraction may merge or break compound claims imperfectly, affecting unsupported-claim rates.
7. **Correlated errors / parametric agreement:** As noted in `arXiv:2608.22228`, if both generator parametric memory and a misleading passage endorse the same wrong entity, NLI verification against that passage will validate the error rather than catch it.
8. **Single-annotator manual evaluation risk:** If benchmark labels and ~30 failure-analysis annotations are completed by one researcher, subjective boundary cases (especially `partial` vs. `complete`) can introduce bias; mitigation is documenting explicit rubrics before inspecting test outputs.
9. **HIGH PRIORITY — Lexical overlap imbalance in provisional Phase 3 benchmark:** Automated validation (`data/benchmarks/validation_report.json`) measured materially lower exact question-token overlap on `partial` (`0.315` test / `0.439` dev) and `missing` (`0.221` test / `0.220` dev) compared to `complete` (`0.775` / `0.676`) and `contradictory` (`0.764` / `0.666`). Left unaddressed, simple lexical-overlap heuristics could partially separate insufficient-evidence conditions from `complete`/`contradictory` cases without genuine semantic sufficiency checking (directly threatening construct validity noted in `arXiv:2609.37469`). Hardening `partial` and `missing` passages to reuse target-entity/question tokens naturally is **mandatory before freezing the benchmark for Phase 7**.
10. **NLI with interrogative questions for pre-generation sufficiency:** Standard NLI encoders (`nli-deberta-v3-small`) are trained on declarative `(premise, hypothesis)` entailment pairs, not question-answering sufficiency. Wrapping questions into *"This passage directly answers the question: ..."* is out-of-distribution—confirmed empirically in the Phase 4 T4 dev audit ([experiments/artifacts/phase4_verification_report.md](experiments/artifacts/phase4_verification_report.md)), where `D009_complete` scored `0.079` vs. `D009_partial` scoring `0.947`.
11. **Dual-evidence interaction (`C6` vs. claim verification):** When a claim is simultaneously supported by one passage and contradicted by another, `EvidenceVerifier` flags `is_conflicted=True` (`hallucination_risk_label="CONFLICTING_EVIDENCE"`) rather than hiding the contradiction behind whichever raw logit is larger. Consequently, `C6_no_contradiction_detection` disables *inter-source passage conflict detection* while post-generation claim verification can still detect that a generated claim conflicts with another supplied passage (confirmed live on `D001_contradictory` in Phase 4).
12. **`nli-deberta-v3-small` contradiction over-prediction & Phase 4B exploratory comparison:** On the Phase 4 dev audit (`64` cases), `nli-deberta-v3-small` flagged `28/48` non-contradictory cases as contradictory (`P=0.3488, R=0.9375, F1=0.5085`). In the subsequent Phase 4B exploratory dev `v1.1` comparison ([experiments/artifacts/phase4b_nli_comparison_report.md](experiments/artifacts/phase4b_nli_comparison_report.md)), both `nli-deberta-v3-small` (`4/6`) and `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`5/6`) failed compatible-neutral sanity checks due to over-aggressive contradiction bias (all 3 models matched verified `id2label` mappings). `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` passed `6/6` sanity checks and achieved the highest exploratory case F1 (`0.7895`), pair F1 (`0.6383`), and pair AUROC (`0.9719`), though it missed `D014_contradictory` (`sym=0.1247`) and remains a **provisional leading candidate** (not finalized) pending Phase 4C end-to-end verification and Phase 5 question-grouped validation.
13. **Bidirectional NLI asymmetry (`max` vs. `min`/`mean`):** Under the current symmetric aggregation rule `max(C(A,B), C(B,A)) >= 0.65`, most Phase 4B pair-level false positives were triggered in only one direction (`13/16` Large, `16/21` Base, `38/61` Small). Evaluating mutual/averaged bidirectional aggregation alongside threshold calibration is reserved for Phase 5 question-grouped development validation. Also note `batch_size` (`8` vs. `4`) and observed checkpoint precision patterns (consistent with FP16 defaults on MoritzLaurer HF checkpoints, unverified without inspecting HF `config.json`) should be aligned before final model selection.
14. **Hard pre-generation sufficiency gating & trailing-citation splitting (Phase 4C audit):** In the Phase 4C real-model dev `v1.1` audit ([experiments/artifacts/phase4c_verification_report.md](experiments/artifacts/phase4c_verification_report.md)), disabling interrogative NLI and using exact unlemmatized question-token overlap (`threshold=0.50`) as a **hard** pre-generation gate produced `85%` abstention on `C3`/`C5`/`C6` (`14/20` pre-gen refusals, `60%` false refusals on `complete`: `D009`, `D011`, `D014`) and let `D015_missing` pass (`"Robert Walton"` character name triggering `_has_plausible_person_name`). Additionally, `claim_extractor._split_sentences()` split between trailing `.` and `[cN]` tags, leaving `16/19` cited `C3`–`C6` answers with `num_citations_checked == 0`. Both must be addressed before Phase 5 calibration and Phase 7 execution.

### Experimental Assumptions
- All controlled experiments treat supplied evidence as the sole admissible grounding source (hence the distinction between factual and evidence-supported correctness).
- `temperature: 0.0` approximates deterministic decoding across Ollama CPU inference, though floating-point/version differences across environments can still introduce minor variance.
- Model licenses and local Ollama quantization defaults remain documented alongside exact model digests when downloaded in Phase 2B+.
