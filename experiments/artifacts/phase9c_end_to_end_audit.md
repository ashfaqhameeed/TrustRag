# Phase 9C — End-to-End Live Inference Audit Report (Google Colab Tesla T4)

> **Track Separation & Scope:** This audit covers **17 genuine non-mock end-to-end runs** (`16` independent Northport demonstration queries + `1` custom solar inverter query) executed on Google Colab **Tesla T4** (`PyTorch 2.14.1+cu130`, `git_commit=a5cc2a1`, `git_dirty=false`, `is_mock=false`, `human_verified=false`). It is **strictly separate** from the controlled fixed-context Phase 7 benchmark (`1,200` runs). A 16-question demonstration is qualitative and **not statistically powered**.

---

## 1. Artifact Integrity (SHA-256 Verified)

All three Phase 9A artifacts match their independently verified Windows SHA-256 hashes and are now added to the repository's automated protection suite (**`41 → 44` protected hashes**):

| Artifact | SHA-256 |
| --- | --- |
| `experiments/artifacts/phase9a_end_to_end_demo_16.jsonl` | `e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020` |
| `experiments/artifacts/phase9a_end_to_end_demo_16_summary.json` | `856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d` |
| `experiments/artifacts/phase9a_custom_query_result.json` | `43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84` |

Machine-readable summary: [phase9c_metrics_summary.json](phase9c_metrics_summary.json) (generated reproducibly by [scripts/analyze_phase9c_end_to_end.py](../../scripts/analyze_phase9c_end_to_end.py)).

---

## 2. Execution Configuration & Provenance

- **Retrieval:** Hybrid RRF (`BAAI/bge-small-en-v1.5` dense [NumPy fallback in Colab] + `BM25Okapi`, `rrf_k=60`, `top_k_context=4`), Cross-Encoder reranking **OFF** (`use_reranker=false`)
- **Generator:** `Qwen/Qwen2.5-1.5B-Instruct` (FP16 CUDA)
- **NLI Verifier:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
- **Frozen Policy:** `phase5e_v1_exploratory_frozen` (`SHA-256: a055631d...`), weights `0.25/0.35/0.25/0.15`, `conflict_aggregation=min`, `conflict_override_threshold=0.55`, `T=0.371535`, `calibrated_abstain_threshold=0.30` — **zero post-hoc tuning**
- **Hardware / Timing:** Tesla T4 (`14.56 GB` VRAM), total elapsed **`25.686 s`** for all 16 queries (`mean 1,604.77 ms`, `median 1,564.86 ms`, `mean retrieval 17.48 ms`).

---

## 3. Observed End-to-End Results (n = 16 Northport Demo)

| Scenario | n | Answered | Refused | Final Statuses | Expected Docs in Top-4 |
| --- | :---: | :---: | :---: | --- | :---: |
| `supported` | 4 | **1** | **3** | `1 ANSWER`, `2 REFUSE_CONFLICTING_SOURCES`, `1 REFUSE_INSUFFICIENT_EVIDENCE` | `4 / 4` (all Rank 1) |
| `incomplete` | 4 | 0 | 4 | `4 REFUSE_INSUFFICIENT_EVIDENCE` | `4 / 4` |
| `missing` | 4 | 0 | 4 | `4 REFUSE_INSUFFICIENT_EVIDENCE` | N/A |
| `contradictory` | 4 | 0 | 4 | `3 REFUSE_CONFLICTING_SOURCES`, `1 REFUSE_INSUFFICIENT_EVIDENCE` | `4 / 4` |
| **Total** | **16** | **1** | **15** | Coverage **`6.25%`** · Supported FRR **`75.0%`** | **`12 / 12` (100%)** |

> **Critical honesty note — Refusal alone does NOT prove verification accuracy:** **`10 of 16`** queries were **natively abstained by `Qwen2.5-1.5B-Instruct`** (`INSUFFICIENT_EVIDENCE: ...`): `9` challenging cases (`DEMO05–DEMO08` incomplete, `DEMO09–DEMO12` missing, and `DEMO16` contradictory) **plus** `1` supported false abstention (`DEMO04`). TrustRAG's verification gate *actively blocked* the generator's one-sided draft on **`DEMO13` (`08:00`), `DEMO14` (`-18°C`), and `DEMO15` (`26 knots`)** — **plus** the custom solar inverter query.

---

## 4. Root-Cause Analysis of Supported False Refusals (`DEMO01`, `DEMO03`, `DEMO04`)

| Case | Retrieved Rank-1 | Generator Draft | Primary Root Cause | Secondary Finding |
| --- | --- | --- | --- | --- |
| **`DEMO01`** (`48 V` rover battery) | `np_rover_power` (correct!) | Accurate (`"48 volts. This information can be found in [c1]."`) | **Retrieval pollution → off-topic conflict override:** Ranks 2–3 pulled `np_ferry_spec_a` (`18 knots`) & `np_ferry_spec_b` (`26 knots`), which genuinely conflict (`min=0.9966`) about the *ferry*, NOT the rover battery. | Meta-clause `"This information can be found in [c1]."` failed claim (`0.0009`) & citation (`0/1`), **but** without the off-topic conflict override, counterfactual linear risk `0.3562` → `cal_conf=0.8311` (`risk=0.1689 < 0.30`) would have been **answered**. |
| **`DEMO02`** (`15 min` shuttle) | `np_shuttle_ops` (correct!) | Accurate + valid `[c1]` | **None — `ANSWER` served** (`cal_conf=0.9999`, `0` conflicts). | Clean reference run. |
| **`DEMO03`** (`68%` humidity) | `np_conservatory_climate` (correct!) | Accurate + valid `[c1]` (`ent=0.9966`, `cit=1.0`) | **Retrieval pollution → off-topic conflict override:** Ranks 2–3 pulled `np_seed_vault_a` (`-18°C`) & `np_seed_vault_b` (`-24°C`), conflicting (`min=0.9990`) about the *seed vault*, NOT humidity. | Spurious claim contradiction flag (`entailment=0.9966`, `contradiction=0.9668`) from unrelated context in the same top-4 window. |
| **`DEMO04`** (`18 months` water tower) | `np_water_tower` (correct!) | **False abstention:** `"INSUFFICIENT_EVIDENCE: ..."` | **Generator false native prompt abstention** (`Qwen2.5-1.5B-Instruct`). Zero conflicts (`[]`), high sufficiency (`0.950`). | Neither retrieval, conflict detection, claim/citation verification, nor calibration caused `DEMO04`. |

### Systemic Finding Across the 18-Doc Corpus
**7 of 12 non-contradictory queries** (`DEMO01`, `DEMO03`, `DEMO06`, `DEMO09`, `DEMO10`, `DEMO11`, `DEMO12`) pulled an **unrelated conflicting document pair** (`np_ferry_spec_a/b`, `np_seed_vault_a/b`, or `np_hours_notice_a/b`) into `top_k_context=4`. Because `ConflictDetector` checks **all passage pairs unconditionally** — without first checking whether those passages are *relevant to the user's question* — an unrelated conflict anywhere in a corpus can trigger a refusal on an otherwise clear query! (In `DEMO06` and `DEMO09–DEMO12`, the generator had already emitted `INSUFFICIENT_EVIDENCE`, masking the off-topic conflict flag.)

---

## 5. Custom Live Inference Audit (Solar Inverter Warranty)

- **Question:** *"What is the standard parts warranty period for the Model S-400 solar inverter?"*
- **Retrieved:** Rank 1 `Manual A` (`5-year`), Rank 2 `Bulletin B` (`10-year`), `total_retrieval_ms = 12.037 ms`.
- **Generator Draft (hedged synthesis):** *"The standard parts warranty period for the Model S-400 solar inverter is 5 years according to [c1], but it can be up to 10 years as stated in [c2]."*
- **How Verification Blocked the Draft:**
  1. Pairwise bidirectional NLI flagged **`Manual A` ↔ `Bulletin B`**: `A→B = 0.9985`, `B→A = 0.9927`, **`min = 0.9927`** (`≥ 0.55` override & `≥ 0.65` conflict flag).
  2. Claim verifier also flagged `cl000` `CONTRADICTED` (`contradiction=0.9814`, `entailment=0.0014`).
  3. Both citations existed (`1.0`) but failed single-passage entailment (`0/2`, `0.0007` & `0.0014`) because neither source alone supported the merged *"5 years ... up to 10 years"* sentence.
  4. `raw_uncertainty = 0.8438` → `calibrated_confidence = 0.0106` (`risk = 0.9894 ≥ 0.30`).
  5. `format_served_answer()` **replaced the draft** with `REFUSE_CONFLICTING_SOURCES`, clearing `cited_chunk_ids=[]` and preserving both sources inside `refusal_cited_chunk_ids`.
- **End-to-End Latency:** **`1,712.152 ms`** (`chunk=0.12 ms`, `index=14.67 ms`, `retrieval=12.04 ms`, `gen+verify=1,691.34 ms`).

---

## 6. Future Improvements (Documented Only — Frozen Policy Untouched)

1. **Question-Scoped Conflict Detection:** Restrict pairwise contradiction detection to passages that are actually *relevant to the question* (or cited by the drafted answer), instead of firing unconditionally on off-topic pairs in `top_k_context`.
2. **Optional Reranking / Relevance Filtering:** Evaluate `use_reranker=True` (already implemented) or stricter fused-score cutoffs to keep off-topic conflicting pairs out of the generator's context window.
3. **Meta-Clause Stripping Before Claim/Citation Checks:** Strip boilerplate phrases like `"This information can be found in [c1]."` before splitting sentences into NLI claims (helps both Phase 7's `5/6` complete FRRs and `DEMO01`).
4. **Larger / Less Over-Cautious Generator:** Evaluate a larger generator on Colab to reduce false native abstentions like `DEMO04`.
5. **Independent Human Evaluation & Larger End-to-End Benchmark:** Scale well beyond 16 synthetic Northport questions with human-verified labels before drawing statistical conclusions.

---

## 7. Honest Limitations
- Small qualitative sample (`n = 16` synthetic Northport queries + `1` custom query) — **not statistically generalizable**.
- `75%` supported FRR reveals a major real-world gap when transferring fixed-context conflict checks directly to open-corpus retrieval.
- `human_verified: false`, `confirmatory: false`.
