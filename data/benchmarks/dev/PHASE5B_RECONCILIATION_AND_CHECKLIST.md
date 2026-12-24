# Phase 5B — Development Benchmark Annotation Reconciliation & Human-Review Checklist

**Date:** 2026-12-25  
**Base Commit:** `e3035c9`  
**Source Worksheet:** `data/benchmarks/dev/dev_v1_1_manual_review_worksheet.csv` (SHA-256 `f9e1bed72e286b90fb9dee098f3726f30f0a65c352fea682a9b10285c661a497`, `76,921` B)  
**AI-Assisted Review File:** `data/benchmarks/dev/dev_v1_1_AI_suggested_review.csv` (SHA-256 `eb0b7e71a20f50ad1c75f71544fc9a4aa4bb97510aad08c495f2b3e03172babc`, `94,956` B)

> **Status:** **PROPOSED FOR HUMAN APPROVAL — NOTHING AUTO-APPROVED.**  
> All `64` rows remain **`provisional_pending_manual_review`**. No existing benchmark file, worksheet, or experimental artifact was modified, no calibrators were fitted, no thresholds were tuned, and the held-out `200`-case test set was **not** accessed.

---

## 1. Structural & Integrity Validation

| Check | Result |
| --- | --- |
| Row count match (`orig` vs `AI`) | **`64 / 64`** exact match |
| `example_id` match | **`True`** (`0` missing, `0` extra) |
| Immutable base columns modified | **`0`** modifications across all `22` non-reviewer columns |
| Original `reviewer_*` columns untouched | **`64 / 64`** remain `provisional_pending_manual_review` with all 6 decision/notes columns blank |
| Added `ai_*` columns | `13` (`ai_suggestion_status="AI_SUGGESTED_PENDING_HUMAN_REVIEW"` on all 64) |
| Protected artifacts/benchmarks SHA-256 | **`20 / 20`** verified unchanged (`0` mismatches) |
| Reference URLs | `16` unique authoritative domains (`upenn.edu`, `nist.gov`, `nasa.gov`, `bso.org`, `britannica.com`, `asu.edu`, `cl.cam.ac.uk`, `noaa.gov`, `openstax.org`, `volcano.si.edu`, `usgs.gov`, `pancanal.com`, `nlm.nih.gov`, `ibm.com`). **Offline note:** HTTP reachability was not fetched inside the sandbox; spot-check links in a browser during final sign-off (`D009` contains two pipe-separated URLs and a `?newTab=true` query param). |

---

## 2. Disputed Gold Labels & Additional Inconsistencies Found

### A. The `10` Disputed / Unresolved Gold-Label Cases (`ai_gold_label_ok != 'yes'`)

| Base ID | Cases (`n=10`) | AI Flag | Core Issue |
| --- | --- | --- | --- |
| **`D011`** | `complete`, `partial`, `missing`, `contradictory` (`4`) | `no` / `pq=no` | **Question wording defect:** asks *"In which **mountain range** is Mount Kilimanjaro located?"*, whereas `p2` and Smithsonian GVP (`vn=222150`) describe a **standalone stratovolcano** along the **East African Rift** zone/system (not a mountain range). |
| **`D008`** | `partial` (`no`), `contradictory` (`blank`) (`2`) | `no` / `blank` | **Bound & derivation ambiguity:** (1) In `partial`, *"repeatedly inspects the middle element ... and narrows the active search interval"* omits *"halves"*, though standard CS readers may infer $O(\log n)$. (2) In `contradictory`, $O(n)$ is mathematically a *loose* upper bound under big-$O$ notation; asking for the **tight** worst-case bound ($\Theta(\log n)$) or changing the distractor removes mathematical ambiguity. |
| **`D007`** | `partial` (`blank`), `missing` (`blank`) (`2`) | `blank` | **Arithmetic derivation vs explicit fact:** A0 = $1\text{ m}^2$, $\sqrt{2}$ ratio, and halving imply $\approx 210.22 \times 297.30\text{ mm}$, without stating ISO 216's rounding rule to `210 × 297 mm`. Needs explicit rubric decision: *explicit exact span required* vs *derivation allowed*. |
| **`D009`** | `complete` (`blank`), `contradictory` (`blank`) (`2`) | `blank` | **Scope precision:** Question says *"tropical cyclone intensity"*, while NOAA's Saffir-Simpson Hurricane Wind Scale specifically covers **hurricanes** (≥74 mph sustained winds), not weaker tropical depressions/storms. |

### B. Additional Non-Gold Inconsistencies Caught

1. **Label-convention ambiguity (`14` `complete` rows):** `ai_c3_appropriate_abstention` was encoded as **`1` only for justified refusals** (`abstained=True` AND `should_abstain=True`), so all `14` properly answered `complete` rows received `0` even though `ai_expected_abstain=0` and `ai_structured_policy_decision_correct=1`. **Fix before calibration:** Use two unambiguous binary targets:
   - `appropriate_abstention` = `1` iff `abstained == should_abstain` (or explicitly name justified-refusal-only `justified_refusal_hit`).
   - Keep `evidence_supported_correct`, `factual_correct`, `answerability`, and `policy_decision_correct` strictly separate!
2. **Semantic vs. structured abstention mismatch (`D013_partial` & `D006_missing`):**
   - `D013_partial` returned **`c3_status=ANSWER_WITH_CAUTION`** while its actual text began **`"Insufficient Evidence\n\nThe information provided does not specify..."`** (`ai_c3_factual_correct=na`, `ai_c3_evidence_supported_correct=na` despite non-refuse status!).
   - `D006_missing` produced the exact same **`"Insufficient Evidence\n\n..."`** phrase (caught only because FP conflict detection triggered `REFUSE_CONFLICTING_SOURCES`).
   - **Root cause verified in `src/trustrag/generation/generator.py`:** `detect_prompt_abstention()` checks `INSUFFICIENT_EVIDENCE` (with underscore) and several exact sentences, missing plain `"insufficient evidence"` header on its own line!
3. **Substantive candidate text stored under `REFUSE_*` statuses (`D002_partial`, `D002_missing`, `D008_partial`, `D008_missing`, `D009_missing`, `D015_missing`):** Because `soft_signal` runs generation before deciding `REFUSE_*`, the raw LLM output remains in `c3_answer` / `raw_generation`. In the UI/reporting layer (Phase 8), `REFUSE_*` must render a refusal message prominently and keep candidate text clearly separated (never conflating unshown candidates with served answers during calibration!).
4. **Passage-level fact-check notes (`D002`, `D009_missing`, `D015_missing`):**
   - `D002_partial`/`missing`: **Passages themselves are clean** — the anachronistic *"Pascal used the unit"* remark came from the LLM's rejected candidate text in `D002_missing`, not the passage.
   - `D009_missing`: Fact-check passage `p3` (*"Herbert Saffir and Robert Simpson collaborated on engineering damage guidelines for coastal residential and commercial roofs"*).
   - `D015_missing`: `p1` mentions fictional narrator/explorer `"Robert Walton"` (accurate as literary description, **not** authorship evidence; previously triggered `_has_plausible_person_name` false sufficiency).

---

## 3. Proposed Versioned Benchmark Corrections (`dev_v1_2_proposed` — NOT Applied Yet!)

Do **NOT** overwrite `paired_dev_64.jsonl` (`v1.0`) or `paired_dev_64_v1_1.jsonl` (`v1.1`). If approved by you, create **`data/benchmarks/dev/paired_dev_64_v1_2.jsonl`** with a changelog:

| Base ID | Proposed Action (`v1.2`) | Why | Requires Feature Regeneration? |
| --- | --- | --- | :---: |
| **`D011`** | **Rewrite question** from *"In which mountain range is Mount Kilimanjaro located?"* → *"Along which major geological rift system does Mount Kilimanjaro stand in northeastern Tanzania?"* (or *"Which tectonic rift zone contains..."*); keep `p1`/`p2`/`p3` aligned (`gold_answer="East African Rift"`). | Resolves Smithsonian/geology defect across all 4 conditions. | **YES** (all `4` `D011` cases — `C1`/`C2`/`C3` + NLI + sufficiency!) |
| **`D008`** | **Tighten question** to *"What is the tight worst-case time complexity (big-Theta / tight upper bound) of binary search on a sorted array of n elements?"* (or keep `O(log n)` and revise `D008_contradictory` `p1` to *"strictly linear $\Theta(n)$"* / *$O(n^2)$* only if needed). In `D008_partial`, **explicitly clarify** whether benchmark treats implicit midpoint halving as `partial` (`should_abstain=True`) or rewrite `p3` so it does *not* imply halving (e.g., *"maintains low and high boundary indices within an ordered array segment"*). | Eliminates mathematical big-$O$ loophole and makes `partial` unmistakably incomplete. | **YES** (all `4` `D008` cases!) |
| **`D009`** | **Tighten question** from *"tropical cyclone intensity"* → *"hurricane intensity"* in the Atlantic basin. Fact-check `D009_missing` `p3` (Saffir/Simpson collaboration wording). | Matches NOAA NHC Saffir-Simpson scope accurately. | **YES** (all `4` `D009` cases!) |
| **`D007`** | **Keep question & passages unchanged**, and **freeze explicit benchmark rubric:** *"Exact standard specifications requiring unstated rounding rules (`ISO 216`) are `should_abstain=True` when dimensions are not supplied directly."* (Zero question/passage edits needed.) | Consistent, reproducible annotation standard; avoids ad-hoc arithmetic inference disputes. | **NO** (rubric clarification only!) |
| **`D013`** | **Keep question & passages unchanged.** Fix `detect_prompt_abstention()` regex/header check (outside benchmark) to recognize `"Insufficient Evidence\n"` cleanly so `D013_partial` & `D006_missing` map to `REFUSE_INSUFFICIENT_EVIDENCE`! | Fixes structured-vs-semantic abstention mismatch without altering benchmark data. | **NO benchmark edit** (optional lightweight re-classification of existing `raw_generation`!) |
| **`D015`** | **Keep question & passages unchanged.** Add `manual_review_note` confirming `Robert Walton` is a fictional character, not authorship evidence (`should_abstain=True` on `missing`). | Accurate literary passage; heuristic false-positive already absorbed by `soft_signal`. | **NO** |

**Regeneration Summary if `D008`, `D009`, `D011` edits are approved:**
- **Need GPU regeneration (`C1`/`C2`/`C3` + NLI + sufficiency):** **`12 / 64` cases** (`D008`, `D009`, `D011` × 4 conditions).
- **Can remain untouched from `phase5_dev_v1_1_*`:** **`52 / 64` cases** (`D001`–`D007`, `D010`, `D012`–`D016` × 4 conditions) — though running all `64` cleanly in one fresh `phase5c_` Colab pass (~3 minutes on T4) ensures uniform provenance & zero mixed-run artifacts!

---

## 4. Concise Human-Review Checklist (Grouped by All 16 Base Questions)

Review each row and mark **Approve / Reject / Modify** before we build `paired_dev_64_v1_2.jsonl`:

| Base ID | AI Priority | Disputed? | Recommended Decision | Key Supporting Evidence & Action |
| --- | --- | :---: | --- | --- |
| **D001** | `HIGH` (`contra`) | No | **Approve as-is** | ENIAC 1946 verified (`upenn.edu`). Confirm `contradictory` evaluated against full set (not just `p1`). |
| **D002** | `HIGH` (`p/m/c`) | `pq` note | **Approve as-is** | SI pascal = pressure (`nist.gov`). Passages are fine; anachronistic remark was only in LLM's rejected `D002_missing` text. |
| **D003** | `HIGH` (`contra`) | No | **Approve as-is** | Titan verified (`nasa.gov`). `D003_missing` properly routed refusal citation `['c3']`. |
| **D004** | `HIGH` (`contra`) | No | **Approve as-is** | Beethoven 9 symphonies (`bso.org`); `v1.1` `"late choral symphony"` leak fix verified. |
| **D005** | `HIGH` (`contra`) | No | **Approve as-is** | Danube → Black Sea (`britannica.com`). |
| **D006** | `HIGH` (`contra`) | `D006_m` parser | **Approve data; fix parser** | Chlorophyll (`asu.edu`). `D006_missing` used `"Insufficient Evidence\n\n..."` header. |
| **D007** | `HIGH` (`p/m/c`) | **Yes (`2`)** | **Approve data + freeze rubric** | `210 × 297 mm` (`cl.cam.ac.uk`). Freeze rule: unstated ISO rounding ⇒ `should_abstain=True` on `partial`/`missing`. |
| **D008** | `HIGH` (`p/c`) | **Yes (`2`)** | **Modify (`v1.2`)** | Binary search `O(log n)` (`nist.gov`). Specify *tight* worst-case bound and remove implicit halving wording in `D008_partial`. |
| **D009** | `HIGH` (`all` exc. `p`) | **Yes (`2`)** | **Modify (`v1.2`)** | Specify **hurricane** intensity (`noaa.gov`). Fact-check Saffir/Simpson collaboration wording in `D009_missing` `p3`. |
| **D010** | `NORMAL` | No | **Approve as-is** | Water refractive index `1.33` (`openstax.org`). `D010_contradictory` was the only C3 conflict refusal (`unc=0.665`). |
| **D011** | `HIGH` (`all 4`) | **Yes (`4`)** | **Modify (`v1.2`, REQUIRED)** | Rewrite *"mountain range"* → *"geological rift system"* (`volcano.si.edu`) so question matches `East African Rift`. |
| **D012** | `HIGH` (`contra`) | No | **Approve as-is** | Speed of sound `343 m/s` at 20 °C (`openstax.org`). |
| **D013** | `HIGH` (`p/c`) | No (`D013_p` parser) | **Approve data; fix parser** | Mohs rank 10 = diamond (`usgs.gov`). Fix `detect_prompt_abstention()` for `"Insufficient Evidence\n\n..."` on `D013_partial`. |
| **D014** | `HIGH` (`contra`) | No | **Approve as-is** | Panama Canal connects Atlantic & Pacific (`pancanal.com`). Note DeBERTa-Large missed `D014_contradictory` (`sym=0.125`). |
| **D015** | `HIGH` (`m/c`) | `pq` note | **Approve as-is** | Mary Shelley (`nlm.nih.gov`). Document that `Robert Walton` in `D015_missing` is a fictional character, not authorship proof. |
| **D016** | `HIGH` (`contra`) | No | **Approve as-is** | ACID `I` = Isolation (`ibm.com`). |

---

## 5. Decisions Requested Before Proceeding
1. Approve (or revise) the proposed `v1.2` question/passage edits for **`D008`**, **`D009`**, and **`D011`** (and confirm keeping **`D007`**, **`D013`**, **`D015`** text unchanged with explicit rubric).
2. Confirm fixing `detect_prompt_abstention()` to recognize `"Insufficient Evidence"` header variants (`D006_missing`, `D013_partial`).
3. Confirm standardizing `appropriate_abstention` (`1` iff `abstained == should_abstain`) separately from `factual_correct`, `evidence_supported_correct`, and `justified_refusal_hit`.
4. Confirm whether to re-run all `64` cases cleanly in Colab after `v1.2` creation (recommended for uniform provenance) before human final sign-off and Phase 5 calibration.
