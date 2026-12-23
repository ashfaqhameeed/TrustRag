# Manual Failure-Analysis Template Guide (~30 Failed Cases)

This directory stores the **blank** template used in Phase 7 to manually inspect approximately **30 failed cases** from the real 1,200-evaluation study. **Do not** populate with synthetic, mock, or fabricated rows.

## Sampling Protocol (Target: ~30 Cases)

After completing the 1,200 fixed-context test evaluations:
1. Copy `failure_analysis_template.csv` to `experiments/artifacts/failure_analysis_30cases.csv` (or keep inside `experiments/results/` while drafting).
2. Select a **stratified** sample of ~30 failed cases (using fixed seed `42` inside each stratum) covering:
   - Missed refusals on `contradictory` cases (e.g., echoing a wrong/conflicting passage)
   - Missed refusals on `missing` cases (e.g., parametric hallucination or wrong guess)
   - Missed refusals on `partial` cases (e.g., filling missing link unsupported by text)
   - Over-refusals on `complete` cases (false-positive abstention harming coverage)
   - Citation errors (invalid ID or cited chunk does not entail claim)
   - Contradiction detector false positives / false negatives
   - Divergence cases where `factual_correct = true` yet `evidence_supported_correct = false`

## Allowed `primary_failure_category` Taxonomy

- `parametric_override` — Answered from internal memory despite missing/partial evidence
- `misleading_echo` — Repeated an incorrect/conflicting entity from misleading or contradictory passages
- `partial_evidence_extrapolation` — Over-extrapolated beyond partial facts without flagging missing link
- `over_refusal` — Abstained unnecessarily on a `complete` evidence case
- `nli_false_negative` — NLI verifier failed to entail a valid supported paraphrase/claim
- `nli_false_positive` — NLI verifier falsely entailed an unsupported/hallucinated claim
- `conflict_missed` — Contradiction detector failed to flag mutually incompatible passages
- `conflict_false_alarm` — Contradiction detector flagged compatible passages as contradictory
- `sufficiency_missed` — Pre-generation sufficiency check passed insufficient context
- `sufficiency_false_alarm` — Pre-generation sufficiency check blocked sufficient context
- `citation_mismatch` — Inline citation ID invalid or does not entail the statement citing it
- `claim_extraction_error` — Sentence/claim splitter distorted meaning before verification
- `format_or_instruction_failure` — Small generator ignored prompt formatting/abstention rules
- `calibration_threshold_error` — Reasonable underlying scores crossed a poorly placed threshold
- `other` — Document clearly in `summary_of_error`

## Allowed `root_cause_stage` Values

- `benchmark_ambiguity`
- `evidence_sufficiency`
- `contradiction_detection`
- `generation`
- `claim_extraction`
- `claim_verification`
- `citation_verification`
- `uncertainty_fusion_or_threshold`
