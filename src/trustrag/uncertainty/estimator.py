"""Transparent composite uncertainty estimator over active verification signals (Phase 5).

Combines ONLY signals enabled and observed for a given configuration,
automatically renormalizing active weights to sum to ``1.0`` so ablations
(``C4``/``C5``/``C6``) never retain dead weight.

IMPORTANT: ``raw_uncertainty`` is an **uncalibrated heuristic risk score** in
``[0, 1]`` (higher = riskier / more uncertain). It is NOT a calibrated
probability until transformed by a fitted dev-only calibrator from
:mod:`trustrag.uncertainty.calibration`.
"""

from __future__ import annotations

import statistics
from typing import Literal, Sequence

from trustrag.schemas import (
    CitationVerification,
    ClaimStatus,
    ClaimVerification,
    EvidenceSufficiencyResult,
    UncertaintyEstimate,
)

DEFAULT_SIGNAL_WEIGHTS: dict[str, float] = {
    "evidence_sufficiency": 0.25,
    "claim_verification": 0.35,
    "contradiction": 0.25,
    "citation_validity": 0.15,
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class CompositeUncertaintyEstimator:
    """Computes transparent, active-weight-renormalized risk in ``[0, 1]``."""

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        claim_risk_mode: Literal["mean_non_entailment", "unsupported_rate"] = "mean_non_entailment",
        missing_citation_penalty: float = 0.50,
    ) -> None:
        self.weights = dict(weights or DEFAULT_SIGNAL_WEIGHTS)
        if claim_risk_mode not in {"mean_non_entailment", "unsupported_rate"}:
            raise ValueError(f"Unsupported claim_risk_mode: {claim_risk_mode!r}")
        self.claim_risk_mode = claim_risk_mode
        self.missing_citation_penalty = _clamp01(missing_citation_penalty)

    def estimate(
        self,
        *,
        evidence_sufficiency: EvidenceSufficiencyResult | None = None,
        claim_verifications: Sequence[ClaimVerification] | None = None,
        claim_verification_enabled: bool = False,
        max_conflict_score: float | None = None,
        contradiction_detection_enabled: bool = False,
        citation_verifications: Sequence[CitationVerification] | None = None,
        citation_verification_enabled: bool = False,
        prompt_abstained: bool = False,
        retrieval_uncertainty: float | None = None,
    ) -> UncertaintyEstimate:
        """Compute composite uncalibrated risk across active signals."""
        active_signals: dict[str, float] = {}
        reasons: list[str] = []

        # 1. Pre-generation evidence insufficiency risk (1 - sufficiency)
        if evidence_sufficiency is not None:
            suff_risk = _clamp01(1.0 - evidence_sufficiency.score)
            active_signals["evidence_sufficiency"] = round(suff_risk, 4)
            if suff_risk >= 0.50:
                reasons.append(
                    f"Low evidence sufficiency signal (score={evidence_sufficiency.score:.3f}, risk={suff_risk:.3f})."
                )

        # 2. Post-generation claim support risk
        if claim_verification_enabled and claim_verifications:
            if self.claim_risk_mode == "mean_non_entailment":
                non_ent = [_clamp01(1.0 - cv.entailment_prob) for cv in claim_verifications]
                claim_risk = statistics.mean(non_ent)
            else:
                bad = sum(
                    1 for cv in claim_verifications if cv.status != ClaimStatus.SUPPORTED
                )
                claim_risk = bad / len(claim_verifications)
            claim_risk = _clamp01(claim_risk)
            active_signals["claim_verification"] = round(claim_risk, 4)
            n_contra = sum(
                1 for cv in claim_verifications if cv.status == ClaimStatus.CONTRADICTED
            )
            n_unsup = sum(
                1 for cv in claim_verifications if cv.status == ClaimStatus.UNSUPPORTED
            )
            if n_contra:
                reasons.append(f"{n_contra} claim(s) contradicted by supplied evidence.")
            elif n_unsup:
                reasons.append(f"{n_unsup} claim(s) lacked sufficient entailment support.")

        # 3. Inter-source contradiction risk (continuous raw aggregated score)
        if contradiction_detection_enabled and max_conflict_score is not None:
            conflict_risk = _clamp01(max_conflict_score)
            active_signals["contradiction"] = round(conflict_risk, 4)
            if conflict_risk >= 0.50:
                reasons.append(f"Elevated inter-source contradiction score ({conflict_risk:.3f}).")

        # 4. Citation validity risk (1 - citation correctness rate)
        if citation_verification_enabled:
            if citation_verifications:
                correct = sum(1 for cv in citation_verifications if cv.citation_correct)
                cite_risk = _clamp01(1.0 - (correct / len(citation_verifications)))
                active_signals["citation_validity"] = round(cite_risk, 4)
                if cite_risk > 0.0:
                    reasons.append(
                        f"Citation validity risk={cite_risk:.3f} ({correct}/{len(citation_verifications)} valid)."
                    )
            elif not prompt_abstained:
                active_signals["citation_validity"] = round(self.missing_citation_penalty, 4)
                reasons.append(
                    f"No citations extracted on non-abstaining response (penalty={self.missing_citation_penalty:.2f})."
                )

        # 5. Optional retrieval uncertainty (kept separate from fixed-context runs unless provided)
        if retrieval_uncertainty is not None:
            ret_risk = _clamp01(retrieval_uncertainty)
            active_signals["retrieval"] = round(ret_risk, 4)

        if prompt_abstained:
            reasons.append("Generator emitted explicit prompt abstention.")

        # Renormalize weights strictly over active signals present in active_signals
        raw_weights = {
            k: max(0.0, float(self.weights.get(k, 0.0)))
            for k in active_signals.keys()
        }
        total_w = sum(raw_weights.values())
        if total_w <= 0.0:
            if active_signals:
                equal = 1.0 / len(active_signals)
                norm_weights = {k: round(equal, 6) for k in active_signals}
            else:
                norm_weights = {}
        else:
            norm_weights = {k: round(v / total_w, 6) for k, v in raw_weights.items()}

        if not active_signals:
            raw_uncertainty = 1.0 if prompt_abstained else 0.0
        else:
            raw_uncertainty = sum(
                active_signals[k] * norm_weights[k] for k in active_signals
            )
            if prompt_abstained:
                raw_uncertainty = max(raw_uncertainty, 0.75)

        return UncertaintyEstimate(
            active_signals=active_signals,
            active_weights=norm_weights,
            raw_uncertainty=round(_clamp01(raw_uncertainty), 4),
            calibrated_confidence=None,
            scores_are_calibrated=False,
            trigger_reasons=reasons,
        )
