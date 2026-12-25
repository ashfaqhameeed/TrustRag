"""Transparent composite uncertainty estimator over active verification signals (Phase 5/5E).

Single source of truth for offline-to-live mathematical parity: delegates
aggregation directly to :func:`trustrag.uncertainty.calibration_suite.compute_aggregated_risk`
and applies optional temperature scaling via :class:`TemperatureScaler` so the
runtime pipeline reproduces offline nested-CV scores identically.

IMPORTANT: ``raw_uncertainty`` is always an **uncalibrated heuristic risk score**
in ``[0, 1]``. ``calibrated_confidence`` is populated ONLY when a fitted
calibrator temperature is explicitly supplied; ``calibration_source_status``
preserves provenance (e.g., ``exploratory_ai_reviewed_not_confirmatory``).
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
from trustrag.uncertainty.calibration import TemperatureScaler

DEFAULT_SIGNAL_WEIGHTS: dict[str, float] = {
    "evidence_sufficiency": 0.25,
    "claim_verification": 0.35,
    "contradiction": 0.25,
    "citation_validity": 0.15,
}

AggregationFamily = Literal["linear", "conflict_override", "nonlinear_interaction"]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compute_normalized_weights(
    active_signals: dict[str, float],
    base_weights: dict[str, float],
) -> dict[str, float]:
    raw_w = {k: max(0.0, float(base_weights.get(k, 0.0))) for k in active_signals}
    total_w = sum(raw_w.values())
    if total_w <= 0.0:
        if not active_signals:
            return {}
        eq = 1.0 / len(active_signals)
        return {k: round(eq, 6) for k in active_signals}
    return {k: round(v / total_w, 6) for k, v in raw_w.items()}


class CompositeUncertaintyEstimator:
    """Computes transparent, active-weight-renormalized risk in ``[0, 1]``."""

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        claim_risk_mode: Literal["mean_non_entailment", "unsupported_rate"] = "mean_non_entailment",
        missing_citation_penalty: float = 0.50,
        aggregation_family: AggregationFamily = "linear",
        conflict_override_threshold: float = 0.65,
        conflict_override_floor: float = 0.85,
        calibrated_temperature: float | None = None,
    ) -> None:
        self.weights = dict(weights or DEFAULT_SIGNAL_WEIGHTS)
        if claim_risk_mode not in {"mean_non_entailment", "unsupported_rate"}:
            raise ValueError(f"Unsupported claim_risk_mode: {claim_risk_mode!r}")
        if aggregation_family not in {"linear", "conflict_override", "nonlinear_interaction"}:
            raise ValueError(f"Unsupported aggregation_family: {aggregation_family!r}")
        if calibrated_temperature is not None and calibrated_temperature <= 0.0:
            raise ValueError(f"calibrated_temperature must be > 0, got {calibrated_temperature!r}")
        self.claim_risk_mode = claim_risk_mode
        self.missing_citation_penalty = _clamp01(missing_citation_penalty)
        self.aggregation_family: AggregationFamily = aggregation_family
        self.conflict_override_threshold = float(conflict_override_threshold)
        self.conflict_override_floor = float(conflict_override_floor)
        self.calibrated_temperature = (
            float(calibrated_temperature) if calibrated_temperature is not None else None
        )

    def estimate_from_signals(
        self,
        active_signals: dict[str, float],
        *,
        prompt_abstained: bool = False,
        reasons: Sequence[str] = (),
    ) -> UncertaintyEstimate:
        """Compute risk + optional temperature-calibrated confidence directly from active signals.

        Shared identically by live pipeline execution and Phase 5E offline-to-live
        parity checks.
        """
        from trustrag.uncertainty.calibration_suite import compute_aggregated_risk

        rounded_signals = {k: round(_clamp01(v), 4) for k, v in active_signals.items()}
        norm_weights = _compute_normalized_weights(rounded_signals, self.weights)
        raw_risk = compute_aggregated_risk(
            rounded_signals,
            weights=self.weights,
            family=self.aggregation_family,
            conflict_override_threshold=self.conflict_override_threshold,
            conflict_override_floor=self.conflict_override_floor,
            prompt_abstained=prompt_abstained,
        )

        calibrated_conf: float | None = None
        is_cal = False
        if self.calibrated_temperature is not None:
            scaler = TemperatureScaler()
            scaler.temperature = self.calibrated_temperature
            calibrated_conf = round(float(scaler.predict([1.0 - raw_risk])[0]), 6)
            is_cal = True

        return UncertaintyEstimate(
            active_signals=rounded_signals,
            active_weights=norm_weights,
            raw_uncertainty=round(raw_risk, 6),
            calibrated_confidence=calibrated_conf,
            scores_are_calibrated=is_cal,
            trigger_reasons=list(reasons),
        )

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
        """Compute composite risk (and optional calibrated confidence) from module outputs."""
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
            if conflict_risk >= self.conflict_override_threshold:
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

        # 5. Optional retrieval uncertainty (separate from fixed-context runs unless provided)
        if retrieval_uncertainty is not None:
            ret_risk = _clamp01(retrieval_uncertainty)
            active_signals["retrieval"] = round(ret_risk, 4)

        if prompt_abstained:
            reasons.append("Generator emitted explicit prompt abstention.")

        return self.estimate_from_signals(
            active_signals,
            prompt_abstained=prompt_abstained,
            reasons=reasons,
        )
