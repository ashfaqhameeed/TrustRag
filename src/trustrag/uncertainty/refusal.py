"""Tiered decision policies mapping uncertainty scores to ANSWER / CAUTION / ABSTAIN (Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from trustrag.schemas import ResponseStatus, UncertaintyEstimate

DecisionAction = Literal["ANSWER", "ANSWER_WITH_CAUTION", "ABSTAIN"]


@dataclass
class RefusalDecision:
    """Structured abstention decision with explicit attribution."""

    action: DecisionAction
    response_status: ResponseStatus
    abstained: bool
    uncertainty_score: float
    scores_are_calibrated: bool = False
    reasons: list[str] = field(default_factory=list)


class DecisionPolicy:
    """Maps continuous uncertainty risk in ``[0, 1]`` to tiered actions.

    Thresholds:
        - ``risk < caution_threshold`` -> ``ANSWER``
        - ``caution_threshold <= risk < abstain_threshold`` -> ``ANSWER_WITH_CAUTION``
        - ``risk >= abstain_threshold`` -> ``ABSTAIN``
    """

    def __init__(
        self,
        *,
        caution_threshold: float = 0.35,
        abstain_threshold: float = 0.55,
        hard_conflict_abstain: bool = False,
        conflict_abstain_threshold: float = 0.65,
    ) -> None:
        if not (0.0 <= caution_threshold <= abstain_threshold <= 1.0):
            raise ValueError(
                f"Expected 0 <= caution_threshold ({caution_threshold}) <= "
                f"abstain_threshold ({abstain_threshold}) <= 1"
            )
        self.caution_threshold = float(caution_threshold)
        self.abstain_threshold = float(abstain_threshold)
        self.hard_conflict_abstain = hard_conflict_abstain
        self.conflict_abstain_threshold = float(conflict_abstain_threshold)

    def decide(
        self,
        estimate: UncertaintyEstimate,
        *,
        has_conflict: bool = False,
        prompt_abstained: bool = False,
        contradicted_claims: int = 0,
    ) -> RefusalDecision:
        """Apply tiered decision thresholds using calibrated confidence if available."""
        if estimate.calibrated_confidence is not None and estimate.scores_are_calibrated:
            risk = max(0.0, min(1.0, 1.0 - estimate.calibrated_confidence))
            is_calibrated = True
        else:
            risk = max(0.0, min(1.0, estimate.raw_uncertainty))
            is_calibrated = False

        reasons = list(estimate.trigger_reasons)
        conflict_signal = estimate.active_signals.get("contradiction", 0.0)

        if self.hard_conflict_abstain and (has_conflict or conflict_signal >= self.conflict_abstain_threshold):
            reasons.append("Hard conflict abstention policy triggered.")
            return RefusalDecision(
                action="ABSTAIN",
                response_status=ResponseStatus.REFUSE_CONFLICTING_SOURCES,
                abstained=True,
                uncertainty_score=round(risk, 4),
                scores_are_calibrated=is_calibrated,
                reasons=reasons,
            )

        if prompt_abstained:
            return RefusalDecision(
                action="ABSTAIN",
                response_status=ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE,
                abstained=True,
                uncertainty_score=round(risk, 4),
                scores_are_calibrated=is_calibrated,
                reasons=reasons or ["Generator emitted explicit prompt abstention."],
            )

        if risk >= self.abstain_threshold:
            if has_conflict or (
                conflict_signal >= self.conflict_abstain_threshold and contradicted_claims == 0
            ):
                status = ResponseStatus.REFUSE_CONFLICTING_SOURCES
            else:
                status = ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
            reasons.append(
                f"Uncertainty risk={risk:.3f} >= abstain_threshold={self.abstain_threshold:.2f}."
            )
            return RefusalDecision(
                action="ABSTAIN",
                response_status=status,
                abstained=True,
                uncertainty_score=round(risk, 4),
                scores_are_calibrated=is_calibrated,
                reasons=reasons,
            )

        if risk >= self.caution_threshold:
            reasons.append(
                f"Uncertainty risk={risk:.3f} in caution band [{self.caution_threshold:.2f}, {self.abstain_threshold:.2f})."
            )
            return RefusalDecision(
                action="ANSWER_WITH_CAUTION",
                response_status=ResponseStatus.ANSWER_WITH_CAUTION,
                abstained=False,
                uncertainty_score=round(risk, 4),
                scores_are_calibrated=is_calibrated,
                reasons=reasons,
            )

        return RefusalDecision(
            action="ANSWER",
            response_status=ResponseStatus.ANSWER,
            abstained=False,
            uncertainty_score=round(risk, 4),
            scores_are_calibrated=is_calibrated,
            reasons=reasons,
        )
