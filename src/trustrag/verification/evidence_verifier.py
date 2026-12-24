"""NLI-based claim-to-evidence verification & hallucination indicators (Phase 4).

IMPORTANT:
- Classifies **evidence support** relative to supplied/retrieved passages,
  NOT absolute real-world factual truth.
- Raw NLI scores are **uncalibrated model softmax scores**, NOT calibrated
  probabilities (calibration belongs in Phase 5 on the development split).
"""

from __future__ import annotations

from typing import Literal, Sequence

from trustrag.schemas import Claim, ClaimStatus, ClaimVerification, RetrievedChunk
from trustrag.verification.nli_backend import (
    NLIBackend,
    assert_no_mock_nli_for_experiment,
    sanitize_chunks_for_model,
)


def _hallucination_risk_label(
    status: ClaimStatus,
    *,
    is_conflicted: bool = False,
) -> Literal[
    "LOW_EVIDENCE_RISK",
    "UNSUPPORTED_CLAIM",
    "CONTRADICTED_BY_EVIDENCE",
    "CONFLICTING_EVIDENCE",
]:
    if is_conflicted:
        return "CONFLICTING_EVIDENCE"
    if status == ClaimStatus.SUPPORTED:
        return "LOW_EVIDENCE_RISK"
    if status == ClaimStatus.CONTRADICTED:
        return "CONTRADICTED_BY_EVIDENCE"
    return "UNSUPPORTED_CLAIM"


class EvidenceVerifier:
    """Verifies atomic claims against raw passage text via a configurable NLI backend."""

    def __init__(
        self,
        nli_backend: NLIBackend,
        *,
        entailment_threshold: float = 0.60,
        contradiction_threshold: float = 0.65,
        allow_mock: bool = False,
    ) -> None:
        assert_no_mock_nli_for_experiment(nli_backend, allow_mock=allow_mock)
        self.nli_backend = nli_backend
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold

    def verify_claims(
        self,
        claims: Sequence[Claim],
        chunks: Sequence[RetrievedChunk],
    ) -> list[ClaimVerification]:
        """Score every ``(chunk_text, claim_text)`` pair and return claim verdicts."""
        if not claims:
            return []
        sanitized = sanitize_chunks_for_model(chunks)
        if not sanitized:
            return [
                ClaimVerification(
                    claim=claim,
                    best_chunk_id=None,
                    entailment_prob=0.0,
                    neutral_prob=1.0,
                    contradiction_prob=0.0,
                    status=ClaimStatus.UNSUPPORTED,
                    unsupported_flag=True,
                    hallucination_risk_label="UNSUPPORTED_CLAIM",
                    scores_are_calibrated=False,
                    explanation="No evidence passages supplied; claim is unsupported.",
                )
                for claim in claims
            ]

        pairs: list[tuple[str, str]] = []
        pair_map: list[tuple[int, str]] = []
        for c_idx, claim in enumerate(claims):
            for chunk_id, chunk_text in sanitized:
                pairs.append((chunk_text, claim.text))
                pair_map.append((c_idx, chunk_id))

        scores = self.nli_backend.score_pairs(pairs)
        per_claim: list[list[tuple[str, float, float, float]]] = [[] for _ in claims]
        for (c_idx, chunk_id), sc in zip(pair_map, scores):
            per_claim[c_idx].append((chunk_id, sc.entailment, sc.neutral, sc.contradiction))

        verifications: list[ClaimVerification] = []
        for claim, entries in zip(claims, per_claim):
            best_ent_chunk, best_ent, best_ent_neu, best_ent_con = max(entries, key=lambda x: x[1])
            best_con_chunk, best_con_ent, best_con_neu, best_con = max(entries, key=lambda x: x[3])

            supporting_ids = [
                cid for cid, ent, _neu, _con in entries if ent >= self.entailment_threshold
            ]
            contradicting_ids = [
                cid for cid, _ent, _neu, con in entries if con >= self.contradiction_threshold
            ]
            is_conflicted = bool(supporting_ids and contradicting_ids)

            if is_conflicted:
                # Claim is simultaneously entailed by at least one passage AND contradicted by another.
                # Surface BOTH sets explicitly instead of silently picking whichever raw logit is larger.
                status = ClaimStatus.CONTRADICTED
                chosen_chunk = best_con_chunk
                ent_s, neu_s, con_s = best_ent, best_con_neu, best_con
                explanation = (
                    f"Conflicting evidence: claim is simultaneously supported by {supporting_ids} "
                    f"(max raw NLI entailment={best_ent:.3f}) AND contradicted by {contradicting_ids} "
                    f"(max raw NLI contradiction={best_con:.3f}). Uncalibrated evidence-level check."
                )
            elif best_con >= self.contradiction_threshold and best_con > best_ent:
                status = ClaimStatus.CONTRADICTED
                chosen_chunk = best_con_chunk
                ent_s, neu_s, con_s = best_con_ent, best_con_neu, best_con
                explanation = (
                    f"Contradicted by passage {chosen_chunk} "
                    f"(raw NLI contradiction={con_s:.3f} >= {self.contradiction_threshold:.2f}; "
                    f"entailment={ent_s:.3f}). Uncalibrated evidence-level check."
                )
            elif best_ent >= self.entailment_threshold:
                status = ClaimStatus.SUPPORTED
                chosen_chunk = best_ent_chunk
                ent_s, neu_s, con_s = best_ent, best_ent_neu, best_ent_con
                explanation = (
                    f"Entailed by passage {chosen_chunk} "
                    f"(raw NLI entailment={ent_s:.3f} >= {self.entailment_threshold:.2f}). "
                    "Indicates passage support, not guaranteed real-world truth."
                )
            else:
                status = ClaimStatus.UNSUPPORTED
                chosen_chunk = best_ent_chunk
                ent_s, neu_s, con_s = best_ent, best_ent_neu, best_ent_con
                explanation = (
                    f"Insufficient entailment from supplied passages "
                    f"(best={chosen_chunk}, raw NLI entailment={ent_s:.3f} < {self.entailment_threshold:.2f}, "
                    f"neutral={neu_s:.3f}, contradiction={best_con:.3f})."
                )

            verifications.append(
                ClaimVerification(
                    claim=claim,
                    best_chunk_id=chosen_chunk,
                    entailment_prob=round(ent_s, 4),
                    neutral_prob=round(neu_s, 4),
                    contradiction_prob=round(con_s, 4),
                    status=status,
                    unsupported_flag=(status != ClaimStatus.SUPPORTED),
                    hallucination_risk_label=_hallucination_risk_label(
                        status, is_conflicted=is_conflicted
                    ),
                    supporting_chunk_ids=supporting_ids,
                    contradicting_chunk_ids=contradicting_ids,
                    is_conflicted=is_conflicted,
                    scores_are_calibrated=False,
                    explanation=explanation,
                )
            )

        return verifications
