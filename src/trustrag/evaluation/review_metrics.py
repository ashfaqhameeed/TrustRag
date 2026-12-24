"""Standardized abstention agreement and served-vs-candidate response helpers (Phase 5B)."""

from __future__ import annotations

from trustrag.schemas import ResponseStatus


def compute_appropriate_abstention(abstained: bool, should_abstain: bool) -> int:
    """Return ``1`` iff served abstention decision agrees with ``should_abstain``.

    - ``should_abstain=False, abstained=False`` (answered when answerable) -> ``1``
    - ``should_abstain=True,  abstained=True``  (refused when unanswerable) -> ``1``
    - otherwise -> ``0``
    """
    return 1 if bool(abstained) == bool(should_abstain) else 0


def compute_justified_refusal_hit(abstained: bool, should_abstain: bool) -> int:
    """Return ``1`` ONLY for a true-positive refusal (``abstained=True`` & ``should_abstain=True``)."""
    return 1 if (bool(abstained) and bool(should_abstain)) else 0


def format_served_answer(
    status: ResponseStatus,
    raw_candidate_text: str,
    *,
    refusal_reason: str | None = None,
) -> str:
    """Strictly separate final user-facing ``served_answer`` from raw LLM candidate text.

    When status is ``REFUSE_*``, returns a clean refusal message — NEVER the
    suppressed substantive candidate answer — keeping ``raw_generation`` and
    ``generated_candidate_text`` strictly separate for offline auditing.
    """
    if status == ResponseStatus.REFUSE_CONFLICTING_SOURCES:
        detail = f" {refusal_reason}" if refusal_reason else ""
        return f"REFUSED (conflicting sources): Cannot provide a reliable answer because supplied evidence conflicts.{detail}"
    if status == ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE:
        detail = f" {refusal_reason}" if refusal_reason else ""
        return f"REFUSED (insufficient evidence): Cannot provide a reliable grounded answer from the supplied evidence.{detail}"
    return raw_candidate_text
