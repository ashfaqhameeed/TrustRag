"""Pairwise inter-source contradiction detection with configurable bidirectional aggregation.

Supports ``max`` (legacy Phase 4/4B default), ``mean``, and ``min`` aggregation
across directional raw NLI contradiction scores ``C(A->B)`` and ``C(B->A)``.
Preserves raw directional scores on every :class:`ConflictPair` for Phase 5
question-grouped dev evaluation.

Returned scores are **uncalibrated raw NLI contradiction scores**, NOT
calibrated probabilities.
"""

from __future__ import annotations

from typing import Literal, Sequence

from trustrag.schemas import ConflictPair, RetrievedChunk
from trustrag.verification.nli_backend import (
    NLIBackend,
    assert_no_mock_nli_for_experiment,
    sanitize_chunks_for_model,
)

ContradictionAggregation = Literal["max", "mean", "min"]
VALID_AGGREGATIONS = frozenset({"max", "mean", "min"})


def _snippet(text: str, max_chars: int = 160) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= max_chars else clean[: max_chars - 3].rstrip() + "..."


def aggregate_directional_contradiction(
    score_ab: float,
    score_ba: float,
    mode: ContradictionAggregation = "max",
) -> float:
    """Aggregate directional raw contradiction scores using ``max``, ``mean``, or ``min``."""
    if mode == "max":
        return max(score_ab, score_ba)
    if mode == "mean":
        return 0.5 * (score_ab + score_ba)
    if mode == "min":
        return min(score_ab, score_ba)
    raise ValueError(f"Unsupported contradiction aggregation mode: {mode!r}")


class ConflictDetector:
    """Detects pairwise contradictions across supplied/retrieved passages."""

    def __init__(
        self,
        nli_backend: NLIBackend,
        *,
        contradiction_threshold: float = 0.65,
        aggregation: ContradictionAggregation = "max",
        allow_mock: bool = False,
    ) -> None:
        if aggregation not in VALID_AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {sorted(VALID_AGGREGATIONS)}, got {aggregation!r}"
            )
        assert_no_mock_nli_for_experiment(nli_backend, allow_mock=allow_mock)
        self.nli_backend = nli_backend
        self.contradiction_threshold = contradiction_threshold
        self.aggregation: ContradictionAggregation = aggregation

    def detect_conflicts(
        self,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[list[ConflictPair], float]:
        """Return flagged :class:`ConflictPair` entries and max aggregated raw score."""
        conflicts, max_score, _all_pairs = self.detect_conflicts_with_all_pairs(chunks)
        return conflicts, max_score

    def detect_conflicts_with_all_pairs(
        self,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[list[ConflictPair], float, list[ConflictPair]]:
        """Score every passage pair once and return ``(flagged, max_score, all_pairs)``."""
        sanitized = sanitize_chunks_for_model(chunks)
        if len(sanitized) < 2:
            return [], 0.0, []

        pairs: list[tuple[str, str]] = []
        meta: list[tuple[str, str, str, str]] = []
        for i in range(len(sanitized)):
            id_a, text_a = sanitized[i]
            for j in range(i + 1, len(sanitized)):
                id_b, text_b = sanitized[j]
                pairs.append((text_a, text_b))
                pairs.append((text_b, text_a))
                meta.append((id_a, text_a, id_b, text_b))

        scores = self.nli_backend.score_pairs(pairs)
        all_pairs: list[ConflictPair] = []
        conflicts: list[ConflictPair] = []
        max_score = 0.0

        for idx, (id_a, text_a, id_b, text_b) in enumerate(meta):
            sc_ab = scores[2 * idx]
            sc_ba = scores[2 * idx + 1]
            agg = aggregate_directional_contradiction(
                sc_ab.contradiction,
                sc_ba.contradiction,
                self.aggregation,
            )
            max_score = max(max_score, agg)
            pair_obj = ConflictPair(
                chunk_a_id=id_a,
                chunk_b_id=id_b,
                contradiction_score=round(agg, 4),
                score_ab=round(sc_ab.contradiction, 6),
                score_ba=round(sc_ba.contradiction, 6),
                aggregation_mode=self.aggregation,
                snippet_a=_snippet(text_a),
                snippet_b=_snippet(text_b),
                scores_are_calibrated=False,
                explanation=(
                    f"Raw NLI contradiction ({self.aggregation})={agg:.3f} "
                    f"(A->B={sc_ab.contradiction:.3f}, B->A={sc_ba.contradiction:.3f}, "
                    f"threshold={self.contradiction_threshold:.2f}). Uncalibrated score."
                ),
            )
            all_pairs.append(pair_obj)
            if agg >= self.contradiction_threshold:
                conflicts.append(pair_obj)

        conflicts.sort(key=lambda c: (-c.contradiction_score, c.chunk_a_id, c.chunk_b_id))
        return conflicts, round(max_score, 4), all_pairs
