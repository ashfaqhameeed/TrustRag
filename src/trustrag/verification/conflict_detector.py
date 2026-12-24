"""Pairwise inter-source contradiction detection using symmetric NLI scoring (Phase 4).

Scores raw passage text pairs ONLY (zero benchmark labels). Returned scores are
**uncalibrated raw NLI contradiction scores**, not calibrated probabilities.
"""

from __future__ import annotations

from typing import Sequence

from trustrag.schemas import ConflictPair, RetrievedChunk
from trustrag.verification.nli_backend import (
    NLIBackend,
    assert_no_mock_nli_for_experiment,
    sanitize_chunks_for_model,
)


def _snippet(text: str, max_chars: int = 160) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= max_chars else clean[: max_chars - 3].rstrip() + "..."


class ConflictDetector:
    """Detects pairwise contradictions across supplied/retrieved passages."""

    def __init__(
        self,
        nli_backend: NLIBackend,
        *,
        contradiction_threshold: float = 0.65,
        allow_mock: bool = False,
    ) -> None:
        assert_no_mock_nli_for_experiment(nli_backend, allow_mock=allow_mock)
        self.nli_backend = nli_backend
        self.contradiction_threshold = contradiction_threshold

    def detect_conflicts(
        self,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[list[ConflictPair], float]:
        """Return flagged :class:`ConflictPair` entries and max raw contradiction score."""
        sanitized = sanitize_chunks_for_model(chunks)
        if len(sanitized) < 2:
            return [], 0.0

        pairs: list[tuple[str, str]] = []
        meta: list[tuple[str, str, str, str]] = []
        for i in range(len(sanitized)):
            id_a, text_a = sanitized[i]
            for j in range(i + 1, len(sanitized)):
                id_b, text_b = sanitized[j]
                # Score both directions to account for NLI directional asymmetry
                pairs.append((text_a, text_b))
                pairs.append((text_b, text_a))
                meta.append((id_a, text_a, id_b, text_b))

        scores = self.nli_backend.score_pairs(pairs)
        conflicts: list[ConflictPair] = []
        max_score = 0.0

        for idx, (id_a, text_a, id_b, text_b) in enumerate(meta):
            sc_ab = scores[2 * idx]
            sc_ba = scores[2 * idx + 1]
            sym_contradiction = max(sc_ab.contradiction, sc_ba.contradiction)
            max_score = max(max_score, sym_contradiction)
            if sym_contradiction >= self.contradiction_threshold:
                conflicts.append(
                    ConflictPair(
                        chunk_a_id=id_a,
                        chunk_b_id=id_b,
                        contradiction_score=round(sym_contradiction, 4),
                        snippet_a=_snippet(text_a),
                        snippet_b=_snippet(text_b),
                        scores_are_calibrated=False,
                        explanation=(
                            f"Symmetric raw NLI contradiction={sym_contradiction:.3f} "
                            f"(A->B={sc_ab.contradiction:.3f}, B->A={sc_ba.contradiction:.3f}, "
                            f"threshold={self.contradiction_threshold:.2f}). Uncalibrated score."
                        ),
                    )
                )

        conflicts.sort(key=lambda c: (-c.contradiction_score, c.chunk_a_id, c.chunk_b_id))
        return conflicts, round(max_score, 4)
