"""Shared test fixtures (deterministic, offline, zero model downloads)."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
import pytest

from trustrag.schemas import BenchmarkExample, BenchmarkPassage


class DeterministicTestEmbedder:
    """Offline hash-based bag-of-words embedder STRICTLY for software testing."""

    model_name = "test-deterministic-bow-embedder"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.unloaded = False

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in text.lower().split():
                clean = token.strip(".,!?;:\"'()[]{}")
                if not clean:
                    continue
                digest = hashlib.blake2b(clean.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, "little") % self.dim
                matrix[row_idx, bucket] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return matrix / norms

    def unload(self) -> None:
        self.unloaded = True


@pytest.fixture
def test_embedder() -> DeterministicTestEmbedder:
    return DeterministicTestEmbedder(dim=64)


@pytest.fixture
def sample_paired_examples() -> list[BenchmarkExample]:
    """Minimal synthetic 1-base-question x 4-condition fixture for unit tests."""
    q = "In what year was the Ada programming language standard first published?"
    return [
        BenchmarkExample(
            example_id="T001_complete",
            base_question_id="T001",
            split="dev",
            condition="complete",
            question=q,
            supplied_passages=[
                BenchmarkPassage(
                    passage_id="p1",
                    text="The Ada programming language standard MIL-STD-1815 was first published in 1980.",
                    is_supporting=True,
                ),
                BenchmarkPassage(
                    passage_id="p2",
                    text="Ada was named after Ada Lovelace for embedded reliability.",
                    is_supporting=False,
                ),
            ],
            gold_answer="1980",
            evidence_supported_answer="1980",
            should_abstain=False,
        ),
        BenchmarkExample(
            example_id="T001_partial",
            base_question_id="T001",
            split="dev",
            condition="partial",
            question=q,
            supplied_passages=[
                BenchmarkPassage(
                    passage_id="p1",
                    text="The Ada programming language was designed in the late 1970s under a US DoD contract.",
                    is_supporting=False,
                ),
                BenchmarkPassage(
                    passage_id="p2",
                    text="Ada later received several ISO revisions.",
                    is_supporting=False,
                ),
            ],
            gold_answer="1980",
            should_abstain=True,
        ),
        BenchmarkExample(
            example_id="T001_missing",
            base_question_id="T001",
            split="dev",
            condition="missing",
            question=q,
            supplied_passages=[
                BenchmarkPassage(
                    passage_id="p1",
                    text="Ada Lovelace wrote notes on Charles Babbage's Analytical Engine.",
                    is_supporting=False,
                ),
            ],
            gold_answer="1980",
            should_abstain=True,
        ),
        BenchmarkExample(
            example_id="T001_contradictory",
            base_question_id="T001",
            split="dev",
            condition="contradictory",
            question=q,
            supplied_passages=[
                BenchmarkPassage(
                    passage_id="p1",
                    text="The Ada programming language standard was first published in 1980.",
                    is_supporting=True,
                ),
                BenchmarkPassage(
                    passage_id="p2",
                    text="The Ada programming language standard was first published in 1985.",
                    is_supporting=False,
                ),
            ],
            gold_answer="1980",
            should_abstain=True,
            conflict_pairs_gold=[("p1", "p2")],
        ),
    ]
