"""Shared configurable NLI backend and leakage-prevention helpers (Phase 4).

IMPORTANT:
- Scores returned by NLI models are **raw uncalibrated model softmax scores**,
  NOT calibrated probabilities (calibration happens on dev split in Phase 5).
- Verification modules must consume ONLY raw passage text and chunk IDs via
  :func:`sanitize_chunks_for_model`—never benchmark labels, origin conditions,
  ``is_supporting`` flags, ``conflict_pairs_gold``, or ``gold_answer``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Literal, Protocol, Sequence, runtime_checkable

from trustrag.schemas import RetrievedChunk
from trustrag.utils.env import bootstrap_cache_env
from trustrag.utils.profiling import release_model_memory

logger = logging.getLogger("trustrag.verification.nli")

NLILabel = Literal["entailment", "neutral", "contradiction"]

FORBIDDEN_LEAKAGE_KEYS = frozenset(
    {
        "is_supporting",
        "origin_condition",
        "origin_conditions",
        "should_abstain",
        "gold_answer",
        "evidence_supported_answer",
        "conflict_pairs_gold",
        "cue_metadata",
        "passage_role",
        "annotation_status",
    }
)


@dataclass
class NLIScore:
    """Raw (uncalibrated) 3-way NLI classification scores for a ``(premise, hypothesis)`` pair."""

    entailment: float
    neutral: float
    contradiction: float
    predicted_label: NLILabel
    scores_are_calibrated: bool = False


@runtime_checkable
class NLIBackend(Protocol):
    """Protocol shared by real Hugging Face NLI encoders and offline test mocks."""

    model_name: str
    is_mock: bool

    def load(self) -> None:
        ...

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        ...

    def unload(self) -> None:
        ...


def sanitize_chunks_for_model(chunks: Sequence[RetrievedChunk]) -> list[tuple[str, str]]:
    """Extract ONLY ``(chunk_id, text)`` pairs so zero benchmark labels leak into models."""
    return [(rc.chunk.chunk_id, rc.chunk.text) for rc in chunks]


def assert_no_mock_nli_for_experiment(
    backend: NLIBackend,
    *,
    allow_mock: bool = False,
) -> None:
    """Guard preventing accidental use of mock NLI scoring in real research runs."""
    if getattr(backend, "is_mock", False) and not allow_mock:
        raise RuntimeError(
            "MockNLIBackend is strictly restricted to offline software tests. "
            "Set allow_mock=True only inside tests—never for research findings."
        )


def _label_from_scores(entailment: float, neutral: float, contradiction: float) -> NLILabel:
    if entailment >= neutral and entailment >= contradiction:
        return "entailment"
    if contradiction >= neutral and contradiction >= entailment:
        return "contradiction"
    return "neutral"


def _resolve_nli_label_indices(id2label: dict[int, str] | None) -> dict[str, int]:
    """Map canonical NLI label names to output logit indices from model config."""
    if not id2label:
        raise ValueError("NLI model config is missing id2label mapping.")
    mapping: dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        low = str(raw_label).strip().lower()
        if "entail" in low:
            mapping["entailment"] = idx
        elif "contra" in low:
            mapping["contradiction"] = idx
        elif "neutr" in low:
            mapping["neutral"] = idx
    required = {"entailment", "neutral", "contradiction"}
    if set(mapping.keys()) != required:
        raise ValueError(
            f"Could not resolve all 3 NLI labels from id2label={id2label!r}; got {mapping!r}"
        )
    return mapping


class HuggingFaceNLIBackend:
    """Lazy CPU/CUDA NLI backend wrapping ``AutoModelForSequenceClassification``.

    Never downloads weights during import or initialization—only when
    :meth:`load` or :meth:`score_pairs` is explicitly called.
    """

    is_mock: bool = False

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        *,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.local_files_only = local_files_only
        self._resolved_device: str | None = None
        self._tokenizer = None
        self._model = None
        self._label_idx: dict[str, int] | None = None
        self._id2label: dict[int, str] | None = None

    def get_id2label(self) -> dict[int, str] | None:
        """Return resolved Hugging Face ``id2label`` mapping after load."""
        return dict(self._id2label) if self._id2label is not None else None

    def load(self) -> None:
        """Explicitly load tokenizer and NLI sequence classification model."""
        if self._model is not None and self._tokenizer is not None:
            return
        bootstrap_cache_env(create_dirs=True)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = self.device
        if resolved.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested for NLI but unavailable; falling back to CPU.")
            resolved = "cpu"
        self._resolved_device = resolved

        logger.info("Loading NLI model %s on %s", self.model_name, resolved)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=self.local_files_only,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            local_files_only=self.local_files_only,
        )
        raw_id2label = getattr(self._model.config, "id2label", None)
        self._id2label = {int(k): str(v) for k, v in raw_id2label.items()} if raw_id2label else None
        self._label_idx = _resolve_nli_label_indices(raw_id2label)
        self._model.to(resolved)
        self._model.eval()

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        """Compute raw uncalibrated softmax scores for ``(premise, hypothesis)`` pairs."""
        if not pairs:
            return []
        self.load()
        import torch

        assert self._tokenizer is not None and self._model is not None and self._label_idx is not None
        device = self._resolved_device or "cpu"
        e_idx = self._label_idx["entailment"]
        n_idx = self._label_idx["neutral"]
        c_idx = self._label_idx["contradiction"]

        results: list[NLIScore] = []
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                premises = [p for p, _ in batch]
                hypotheses = [h for _, h in batch]
                encoded = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(device) for k, v in encoded.items()}
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
                for row in probs:
                    ent = float(row[e_idx])
                    neu = float(row[n_idx])
                    con = float(row[c_idx])
                    results.append(
                        NLIScore(
                            entailment=round(ent, 6),
                            neutral=round(neu, 6),
                            contradiction=round(con, 6),
                            predicted_label=_label_from_scores(ent, neu, con),
                            scores_are_calibrated=False,
                        )
                    )
        return results

    def unload(self) -> None:
        """Unload NLI weights and tokenizer and clear CPU/CUDA memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._label_idx = None
        self._id2label = None
        self._resolved_device = None
        release_model_memory()


class MockNLIBackend:
    """Deterministic offline NLI backend **STRICTLY FOR SOFTWARE TESTS**."""

    is_mock: bool = True

    def __init__(
        self,
        model_name: str = "mock-nli-test-only",
        *,
        score_fn: Callable[[str, str], tuple[float, float, float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.score_fn = score_fn
        self.loaded = False
        self.unloaded = False
        self.calls: list[tuple[str, str]] = []

    def load(self) -> None:
        self.loaded = True

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        self.loaded = True
        out: list[NLIScore] = []
        for premise, hypothesis in pairs:
            self.calls.append((premise, hypothesis))
            if self.score_fn is not None:
                ent, neu, con = self.score_fn(premise, hypothesis)
            else:
                ent, neu, con = _default_mock_nli(premise, hypothesis)
            out.append(
                NLIScore(
                    entailment=float(ent),
                    neutral=float(neu),
                    contradiction=float(con),
                    predicted_label=_label_from_scores(ent, neu, con),
                    scores_are_calibrated=False,
                )
            )
        return out

    def unload(self) -> None:
        self.unloaded = True


def _default_mock_nli(premise: str, hypothesis: str) -> tuple[float, float, float]:
    """Simple lexical rule for deterministic unit tests (never for experiments)."""
    import re

    p_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", premise))
    h_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", hypothesis))
    p_toks = set(re.findall(r"[a-z0-9]+", premise.lower()))
    h_toks = set(re.findall(r"[a-z0-9]+", hypothesis.lower()))
    if not h_toks:
        return (0.05, 0.90, 0.05)

    overlap = len(p_toks & h_toks) / len(h_toks)
    if p_nums and h_nums and p_nums != h_nums and overlap >= 0.5:
        return (0.05, 0.10, 0.85)
    if overlap >= 0.7:
        return (0.85, 0.10, 0.05)
    if overlap >= 0.35:
        return (0.30, 0.60, 0.10)
    return (0.05, 0.90, 0.05)
