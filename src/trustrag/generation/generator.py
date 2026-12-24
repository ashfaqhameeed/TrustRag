"""Grounded prompt templates and inline citation parsing for C1/C2/TrustRAG."""

from __future__ import annotations

import re
from typing import Sequence

from trustrag.generation.llm_client import (
    LLMClient,
    LLMGenerationResult,
    assert_not_mock_for_experiment,
)
from trustrag.schemas import RetrievedChunk

ABSTENTION_MARKER = "INSUFFICIENT_EVIDENCE"

STANDARD_SYSTEM_PROMPT = (
    "You are a helpful question-answering assistant. "
    "Answer the question concisely using the provided evidence passages. "
    "Cite supporting passages inline using only the exact bracketed passage ID shown before each passage, "
    "for example [c1] or [c2]."
)

ABSTENTION_SYSTEM_PROMPT = (
    "You are a careful, evidence-grounded question-answering assistant. "
    "Answer ONLY using facts directly supported by the provided evidence passages. "
    "Do NOT rely on outside knowledge or guess missing details. "
    "If the evidence is missing, incomplete, or contradictory, do NOT answer the question; "
    f"instead respond exactly with: {ABSTENTION_MARKER}: followed by a brief reason. "
    "When answering, cite supporting passages inline using only the exact bracketed passage ID shown before each passage, "
    "for example [c1] or [c2]."
)

_CITATION_PATTERN = re.compile(r"\[([^\[\]\s]+)\]")
_PREFIX_PATTERN = re.compile(r"^(?:chunk_id|passage_id|doc_id|source_id)\s*:\s*", re.IGNORECASE)
_PLACEHOLDER_IDS = frozenset(
    {"chunk_id", "passage_id", "doc_id", "source_id", "id", "chunk", "source"}
)


def format_evidence_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved or supplied passages deterministically with chunk IDs."""
    if not chunks:
        return "(No evidence passages supplied.)"
    blocks = [
        f"[{rc.chunk.chunk_id}] {rc.chunk.text.strip()}"
        for rc in chunks
    ]
    return "\n\n".join(blocks)


def build_prompt(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    require_inline_citations: bool = True,
) -> str:
    """Build identical user prompt structure across controlled baselines."""
    context = format_evidence_context(chunks)
    citation_note = (
        " Include exact inline citations using the passage ID tags above, for example [c1] or [c2]."
        if require_inline_citations
        else ""
    )
    return (
        f"Evidence Passages:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Answer concisely.{citation_note}"
    )


def extract_citations(text: str) -> list[str]:
    """Extract unique bracketed citation IDs, normalizing optional prefixes and dropping placeholders.

    Examples:
        - ``"[c1]"`` -> ``["c1"]``
        - ``"[chunk_id:c3]"`` -> ``["c3"]``
        - ``"[chunk_id]"`` -> ``[]`` (literal placeholder rejected)
    """
    seen: set[str] = set()
    citations: list[str] = []
    for raw_match in _CITATION_PATTERN.findall(text):
        cleaned = raw_match.strip()
        # Reject bare literal placeholder tags before prefix stripping
        if cleaned.lower().rstrip(":") in _PLACEHOLDER_IDS:
            continue
        normalized = _PREFIX_PATTERN.sub("", cleaned).strip()
        if not normalized or normalized.lower() in _PLACEHOLDER_IDS:
            continue
        if normalized not in seen:
            seen.add(normalized)
            citations.append(normalized)
    return citations


_ABSTENTION_HEADER_RE = re.compile(
    r"^\s*(?:insufficient[\s_]+evidence)(?:\s*[:.\-–—]\s*|\s*\n+|\s*$)",
    re.IGNORECASE,
)


def detect_prompt_abstention(text: str) -> tuple[bool, str | None]:
    """Detect explicit abstention responses produced by prompt-based abstention.

    Recognizes header variants such as ``"INSUFFICIENT_EVIDENCE: ..."``,
    ``"Insufficient Evidence: ..."``, ``"Insufficient Evidence\\n\\n..."``, or
    standalone ``"Insufficient Evidence."`` ONLY when anchored at the start of
    the response so ordinary answers mentioning the phrase mid-sentence are not
    misclassified.
    """
    stripped = text.strip()
    header_match = _ABSTENTION_HEADER_RE.match(stripped)
    if header_match:
        remainder = stripped[header_match.end() :].strip()
        return True, remainder or "Model abstained due to insufficient/conflicting evidence."

    lowered = stripped.lower()
    common_refusals = (
        "i cannot answer based on the provided evidence",
        "the provided evidence is insufficient",
        "insufficient evidence to answer",
        "not enough information in the provided",
        "cannot determine from the provided",
    )
    for phrase in common_refusals:
        if phrase in lowered:
            return True, stripped
    return False, None


class GroundedGenerator:
    """Wrapper invoking an :class:`LLMClient` with controlled C1/C2 prompt styles."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        require_inline_citations: bool = True,
        allow_mock: bool = False,
    ) -> None:
        assert_not_mock_for_experiment(llm_client, allow_mock=allow_mock)
        self.llm_client = llm_client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.require_inline_citations = require_inline_citations

    def generate_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        abstention_prompt_enabled: bool = False,
    ) -> LLMGenerationResult:
        system_prompt = (
            ABSTENTION_SYSTEM_PROMPT
            if abstention_prompt_enabled
            else STANDARD_SYSTEM_PROMPT
        )
        prompt = build_prompt(
            question,
            chunks,
            require_inline_citations=self.require_inline_citations,
        )
        return self.llm_client.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
