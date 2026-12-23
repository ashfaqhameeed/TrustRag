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
    "Cite supporting passages inline using their exact bracketed IDs, e.g. [chunk_id]."
)

ABSTENTION_SYSTEM_PROMPT = (
    "You are a careful, evidence-grounded question-answering assistant. "
    "Answer ONLY using facts directly supported by the provided evidence passages. "
    "Do NOT rely on outside knowledge or guess missing details. "
    "If the evidence is missing, incomplete, or contradictory, do NOT answer the question; "
    f"instead respond exactly with: {ABSTENTION_MARKER}: followed by a brief reason. "
    "When answering, cite supporting passages inline using their exact bracketed IDs, e.g. [chunk_id]."
)

_CITATION_PATTERN = re.compile(r"\[([^\[\]\s]+)\]")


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
        " Include exact inline citations like [chunk_id] for factual statements."
        if require_inline_citations
        else ""
    )
    return (
        f"Evidence Passages:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Answer concisely.{citation_note}"
    )


def extract_citations(text: str) -> list[str]:
    """Extract unique bracketed citation IDs preserving order of appearance."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in _CITATION_PATTERN.findall(text):
        cleaned = match.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            citations.append(cleaned)
    return citations


def detect_prompt_abstention(text: str) -> tuple[bool, str | None]:
    """Detect explicit abstention responses produced by prompt-based abstention."""
    stripped = text.strip()
    if stripped.upper().startswith(ABSTENTION_MARKER):
        reason = stripped.split(":", 1)[1].strip() if ":" in stripped else stripped
        return True, reason or "Model abstained due to insufficient/conflicting evidence."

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
