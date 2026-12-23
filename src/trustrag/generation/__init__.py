"""Local LLM client adapters and evidence-grounded answer generation."""

from trustrag.generation.generator import (
    ABSTENTION_MARKER,
    ABSTENTION_SYSTEM_PROMPT,
    STANDARD_SYSTEM_PROMPT,
    GroundedGenerator,
    build_prompt,
    detect_prompt_abstention,
    extract_citations,
    format_evidence_context,
)
from trustrag.generation.llm_client import (
    LLMClient,
    LLMGenerationResult,
    MockLLMClient,
    OllamaClient,
    assert_not_mock_for_experiment,
)

__all__ = [
    "ABSTENTION_MARKER",
    "ABSTENTION_SYSTEM_PROMPT",
    "GroundedGenerator",
    "LLMClient",
    "LLMGenerationResult",
    "MockLLMClient",
    "OllamaClient",
    "STANDARD_SYSTEM_PROMPT",
    "assert_not_mock_for_experiment",
    "build_prompt",
    "detect_prompt_abstention",
    "extract_citations",
    "format_evidence_context",
]
