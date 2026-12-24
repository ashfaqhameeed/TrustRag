"""Local & cloud LLM client adapters and evidence-grounded answer generation."""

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
    TransformersClient,
    assert_not_mock_for_experiment,
    create_llm_client,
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
    "TransformersClient",
    "assert_not_mock_for_experiment",
    "build_prompt",
    "create_llm_client",
    "detect_prompt_abstention",
    "extract_citations",
    "format_evidence_context",
]
