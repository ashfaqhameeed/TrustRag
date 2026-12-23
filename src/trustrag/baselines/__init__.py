"""Controlled RAG baseline implementations (C1 and C2)."""

from trustrag.baselines.conventional_rag import (
    BaselineConfigId,
    BaselineRAGPipeline,
    passages_to_retrieved_chunks,
)

__all__ = [
    "BaselineConfigId",
    "BaselineRAGPipeline",
    "passages_to_retrieved_chunks",
]
