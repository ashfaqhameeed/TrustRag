"""Dense, sparse, hybrid, reranking, and adaptive retrieval modules."""

from trustrag.retrieval.dense import (
    DenseRetriever,
    EmbeddingBackend,
    SentenceTransformerEmbedder,
)

__all__ = [
    "DenseRetriever",
    "EmbeddingBackend",
    "SentenceTransformerEmbedder",
]
