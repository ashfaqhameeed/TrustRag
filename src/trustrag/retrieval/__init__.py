"""Dense, sparse (BM25), hybrid (RRF/weighted), reranking, and integrity helpers."""

from trustrag.retrieval.dense import (
    DenseRetriever,
    EmbeddingBackend,
    SentenceTransformerEmbedder,
)
from trustrag.retrieval.hybrid import HybridRetriever
from trustrag.retrieval.reranker import (
    CrossEncoderReranker,
    RerankerBackend,
    SentenceTransformerCrossEncoderBackend,
)
from trustrag.retrieval.sparse import BM25Retriever, tokenize_for_bm25
from trustrag.retrieval.validation import (
    assert_unique_chunk_ids,
    assert_unique_retrieved_chunk_ids,
)

__all__ = [
    "BM25Retriever",
    "CrossEncoderReranker",
    "DenseRetriever",
    "EmbeddingBackend",
    "HybridRetriever",
    "RerankerBackend",
    "SentenceTransformerCrossEncoderBackend",
    "SentenceTransformerEmbedder",
    "assert_unique_chunk_ids",
    "assert_unique_retrieved_chunk_ids",
    "tokenize_for_bm25",
]
