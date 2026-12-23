"""Document ingestion, normalization, chunking, and metadata extraction."""

from trustrag.document_processing.chunker import chunk_document, chunk_documents
from trustrag.document_processing.loaders import (
    SUPPORTED_EXTENSIONS,
    load_directory,
    load_document,
    normalize_text,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "chunk_document",
    "chunk_documents",
    "load_directory",
    "load_document",
    "normalize_text",
]
