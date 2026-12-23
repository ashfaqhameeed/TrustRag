"""Deterministic fixed-size and recursive document chunking."""

from __future__ import annotations

from typing import Iterable, Literal

from trustrag.schemas import Chunk, Document


def _chunk_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int, str]]:
    if not text:
        return []
    step = chunk_size - chunk_overlap
    spans: list[tuple[int, int, str]] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        piece = text[start:end].strip()
        if piece:
            spans.append((start, end, piece))
        if end == length:
            break
        start += step
    return spans


def _split_recursive(
    text: str,
    chunk_size: int,
    separators: list[str],
) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    if not separators:
        return [
            text[i : i + chunk_size]
            for i in range(0, len(text), chunk_size)
            if text[i : i + chunk_size].strip()
        ]

    sep = separators[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, separators[1:])

    pieces: list[str] = []
    current = ""
    for idx, part in enumerate(parts):
        candidate = part if not current else current + sep + part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                pieces.append(current)
            if len(part) > chunk_size:
                pieces.extend(_split_recursive(part, chunk_size, separators[1:]))
                current = ""
            else:
                current = part
        if idx == len(parts) - 1 and current.strip():
            pieces.append(current)
    return pieces


def _chunk_recursive(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int, str]]:
    if not text:
        return []
    separators = ["\n\n", "\n", ". ", " "]
    raw_pieces = _split_recursive(text, chunk_size, separators)

    spans: list[tuple[int, int, str]] = []
    cursor = 0
    prev_tail = ""
    for idx, piece in enumerate(raw_pieces):
        clean_piece = piece.strip()
        if not clean_piece:
            continue
        pos = text.find(clean_piece, cursor)
        if pos == -1:
            pos = cursor
        end = pos + len(clean_piece)
        cursor = pos
        if idx > 0 and chunk_overlap > 0 and prev_tail:
            combined = f"{prev_tail} {clean_piece}".strip()
            start_with_overlap = max(0, pos - len(prev_tail) - 1)
        else:
            combined = clean_piece
            start_with_overlap = pos
        spans.append((start_with_overlap, end, combined))
        prev_tail = clean_piece[-chunk_overlap:].lstrip() if chunk_overlap > 0 else ""
    return spans


def chunk_document(
    document: Document,
    *,
    strategy: Literal["fixed", "recursive"] = "recursive",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Split a :class:`Document` into deterministic :class:`Chunk` objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    if strategy == "fixed":
        spans = _chunk_fixed(document.text, chunk_size, chunk_overlap)
    elif strategy == "recursive":
        spans = _chunk_recursive(document.text, chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unsupported chunk strategy: {strategy!r}")

    chunks: list[Chunk] = []
    for idx, (start, end, piece) in enumerate(spans):
        meta = dict(document.metadata)
        meta["source"] = document.source
        meta["chunk_strategy"] = strategy
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}_c{idx:04d}",
                doc_id=document.doc_id,
                text=piece,
                chunk_index=idx,
                start_char=start,
                end_char=end,
                metadata=meta,
            )
        )
    return chunks


def chunk_documents(
    documents: Iterable[Document],
    *,
    strategy: Literal["fixed", "recursive"] = "recursive",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Chunk an iterable of documents preserving deterministic order."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(
                doc,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
