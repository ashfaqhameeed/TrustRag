"""Sparse lexical retrieval using BM25Okapi with safe JSONL persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from trustrag.retrieval.validation import assert_unique_chunk_ids
from trustrag.schemas import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Local lexical BM25 retriever preserving scores, ranks, and provenance."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def build_index(self, chunks: Sequence[Chunk]) -> None:
        """Tokenize ``chunks`` and construct a local ``BM25Okapi`` index."""
        assert_unique_chunk_ids(chunks, context="BM25Retriever.build_index")
        self._chunks = list(chunks)
        if not self._chunks:
            self._tokenized = []
            self._bm25 = None
            return
        self._tokenized = [tokenize_for_bm25(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized, k1=self.k1, b=self.b)

    def search(self, query: str, *, top_k: int = 10) -> list[RetrievedChunk]:
        """Retrieve top-k chunks ordered by descending BM25 score."""
        if not self._chunks or self._bm25 is None or top_k <= 0:
            return []

        q_tokens = tokenize_for_bm25(query)
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        k = min(top_k, len(self._chunks))
        order = np.argsort(-scores, kind="stable")[:k]

        results: list[RetrievedChunk] = []
        for rank_pos, idx in enumerate(order, start=1):
            chunk = self._chunks[int(idx)]
            score = float(scores[int(idx)])
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    retriever="sparse",
                    raw_score=score,
                    rank=rank_pos,
                    sparse_score=score,
                    sparse_rank=rank_pos,
                    provenance={
                        "mode": "end_to_end_retrieval",
                        "source_id": chunk.metadata.get("source_id", chunk.doc_id),
                        "source": chunk.metadata.get("source", chunk.doc_id),
                        "sparse_model": f"BM25Okapi(k1={self.k1},b={self.b})",
                    },
                )
            )
        return results

    def save(self, directory: str | Path) -> None:
        """Persist chunks and BM25 parameters safely as JSONL/JSON (no pickle)."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self._chunks:
                fh.write(chunk.model_dump_json() + "\n")
        meta = {
            "num_chunks": len(self._chunks),
            "k1": self.k1,
            "b": self.b,
            "tokenizer": "alnum_lower_v1",
        }
        (out_dir / "bm25_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "BM25Retriever":
        """Reload chunks and rebuild deterministic BM25 index from JSONL/JSON."""
        in_dir = Path(directory)
        meta_path = in_dir / "bm25_meta.json"
        chunks_path = in_dir / "chunks.jsonl"
        if not chunks_path.is_file():
            raise FileNotFoundError(f"BM25 chunks file not found: {chunks_path}")

        k1, b = 1.5, 0.75
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            k1 = float(meta.get("k1", 1.5))
            b = float(meta.get("b", 0.75))

        chunks = [
            Chunk.model_validate_json(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        retriever = cls(k1=k1, b=b)
        retriever.build_index(chunks)
        return retriever
