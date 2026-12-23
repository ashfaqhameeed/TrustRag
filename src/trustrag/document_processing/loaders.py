"""Multi-format local document loaders (TXT, MD, JSONL, PDF, DOCX, HTML)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

from trustrag.schemas import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm"}


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines/whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _make_doc_id(path: Path) -> str:
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_") or "doc"
    return f"{stem}_{digest}"


def load_document(path: str | Path, *, doc_id: str | None = None) -> Document:
    """Load a single supported document into a normalized :class:`Document`."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document extension {suffix!r} for {file_path}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    metadata: dict[str, object] = {
        "filename": file_path.name,
        "extension": suffix,
        "size_bytes": file_path.stat().st_size,
    }

    if suffix in {".txt", ".md", ".markdown"}:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        fmt = "md" if suffix in {".md", ".markdown"} else "txt"
    elif suffix in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        html = file_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        raw_text = soup.get_text(separator="\n")
        fmt = "html"
    elif suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        metadata["num_pages"] = len(pages)
        raw_text = "\n\n".join(pages)
        fmt = "pdf"
    elif suffix == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(file_path))
        raw_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        fmt = "docx"
    else:  # pragma: no cover
        raise ValueError(f"Unsupported extension: {suffix}")

    return Document(
        doc_id=doc_id or _make_doc_id(file_path),
        text=normalize_text(raw_text),
        source=str(file_path),
        format=fmt,
        metadata=metadata,
    )


def load_directory(
    directory: str | Path,
    *,
    recursive: bool = True,
    extensions: Iterable[str] | None = None,
) -> list[Document]:
    """Load all supported documents from ``directory`` in deterministic order."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    allowed = (
        {ext.lower() for ext in extensions}
        if extensions is not None
        else SUPPORTED_EXTENSIONS
    )
    iterator = root.rglob("*") if recursive else root.glob("*")
    paths = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in allowed)
    return [load_document(p) for p in paths]
