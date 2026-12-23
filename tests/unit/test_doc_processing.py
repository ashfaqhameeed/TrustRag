"""Unit tests for document loading and deterministic chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from trustrag.document_processing import (
    chunk_document,
    load_directory,
    load_document,
)


def test_load_txt_md_html_and_directory(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Hello   world.\r\n\r\n\r\nLine two.", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Heading\n\nSome markdown text.", encoding="utf-8")
    (tmp_path / "c.html").write_text(
        "<html><head><style>body{}</style></head><body><script>x=1</script><p>Visible text.</p></body></html>",
        encoding="utf-8",
    )

    doc_txt = load_document(tmp_path / "a.txt")
    assert doc_txt.format == "txt"
    assert doc_txt.text == "Hello world.\n\nLine two."

    doc_html = load_document(tmp_path / "c.html")
    assert doc_html.format == "html"
    assert "Visible text." in doc_html.text
    assert "x=1" not in doc_html.text

    docs = load_directory(tmp_path)
    assert len(docs) == 3


def test_load_unsupported_extension_raises(tmp_path: Path) -> None:
    bad = tmp_path / "file.xyz"
    bad.write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported document extension"):
        load_document(bad)


def test_chunk_fixed_and_recursive_deterministic(tmp_path: Path) -> None:
    text = (
        "Paragraph one has several words explaining evidence verification. "
        "It stays clear and structured.\n\n"
        "Paragraph two describes uncertainty estimation and selective refusal. "
        "Confidence calibration helps align probabilities with outcomes."
    )
    f = tmp_path / "sample.txt"
    f.write_text(text, encoding="utf-8")
    doc = load_document(f, doc_id="doc1")

    fixed = chunk_document(doc, strategy="fixed", chunk_size=80, chunk_overlap=20)
    assert len(fixed) >= 2
    assert fixed[0].chunk_id == "doc1_c0000"
    assert all(c.doc_id == "doc1" for c in fixed)

    rec1 = chunk_document(doc, strategy="recursive", chunk_size=100, chunk_overlap=20)
    rec2 = chunk_document(doc, strategy="recursive", chunk_size=100, chunk_overlap=20)
    assert [c.model_dump() for c in rec1] == [c.model_dump() for c in rec2]
    assert len(rec1) >= 2

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document(doc, chunk_size=50, chunk_overlap=50)
