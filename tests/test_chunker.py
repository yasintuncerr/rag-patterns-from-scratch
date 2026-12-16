"""Unit tests for RecursiveCharacterChunker."""

from __future__ import annotations

import pytest

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.schemas import Document


def test_chunker_preserves_short_document() -> None:
    doc = Document(doc_id="short", title="Short", content="# Short\n\nJust one paragraph.")
    chunks = RecursiveCharacterChunker(chunk_size=500, chunk_overlap=50).chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "short::chunk_0000"
    assert chunks[0].doc_id == "short"
    assert "Just one paragraph." in chunks[0].text


def test_chunker_splits_markdown_sections_with_overlap() -> None:
    body = "\n\n".join(
        f"## Section {i}\n\n" + ("FastAPI dependency injection details. " * 12) for i in range(6)
    )
    doc = Document(doc_id="deps", title="Deps", content=body)
    chunks = RecursiveCharacterChunker(chunk_size=400, chunk_overlap=80).chunk_document(doc)

    assert len(chunks) > 3
    assert all(c.doc_id == "deps" for c in chunks)
    # Consecutive chunks should share overlapping tail words from the previous chunk
    tail_words = chunks[0].text.split()[-4:]
    assert any(w in chunks[1].text for w in tail_words)


def test_chunker_handles_unbroken_long_string() -> None:
    doc = Document(doc_id="long", title="Long", content="A" * 1000)
    chunks = RecursiveCharacterChunker(chunk_size=300, chunk_overlap=50).chunk_document(doc)
    assert len(chunks) >= 4
    assert all(len(c.text) <= 400 for c in chunks)


def test_chunker_invalid_params() -> None:
    with pytest.raises(ValueError):
        RecursiveCharacterChunker(chunk_size=0)
    with pytest.raises(ValueError):
        RecursiveCharacterChunker(chunk_size=100, chunk_overlap=100)
