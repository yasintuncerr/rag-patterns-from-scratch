"""Unit tests for the pure-NumPy Cosine Similarity VectorStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag_patterns.core.schemas import Chunk
from rag_patterns.core.vector_store import NumpyCosineVectorStore


def _make_chunk(idx: int) -> Chunk:
    return Chunk(
        chunk_id=f"doc{idx}::chunk_0000",
        doc_id=f"doc{idx}",
        text=f"Chunk text {idx}",
        chunk_index=0,
        start_char=0,
        end_char=12,
    )


def test_cosine_ranking_invariant_to_vector_magnitude() -> None:
    store = NumpyCosineVectorStore()
    chunks = [_make_chunk(0), _make_chunk(1), _make_chunk(2)]
    # Chunk 0 is parallel to query (scaled 100x), Chunk 1 orthogonal, Chunk 2 opposite
    vecs = np.array(
        [
            [100.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add(chunks, vecs)

    results = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert [r.chunk.doc_id for r in results] == ["doc0", "doc1", "doc2"]
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].score == pytest.approx(0.0, abs=1e-5)
    assert results[2].score == pytest.approx(-1.0, abs=1e-5)
    assert [r.rank for r in results] == [1, 2, 3]


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    store = NumpyCosineVectorStore()
    chunks = [_make_chunk(0), _make_chunk(1)]
    vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.add(chunks, vecs)
    store.save(tmp_path)

    reloaded = NumpyCosineVectorStore.load(tmp_path)
    assert reloaded.count() == 2
    res = reloaded.search(np.array([0.0, 1.0], dtype=np.float32), top_k=1)
    assert res[0].chunk.doc_id == "doc1"


def test_dimension_mismatch_raises() -> None:
    store = NumpyCosineVectorStore()
    store.add([_make_chunk(0)], np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32))

