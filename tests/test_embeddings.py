"""Unit tests for embedding providers."""

from __future__ import annotations

import numpy as np
import pytest

from rag_patterns.core.embeddings import HashEmbeddingProvider, build_embedding_provider


def test_hash_embedder_shapes_and_unit_norm() -> None:
    emb = HashEmbeddingProvider(dimension=128)
    vecs = emb.embed_documents(["FastAPI CORS middleware", "SQLite SQLModel session"])
    assert vecs.shape == (2, 128)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_hash_embedder_empty_input() -> None:
    emb = HashEmbeddingProvider(dimension=64)
    vecs = emb.embed_documents([])
    assert vecs.shape == (0, 64)
    assert vecs.dtype == np.float32


def test_hash_embedder_deterministic_and_similar_texts_score_higher() -> None:
    emb = HashEmbeddingProvider(dimension=384)
    q1 = emb.embed_query("FastAPI CORSMiddleware allow_origins")
    q2 = emb.embed_query("FastAPI CORSMiddleware allow_origins")
    assert np.array_equal(q1, q2)

    docs = emb.embed_documents(
        [
            "Configure CORSMiddleware with allow_origins in FastAPI",
            "UploadFile uses SpooledTemporaryFile for disk storage",
        ]
    )
    scores = docs @ q1
    assert scores[0] > scores[1]


def test_build_embedding_provider_rejects_unknown() -> None:
    assert isinstance(build_embedding_provider("hash"), HashEmbeddingProvider)
    with pytest.raises(ValueError):
        build_embedding_provider("unknown-provider")
