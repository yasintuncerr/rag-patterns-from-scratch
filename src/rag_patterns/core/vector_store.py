"""VectorStore protocol and a pure-NumPy Exact Cosine Similarity implementation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from rag_patterns.core.schemas import Chunk, RetrievedChunk

FloatArray = NDArray[np.float32]


class VectorStore(Protocol):
    """Storage-agnostic interface so Qdrant or pgvector can drop in cleanly later."""

    def add(self, chunks: list[Chunk], embeddings: FloatArray) -> None: ...

    def search(self, query_embedding: FloatArray, top_k: int = 5) -> list[RetrievedChunk]: ...

    def count(self) -> int: ...

    def clear(self) -> None: ...


def _l2_normalize(matrix: FloatArray) -> FloatArray:
    """Row-wise L2 normalization with zero-vector protection."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class NumpyCosineVectorStore:
    """Exact brute-force Cosine Similarity vector store built from scratch with NumPy.

    Pre-normalizes all indexed embeddings to unit L2 norm so query-time cosine similarity
    reduces to a single matrix-vector dot product: `scores = normalized_matrix @ normalized_query`.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: FloatArray | None = None

    def add(self, chunks: list[Chunk], embeddings: FloatArray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatched lengths: {len(chunks)} chunks vs {len(embeddings)} embeddings"
            )
        if not chunks:
            return

        normalized = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        if normalized.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {normalized.shape}")

        if self._matrix is None:
            self._matrix = normalized
        else:
            if self._matrix.shape[1] != normalized.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: existing {self._matrix.shape[1]} "
                    f"vs incoming {normalized.shape[1]}"
                )
            self._matrix = np.vstack([self._matrix, normalized])

        self._chunks.extend(chunks)

    def search(self, query_embedding: FloatArray, top_k: int = 5) -> list[RetrievedChunk]:
        if self._matrix is None or not self._chunks or top_k <= 0:
            return []

        q = _l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(-1))
        if q.shape[0] != self._matrix.shape[1]:
            raise ValueError(
                f"Query dim {q.shape[0]} does not match index dim {self._matrix.shape[1]}"
            )

        # Cosine similarity on unit vectors == dot product
        scores = self._matrix @ q
        k = min(top_k, len(self._chunks))

        # argpartition avoids O(N log N) full sort when N >> k
        if k < len(scores):
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]

        return [
            RetrievedChunk(
                chunk=self._chunks[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(top_idx, start=1)
        ]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []
        self._matrix = None

    def save(self, directory: Path) -> None:
        """Persist chunks + normalized matrix to disk for fast reloads."""
        directory.mkdir(parents=True, exist_ok=True)
        meta_path = directory / "chunks.json"
        vec_path = directory / "vectors.npy"
        meta_path.write_text(
            json.dumps([c.model_dump() for c in self._chunks], ensure_ascii=False),
            encoding="utf-8",
        )
        if self._matrix is not None:
            np.save(vec_path, self._matrix)

    @classmethod
    def load(cls, directory: Path) -> NumpyCosineVectorStore:
        """Restore a persisted NumpyCosineVectorStore from disk."""
        store = cls()
        meta_path = directory / "chunks.json"
        vec_path = directory / "vectors.npy"
        raw_chunks = json.loads(meta_path.read_text(encoding="utf-8"))
        store._chunks = [Chunk.model_validate(item) for item in raw_chunks]
        if vec_path.exists():
            store._matrix = np.load(vec_path).astype(np.float32)
        return store
