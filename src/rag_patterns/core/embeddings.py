"""Embedding provider protocol and implementations (SentenceTransformers + offline mock)."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


class EmbeddingProvider(Protocol):
    """Minimal embedding contract shared by all RAG levels."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> FloatArray: ...

    def embed_query(self, text: str) -> FloatArray: ...


class SentenceTransformerEmbeddings:
    """Local dense embeddings via `sentence-transformers` (free, reproducible, zero API cost)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        query_prefix: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._batch_size = batch_size
        # BGE v1.5 recommends a short retrieval prefix on queries (not passages)
        if query_prefix is None and "bge-" in model_name.lower():
            self._query_prefix = "Represent this sentence for searching relevant passages: "
        else:
            self._query_prefix = query_prefix or ""
        self._model = SentenceTransformer(model_name)
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        dim = dim_fn()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model_name}")
        self._dimension = int(dim)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> FloatArray:
        prefixed = f"{self._query_prefix}{text}" if self._query_prefix else text
        vec = self._model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)


class HashEmbeddingProvider:
    """Deterministic signed feature-hashing embedder for fast offline unit tests / CI.

    Not a semantic neural model — intended exclusively for deterministic unit tests and
    environments where model weights cannot be downloaded.
    """

    _TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self._model_name = f"hash-bow-{dimension}d"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_one(self, text: str) -> FloatArray:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = [tok.lower() for tok in self._TOKEN_RE.findall(text)]
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> FloatArray:
        return self._encode_one(text)


def build_embedding_provider(
    provider: str = "sentence-transformers",
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> EmbeddingProvider:
    """Instantiate an embedding provider by name."""
    normalized = provider.strip().lower()
    if normalized in ("sentence-transformers", "st", "local"):
        return SentenceTransformerEmbeddings(model_name=model_name)
    if normalized in ("hash", "mock", "offline"):
        return HashEmbeddingProvider(dimension=384)
    raise ValueError(f"Unsupported embedding provider: {provider!r}")
