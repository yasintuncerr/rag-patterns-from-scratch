"""Base interface that every RAG level (01 through 05) implements."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from rag_patterns.core.schemas import Document, RAGResponse, RetrievedChunk


class BaseRAGPipeline(ABC):
    """Common contract enabling identical evaluation across all 5 RAG levels."""

    level_name: str = "base"

    @abstractmethod
    def index(self, documents: list[Document]) -> int:
        """Ingest and index documents. Returns total number of indexed chunks."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-K relevant chunks for a user query."""

    @abstractmethod
    def generate(self, query: str, retrieved: list[RetrievedChunk]) -> str:
        """Generate a grounded answer from retrieved chunks."""

    def query(self, query: str, top_k: int = 5) -> RAGResponse:
        """Run full Retrieve -> Generate flow and measure end-to-end latency."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(query, top_k=top_k)
        answer = self.generate(query, retrieved)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RAGResponse(
            query=query,
            answer=answer,
            retrieved_chunks=retrieved,
            latency_ms=round(latency_ms, 2),
            level=self.level_name,
        )

