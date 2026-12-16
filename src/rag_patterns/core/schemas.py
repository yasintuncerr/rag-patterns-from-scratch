"""Typed data models shared across ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw source document loaded from the corpus."""

    doc_id: str
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A contiguous slice of a Document prepared for indexing."""

    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever together with its similarity/relevance score."""

    chunk: Chunk
    score: float
    rank: int


class RAGResponse(BaseModel):
    """End-to-end output of a RAG pipeline."""

    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: float
    level: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalQuestion(BaseModel):
    """A single labeled benchmark item in the Golden QA dataset."""

    id: str
    question: str
    category: str
    target_level: str
    relevant_doc_ids: list[str]
    expected_answer: str
    expected_keywords: list[str] = Field(default_factory=list)
    absent_terms: list[str] = Field(default_factory=list)
    unanswerable: bool = False
