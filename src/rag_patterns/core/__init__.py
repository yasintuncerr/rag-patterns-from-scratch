"""Core building blocks shared across all RAG levels."""

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.loader import load_markdown_corpus
from rag_patterns.core.schemas import (
    Chunk,
    Document,
    EvalQuestion,
    RAGResponse,
    RetrievedChunk,
)

__all__ = [
    "Chunk",
    "Document",
    "EvalQuestion",
    "RAGResponse",
    "RecursiveCharacterChunker",
    "RetrievedChunk",
    "load_markdown_corpus",
]
