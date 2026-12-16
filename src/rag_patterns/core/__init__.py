"""Core building blocks shared across all RAG levels."""

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.embeddings import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    SentenceTransformerEmbeddings,
    build_embedding_provider,
)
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
    "EmbeddingProvider",
    "EvalQuestion",
    "HashEmbeddingProvider",
    "RAGResponse",
    "RecursiveCharacterChunker",
    "RetrievedChunk",
    "SentenceTransformerEmbeddings",
    "build_embedding_provider",
    "load_markdown_corpus",
]
