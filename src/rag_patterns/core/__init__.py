"""Core building blocks shared across all RAG levels."""

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.embeddings import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    SentenceTransformerEmbeddings,
    build_embedding_provider,
)
from rag_patterns.core.llm import GeminiLLM, LLMProvider, MockLLM, build_llm_provider
from rag_patterns.core.loader import load_markdown_corpus
from rag_patterns.core.schemas import (
    Chunk,
    Document,
    EvalQuestion,
    RAGResponse,
    RetrievedChunk,
)
from rag_patterns.core.vector_store import NumpyCosineVectorStore, VectorStore

__all__ = [
    "Chunk",
    "Document",
    "EmbeddingProvider",
    "EvalQuestion",
    "GeminiLLM",
    "HashEmbeddingProvider",
    "LLMProvider",
    "MockLLM",
    "NumpyCosineVectorStore",
    "RAGResponse",
    "RecursiveCharacterChunker",
    "RetrievedChunk",
    "SentenceTransformerEmbeddings",
    "VectorStore",
    "build_embedding_provider",
    "build_llm_provider",
    "load_markdown_corpus",
]
