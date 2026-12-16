"""Level 01 — Naive RAG (Baseline).

Architecture:
    Documents -> RecursiveCharacterChunker -> Dense Embeddings -> Exact Cosine Similarity
    -> Grounded Prompt -> LLM Generation
"""

from __future__ import annotations

from pathlib import Path

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.embeddings import EmbeddingProvider
from rag_patterns.core.llm import LLMProvider
from rag_patterns.core.schemas import Document, RetrievedChunk
from rag_patterns.core.vector_store import NumpyCosineVectorStore, VectorStore
from rag_patterns.levels.base import BaseRAGPipeline

NAIVE_RAG_SYSTEM_PROMPT = """You are a precise technical assistant answering FastAPI questions.
Rules:
1. Answer ONLY using the provided context excerpts below.
2. Cite supporting excerpts inline using bracketed numbers like [1], [2].
3. If the provided context does not contain enough information to answer the question, reply:
   "This information is not provided in the context documents."
4. Keep answers concise, accurate, and technically grounded."""


class NaiveRAGPipeline(BaseRAGPipeline):
    """Level 01 baseline: recursive chunking + single dense vector search."""

    level_name = "01_naive_rag"

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        vector_store: VectorStore | None = None,
        chunker: RecursiveCharacterChunker | None = None,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.vector_store: VectorStore = vector_store or NumpyCosineVectorStore()
        self.chunker = chunker or RecursiveCharacterChunker(chunk_size=1000, chunk_overlap=150)

    def index(self, documents: list[Document]) -> int:
        self.vector_store.clear()
        chunks = self.chunker.chunk_documents(documents)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.add(chunks, embeddings)
        return len(chunks)

    def save_index(self, directory: Path) -> None:
        if not isinstance(self.vector_store, NumpyCosineVectorStore):
            raise TypeError("save_index is only supported for NumpyCosineVectorStore")
        self.vector_store.save(directory)

    def load_index(self, directory: Path) -> int:
        self.vector_store = NumpyCosineVectorStore.load(directory)
        return self.vector_store.count()

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.search(query_vec, top_k=top_k)

    @staticmethod
    def build_prompt(query: str, retrieved: list[RetrievedChunk]) -> str:
        context_blocks = [
            f"[{item.rank}] Source: {item.chunk.doc_id} (score={item.score:.3f})\n{item.chunk.text}"
            for item in retrieved
        ]
        context_str = "\n\n---\n\n".join(context_blocks)
        return (
            f"Context excerpts:\n\n{context_str}\n\n"
            f"Question: {query}\n\n"
            f"Answer (cite sources as [1], [2], ...):"
        )

    def generate(self, query: str, retrieved: list[RetrievedChunk]) -> str:
        if not retrieved:
            return "This information is not provided in the context documents."
        prompt = self.build_prompt(query, retrieved)
        return self.llm.generate(
            prompt,
            system_instruction=NAIVE_RAG_SYSTEM_PROMPT,
            temperature=0.0,
        )
