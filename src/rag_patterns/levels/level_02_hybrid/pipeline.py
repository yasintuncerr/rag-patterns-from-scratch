"""Level 02 — Hybrid Search (Dense Cosine + Sparse BM25 + Reciprocal Rank Fusion).

Architecture:
    Documents -> RecursiveCharacterChunker
        |-> Dense Path : EmbeddingProvider -> NumpyCosineVectorStore (Top-candidate_k)
        |-> Sparse Path: BM25Index (Inverted Posting List, Top-candidate_k)
    -> Reciprocal Rank Fusion (RRF, k=60) -> Top-K -> Grounded Prompt -> LLM

Controlled Experiment Guarantee:
    Uses the exact same chunker, embedding model, prompt, and LLM as Level 01 so any
    metric change is strictly attributable to Hybrid Retrieval (Dense + BM25 + RRF).
"""

from __future__ import annotations

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.embeddings import EmbeddingProvider
from rag_patterns.core.llm import LLMProvider
from rag_patterns.core.schemas import Document, RetrievedChunk
from rag_patterns.core.vector_store import NumpyCosineVectorStore, VectorStore
from rag_patterns.levels.base import BaseRAGPipeline
from rag_patterns.levels.level_01_naive.pipeline import (
    NAIVE_RAG_SYSTEM_PROMPT,
    NaiveRAGPipeline,
)
from rag_patterns.levels.level_02_hybrid.bm25 import BM25Index
from rag_patterns.levels.level_02_hybrid.fusion import reciprocal_rank_fusion


class HybridRAGPipeline(BaseRAGPipeline):
    """Level 02: Dense Vector Search + Okapi BM25 combined via Reciprocal Rank Fusion."""

    level_name = "02_hybrid_rrf"

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        vector_store: VectorStore | None = None,
        chunker: RecursiveCharacterChunker | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        candidate_multiplier: int = 4,
        min_candidates: int = 20,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.vector_store: VectorStore = vector_store or NumpyCosineVectorStore()
        self.chunker = chunker or RecursiveCharacterChunker(chunk_size=1000, chunk_overlap=150)
        self.bm25 = BM25Index(k1=bm25_k1, b=bm25_b)
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.candidate_multiplier = candidate_multiplier
        self.min_candidates = min_candidates

    def index(self, documents: list[Document]) -> int:
        self.vector_store.clear()
        chunks = self.chunker.chunk_documents(documents)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.add(chunks, embeddings)
        self.bm25.build(chunks)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        # Pull a wider candidate pool from each retriever so RRF has enough overlap to fuse
        candidate_k = max(self.min_candidates, top_k * self.candidate_multiplier)
        query_vec = self.embedder.embed_query(query)
        dense_hits = self.vector_store.search(query_vec, top_k=candidate_k)
        bm25_hits = self.bm25.search(query, top_k=candidate_k)
        return reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=self.rrf_k,
            weights=[self.dense_weight, self.bm25_weight],
            top_k=top_k,
        )

    def generate(self, query: str, retrieved: list[RetrievedChunk]) -> str:
        if not retrieved:
            return "This information is not provided in the context documents."
        prompt = NaiveRAGPipeline.build_prompt(query, retrieved)
        return self.llm.generate(
            prompt,
            system_instruction=NAIVE_RAG_SYSTEM_PROMPT,
            temperature=0.0,
        )
