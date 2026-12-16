"""End-to-end offline tests for Level 01 Naive RAG pipeline."""

from __future__ import annotations

from rag_patterns.core.embeddings import HashEmbeddingProvider
from rag_patterns.core.llm import MockLLM
from rag_patterns.core.schemas import Document
from rag_patterns.levels.level_01_naive import NaiveRAGPipeline


def test_naive_rag_end_to_end_offline() -> None:
    docs = [
        Document(
            doc_id="cors",
            title="CORS",
            content="# CORS\n\nUse CORSMiddleware and configure allow_origins for browsers.",
        ),
        Document(
            doc_id="files",
            title="Files",
            content="# Request Files\n\nUploadFile uses a SpooledTemporaryFile for uploads.",
        ),
        Document(
            doc_id="lifespan",
            title="Lifespan",
            content="# Lifespan\n\nUse Depends(fn, scope='lifespan') for startup and shutdown.",
        ),
    ]
    pipeline = NaiveRAGPipeline(embedder=HashEmbeddingProvider(), llm=MockLLM())
    count = pipeline.index(docs)
    assert count == 3

    resp = pipeline.query("How does UploadFile handle uploads with SpooledTemporaryFile?", top_k=2)
    assert resp.level == "01_naive_rag"
    assert resp.retrieved_chunks[0].chunk.doc_id == "files"
    assert "[MockLLM]" in resp.answer
    assert resp.latency_ms >= 0.0
    assert "[1] Source: files" in NaiveRAGPipeline.build_prompt(resp.query, resp.retrieved_chunks)
