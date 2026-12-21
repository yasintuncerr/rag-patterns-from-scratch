"""Unit tests for from-scratch BM25Index and Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from rag_patterns.core.embeddings import HashEmbeddingProvider
from rag_patterns.core.llm import MockLLM
from rag_patterns.core.schemas import Chunk, Document, RetrievedChunk
from rag_patterns.levels.level_02_hybrid import (
    BM25Index,
    HybridRAGPipeline,
    reciprocal_rank_fusion,
    tokenize,
)


def _chunk(doc_id: str, idx: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::chunk_{idx:04d}",
        doc_id=doc_id,
        text=text,
        chunk_index=idx,
        start_char=0,
        end_char=len(text),
    )


def test_tokenize_preserves_snake_case_identifiers() -> None:
    tokens = tokenize("Use convert_underscores=False with X-Process-Time and ge=1.")
    assert "convert_underscores" in tokens
    assert "false" in tokens
    assert "ge" in tokens
    assert "process" in tokens


def test_bm25_ranks_rare_exact_term_highest() -> None:
    chunks = [
        _chunk("general", 0, "FastAPI is a modern Python web framework for APIs."),
        _chunk("files", 0, "FastAPI UploadFile wraps a SpooledTemporaryFile for uploads."),
        _chunk("cors", 0, "FastAPI CORSMiddleware controls cross origin requests."),
    ]
    index = BM25Index(k1=1.5, b=0.75)
    index.build(chunks)

    res = index.search("FastAPI SpooledTemporaryFile", top_k=3)
    assert res[0].chunk.doc_id == "files"
    assert res[0].score > res[1].score


def test_bm25_length_normalization_prefers_concise_match() -> None:
    filler = " ".join(["extra"] * 60)
    chunks = [
        _chunk("verbose", 0, f"lifespan dependency {filler} lifespan"),
        _chunk("concise", 0, "lifespan dependency lifespan"),
        _chunk("other", 0, "unrelated middleware header cors"),
    ]
    index = BM25Index(k1=1.5, b=0.75)
    index.build(chunks)

    res = index.search("lifespan", top_k=2)
    assert [r.chunk.doc_id for r in res] == ["concise", "verbose"]
    assert res[0].score > res[1].score


def test_bm25_k1_zero_disables_frequency_scaling() -> None:
    chunks = [
        _chunk("once", 0, "lifespan alpha beta gamma"),
        _chunk("many", 0, "lifespan lifespan lifespan lifespan"),
        _chunk("other", 0, "cors header cookie body"),
    ]
    # Same document length (4 tokens each) and k1=0 -> identical score despite 1 vs 4 occurrences
    index = BM25Index(k1=0.0, b=0.75)
    index.build(chunks)

    res = index.search("lifespan", top_k=2)
    assert len(res) == 2
    assert res[0].score == pytest.approx(res[1].score, rel=1e-6)


def test_rrf_consensus_beats_single_list_rank_one() -> None:
    c_body = _chunk("body", 0, "body chunk")
    c_query = _chunk("query", 0, "query chunk")
    c_num = _chunk("numeric", 0, "numeric ge le chunk")

    dense_list = [
        RetrievedChunk(chunk=c_body, score=0.78, rank=1),
        RetrievedChunk(chunk=c_query, score=0.76, rank=2),
        RetrievedChunk(chunk=c_num, score=0.74, rank=3),
    ]
    bm25_list = [
        RetrievedChunk(chunk=c_num, score=24.8, rank=1),
        RetrievedChunk(chunk=c_query, score=6.4, rank=2),
    ]

    fused = reciprocal_rank_fusion([dense_list, bm25_list], k=60, top_k=3)
    # numeric: 1/63 + 1/61 = 0.032266; query: 1/62 + 1/62 = 0.032258; body: 1/61 = 0.016393
    assert [r.chunk.doc_id for r in fused] == ["numeric", "query", "body"]
    assert fused[0].score == pytest.approx((1 / 63) + (1 / 61), rel=1e-6)
    assert fused[2].score == pytest.approx(1 / 61, rel=1e-6)


def test_rrf_weighted_preference() -> None:
    c_a = _chunk("a", 0, "a")
    c_b = _chunk("b", 0, "b")

    list_dense = [RetrievedChunk(chunk=c_a, score=0.9, rank=1)]
    list_bm25 = [RetrievedChunk(chunk=c_b, score=20.0, rank=1)]

    fused = reciprocal_rank_fusion(
        [list_dense, list_bm25],
        k=60,
        weights=[1.5, 0.8],
        top_k=2,
    )
    assert [r.chunk.doc_id for r in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(1.5 / 61, rel=1e-6)
    assert fused[1].score == pytest.approx(0.8 / 61, rel=1e-6)


def test_hybrid_pipeline_end_to_end_offline() -> None:
    docs = [
        Document(
            doc_id="headers",
            title="Headers",
            content=(
                "# Header Params\n\n"
                "Set convert_underscores=False to disable hyphen conversion."
            ),
        ),
        Document(
            doc_id="cors",
            title="CORS",
            content="# CORS\n\nConfigure CORSMiddleware with allow_origins.",
        ),
    ]
    pipeline = HybridRAGPipeline(embedder=HashEmbeddingProvider(), llm=MockLLM())
    assert pipeline.index(docs) == 2

    resp = pipeline.query("What does convert_underscores=False do?", top_k=2)
    assert resp.level == "02_hybrid_rrf"
    assert resp.retrieved_chunks[0].chunk.doc_id == "headers"
    assert "[MockLLM]" in resp.answer
