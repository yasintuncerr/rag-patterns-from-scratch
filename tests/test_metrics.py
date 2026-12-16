"""Unit tests for retrieval, generation, and LLM-as-Judge evaluation metrics."""

from __future__ import annotations

import pytest

from rag_patterns.core.llm import MockLLM, build_llm_provider
from rag_patterns.eval.metrics import (
    hit_rate_at_k,
    is_abstention,
    keyword_coverage,
    llm_judge_response,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_retrieval_metrics_with_duplicate_doc_chunks() -> None:
    # Chunk-level retrieval often returns multiple chunks from the same doc
    retrieved = ["doc_a", "doc_a", "doc_b", "doc_c", "doc_d"]
    relevant = ["doc_b", "doc_d"]

    # Unique ranked docs: ["doc_a", "doc_b", "doc_c", "doc_d"] -> doc_b rank 2, doc_d rank 4
    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(0.5)
    assert mrr_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)
    assert hit_rate_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_rate_at_k(retrieved, relevant, k=2) == 1.0
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=5) < 1.0


def test_perfect_ranking_scores_one() -> None:
    retrieved = ["doc_b", "doc_a", "doc_c"]
    relevant = ["doc_b", "doc_a"]
    assert recall_at_k(retrieved, relevant, k=2) == 1.0
    assert mrr_at_k(retrieved, relevant, k=2) == 1.0
    assert ndcg_at_k(retrieved, relevant, k=2) == pytest.approx(1.0)


def test_keyword_coverage_and_abstention() -> None:
    assert (
        keyword_coverage(
            "Use CORSMiddleware with allow_origins.",
            ["CORSMiddleware", "allow_origins"],
        )
        == 1.0
    )
    assert keyword_coverage("Use CORSMiddleware.", ["CORSMiddleware", "allow_origins"]) == 0.5
    assert is_abstention("This information is not provided in the context documents.") is True
    assert is_abstention("FastAPI uses CORSMiddleware for cross-origin requests.") is False


def test_mock_llm_and_judge_json_parsing() -> None:
    assert isinstance(build_llm_provider("mock"), MockLLM)

    class FakeJudgeLLM:
        model_name = "fake-judge"

        def generate(
            self,
            prompt: str,
            *,
            system_instruction: str | None = None,
            temperature: float = 0.0,
        ) -> str:
            return '{"faithfulness": 0.9, "answer_relevance": 0.85, "rationale": "Well grounded."}'

    scores = llm_judge_response(
        FakeJudgeLLM(),
        question="Q",
        context="Context",
        answer="Answer",
        expected_answer="Expected",
    )
    assert scores.faithfulness == pytest.approx(0.9)
    assert scores.answer_relevance == pytest.approx(0.85)
    assert scores.rationale == "Well grounded."
