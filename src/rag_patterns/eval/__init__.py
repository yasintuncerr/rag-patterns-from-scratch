"""Evaluation metrics and benchmark runner for comparing RAG architectures."""

from rag_patterns.eval.metrics import (
    JudgeScores,
    hit_rate_at_k,
    is_abstention,
    keyword_coverage,
    llm_judge_response,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_patterns.eval.runner import (
    evaluate_pipeline,
    format_markdown_report,
    load_golden_qa,
    save_report,
)

__all__ = [
    "JudgeScores",
    "evaluate_pipeline",
    "format_markdown_report",
    "hit_rate_at_k",
    "is_abstention",
    "keyword_coverage",
    "llm_judge_response",
    "load_golden_qa",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "save_report",
]
