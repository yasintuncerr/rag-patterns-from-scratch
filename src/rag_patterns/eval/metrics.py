"""Information retrieval and RAG generation evaluation metrics."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from rag_patterns.core.llm import LLMProvider


def _dedupe_preserve_order(doc_ids: list[str]) -> list[str]:
    """Deduplicate retrieved document IDs while preserving first-appearance rank.

    Because retrieval operates at the chunk level, multiple chunks from the same document
    can appear in Top-K. Document-level metrics evaluate each unique doc at its highest rank.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Fraction of ground-truth relevant documents found within the top-K unique docs."""
    if not relevant_doc_ids:
        return 1.0
    top_k = set(_dedupe_preserve_order(retrieved_doc_ids)[:k])
    rel = set(relevant_doc_ids)
    return len(top_k & rel) / len(rel)


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Fraction of top-K unique retrieved documents that are relevant."""
    if k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    if not top_k:
        return 0.0
    rel = set(relevant_doc_ids)
    hits = sum(1 for doc_id in top_k if doc_id in rel)
    return hits / len(top_k)


def hit_rate_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """1.0 if at least one relevant document appears in top-K, else 0.0."""
    if not relevant_doc_ids:
        return 1.0
    top_k = set(_dedupe_preserve_order(retrieved_doc_ids)[:k])
    return 1.0 if any(doc_id in top_k for doc_id in relevant_doc_ids) else 0.0


def mrr_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Mean Reciprocal Rank: 1 / rank of the first relevant doc within top-K (0.0 if absent)."""
    if not relevant_doc_ids:
        return 1.0
    rel = set(relevant_doc_ids)
    top_k = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Binary Normalized Discounted Cumulative Gain at K."""
    if not relevant_doc_ids:
        return 1.0
    rel = set(relevant_doc_ids)
    top_k = _dedupe_preserve_order(retrieved_doc_ids)[:k]

    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in rel:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """Case-insensitive fraction of expected key terms present in the generated answer."""
    if not expected_keywords:
        return 1.0
    lowered = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return found / len(expected_keywords)


_ABSTENTION_PATTERNS = re.compile(
    r"(not (found|mentioned|covered|provided|specified) in (the )?(provided )?(context|documents?)"
    r"|does not (contain|mention|cover|provide)"
    r"|no information (about|regarding|in the)"
    r"|cannot answer (this )?based on"
    r"|i don'?t know"
    r"|dokümanlarda.*(yok|bulunmuyor|yer almıyor))",
    flags=re.IGNORECASE,
)


def is_abstention(answer: str) -> bool:
    """Heuristic check for whether the model declined to answer due to missing context."""
    return bool(_ABSTENTION_PATTERNS.search(answer))


@dataclass(frozen=True)
class JudgeScores:
    faithfulness: float
    answer_relevance: float
    rationale: str


def llm_judge_response(
    llm: LLMProvider,
    *,
    question: str,
    context: str,
    answer: str,
    expected_answer: str,
) -> JudgeScores:
    """Score faithfulness and answer relevance (0.0 to 1.0) using an LLM-as-a-Judge."""
    prompt = f"""You are a strict RAG evaluator. Score the answer on two axes from 0.0 to 1.0:
1. faithfulness: Are ALL claims in the answer strictly supported by the provided context?
   (1.0 = fully grounded, 0.0 = hallucinated)
2. answer_relevance: Does the answer accurately and completely address the user's question
   compared to the reference answer?

Return ONLY valid JSON with keys: "faithfulness", "answer_relevance", and "rationale".

Question: {question}
Reference Answer: {expected_answer}
Retrieved Context:
{context[:4000]}

Assistant Answer:
{answer}
"""
    raw = llm.generate(prompt, temperature=0.0)
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return JudgeScores(0.0, 0.0, f"Judge parse failure: {raw[:120]}")
    data = json.loads(match.group(0))
    return JudgeScores(
        faithfulness=max(0.0, min(1.0, float(data.get("faithfulness", 0.0)))),
        answer_relevance=max(0.0, min(1.0, float(data.get("answer_relevance", 0.0)))),
        rationale=str(data.get("rationale", "")),
    )
