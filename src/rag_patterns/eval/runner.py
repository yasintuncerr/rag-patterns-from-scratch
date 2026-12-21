"""Benchmark runner that evaluates any BaseRAGPipeline against the Golden QA dataset."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag_patterns.core.llm import LLMProvider
from rag_patterns.core.schemas import EvalQuestion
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
from rag_patterns.levels.base import BaseRAGPipeline


def load_golden_qa(path: Path) -> list[EvalQuestion]:
    """Load labeled evaluation questions from a JSONL file."""
    questions: list[EvalQuestion] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        questions.append(EvalQuestion.model_validate_json(line))
    return questions


def evaluate_pipeline(
    pipeline: BaseRAGPipeline,
    questions: list[EvalQuestion],
    *,
    top_k: int = 5,
    run_generation: bool = False,
    judge_llm: LLMProvider | None = None,
) -> dict[str, Any]:
    """Run retrieval (and optionally generation + LLM-as-Judge) evaluation across all questions."""
    per_question: list[dict[str, Any]] = []
    answerable_metrics: list[dict[str, float]] = []
    category_buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    unanswerable_checks: list[float] = []

    for q in questions:
        t0 = time.perf_counter()
        retrieved = pipeline.retrieve(q.question, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        retrieved_doc_ids = [r.chunk.doc_id for r in retrieved]

        record: dict[str, Any] = {
            "id": q.id,
            "category": q.category,
            "target_level": q.target_level,
            "question": q.question,
            "unanswerable": q.unanswerable,
            "relevant_doc_ids": q.relevant_doc_ids,
            "retrieved_doc_ids": retrieved_doc_ids,
            "top_scores": [round(r.score, 4) for r in retrieved],
            "retrieval_ms": round(retrieval_ms, 2),
        }

        if not q.unanswerable:
            m: dict[str, float] = {
                f"recall@{top_k}": recall_at_k(retrieved_doc_ids, q.relevant_doc_ids, k=top_k),
                f"precision@{top_k}": precision_at_k(
                    retrieved_doc_ids, q.relevant_doc_ids, k=top_k
                ),
                f"hit_rate@{top_k}": hit_rate_at_k(retrieved_doc_ids, q.relevant_doc_ids, k=top_k),
                f"mrr@{top_k}": mrr_at_k(retrieved_doc_ids, q.relevant_doc_ids, k=top_k),
                f"ndcg@{top_k}": ndcg_at_k(retrieved_doc_ids, q.relevant_doc_ids, k=top_k),
            }
            record["metrics"] = {k: round(v, 4) for k, v in m.items()}
            answerable_metrics.append(m)
            category_buckets[q.category].append(m)
        else:
            max_sim = round(retrieved[0].score, 4) if retrieved else 0.0
            record["metrics"] = {"max_similarity": max_sim}

        if run_generation:
            t1 = time.perf_counter()
            answer = pipeline.generate(q.question, retrieved)
            gen_ms = (time.perf_counter() - t1) * 1000.0
            record["answer"] = answer
            record["generation_ms"] = round(gen_ms, 2)

            if q.unanswerable:
                abstained = 1.0 if is_abstention(answer) else 0.0
                record["metrics"]["abstention_accuracy"] = abstained
                unanswerable_checks.append(abstained)
            else:
                kw_cov = keyword_coverage(answer, q.expected_keywords)
                record["metrics"]["keyword_coverage"] = round(kw_cov, 4)
                answerable_metrics[-1]["keyword_coverage"] = kw_cov
                category_buckets[q.category][-1]["keyword_coverage"] = kw_cov

                if judge_llm is not None:
                    context_text = "\n\n".join(
                        f"[{r.rank}] ({r.chunk.doc_id}): {r.chunk.text}" for r in retrieved
                    )
                    judge = llm_judge_response(
                        judge_llm,
                        question=q.question,
                        context=context_text,
                        answer=answer,
                        expected_answer=q.expected_answer,
                    )
                    record["metrics"]["faithfulness"] = round(judge.faithfulness, 4)
                    record["metrics"]["answer_relevance"] = round(judge.answer_relevance, 4)
                    record["judge_rationale"] = judge.rationale
                    answerable_metrics[-1]["faithfulness"] = judge.faithfulness
                    answerable_metrics[-1]["answer_relevance"] = judge.answer_relevance
                    category_buckets[q.category][-1]["faithfulness"] = judge.faithfulness
                    category_buckets[q.category][-1]["answer_relevance"] = judge.answer_relevance

        per_question.append(record)

    def _avg_bucket(items: list[dict[str, float]]) -> dict[str, float]:
        if not items:
            return {}
        keys = items[0].keys()
        return {k: round(sum(item[k] for item in items) / len(items), 4) for k in keys}

    summary: dict[str, Any] = {
        "level": pipeline.level_name,
        "top_k": top_k,
        "total_questions": len(questions),
        "answerable_questions": len(answerable_metrics),
        "unanswerable_questions": sum(1 for q in questions if q.unanswerable),
        "overall_retrieval": _avg_bucket(answerable_metrics),
        "by_category": {cat: _avg_bucket(vals) for cat, vals in sorted(category_buckets.items())},
        "avg_retrieval_ms": round(
            sum(r["retrieval_ms"] for r in per_question) / max(1, len(per_question)), 2
        ),
    }
    if unanswerable_checks:
        summary["unanswerable_abstention_accuracy"] = round(
            sum(unanswerable_checks) / len(unanswerable_checks), 4
        )

    return {"summary": summary, "results": per_question}


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format an evaluation report as a clean Markdown table for CLI / README."""
    s = report["summary"]
    k = s["top_k"]
    ov = s["overall_retrieval"]
    lines = [
        f"### Evaluation Summary — `{s['level']}` (Top-{k})",
        "",
        f"- **Questions**: {s['total_questions']} total "
        f"({s['answerable_questions']} answerable, "
        f"{s['unanswerable_questions']} unanswerable traps)",
        f"- **Avg Retrieval Latency**: {s['avg_retrieval_ms']} ms",
        "",
        f"| Category | Recall@{k} | MRR@{k} | NDCG@{k} | HitRate@{k} |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cat, vals in s["by_category"].items():
        lines.append(
            f"| `{cat}` | {vals.get(f'recall@{k}', 0):.3f} | "
            f"{vals.get(f'mrr@{k}', 0):.3f} | {vals.get(f'ndcg@{k}', 0):.3f} | "
            f"{vals.get(f'hit_rate@{k}', 0):.3f} |"
        )
    lines.append(
        f"| **OVERALL (Answerable)** | **{ov.get(f'recall@{k}', 0):.3f}** | "
        f"**{ov.get(f'mrr@{k}', 0):.3f}** | **{ov.get(f'ndcg@{k}', 0):.3f}** | "
        f"**{ov.get(f'hit_rate@{k}', 0):.3f}** |"
    )
    if "keyword_coverage" in ov:
        lines.append("")
        lines.append(f"- **Keyword Coverage**: `{ov['keyword_coverage']:.3f}`")
    if "faithfulness" in ov:
        lines.append(
            f"- **Faithfulness (LLM Judge)**: `{ov['faithfulness']:.3f}` | "
            f"**Answer Relevance**: `{ov['answer_relevance']:.3f}`"
        )
    if "unanswerable_abstention_accuracy" in s:
        lines.append(
            f"- **Unanswerable Abstention Accuracy**: `{s['unanswerable_abstention_accuracy']:.3f}`"
        )
    return "\n".join(lines)


def save_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
