"""CLI runner for querying or benchmarking a RAG level."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_patterns.core.chunker import RecursiveCharacterChunker
from rag_patterns.core.embeddings import build_embedding_provider
from rag_patterns.core.llm import build_llm_provider
from rag_patterns.core.loader import load_markdown_corpus
from rag_patterns.eval.runner import (
    evaluate_pipeline,
    format_markdown_report,
    load_golden_qa,
    save_report,
)
from rag_patterns.levels.base import BaseRAGPipeline
from rag_patterns.levels.level_01_naive import NaiveRAGPipeline
from rag_patterns.levels.level_02_hybrid import HybridRAGPipeline


def main() -> None:
    load_dotenv()
    root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Run or evaluate a RAG level.")
    parser.add_argument("--level", default="01", choices=["01", "02"], help="RAG level to run")
    parser.add_argument("--query", type=str, default=None, help="Ask a single ad-hoc question")
    parser.add_argument("--eval", action="store_true", help="Run Golden QA benchmark")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in characters")
    parser.add_argument(
        "--chunk-overlap", type=int, default=150, help="Chunk overlap in characters"
    )
    parser.add_argument(
        "--embedding-provider",
        default=os.getenv("EMBEDDING_PROVIDER", "sentence-transformers"),
        help="Embedding provider: sentence-transformers | hash",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        help="Embedding model name",
    )
    parser.add_argument(
        "--llm-provider",
        default=os.getenv("LLM_PROVIDER", "mock"),
        help="LLM provider: gemini | mock",
    )
    parser.add_argument(
        "--llm-model",
        default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="LLM model name",
    )
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also run LLM answer generation during --eval",
    )
    parser.add_argument(
        "--with-llm-judge",
        action="store_true",
        help="Score faithfulness & answer relevance with LLM-as-Judge during --eval",
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF rank smoothing constant k")
    parser.add_argument("--dense-weight", type=float, default=1.0, help="RRF dense list weight")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="RRF BM25 list weight")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to save JSON evaluation report (defaults to results/level_<level>.json)",
    )
    args = parser.parse_args()

    docs = load_markdown_corpus(root / "data" / "corpus")
    embedder = build_embedding_provider(args.embedding_provider, args.embedding_model)
    llm = build_llm_provider(args.llm_provider, args.llm_model)
    chunker = RecursiveCharacterChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    pipeline: BaseRAGPipeline
    if args.level == "01":
        pipeline = NaiveRAGPipeline(embedder=embedder, llm=llm, chunker=chunker)
        default_out = root / "results" / "level_01_baseline.json"
    else:
        pipeline = HybridRAGPipeline(
            embedder=embedder,
            llm=llm,
            chunker=chunker,
            rrf_k=args.rrf_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )
        default_out = root / "results" / "level_02_hybrid.json"

    output_path = args.output or default_out
    n_chunks = pipeline.index(docs)
    print(
        f"Indexed {len(docs)} documents -> {n_chunks} chunks "
        f"(embedder={embedder.model_name}, dim={embedder.dimension}, llm={llm.model_name})"
    )

    if args.query:
        resp = pipeline.query(args.query, top_k=args.top_k)
        print(f"\n=== Answer ({resp.level}, {resp.latency_ms} ms) ===\n{resp.answer}\n")
        print("=== Retrieved Sources ===")
        for r in resp.retrieved_chunks:
            print(
                f"  [{r.rank}] {r.chunk.doc_id} "
                f"(chunk={r.chunk.chunk_index}, score={r.score:.4f})"
            )

    if args.eval:
        questions = load_golden_qa(root / "data" / "eval" / "golden_qa.jsonl")
        judge_llm = llm if args.with_llm_judge else None
        report = evaluate_pipeline(
            pipeline,
            questions,
            top_k=args.top_k,
            run_generation=args.with_generation or args.with_llm_judge,
            judge_llm=judge_llm,
        )
        report["config"] = {
            "embedding_provider": args.embedding_provider,
            "embedding_model": embedder.model_name,
            "llm_provider": args.llm_provider,
            "llm_model": llm.model_name,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "num_documents": len(docs),
            "num_chunks": n_chunks,
        }
        save_report(report, output_path)
        print()
        print(format_markdown_report(report))
        print(f"\nSaved full evaluation report to {output_path}")


if __name__ == "__main__":
    main()
