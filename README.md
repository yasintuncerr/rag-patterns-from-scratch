# `rag-patterns-from-scratch`

Progressive Retrieval-Augmented Generation (RAG) architectures implemented **from scratch** in Python and benchmarked on the **exact same real-world corpus (43 official FastAPI Markdown docs, 50,930 words, MIT)** and the **exact same 40-question Golden QA dataset**.

> **Live Interactive Visualizers (GitHub Pages):** [yasintuncerr.github.io/rag-patterns-from-scratch](https://yasintuncerr.github.io/rag-patterns-from-scratch/)

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Offline["1. Offline Ingestion Pipeline"]
        D["43 FastAPI Docs (.md)"] --> C["RecursiveCharacterChunker\n(1000 chars, 150 overlap -> 527 chunks)"]
        C --> E["Local Dense Embedder\n(BAAI/bge-small-en-v1.5, 384d)"]
        E --> V["NumpyCosineVectorStore\n(L2-normalized exact cosine)"]
        C --> B["BM25Index\n(From-scratch inverted index)"]
    end

    subgraph Online["2. Online Query Pipeline (Level 01 -> 05)"]
        Q["User Query"] --> QE["Level 03: Query Engineering"]
        QE --> RET["Level 01: Dense\nLevel 02: Dense + BM25 (RRF)"]
        V --> RET
        B --> RET
        RET --> RR["Level 04: Cross-Encoder Rerank"]
        RR --> CG["Level 05: Relevance Grader\n& Abstention Check"]
        CG --> LLM["Gemini 3.5 Flash Lite"]
    end
```

---

## Measured Benchmark Results (40 Golden QA Questions)

Controlled experiment on `data/eval/golden_qa.jsonl` (**32 answerable** across 4 retrieval difficulty categories + **8 unanswerable hallucination traps**) with identical chunking (`1000 / 150`) and embedding (`BAAI/bge-small-en-v1.5`, 384d):

| Level | Architecture | Status | Recall@5 | MRR@5 | NDCG@5 | HitRate@5 | Avg Latency |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **01 - Naive RAG** | Recursive Chunking + Exact Dense Cosine | Done | `0.922` | `0.896` | `0.894` | `0.938` | `11.93 ms` |
| **02 - Hybrid Search** | Dense + From-Scratch BM25 + RRF (`k=60`, `1:1`) | Done | **`0.953`** | **`0.953`** | **`0.945`** | **`0.969`** | **`9.63 ms`** |
| **03 - Query Engineering** | Multi-Query, HyDE, Step-Back Prompting | Next | — | — | — | — | — |
| **04 - Two-Stage Retrieval** | Top-25 Retrieval → Cross-Encoder Rerank to Top-5 | Planned | — | — | — | — | — |
| **05 - Corrective / Self-RAG** | Relevance Grader + Fallback + Abstention Check | Planned | — | — | — | — | — |

*(Controlled ablation: Pure Dense alone scored `0.896 MRR@5` and Pure BM25 alone scored `0.875 MRR@5` — fusing both with zero-tuning `1:1` RRF beat both individual engines at **`0.953 MRR@5`**.)*

---

## Theory Notes & Interactive Visualizers (“Zero Magic Numbers”)

Every level includes full algebraic derivations, parameter origin/boundary tables (where every constant comes from and what happens at its extremes), and a standalone interactive visualizer:

| Topic | Theory Note (LaTeX + Mermaid) | Live Interactive Tool (GitHub Pages) |
| :--- | :--- | :--- |
| **Level 01 — Naive RAG & Cosine** | [01-naive-rag-cosine.md](docs/notes/01-naive-rag-cosine.md) | [NumPy L2 Norm, `V @ q` & `argpartition` →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/numpy-cosine.html) |
| **Level 02 — Hybrid BM25 & RRF** | [02-hybrid-bm25-rrf.md](docs/notes/02-hybrid-bm25-rrf.md) | [BM25 Saturation Curve & RRF Explorer →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/bm25-curve.html) |
| **Bonus — HNSW & ANN Indexes** | [bonus-hnsw-ann.md](docs/notes/bonus-hnsw-ann.md) | [3-Layer HNSW Search & RNG Pruning →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/hnsw.html) |

---

## Quickstart

```bash
# 1. Setup virtualenv & dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Validate Golden QA dataset grounding (43 docs, 40 questions)
python scripts/validate_golden_qa.py

# 3. Run unit tests, linting, and strict type checks
pytest -v
ruff check src tests scripts/run_level.py scripts/validate_golden_qa.py
mypy src

# 4. Run Level 01 & Level 02 retrieval benchmarks (zero API cost)
python scripts/run_level.py --level 01 --eval --llm-provider mock
python scripts/run_level.py --level 02 --eval --llm-provider mock

# 5. Ask a live question with Gemini (copy .env.example -> .env and set GEMINI_API_KEY)
cp .env.example .env
python scripts/run_level.py --level 02 --llm-provider gemini \
  --query "How do numeric constraints like ge and le work on FastAPI path parameters?"
```
