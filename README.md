# RAG Patterns From Scratch

Build the retrieval side of retrieval-augmented generation (RAG) in plain Python, one improvement at a time. Every step runs on the same 43 FastAPI docs and the same 40 questions, so you can see exactly what each idea adds.

**[Open the documentation site](https://yasintuncerr.github.io/rag-patterns-from-scratch/)** for the theory and interactive visualizers.

## Results

| Level | What it adds | Recall@5 | MRR@5 | NDCG@5 | HitRate@5 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **01: Naive RAG** | Splits documents into chunks and searches them by vector similarity | 0.922 | 0.896 | 0.894 | 0.938 |
| **02: Hybrid search** | Adds BM25 keyword search and merges the rankings with RRF | **0.953** | **0.953** | **0.945** | **0.969** |
| 03: Query engineering | Multi-query, HyDE, and step-back prompting | Next | | | |
| 04: Two-stage retrieval | Reranks the top 25 results with a cross-encoder | Planned | | | |
| 05: Corrective RAG | Checks relevance and declines when there is no answer | Planned | | | |

Scores cover the 32 questions that the docs can answer. The other 8 are traps with no answer in the docs. Both levels use the same chunks (1,000 characters, 150 overlap) and embedding model (`BAAI/bge-small-en-v1.5`).

Merging the two searches beats either one alone: MRR@5 is 0.896 for vector search, 0.875 for BM25, and 0.953 for both. See [what the metrics mean](docs/notes/01-naive-rag-cosine.md#results) and [the full comparison](docs/notes/02-hybrid-bm25-rrf.md#results).

## Learn the theory

| Topic | Question it answers | Read | Try |
| :--- | :--- | :--- | :--- |
| Level 01: Naive RAG | How do you find text by meaning? | [Theory](docs/notes/01-naive-rag-cosine.md) | [Interactive](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/numpy-cosine.html) |
| Level 02: Hybrid search | What if the exact word matters? | [Theory](docs/notes/02-hybrid-bm25-rrf.md) | [Interactive](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/bm25-curve.html) |
| Bonus: HNSW | What if there are millions of vectors? | [Theory](docs/notes/bonus-hnsw-ann.md) | [Interactive](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/hnsw.html) |

## Quickstart

You need Python 3.11 or later.

**1. Install the project.**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**2. Run the benchmarks.** They run locally and need no API key. The first run downloads the embedding model. Each run overwrites its report in `results/`.

```bash
python scripts/run_level.py --level 01 --eval --llm-provider mock
python scripts/run_level.py --level 02 --eval --llm-provider mock
```

**3. Ask a question with Gemini.** Copy the example settings, then set `GEMINI_API_KEY` in `.env`.

```bash
cp .env.example .env
python scripts/run_level.py --level 02 --llm-provider gemini \
  --query "How do numeric constraints like ge and le work on FastAPI path parameters?"
```

## How it works

```mermaid
flowchart LR
    subgraph Index["Indexing (once)"]
        D["43 FastAPI docs"] --> C["Split into 527 chunks"]
        C --> E["Embed chunks\n(bge-small-en-v1.5)"]
        E --> V["Vector store"]
        C --> B["BM25 index"]
    end
    subgraph Answer["Answering (per question)"]
        Q["Question"] --> R["Search\n(Level 01: vectors\nLevel 02: vectors + BM25)"]
        V --> R
        B --> R
        R --> L["LLM answers\nfrom the top 5 chunks"]
    end
```

| Path | Contents |
| :--- | :--- |
| `src/rag_patterns/core/` | Chunker, embeddings, vector store, and LLM clients |
| `src/rag_patterns/levels/` | One package per level |
| `src/rag_patterns/eval/` | Metrics and the benchmark runner |
| `data/` | The FastAPI docs and the test questions |
| `results/` | Saved benchmark reports |
| `docs/` | Documentation site |

## Development

```bash
python scripts/validate_golden_qa.py   # check the test questions against the docs
pytest
ruff check src tests scripts/run_level.py scripts/validate_golden_qa.py scripts/build_docs.py
mypy src
```

The theory pages are generated from `docs/notes/*.md`. After editing a note, rebuild the site and commit the HTML with it:

```bash
pip install -e ".[docs]"
python scripts/build_docs.py
```
