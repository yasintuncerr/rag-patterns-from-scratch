# Level 01: Naive RAG and cosine similarity

The simplest useful RAG pipeline splits documents into chunks, turns each chunk into a vector, and gives the LLM the chunks closest to the question. This note explains the math behind "closest" and shows where the approach fails on real questions.

**Try it:** [step through the matrix operations](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/numpy-cosine.html) · **Code:** [`vector_store.py`](../../src/rag_patterns/core/vector_store.py), [`chunker.py`](../../src/rag_patterns/core/chunker.py)

## The pipeline

Indexing runs once. Answering runs for every question.

```mermaid
flowchart LR
    subgraph Index["Indexing (once)"]
        D["43 FastAPI docs"] --> C["Split into 527 chunks"]
        C --> E["Embed each chunk\n(384 numbers)"]
        E --> V["Store unit-length vectors"]
    end
    subgraph Answer["Answering (per question)"]
        Q["Question"] --> EQ["Embed the question"]
        EQ --> S["Find the 5 closest chunks"]
        V --> S
        S --> L["LLM answers\nfrom those chunks"]
    end
```

## Cosine similarity

Cosine similarity compares the direction of two vectors and ignores their length:

$$\cos(q, v) = \frac{q \cdot v}{\|q\| \, \|v\|}, \qquad \|v\| = \sqrt{\sum_{j=1}^{d} v_j^2}$$

The result is between −1 and 1. A value of 1 means the same direction, 0 means perpendicular, and −1 means opposite.

### One matrix product scores every chunk

The two lengths in the denominator can be removed ahead of time. Divide each chunk vector by its length when indexing, and divide the question vector by its length when it arrives. What remains is a dot product, and one matrix–vector product computes it for all $N$ chunks:

$$\hat{v} = \frac{v}{\|v\|}, \qquad \hat{q} = \frac{q}{\|q\|}, \qquad \text{scores} = \hat{V} \hat{q}$$

Here $\hat{V}$ has one row per chunk ($N \times d$), so `scores` has one number per chunk.

### Guarding against zero vectors

A vector of all zeros has length 0, and `0 / 0` gives `NaN`, which breaks the ranking. The code divides by 1 instead whenever the length is almost zero:

```python
norms = np.linalg.norm(arr, axis=1, keepdims=True)
safe_norms = np.where(norms > 1e-12, norms, 1.0)
```

### Picking the top results without a full sort

Sorting all $N$ scores to keep five wastes work. `np.argpartition` finds the $k$ largest scores in $O(N)$ time but returns them in no particular order. Sorting only those $k$ costs $O(k \log k)$.

```python
top_idx = np.argpartition(scores, -k)[-k:]
top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
```

## Where the parameters come from

| Parameter | Value | Why this value | What goes wrong at the extremes |
| :--- | :--- | :--- | :--- |
| `chunk_size` | 1000 characters | The embedding model reads at most 512 tokens. Our median chunk is 225 tokens. | Very small chunks cut ideas apart. Chunks over the limit are truncated, and long ones mix several topics into one vector. |
| `chunk_overlap` | 150 characters | Repeats about 15% of the text so a sentence at a boundary keeps its context. | At 0, context is lost at boundaries. It must stay below `chunk_size`. |
| Zero-length guard | `1e-12` | Far below the length of any real embedding, but above rounding noise. | Testing for exactly 0 misses vectors that are only almost zero. |
| Query prefix | `Represent this sentence for searching relevant passages:` | Recommended by the authors of the BGE v1.5 models. | It belongs on questions only, never on chunks. |
| `temperature` | 0 | Keeps answers close to the retrieved text and reduces variation between runs. | Higher values make the wording less predictable. |

The overlap is added after splitting, so a chunk can be slightly longer than `chunk_size`. The longest one here is 1,142 characters.

## Results

The test set has 40 questions. The 32 that the docs can answer are scored below; the other 8 are traps with no answer in the docs.

| Question type | Recall@5 | MRR@5 | NDCG@5 | HitRate@5 |
| :--- | ---: | ---: | ---: | ---: |
| Basic meaning (8) | 1.000 | 0.917 | 0.938 | 1.000 |
| Exact terms and code (8) | 1.000 | 1.000 | 1.000 | 1.000 |
| Ambiguous or multi-part (8) | 0.938 | 1.000 | 0.952 | 1.000 |
| Similar-looking pages (8) | **0.750** | **0.667** | **0.688** | **0.750** |
| **All answerable (32)** | **0.922** | **0.896** | **0.894** | **0.938** |

- **Recall@5:** the share of the relevant pages that appear in the top 5.
- **MRR@5:** how high the first relevant page ranks. First place scores 1, second 1/2, third 1/3.
- **NDCG@5:** rewards placing all relevant pages near the top.
- **HitRate@5:** the share of questions with at least one relevant page in the top 5.

Source: [`results/level_01_baseline.json`](../../results/level_01_baseline.json).

## Where it fails

1. **Similar pages hide the right one (q26, q27).** Chunks from the general dependencies page pushed the correct, more specific page out of the top 5.
2. **Exact names carry too little weight (q32).** The question asks about `ge` and `le`, but pages about request bodies and query parameters ranked higher. The right page came third.
3. **Related wording wins over the right page (q08).** A question about startup and shutdown logic matched a deployment section called "Running on Startup" before the lifespan page.
4. **One topic crowds out another (q23).** A two-part question got four of its five results from the settings page, and the testing page was missed.
5. **A high score does not mean there is an answer (q33–q40).** The best chunk for the trap questions scored between 0.671 and 0.745. The best chunk for q32, a real question, scored 0.735, so no score cutoff cleanly separates the two.

[Level 02](02-hybrid-bm25-rrf.md) adds keyword search, which fixes q08, q27, and q32.
