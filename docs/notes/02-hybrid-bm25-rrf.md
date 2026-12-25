# Level 02: Hybrid search with BM25 and RRF

Vector search understands paraphrases but can overlook an exact name such as `ge` or `convert_underscores`. Keyword search does the opposite. Hybrid search runs both and merges the two rankings. This note derives the keyword formula (BM25) and the merging formula (RRF), then measures the gain.

**Try it:** [explore the BM25 curve and rank fusion](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/bm25-curve.html) · **Code:** [`bm25.py`](../../src/rag_patterns/levels/level_02_hybrid/bm25.py), [`fusion.py`](../../src/rag_patterns/levels/level_02_hybrid/fusion.py)

## The pipeline

```mermaid
flowchart LR
    Q["Question"] --> D["Vector search\ntop 20 by meaning"]
    Q --> S["BM25\ntop 20 by keyword"]
    D --> F["RRF merges\nthe two rankings"]
    S --> F
    F --> K["Top 5 chunks"]
    K --> L["LLM answers"]
```

The two searches score on different scales: cosine stays between −1 and 1, while BM25 has no fixed upper limit. RRF avoids the mismatch by using only each chunk's position in the two lists.

## BM25, built in three steps

BM25 scores a chunk $D$ by adding up one term for each word $q_i$ in the question:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot B}, \qquad B = 1 - b + b \cdot \frac{\lvert D \rvert}{\text{avgdl}}$$

Here $f$ is how often the word appears in the chunk, $\lvert D \rvert$ is the chunk's length in words, and avgdl is the average chunk length. The fraction looks arbitrary, but each part answers one question.

### Step 1: Should the tenth repeat count as much as the first?

No. Each repeat should add less than the one before. This expression does that:

$$\frac{f}{f + k_1} = \frac{1}{1 + k_1 / f}$$

It rises towards 1 but never reaches it, so repeating a word cannot raise the score without limit. It reaches one half at $f = k_1$. A small $k_1$ levels off quickly, and a large one keeps rewarding repeats for longer.

### Step 2: What should a single match be worth?

Exactly 1 is convenient, because a single match then contributes its IDF and nothing else. Step 1 gives $1 / (1 + k_1)$ at $f = 1$, so multiply by $k_1 + 1$:

$$\frac{f \cdot (k_1 + 1)}{f + k_1}$$

One match now gives 1, and the upper limit becomes $k_1 + 1$.

### Step 3: Should long chunks be penalized?

It depends on why a chunk is long. If it covers more topics, it deserves no penalty. If it only uses more words for the same topic, its word counts are inflated and should be divided by its relative length. The parameter $b$ blends the two cases:

$$B = (1 - b) \cdot 1 + b \cdot \frac{\lvert D \rvert}{\text{avgdl}}$$

Replace $f$ with the adjusted count $f / B$ in Step 2, then multiply the top and bottom by $B$. The result is the fraction in the BM25 formula:

$$\frac{\frac{f}{B} \cdot (k_1 + 1)}{\frac{f}{B} + k_1} = \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot B}$$

### Rare words count more: IDF

A word found in few chunks says more about a chunk than a word found in most of them. With $N$ chunks in total and $n$ chunks containing the word:

$$\text{IDF} = \ln\left(\frac{N - n + 0.5}{n + 0.5} + 1\right)$$

The 0.5 terms smooth the estimate for very rare and very common words. The + 1, also used by Lucene, keeps the result positive even when a word appears in more than half of the chunks.

## Reciprocal Rank Fusion

RRF gives each chunk points for its position in each list and adds them up:

$$\text{RRF}(d) = \sum_{r} \frac{w_r}{k + \text{rank}_r(d)}$$

A chunk that is missing from a list gets no points from it. This favors chunks that both searches found. For q32, the correct chunk was 4th in vector search and 1st in BM25:

$$\frac{1}{60 + 4} + \frac{1}{60 + 1} = 0.0320$$

The chunk that vector search ranked first did not appear in BM25's top 20, so it scored only $1 / 61 = 0.0164$. With 20 candidates per list, equal weights, and $k = 60$, any chunk found by both searches beats any chunk found by one: the lowest possible shared score is $2 / 80 = 0.025$.

## Where the parameters come from

| Parameter | Value | Why this value | What happens at the extremes |
| :--- | :--- | :--- | :--- |
| $k_1$ (BM25) | 1.5 | Within the usual range of 1.2 to 2.0. Elasticsearch uses 1.2 and the `rank_bm25` library uses 1.5. | At 0, only presence counts. When very large, every repeat counts almost fully. |
| $b$ (BM25) | 0.75 | The common default. | At 0, length is ignored. At 1, the length adjustment is fully applied. |
| $k$ (RRF) | 60 | Used in the paper that introduced RRF (Cormack et al., 2009). | At 1, first place is worth 5.5 times tenth place. At 1000, only 1.009 times. |
| Weights | 1 and 1 | An equal vote, with nothing tuned. Only the ratio matters. | Setting one weight to 0 turns that search off. |
| Candidates per list | 20 | The larger of 20 and 4 × `top_k`. | Too few leaves little overlap to merge. Too many adds weak matches. |

## Results

Both levels use the same chunks, embedding model, and questions. Only retrieval is measured, so the LLM does not affect these numbers. They cover the 32 answerable questions.

| Metric | Vector only (Level 01) | BM25 only | Hybrid (Level 02) | Gain over Level 01 |
| :--- | ---: | ---: | ---: | ---: |
| Recall@5 | 0.922 | 0.953 | **0.953** | +0.031 |
| MRR@5 | 0.896 | 0.875 | **0.953** | +0.057 |
| NDCG@5 | 0.894 | 0.884 | **0.945** | +0.051 |
| HitRate@5 | 0.938 | 0.969 | **0.969** | +0.031 |
| MRR@5, similar-looking pages | 0.667 | 0.813 | **0.875** | +0.208 |

Hybrid search ranks results better than either search alone. Its recall equals BM25's, so the gain over BM25 comes from ordering: the right page appears higher, not more often. With 32 questions, one question can move a score by up to 0.031, so treat small differences with caution.

**Speed:** hybrid search does strictly more work. Timed back to back on one machine, it took about 9.3 ms per question against 8.8 ms for vector search. Embedding the question takes most of that time. The saved reports show the opposite order (9.63 and 11.93 ms) because they come from separate runs, and the Level 01 run started with slow warm-up queries.

### Changing the weights

| Weights (vector, BM25) | Recall@5 | MRR@5 | NDCG@5 | q05 MRR | q27 MRR | q32 MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, 0 (vector only) | 0.922 | 0.896 | 0.894 | 1.000 | 0.000 | 0.333 |
| 0, 1 (BM25 only) | 0.953 | 0.875 | 0.884 | 0.250 | 1.000 | 1.000 |
| 1, 1.5 | 0.953 | 0.917 | 0.915 | 0.333 | 1.000 | 1.000 |
| **1, 1 (default)** | **0.953** | **0.953** | **0.945** | 0.500 | 1.000 | 1.000 |
| 1.5, 1 | 0.953 | 0.953 | 0.945 | 1.000 | 0.500 | 1.000 |

Favoring vector search fixes q05 but hurts q27 by the same amount. Equal weights do just as well without tuning.

### Changing k

$k$ barely matters on this test set. MRR@5 is 0.953 for every value tried from 1 to 1000. NDCG@5 is 0.943 at 1 and 10, and 0.945 at 40, 60, 100, and 1000.

## What is still wrong

- **q23:** a two-part question still finds only one of its two pages. Level 03 will split such questions into several searches.
- **q26:** the short page on global dependencies is still missing from the top 5. Levels 03 and 04 will target it.
- **q05:** the right page dropped from first to second, because BM25 ranked it only fourth. A reranker in Level 04 should help.
