# Level 01 — Naive RAG, Recursive Chunking, and Pure-NumPy Cosine Similarity

> **Live Interactive Visualizer:** [NumPy L2 Norm, `V @ q`, and `argpartition` Explorer →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/numpy-cosine.html)

---

## 1. Ingestion & Query Pipeline

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion"]
        D["43 FastAPI .md Docs\n(50,930 words)"] --> C["RecursiveCharacterChunker\n(1000 chars, 150 overlap)"]
        C --> E["BAAI/bge-small-en-v1.5\n(384-dim dense)"]
        E --> V["NumpyCosineVectorStore\nL2-normalized (527 x 384)"]
    end

    subgraph Online["Online Query"]
        Q["User Query"] --> EQ["embed_query\n(BGE query prefix)"]
        EQ --> DOT["V_norm @ q_norm\n+ argpartition Top-5"]
        V --> DOT
        DOT --> P["Cited Prompt\n[1], [2], ..."]
        P --> LLM["Gemini 3.5 Flash Lite"]
    end
```

---

## 2. Mathematical Foundation

### A) Cosine Similarity & Pre-Normalized Matrix Dot Product
For two vectors $q, v \in \mathbb{R}^d$, cosine similarity measures the angle between them regardless of magnitude:

$$\cos(q, v) = \frac{q \cdot v}{\|q\|_2 \, \|v\|_2}, \qquad \|v\|_2 = \sqrt{\sum_{j=1}^{d} v_j^2}$$

- Theoretical range is **`[-1, +1]`** (`+1`: identical direction, `0`: orthogonal/unrelated, `-1`: opposite direction).
- By L2-normalizing every document vector **once at index time** ($\hat{v} = v / \|v\|_2$) and normalizing the query ($\hat{q} = q / \|q\|_2$), query-time cosine similarity across all $N$ chunks collapses into a single BLAS matrix-vector product:

$$\text{scores} = \hat{V} \hat{q} \qquad \left(\mathbb{R}^{N \times d} \times \mathbb{R}^{d} \to \mathbb{R}^{N}\right)$$

**Zero-vector protection (`np.where`):** If any row has $\|v_i\|_2 = 0$, raw division produces `0 / 0 = NaN`, corrupting downstream ranking. We guard the denominator:

$$\text{safe\_norm}_i = \begin{cases} \|v_i\|_2 & \text{if } \|v_i\|_2 > 10^{-12} \\ 1.0 & \text{otherwise} \end{cases}$$

### B) `O(N)` Top-K Selection (`argpartition` + small `argsort`)
- `np.argsort(scores)` sorts all $N$ scores in $O(N \log N)$.
- `np.argpartition(scores, -k)[-k:]` uses Introselect/Quickselect to isolate the largest $k$ indices in $O(N)$ (unsorted), and we then sort only those $k$ elements descending in $O(k \log k)$.

---

## 3. Where Do the Parameters Come From? (Zero Magic Numbers)

| Parameter | Chosen Value | Origin, Extremes & Empirical Range |
| :--- | :---: | :--- |
| `chunk_size` | `1000` chars (~200–250 tokens) | `bge-small-en-v1.5` has a hard `512`-token context ceiling. Too small (`100` chars) fragments sentences; too large (`3000+` chars) truncates content and blurs semantics. Practical sweet spot: `200–500` tokens. |
| `chunk_overlap` | `150` chars (~15%) | Preserves boundary sentences across adjacent chunks. `0` loses cross-boundary context; `>= chunk_size` makes step size non-positive (invalid). Standard range: `10%–20%`. |
| `epsilon` (norm guard) | `1e-12` | Prevents floating-point underflow artifacts (`1e-16`) from dividing by near-zero values (`> 0` is too brittle for `float32`). |
| `BGE query_prefix` | `"Represent this sentence..."` | Official BAAI/bge-v1.5 asymmetric retrieval instruction applied only to queries, never to indexed passages. |
| `temperature` | `0.0` | RAG answers should be deterministic and strictly grounded in context rather than creative. |

---

## 4. Measured Baseline Scores & Failure Analysis

43 FastAPI docs (**527 chunks**) × 40 Golden QA (`results/level_01_baseline.json`, avg retrieval latency: **`11.93 ms`**):

| Category | Recall@5 | MRR@5 | NDCG@5 | HitRate@5 |
| :--- | ---: | ---: | ---: | ---: |
| `01_basic_semantic` (8q) | `1.000` | `0.917` | `0.938` | `1.000` |
| `02_exact_term_code` (8q) | `1.000` | `1.000` | `1.000` | `1.000` |
| `03_ambiguous_multi_part` (8q) | `0.938` | `1.000` | `0.952` | `1.000` |
| `04_subtle_overlap` (8q) | **`0.750`** | **`0.667`** | **`0.688`** | **`0.750`** |
| **OVERALL (32 answerable)** | **`0.922`** | **`0.896`** | **`0.894`** | **`0.938`** |

### Exact Failure Modes Exposed by Level 01
1. **`q08` (`MRR = 0.333`):** *"application startup and shutdown logic"* ranked `deployment__concepts` (*"Running on Startup"*) above the true target `advanced__lifespan`.
2. **`q23` (`Recall = 0.500`):** Multi-part question flooded 4 of 5 slots with `advanced__settings`, crowding out the second target doc (`advanced__testing-dependencies`).
3. **`q26` & `q27` (`Recall = 0.000`):** `global-dependencies` and `classes-as-dependencies` were completely drowned out by sibling `dependencies__index` chunks.
4. **`q32` (`MRR = 0.333`):** Exact numeric validation parameters `ge` and `le` were outranked by `tutorial__body` and `tutorial__query-params`.
5. **`q33–q40` (8 Unanswerable Traps):** Even for fabricated features absent from the corpus, dense cosine similarity still returned confident-looking Top-1 scores between **`0.671` and `0.745`**.
