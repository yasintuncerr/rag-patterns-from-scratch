# Level 02 — Hybrid Search: From-Scratch Okapi BM25 & Reciprocal Rank Fusion (RRF)

> **Live Interactive Visualizer:** [BM25 Saturation Curve &amp; Live RRF Explorer →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/bm25-curve.html)

---

## 1. Architecture Flow

```mermaid
flowchart LR
    Q["User Query Q"] --> D["Dense: BGE Cosine\n(Semantic — Top-20)"]
    Q --> S["Sparse: Okapi BM25\n(Inverted Index — Top-20)"]
    D --> RRF["Reciprocal Rank Fusion\nRRF(d) = Σ w / (k + rank)"]
    S --> RRF
    RRF --> K["Top-5 Chunks -> LLM"]
```

- **BM25** is purely lexical (zero semantics) and excels at rare identifiers and exact parameters (`ge`, `le`, `convert_underscores`, `shortcut`).
- **Dense** is purely semantic and excels at paraphrasing and conceptual matches.
- **RRF** discards incompatible raw score scales (Cosine `[-1, +1]` vs. BM25 `[0, +∞)`) and fuses only **1-based ranks**.

---

## 2. Three-Step Algebraic Derivation of BM25

For a query $Q = \{q_1, \dots, q_n\}$ and a single chunk $D$:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where does that fraction come from? Derive it in 3 steps:

### Step 1 — Hyperbolic Saturation: $\frac{f}{f + k_1}$
Dividing numerator and denominator by $f$:

$$\frac{f}{f + k_1} = \frac{1}{1 + \frac{k_1}{f}}$$

- As $f \to \infty$, $\frac{k_1}{f} \to 0$, so the ratio **asymptotes to `1`** (keyword spam cannot grow unboundedly).
- At $f = k_1$, the value is exactly $\frac{1}{2}$ (half-saturation point).
- Smaller $k_1$ saturates immediately; larger $k_1$ rewards repeated occurrences for longer.

### Step 2 — Where Does $(k_1 + 1)$ in the Numerator Come From? (Normalization!)
When a term appears **exactly once** ($f = 1$) in an average-length document, $\frac{1}{1 + k_1}$ is less than `1`. Multiplying by $(k_1 + 1)$ anchors $f = 1$ to **exactly `1.0`** (so a single match contributes pure `1 × IDF`):

$$\frac{f \cdot (k_1 + 1)}{f + k_1} \qquad \implies \quad f = 1 \mapsto 1.0, \quad f \to \infty \mapsto (k_1 + 1)$$

### Step 3 — What Is `b` and Why Does $k_1 \cdot B$ Appear in the Denominator?
A long document is either long because it covers multiple distinct topics (**Scope** — no penalty, factor `1`) or because it repeats the same topic verbosely (**Verbosity** — proportional penalty, factor $|D| / \text{avgdl}$). **`b ∈ [0, 1]`** is the linear interpolation weight between those two extremes:

$$B = (1 - b) \cdot 1 + b \cdot \frac{|D|}{\text{avgdl}}$$

Define the **length-normalized effective frequency** $f' = f / B$, substitute $f'$ into Step 2, and multiply numerator and denominator by $B$:

$$\frac{f' \cdot (k_1 + 1)}{f' + k_1} = \frac{\frac{f}{B} \cdot (k_1 + 1)}{\frac{f}{B} + k_1} \;\xrightarrow{\times B / B}\; \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot B}$$

### Inverse Document Frequency (IDF)

$$\text{IDF}(q_i) = \ln\!\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

- `0.5` (Laplace / RSJ smoothing) prevents division by zero.
- `+ 1` (Lucene / BM25+ floor) guarantees $\text{IDF} \ge 0$ even when a common term appears in more than 50% of chunks.

---

## 3. Reciprocal Rank Fusion (RRF)

$$\text{RRF}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)}$$

- Raw scores are discarded; each unique `chunk_id` accumulates `weight / (k + rank)` across all retrieval lists.
- A **consensus chunk** ranked well by both retrievers (e.g., Dense `#3` + BM25 `#1` → $\frac{1}{63} + \frac{1}{61} = 0.0323$) always beats a single-retriever false positive ranked `#1` by only one engine ($\frac{1}{61} = 0.0164$).

---

## 4. Where Do the Parameters Come From? (Zero Magic Numbers)

| Parameter | Default | Origin | Extremes & Empirical Range |
| :--- | :---: | :--- | :--- |
| **`k₁`** (BM25) | `1.5` | Robertson & Walker TREC benchmarks | `k₁ = 0` → binary presence only (repeats ignored); `k₁ → ∞` → linear unclipped TF. Empirical range: **`[1.2, 2.0]`** (Elasticsearch `1.2`, `rank_bm25` `1.5`). |
| **`b`** (BM25) | `0.75` | Robertson & Zaragoza BM25 standard | `b = 0` → length ignored; `b = 1` → full proportional length penalty. Standard range: **`[0.5, 0.8]`**. |
| **`k`** (RRF) | `60` | Cormack, Clarke & Buettcher (SIGIR 2009) | `k = 1` → `#1` dominates (`5.5×` over `#10`); `k = 1000` → rank order flattens (`1.009×`). **`[40, 100]`** is a flat empirical plateau; `60` is simply the standard round convention inside it. |
| **`w_dense`, `w_bm25`** | `1.0`, `1.0` | Original parameter-free RRF (equal vote) | Only the **ratio** `w_dense / w_bm25` matters. `w_bm25 = 0` → Pure Dense; `w_dense = 0` → Pure BM25. Across BEIR & technical docs, optimal ratios typically fall in **`1:1` to `2:1` (`Dense ≥ BM25`)**. |
| **`candidate_k`** | `max(20, 4×top_k)` | Candidate overlap pool size | Too small (`5`) starves list intersection; too large (`200`) injects tail noise. Practical range: **`3×–5× top_k`** (min `20`). |

---

## 5. Controlled Experiment & Ablation Results

### A) Level 01 vs. Level 02 (Identical Chunker, Embedder, Prompt, LLM)

| Metric (32 answerable questions) | Level 01 (Pure Dense) | Pure BM25 | **Level 02 (Hybrid RRF 1:1)** | Delta (L01 → L02) |
| :--- | ---: | ---: | ---: | ---: |
| **Recall@5** | `0.922` | `0.953` | **`0.953`** | **`+0.031`** |
| **MRR@5** | `0.896` | `0.875` | **`0.953`** | **`+0.057`** |
| **NDCG@5** | `0.894` | `0.884` | **`0.945`** | **`+0.051`** |
| **HitRate@5** | `0.938` | `0.969` | **`0.969`** | **`+0.031`** |
| **`04_subtle_overlap` MRR@5** | `0.667` | — | **`0.875`** | **`+0.208`** |

**Key proof (`1 + 1 > 2`):** Pure Dense (`0.896 MRR`) and Pure BM25 (`0.875 MRR`) both stayed below `0.90`, while parameter-free `1:1` RRF beat both individual engines at **`0.953 MRR@5`**.

### B) Weight & `rrf_k` Sensitivity Ablation (Measured on Our 40-Question Dataset)

| `w_dense`, `w_bm25` | Recall@5 | MRR@5 | NDCG@5 | `q05` MRR | `q27` MRR | `q32` MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(1.0, 0.0)` Pure Dense | `0.922` | `0.896` | `0.894` | `1.000` | `0.000` | `0.333` |
| `(0.0, 1.0)` Pure BM25 | `0.953` | `0.875` | `0.884` | `0.250` | `1.000` | `1.000` |
| `(1.0, 1.5)` BM25-heavy | `0.953` | `0.917` | `0.915` | `0.333` | `1.000` | `1.000` |
| **`(1.0, 1.0)` Equal RRF** | **`0.953`** | **`0.953`** | **`0.945`** | `0.500` | `1.000` | `1.000` |
| **`(1.5, 1.0)` Dense-heavy** | **`0.953`** | **`0.953`** | **`0.945`** | `1.000` | `0.500` | `1.000` |

- **`rrf_k` sweep (`1:1` weights):** `k = 1` and `k = 10` yielded `NDCG@5 = 0.943`, whereas **`k = 40, 60, 100`** formed a completely flat optimal plateau (`NDCG@5 = 0.945`, `MRR@5 = 0.953`).
- **Remaining 3 targets:** `q23` (multi-part query → Level 03 Multi-Query), `q26` (short 125-word `global-dependencies` doc → Level 03/04), `q05` (`MRR = 0.5` → Level 04 Cross-Encoder Reranker).
