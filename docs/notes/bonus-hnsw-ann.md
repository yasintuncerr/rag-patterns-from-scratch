# Bonus: Approximate search with HNSW

Levels 01 and 02 compare each question with every chunk. That is exact, and fast enough for 527 chunks, but the work grows in step with the collection. HNSW is a graph index that finds nearly the same results while checking only a small part of the vectors. This project does not need it yet; the note explains how it works for when a collection grows.

**Try it:** [step through a search and test the pruning rule](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/hnsw.html)

## When exact search stops being enough

On the laptop used for these notes, one exact NumPy search over 384-dimensional vectors took about 0.01 ms for 527 vectors, 0.4 ms for 20,000, and 3 ms for 100,000. At millions of vectors, or with many users at once, that cost starts to matter.

Familiar tree indexes do not solve the problem:

- **Sorted trees (AVL, red-black, B+)** need one ordering of the data. Vectors with hundreds of dimensions do not have one.
- **Spatial trees (KD-tree, R-tree)** work well in two or three dimensions. With many dimensions, a query comes close to so many regions that few can be skipped, and the tree ends up checking nearly everything.

Vector databases such as Qdrant, Milvus, and `pgvector` therefore offer **approximate nearest neighbor** search. It may miss a true neighbor now and then, and in return it checks far fewer vectors.

## Where the idea comes from

```mermaid
flowchart LR
    A["Neighbor graphs\nwalk to the closest point"] --> C["NSW\none graph with short and long links"]
    B["Small-world networks\na few long links shorten paths"] --> C
    C --> E["HNSW (2016)\nlayered graph, limited links"]
    D["Skip lists (1990)\nsparse layers above dense ones"] --> E
```

HNSW stands for Hierarchical Navigable Small World. Think of a road trip: motorways first, then main roads, then local streets. The top layers hold few points with long links, and the bottom layer holds every point.

## How it works

### 1. Each vector gets a random top layer

A new vector draws a random number $U$ between 0 and 1, which sets its highest layer:

$$l = \left\lfloor -\ln(U) \cdot m_L \right\rfloor, \qquad m_L = \frac{1}{\ln(M)}$$

This makes each layer $M$ times sparser than the one below:

$$P(l \ge k) = M^{-k}$$

With a million vectors and $M = 16$, the highest layer number is about $\log_{16}(10^6) \approx 5$.

### 2. A search moves down through the layers

- **Upper layers:** move to whichever neighbor is closest to the query. When no neighbor is closer, drop down one layer.
- **Bottom layer:** keep a list of the best `ef_search` points found so far, and keep exploring from the closest unexplored candidate.

The search stops when the list is full and the closest unexplored candidate $c$ is farther from the query than the worst point $f$ in the list:

$$d(q, c) > d(q, f)$$

### 3. Links are spread out, not bunched together

If a point linked only to its nearest neighbors, all its links could lead into one cluster. HNSW therefore considers candidates from nearest to farthest, and links the new point $x$ to candidate $e$ only if $e$ is closer to $x$ than to every neighbor $r$ already selected:

$$d(x, e) < d(r, e) \quad \text{for every selected } r$$

Otherwise the search can reach $e$ through $r$, and the link is better spent in another direction.

## Where the parameters come from

| Parameter | Typical value | What it controls | Trade-off |
| :--- | :--- | :--- | :--- |
| `M` | 16 (8 to 64) | Links per point in each layer. The bottom layer usually allows twice as many. | Too few can leave regions hard to reach. More links use more memory and slow down indexing. |
| $m_L$ | $1 / \ln(M)$ | How quickly the layers thin out. | Recommended by the HNSW authors. It keeps the overlap between layers small. |
| `ef_construction` | 64 to 200 | How many candidates are considered when adding a point. | Higher values build a better graph more slowly. |
| `ef_search` | 40 to 128 | How many candidates are kept during a search. Must be at least `top_k`. | Higher values find more true neighbors but take longer. Can be changed without rebuilding the index. |

## Further reading

Malkov and Yashunin, [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320) (2016).
