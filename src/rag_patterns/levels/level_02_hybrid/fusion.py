"""Reciprocal Rank Fusion (RRF) for combining multiple ranked retrieval lists."""

from __future__ import annotations

from collections import defaultdict

from rag_patterns.core.schemas import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Combine N ranked lists by summing `weight / (k + rank)` per unique `chunk_id`.

    Parameters
    ----------
    ranked_lists:
        Ordered lists of `RetrievedChunk` from different retrievers (e.g. Dense + BM25)
        or different query variants (Level 03 Multi-Query).
    k:
        Rank-smoothing constant (empirical plateau in [40, 100]; Cormack et al. 2009 default: 60).
    weights:
        Optional per-list multipliers. Defaults to equal weights (1.0 for every list).
        Only the relative ratio between weights affects the final ordering.
    top_k:
        Maximum number of fused chunks to return.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if top_k <= 0 or not ranked_lists:
        return []

    if weights is None:
        resolved_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match ranked_lists ({len(ranked_lists)})"
            )
        if any(w < 0.0 for w in weights):
            raise ValueError("weights must be non-negative")
        resolved_weights = weights

    fused_scores: dict[str, float] = defaultdict(float)
    chunk_by_id: dict[str, Chunk] = {}

    for weight, results in zip(resolved_weights, ranked_lists, strict=True):
        if weight == 0.0:
            continue
        # Deduplicate within a single list so a chunk cannot be counted twice from one retriever
        seen_in_list: set[str] = set()
        for rank_pos, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            chunk_by_id[cid] = item.chunk
            fused_scores[cid] += weight / (k + rank_pos)

    ordered = sorted(
        fused_scores.items(),
        key=lambda pair: (-pair[1], pair[0]),
    )[:top_k]

    return [
        RetrievedChunk(
            chunk=chunk_by_id[cid],
            score=float(score),
            rank=rank,
        )
        for rank, (cid, score) in enumerate(ordered, start=1)
    ]
