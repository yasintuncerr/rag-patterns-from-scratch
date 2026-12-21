"""From-scratch Okapi BM25 sparse index using an inverted posting list."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from rag_patterns.core.schemas import Chunk, RetrievedChunk

# Keeps snake_case code identifiers (e.g. `convert_underscores`, `use_cache`, `ge`) intact
# while splitting on whitespace and punctuation (e.g. `X-Process-Time` -> `x`, `process`, `time`).
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric + underscore tokenizer suitable for technical docs."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


class BM25Index:
    """Okapi BM25 sparse retriever built from scratch with an inverted index.

    Parameters
    ----------
    k1:
        Term-frequency saturation parameter (typical empirical range: 1.2 - 2.0).
        k1 = 0 disables frequency scaling (binary presence); larger k1 delays saturation.
    b:
        Document length normalization weight in [0.0, 1.0] (typical default: 0.75).
        b = 0 ignores length; b = 1 applies full proportional length penalty.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be >= 0.0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0.0, 1.0]")
        self.k1 = k1
        self.b = b

        self._chunks: list[Chunk] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        # Inverted index: term -> list of (chunk_index, term_frequency_in_chunk)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}

    def build(self, chunks: list[Chunk]) -> None:
        """Index all chunks into inverted posting lists and precompute IDF scores."""
        self.clear()
        if not chunks:
            return

        self._chunks = list(chunks)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_lens: list[int] = []

        for idx, chunk in enumerate(self._chunks):
            tokens = tokenize(chunk.text)
            doc_lens.append(len(tokens))
            term_counts = Counter(tokens)
            for term, freq in term_counts.items():
                postings[term].append((idx, freq))

        n_docs = len(self._chunks)
        self._doc_lens = doc_lens
        self._avgdl = sum(doc_lens) / n_docs if n_docs > 0 else 0.0
        self._postings = dict(postings)

        # Robertson-Sparck Jones IDF with +1 floor so very frequent terms stay >= 0
        self._idf = {
            term: math.log(((n_docs - len(plist) + 0.5) / (len(plist) + 0.5)) + 1.0)
            for term, plist in self._postings.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Score matching chunks via inverted posting lists and return Top-K results."""
        if not self._chunks or top_k <= 0 or self._avgdl == 0.0:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in query_terms:
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term]
            for doc_idx, freq in plist:
                length_norm = 1.0 - self.b + self.b * (self._doc_lens[doc_idx] / self._avgdl)
                denom = freq + self.k1 * length_norm
                tf_component = (freq * (self.k1 + 1.0)) / denom if denom > 0.0 else 0.0
                scores[doc_idx] += idf * tf_component

        if not scores:
            return []

        ranked = sorted(
            scores.items(),
            key=lambda pair: (-pair[1], self._chunks[pair[0]].chunk_id),
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=self._chunks[doc_idx],
                score=float(score),
                rank=rank,
            )
            for rank, (doc_idx, score) in enumerate(ranked, start=1)
        ]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []
        self._doc_lens = []
        self._avgdl = 0.0
        self._postings = {}
        self._idf = {}
