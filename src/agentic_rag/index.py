"""Hand-rolled BM25 in-memory index. Pure stdlib."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from agentic_rag.chunker import Chunk

# Simple tokenization: lowercased word characters.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class BM25Index:
    """A minimal BM25 index over `Chunk` objects.

    Uses the Robertson/Sparck-Jones BM25 scoring with parameters k1 and b.
    Idf uses the standard "BM25-plus-half" smoothing to avoid negatives.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        # token -> list of (chunk_idx, term_freq)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        # token -> number of chunks containing it
        self._df: Counter[str] = Counter()
        # Per-chunk length in tokens.
        self._lengths: list[int] = []
        self._avg_len: float = 0.0

    # --- mutation ---

    def add(self, chunk: Chunk) -> None:
        """Add a single chunk to the index."""
        idx = len(self._chunks)
        self._chunks.append(chunk)
        toks = _tokenize(chunk.text)
        self._lengths.append(len(toks))
        tf = Counter(toks)
        for term, freq in tf.items():
            self._postings.setdefault(term, []).append((idx, freq))
            self._df[term] += 1
        # Recompute average length.
        self._avg_len = sum(self._lengths) / max(1, len(self._lengths))

    def add_all(self, chunks: Iterable[Chunk]) -> None:
        for c in chunks:
            self.add(c)

    # --- query ---

    def __len__(self) -> int:
        return len(self._chunks)

    def _idf(self, term: str) -> float:
        n = len(self._chunks)
        df = self._df.get(term, 0)
        # BM25 idf with +0.5 smoothing; floor at a small positive value so that
        # very common terms still contribute a little.
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the top-k (chunk, score) for the query."""
        if not self._chunks:
            return []
        terms = _tokenize(query)
        if not terms:
            return []

        scores: dict[int, float] = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for idx, freq in postings:
                dl = self._lengths[idx] or 1
                norm = 1 - self.b + self.b * (dl / (self._avg_len or 1))
                denom = freq + self.k1 * norm
                score = idf * (freq * (self.k1 + 1)) / denom
                scores[idx] = scores.get(idx, 0.0) + score

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(self._chunks[i], s) for i, s in ranked]
