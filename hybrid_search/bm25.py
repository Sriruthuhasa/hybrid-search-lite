"""Okapi BM25 inverted index with incremental add / delete.

>>> idx = BM25Index()
>>> idx.add("a", "vector database for retrieval")
>>> idx.add("b", "fine tuning a language model")
>>> [hit[0] for hit in idx.search("retrieval database")]
['a']
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable

from .text import tokenize

__all__ = ["BM25Index"]


class BM25Index:
    """Sparse lexical index.

    ``k1`` controls term-frequency saturation, ``b`` controls length
    normalisation. IDF uses the Lucene form ``log(1 + (N - df + 0.5) / (df + 0.5))``
    so it is always positive.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, tokenizer: Callable[[str], list[str]] = tokenize):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("need k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self._postings: dict[str, dict[str, int]] = {}
        self._lengths: dict[str, int] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._lengths)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._lengths

    def add(self, doc_id: str, text: str) -> None:
        """Index ``text`` under ``doc_id`` (replaces an existing doc with that id)."""
        if doc_id in self._lengths:
            self.delete(doc_id)
        tf = Counter(self.tokenizer(text))
        for term, n in tf.items():
            self._postings.setdefault(term, {})[doc_id] = n
        length = sum(tf.values())
        self._lengths[doc_id] = length
        self._total_len += length

    def delete(self, doc_id: str) -> bool:
        length = self._lengths.pop(doc_id, None)
        if length is None:
            return False
        self._total_len -= length
        for term in list(self._postings):
            plist = self._postings[term]
            if plist.pop(doc_id, None) is not None and not plist:
                del self._postings[term]
        return True

    def idf(self, term: str) -> float:
        n = len(self._lengths)
        df = len(self._postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str, allowed: set[str] | None = None) -> dict[str, float]:
        """BM25 score for every doc that shares at least one query term."""
        if not self._lengths:
            return {}
        avgdl = self._total_len / len(self._lengths) or 1.0
        out: dict[str, float] = {}
        for term, qtf in Counter(self.tokenizer(query)).items():
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for doc_id, tf in plist.items():
                if allowed is not None and doc_id not in allowed:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self._lengths[doc_id] / avgdl)
                out[doc_id] = out.get(doc_id, 0.0) + qtf * idf * tf * (self.k1 + 1) / norm
        return out

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        s = self.scores(query, allowed)
        return sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
