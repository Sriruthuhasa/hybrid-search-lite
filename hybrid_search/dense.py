"""Dense (vector) retrieval with a pluggable embedder.

The default :class:`HashingEmbedder` needs no model or network: it hashes word
tokens and character n-grams into a fixed-size vector, which already gives some
typo and morphology tolerance. Swap in any real embedding function
(``list[str] -> list[list[float]]``) for semantic search.

>>> e = HashingEmbedder(dim=256)
>>> a, b, c = e(["retrieval augmented generation", "retrieval-augmented generaton", "chocolate cake"])
>>> cosine(a, b) > cosine(a, c)
True
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Sequence

from .text import normalize, tokenize

__all__ = ["Embedder", "HashingEmbedder", "VectorIndex", "cosine"]

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class HashingEmbedder:
    """Signed feature hashing of word tokens + char n-grams, L2-normalised."""

    def __init__(self, dim: int = 512, ngram: tuple[int, int] = (3, 4), word_weight: float = 1.0):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim, self.ngram, self.word_weight = dim, ngram, word_weight

    def _slot(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed_one(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            i, s = self._slot("w:" + tok)
            v[i] += s * self.word_weight
        lo, hi = self.ngram
        for word in normalize(text).split():
            w = f"<{word}>"
            for n in range(lo, hi + 1):
                for j in range(len(w) - n + 1):
                    i, s = self._slot("c:" + w[j : j + n])
                    v[i] += s
        return _unit(v)

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class VectorIndex:
    """Brute-force cosine index. Fine for up to tens of thousands of chunks."""

    def __init__(self, embedder: Embedder | None = None):
        self.embedder: Embedder = embedder or HashingEmbedder()
        self._vecs: dict[str, list[float]] = {}
        self.dim: int | None = None

    def __len__(self) -> int:
        return len(self._vecs)

    def add_many(self, items: Sequence[tuple[str, str]]) -> None:
        """Embed and store ``(doc_id, text)`` pairs in one embedder call."""
        if not items:
            return
        vecs = list(self.embedder([t for _, t in items]))
        if len(vecs) != len(items):
            raise ValueError("embedder returned a different number of vectors")
        for (doc_id, _), v in zip(items, vecs):
            self.add_vector(doc_id, v)

    def add_vector(self, doc_id: str, vector: Sequence[float]) -> None:
        v = _unit([float(x) for x in vector])
        if self.dim is None:
            self.dim = len(v)
        elif len(v) != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {len(v)}")
        self._vecs[doc_id] = v

    def delete(self, doc_id: str) -> bool:
        return self._vecs.pop(doc_id, None) is not None

    def scores(self, query: str, allowed: set[str] | None = None) -> dict[str, float]:
        if not self._vecs:
            return {}
        q = _unit([float(x) for x in self.embedder([query])[0]])
        if len(q) != self.dim:
            raise ValueError(f"query dim {len(q)} != index dim {self.dim}")
        return {
            d: sum(x * y for x, y in zip(q, v))
            for d, v in self._vecs.items()
            if allowed is None or d in allowed
        }

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        s = self.scores(query, allowed)
        return sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
