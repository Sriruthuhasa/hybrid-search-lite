"""HybridSearch: BM25 + vectors + fusion + metadata filters + persistence.

>>> hs = HybridSearch()
>>> n = hs.add_many([
...     {"id": "1", "text": "Reset your password from the account settings page", "meta": {"lang": "en"}},
...     {"id": "2", "text": "Error E1042 means the API key has expired", "meta": {"lang": "en"}},
...     {"id": "3", "text": "Contraseña: restablecer desde ajustes", "meta": {"lang": "es"}},
... ])
>>> hs.search("E1042", k=1)[0].id
'2'
>>> [h.id for h in hs.search("passwrd reset", k=1, filters={"lang": "en"})]
['1']
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .bm25 import BM25Index
from .dense import Embedder, HashingEmbedder, VectorIndex
from .fusion import rrf, weighted_sum

__all__ = ["Hit", "HybridSearch", "match_filters"]

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "$eq": lambda v, x: v == x,
    "$ne": lambda v, x: v != x,
    "$gt": lambda v, x: v is not None and v > x,
    "$gte": lambda v, x: v is not None and v >= x,
    "$lt": lambda v, x: v is not None and v < x,
    "$lte": lambda v, x: v is not None and v <= x,
    "$in": lambda v, x: (any(i in x for i in v) if isinstance(v, list) else v in x),
    "$nin": lambda v, x: not (any(i in x for i in v) if isinstance(v, list) else v in x),
    "$exists": lambda v, x: (v is not None) == bool(x),
}


def match_filters(meta: Mapping[str, Any], filters: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None) -> bool:
    """Mongo-style metadata filter.

    ``{"lang": "en"}`` equality (or membership if the stored value is a list),
    ``{"year": {"$gte": 2024}}`` operators, ``{"$or": [{...}, {...}]}``,
    or any callable ``meta -> bool``.

    >>> match_filters({"tags": ["rag", "llm"], "year": 2025}, {"tags": "rag", "year": {"$gte": 2024}})
    True
    >>> match_filters({"year": 2023}, {"$or": [{"year": 2025}, {"year": {"$lt": 2024}}]})
    True
    """
    if filters is None:
        return True
    if callable(filters):
        return bool(filters(meta))
    for key, cond in filters.items():
        if key == "$or":
            if not any(match_filters(meta, c) for c in cond):
                return False
            continue
        if key == "$and":
            if not all(match_filters(meta, c) for c in cond):
                return False
            continue
        v = meta.get(key)
        if isinstance(cond, Mapping) and cond and all(k.startswith("$") for k in cond):
            for op, x in cond.items():
                if op not in _OPS:
                    raise ValueError(f"unknown filter operator {op!r}")
                try:
                    if not _OPS[op](v, x):
                        return False
                except TypeError:
                    return False
        elif isinstance(v, list) and not isinstance(cond, list):
            if cond not in v:
                return False
        elif v != cond:
            return False
    return True


@dataclass
class Hit:
    id: str
    score: float
    text: str
    meta: dict[str, Any] = field(default_factory=dict)
    sparse_rank: int | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    dense_score: float | None = None

    def explain(self) -> str:
        def part(name, rank, score):
            return f"{name} #{rank} ({score:.3f})" if rank else f"{name} -"
        return f"{self.id}: {self.score:.4f} = " + ", ".join(
            [part("bm25", self.sparse_rank, self.sparse_score or 0), part("dense", self.dense_rank, self.dense_score or 0)]
        )


class HybridSearch:
    """Hybrid lexical + vector retriever.

    ``method="rrf"`` (default) fuses ranks and needs no tuning.
    ``method="weighted"`` normalises scores and mixes them with ``alpha``
    (1.0 = only dense, 0.0 = only BM25).
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        method: str = "rrf",
        alpha: float = 0.5,
        rrf_k: int = 60,
        candidates: int = 50,
    ):
        if method not in ("rrf", "weighted"):
            raise ValueError("method must be 'rrf' or 'weighted'")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        self.sparse = BM25Index(k1=k1, b=b)
        self.dense = VectorIndex(embedder or HashingEmbedder())
        self.method, self.alpha, self.rrf_k, self.candidates = method, alpha, rrf_k, candidates
        self.docs: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.docs)

    # ---- indexing -------------------------------------------------------
    def add(self, doc_id: str, text: str, meta: Mapping[str, Any] | None = None, vector=None) -> None:
        self.add_many([{"id": doc_id, "text": text, "meta": dict(meta or {}), **({"vector": vector} if vector is not None else {})}])

    def add_many(self, docs: Iterable[Mapping[str, Any]]) -> int:
        """Add ``{"id", "text", "meta"?, "vector"?}`` dicts. Embeds in one batch."""
        docs = list(docs)
        to_embed = []
        for d in docs:
            if "id" not in d or "text" not in d:
                raise ValueError("each doc needs 'id' and 'text'")
            doc_id, text = str(d["id"]), str(d["text"])
            self.docs[doc_id] = {"text": text, "meta": dict(d.get("meta") or {})}
            self.sparse.add(doc_id, text)
            if d.get("vector") is not None:
                self.dense.add_vector(doc_id, d["vector"])
            else:
                to_embed.append((doc_id, text))
        self.dense.add_many(to_embed)
        return len(docs)

    def delete(self, doc_id: str) -> bool:
        if self.docs.pop(doc_id, None) is None:
            return False
        self.sparse.delete(doc_id)
        self.dense.delete(doc_id)
        return True

    # ---- search ---------------------------------------------------------
    def search(self, query: str, k: int = 5, filters=None, *, method: str | None = None, alpha: float | None = None) -> list[Hit]:
        method = method or self.method
        alpha = self.alpha if alpha is None else alpha
        if method not in ("rrf", "weighted"):
            raise ValueError("method must be 'rrf' or 'weighted'")
        allowed = None
        if filters is not None:
            allowed = {d for d, doc in self.docs.items() if match_filters(doc["meta"], filters)}
            if not allowed:
                return []

        n = max(k, self.candidates)
        sparse = self.sparse.search(query, n, allowed) if alpha < 1 else []
        dense = self.dense.search(query, n, allowed) if alpha > 0 else []
        s_rank = {d: (i, s) for i, (d, s) in enumerate(sparse, 1)}
        d_rank = {d: (i, s) for i, (d, s) in enumerate(dense, 1)}

        if method == "rrf":
            lists, weights = [], []
            if sparse:
                lists.append([d for d, _ in sparse]); weights.append(2 * (1 - alpha))
            if dense:
                lists.append([d for d, _ in dense]); weights.append(2 * alpha)
            fused = rrf(lists, k=self.rrf_k, weights=weights)
        else:
            fused = weighted_sum([dict(sparse), dict(dense)], [1 - alpha, alpha])

        hits = []
        for doc_id, score in fused[:k]:
            doc = self.docs[doc_id]
            sr, ss = s_rank.get(doc_id, (None, None))
            dr, ds = d_rank.get(doc_id, (None, None))
            hits.append(Hit(doc_id, score, doc["text"], dict(doc["meta"]), sr, dr, ss, ds))
        return hits

    # ---- persistence ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "hybrid-search-lite/1",
            "config": {
                "k1": self.sparse.k1, "b": self.sparse.b, "method": self.method,
                "alpha": self.alpha, "rrf_k": self.rrf_k, "candidates": self.candidates,
            },
            "docs": [
                {"id": d, "text": doc["text"], "meta": doc["meta"], "vector": self.dense._vecs.get(d)}
                for d, doc in self.docs.items()
            ],
        }

    def save(self, path: str | os.PathLike) -> None:
        """Write JSON atomically (texts, metadata and vectors, so load skips re-embedding)."""
        tmp = f"{os.fspath(path)}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | os.PathLike, embedder: Embedder | None = None) -> "HybridSearch":
        """Load an index. Pass the SAME embedder that built it (queries must match the stored vectors)."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != "hybrid-search-lite/1":
            raise ValueError("not a hybrid-search-lite index file")
        hs = cls(embedder, **data["config"])
        hs.add_many(data["docs"])
        return hs
