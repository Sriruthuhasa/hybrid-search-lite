"""Compare BM25-only, dense-only and hybrid on labelled queries.

>>> recall_at_k(["a", "b", "c"], {"c", "z"}, 2)
0.0
>>> reciprocal_rank(["a", "b", "c"], {"c"})
0.3333333333333333
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

__all__ = ["recall_at_k", "reciprocal_rank", "ndcg_at_k", "evaluate", "compare"]


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else 0.0


def evaluate(search, queries: Iterable[Mapping], k: int = 5, **search_kwargs) -> dict[str, float]:
    """``queries``: dicts with ``query`` and ``relevant`` (list of ids), optional ``filters``."""
    qs = list(queries)
    if not qs:
        raise ValueError("no queries")
    tot = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    for q in qs:
        rel = set(q["relevant"])
        ranked = [h.id for h in search.search(q["query"], k=k, filters=q.get("filters"), **search_kwargs)]
        tot["recall"] += recall_at_k(ranked, rel, k)
        tot["mrr"] += reciprocal_rank(ranked, rel)
        tot["ndcg"] += ndcg_at_k(ranked, rel, k)
    return {f"{m}@{k}": round(v / len(qs), 4) for m, v in tot.items()}


def compare(search, queries: Iterable[Mapping], k: int = 5) -> dict[str, dict[str, float]]:
    """Scores for bm25 / dense / hybrid-rrf / hybrid-weighted on the same queries."""
    qs = list(queries)
    return {
        "bm25": evaluate(search, qs, k, alpha=0.0),
        "dense": evaluate(search, qs, k, alpha=1.0),
        "hybrid-rrf": evaluate(search, qs, k, method="rrf", alpha=0.5),
        "hybrid-weighted": evaluate(search, qs, k, method="weighted", alpha=0.5),
    }
