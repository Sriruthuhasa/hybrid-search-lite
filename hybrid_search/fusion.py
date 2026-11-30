"""Ways to merge ranked lists from different retrievers.

>>> rrf([["a", "b", "c"], ["c", "a"]], k=60)[0][0]
'a'
>>> [d for d, _ in weighted_sum([{"a": 10, "b": 0}, {"a": 0.1, "b": 0.9}], [0.5, 0.5])]
['a', 'b']
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

__all__ = ["rrf", "weighted_sum", "min_max", "z_score"]


def rrf(rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: ``sum_i w_i / (k + rank_i)``, rank starts at 1."""
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    out: dict[str, float] = {}
    for w, ranking in zip(weights, rankings):
        for r, doc in enumerate(ranking, 1):
            out[doc] = out.get(doc, 0.0) + w / (k + r)
    return sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))


def min_max(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {d: 1.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def z_score(scores: Mapping[str, float]) -> dict[str, float]:
    """Standardise, then squash with a logistic so values stay in (0, 1)."""
    if not scores:
        return {}
    vals = list(scores.values())
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
    if sd == 0:
        return {d: 0.5 for d in scores}
    return {d: 1 / (1 + math.exp(-(s - mu) / sd)) for d, s in scores.items()}


_NORMS = {"minmax": min_max, "zscore": z_score}


def weighted_sum(
    score_maps: Sequence[Mapping[str, float]],
    weights: Sequence[float],
    norm: str = "minmax",
) -> list[tuple[str, float]]:
    """Normalise each retriever's scores, then take a weighted sum.

    A doc missing from one retriever gets 0 from it.
    """
    if len(score_maps) != len(weights):
        raise ValueError("one weight per score map")
    try:
        f = _NORMS[norm]
    except KeyError:
        raise ValueError(f"norm must be one of {sorted(_NORMS)}") from None
    out: dict[str, float] = {}
    for w, sm in zip(weights, score_maps):
        for d, s in f(sm).items():
            out[d] = out.get(d, 0.0) + w * s
    return sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))
