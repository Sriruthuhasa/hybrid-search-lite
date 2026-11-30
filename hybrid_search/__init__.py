"""hybrid-search-lite: dependency-free BM25 + vector hybrid retrieval for RAG."""

from .bm25 import BM25Index
from .dense import HashingEmbedder, VectorIndex, cosine
from .evaluate import compare, evaluate, ndcg_at_k, recall_at_k, reciprocal_rank
from .fusion import min_max, rrf, weighted_sum, z_score
from .hybrid import Hit, HybridSearch, match_filters
from .text import tokenize

__version__ = "0.1.0"
__all__ = [
    "BM25Index", "HashingEmbedder", "VectorIndex", "cosine", "compare", "evaluate",
    "ndcg_at_k", "recall_at_k", "reciprocal_rank", "min_max", "rrf", "weighted_sum",
    "z_score", "Hit", "HybridSearch", "match_filters", "tokenize",
]
