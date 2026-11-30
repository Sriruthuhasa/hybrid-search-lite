"""CLI.

  python -m hybrid_search index docs.jsonl index.json
  python -m hybrid_search query index.json "how do I rotate an API key" -k 3 --filter '{"lang": "en"}'
  python -m hybrid_search eval index.json queries.jsonl -k 5
"""

from __future__ import annotations

import argparse
import json
import sys

from .evaluate import compare
from .hybrid import HybridSearch


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hybrid_search", description="BM25 + vector hybrid search")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="build an index from JSONL ({id, text, meta?})")
    pi.add_argument("docs"); pi.add_argument("out")

    pq = sub.add_parser("query", help="search an index")
    pq.add_argument("index"); pq.add_argument("query")
    pq.add_argument("-k", type=int, default=5)
    pq.add_argument("--method", choices=["rrf", "weighted"])
    pq.add_argument("--alpha", type=float)
    pq.add_argument("--filter", help="JSON metadata filter")
    pq.add_argument("--json", action="store_true", help="print JSON lines")

    pe = sub.add_parser("eval", help="compare bm25/dense/hybrid on JSONL ({query, relevant})")
    pe.add_argument("index"); pe.add_argument("queries"); pe.add_argument("-k", type=int, default=5)

    a = p.parse_args(argv)
    try:
        if a.cmd == "index":
            hs = HybridSearch()
            n = hs.add_many(_jsonl(a.docs))
            hs.save(a.out)
            print(f"indexed {n} docs -> {a.out}")
        elif a.cmd == "query":
            hs = HybridSearch.load(a.index)
            filters = json.loads(a.filter) if a.filter else None
            for h in hs.search(a.query, k=a.k, filters=filters, method=a.method, alpha=a.alpha):
                if a.json:
                    print(json.dumps({"id": h.id, "score": round(h.score, 6), "text": h.text, "meta": h.meta}, ensure_ascii=False))
                else:
                    print(f"{h.explain()}\n    {h.text[:120]}")
        else:
            hs = HybridSearch.load(a.index)
            for name, m in compare(hs, _jsonl(a.queries), a.k).items():
                print(f"{name:16s} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
