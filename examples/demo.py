"""Offline demo: index a small help-center, run a few queries, compare retrievers."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from hybrid_search import HybridSearch, compare  # noqa: E402


def jsonl(name):
    return [json.loads(l) for l in (HERE / name).read_text(encoding="utf-8").splitlines() if l.strip()]


hs = HybridSearch()
hs.add_many(jsonl("docs.jsonl"))

for q, filters in [
    ("E1042", None),
    ("webhok signatur", None),
    ("how do I change my api key", {"year": {"$gte": 2025}}),
]:
    print(f"\nQ: {q}" + (f"   filters={filters}" if filters else ""))
    for h in hs.search(q, k=3, filters=filters):
        print("  ", h.explain())

print("\nOn examples/queries.jsonl (k=3):")
for name, m in compare(hs, jsonl("queries.jsonl"), k=3).items():
    print(f"  {name:16s} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
