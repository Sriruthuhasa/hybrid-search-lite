# hybrid-search-lite

**BM25 + vector hybrid retrieval for RAG**, in plain Python (3.10+, no dependencies).
Keyword search finds exact things (error codes, product names, IDs). Vector search
finds meaning and survives typos. Hybrid search runs both and fuses the results, so a
RAG pipeline does not miss either kind of match.

```
query ─┬─► BM25 inverted index (tokenize, light stemming) ──► top-N ─┐
       │                                                            ├─► fuse (RRF or weighted) ─► top-k Hits
       └─► embedder ─► cosine over vectors ─────────────────► top-N ─┘        + metadata filters + explain()
```

## Features

- **Okapi BM25** inverted index (`k1`, `b`, Lucene-style positive IDF) with incremental add / replace / delete.
- **Dense index** with a pluggable embedder: any `list[str] -> list[list[float]]` function
  (OpenAI, Bedrock Titan, sentence-transformers, ...). The default `HashingEmbedder`
  (word + char n-gram feature hashing) works offline and tolerates typos.
- **Fusion**: Reciprocal Rank Fusion (no tuning needed) or weighted sum after min-max / z-score normalisation.
  One knob, `alpha`: `0` = BM25 only, `1` = dense only.
- **Metadata filters**, Mongo style: `{"lang": "en"}`, `{"year": {"$gte": 2025}}`, `$in`, `$nin`, `$ne`, `$exists`,
  `$or`, `$and`, list membership, or any callable. Filters are applied **before** ranking, so `k` results come back.
- **Explainable hits**: `hit.explain()` -> `kb-02: 0.0328 = bm25 #1 (2.252), dense #1 (0.203)`.
- **Persistence**: atomic JSON save/load that stores vectors, so loading does not re-embed.
- **Evaluation**: Recall@k, MRR, nDCG@k and `compare()` to check BM25 vs dense vs hybrid on your own labelled queries.
- **CLI** for JSONL files. 35 unit tests + doctests, CI on Python 3.10 / 3.12 / 3.13.

## Quick start

```python
from hybrid_search import HybridSearch

hs = HybridSearch()                     # or HybridSearch(embedder=my_embed_fn)
hs.add_many([
    {"id": "kb-01", "text": "To rotate an API key, open Settings > API Keys ...", "meta": {"section": "security", "year": 2025}},
    {"id": "kb-02", "text": "Error E1042 means the API key has expired ...",        "meta": {"section": "errors", "year": 2025}},
    {"id": "kb-05", "text": "Webhooks are signed with HMAC-SHA256 ...",             "meta": {"section": "security", "year": 2024}},
])

hs.search("E1042", k=1)[0].id                       # 'kb-02'  (exact code: BM25 wins)
hs.search("webhok signatur", k=1)[0].id             # 'kb-05'  (typos: dense side wins)
hs.search("api key", filters={"section": "security"})
hs.search("api key", method="weighted", alpha=0.3)  # lean towards BM25

for h in hs.search("how do I change my api key", k=3):
    print(h.explain())

hs.save("index.json")
hs = HybridSearch.load("index.json")                # pass the same embedder you indexed with
```

Use a real embedding model:

```python
def embed(texts):                      # any batch embedder works
    return my_client.embed(texts)      # -> list of float vectors

hs = HybridSearch(embedder=embed, candidates=100)
hs.add_many(chunks)                    # one embedder call for the whole batch
```

## CLI

```bash
python -m hybrid_search index examples/docs.jsonl index.json
python -m hybrid_search query index.json "api key expired" -k 3 --filter '{"year": {"$gte": 2025}}'
python -m hybrid_search query index.json "E1042" --json
python -m hybrid_search eval index.json examples/queries.jsonl -k 3
```

## Results on the example set

`python examples/demo.py` (12 help-center docs, 13 labelled queries, 3 of them with typos, default offline embedder):

| retriever        | recall@3 | MRR@3 | nDCG@3 |
|------------------|---------:|------:|-------:|
| bm25             | 0.769    | 0.769 | 0.769  |
| dense (hashing)  | 1.000    | 1.000 | 1.000  |
| hybrid-rrf       | 1.000    | 0.962 | 0.972  |
| hybrid-weighted  | 1.000    | 0.962 | 0.972  |

Honest reading: this toy set is tiny and typo-heavy, so the char n-gram dense side
does best and BM25 misses the typo queries. Hybrid fixes BM25's misses while keeping
exact-match strength. On real corpora the winner depends on your data, which is why
`compare()` exists: run it on your own labelled queries before choosing `alpha`.

## Design notes

- RRF uses `w / (k + rank)` with `k = 60`; `alpha` sets the weights as `2(1-alpha)` and `2*alpha`, so `alpha = 0.5` is plain RRF.
- Each retriever returns `candidates` (default 50) results before fusion.
- The dense index is brute-force cosine. It is fine up to tens of thousands of chunks; for more, put an ANN store behind the same `scores()` interface.
- The stemmer is a small suffix stripper on purpose: predictable and easy to debug.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
