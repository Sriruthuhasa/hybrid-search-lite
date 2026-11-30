import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from hybrid_search import (
    BM25Index, HashingEmbedder, HybridSearch, VectorIndex, compare, cosine, evaluate,
    match_filters, min_max, ndcg_at_k, recall_at_k, reciprocal_rank, rrf, tokenize,
    weighted_sum, z_score,
)
from hybrid_search.__main__ import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load_jsonl(name):
    with open(EXAMPLES / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TestText(unittest.TestCase):
    def test_tokenize_keeps_technical_tokens(self):
        self.assertEqual(tokenize("Use GPT-4o with node.js v1.2"), ["use", "gpt-4o", "node.js", "v1.2"])

    def test_accents_and_case(self):
        self.assertEqual(tokenize("CAFÉ Résumé"), ["cafe", "resume"])

    def test_stem_variants_match(self):
        self.assertEqual(tokenize("calls calling called"), ["call"] * 3)
        self.assertEqual(tokenize("indexes indexing indexed"), ["index"] * 3)


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.idx = BM25Index()
        self.idx.add("a", "the cat sat on the mat")
        self.idx.add("b", "dogs and cats living together")
        self.idx.add("c", "stock market report")

    def test_rare_term_has_higher_idf(self):
        self.idx.add("d", "cat cat cat")
        self.assertGreater(self.idx.idf("market"), self.idx.idf("cat"))
        self.assertGreater(self.idx.idf("cat"), 0)

    def test_search_and_no_match(self):
        self.assertEqual(self.idx.search("market")[0][0], "c")
        self.assertEqual(self.idx.search("zebra"), [])

    def test_tf_saturation(self):
        idx = BM25Index(k1=1.2, b=0.0)
        idx.add("one", "rag")
        idx.add("many", "rag " * 50)
        idx.add("other", "nothing here")
        s = idx.scores("rag")
        self.assertGreater(s["many"], s["one"])
        self.assertLess(s["many"], s["one"] * (1.2 + 1))  # bounded by k1 + 1

    def test_replace_and_delete_keep_stats_consistent(self):
        self.idx.add("a", "completely new text")
        self.assertEqual(self.idx.search("mat"), [])
        self.assertTrue(self.idx.delete("a"))
        self.assertFalse(self.idx.delete("a"))
        self.assertNotIn("a", self.idx)
        self.assertEqual(len(self.idx), 2)
        self.assertNotIn("completely", self.idx._postings)
        self.assertEqual(self.idx._total_len, sum(self.idx._lengths.values()))

    def test_allowed_restricts_results(self):
        self.assertEqual([d for d, _ in self.idx.search("cat", allowed={"b"})], ["b"])

    def test_bad_params(self):
        with self.assertRaises(ValueError):
            BM25Index(b=2)


class TestDense(unittest.TestCase):
    def test_embedder_is_deterministic_and_unit(self):
        e = HashingEmbedder(dim=64)
        v1, v2 = e(["hello world"])[0], e(["hello world"])[0]
        self.assertEqual(v1, v2)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v1)), 1.0, places=9)

    def test_typo_tolerance(self):
        e = HashingEmbedder()
        a, b, c = e(["password reset", "pasword resett", "quarterly revenue"])
        self.assertGreater(cosine(a, b), 0.5)
        self.assertGreater(cosine(a, b), cosine(a, c))

    def test_dimension_checks(self):
        idx = VectorIndex(lambda texts: [[1.0, 0.0] for _ in texts])
        idx.add_many([("x", "a")])
        with self.assertRaises(ValueError):
            idx.add_vector("y", [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            cosine([1], [1, 2])

    def test_embedder_count_mismatch(self):
        idx = VectorIndex(lambda texts: [[1.0]])
        with self.assertRaises(ValueError):
            idx.add_many([("a", "x"), ("b", "y")])

    def test_zero_vector_is_safe(self):
        self.assertEqual(cosine([0, 0], [1, 0]), 0.0)


class TestFusion(unittest.TestCase):
    def test_rrf_math(self):
        fused = dict(rrf([["a", "b"], ["b", "c"]], k=60))
        self.assertAlmostEqual(fused["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(fused["c"], 1 / 62)
        self.assertEqual(rrf([["a", "b"], ["b", "a"]], k=60)[0][0], "a")  # tie -> id order

    def test_rrf_weights(self):
        self.assertEqual(rrf([["a"], ["b"]], weights=[1, 3])[0][0], "b")
        with self.assertRaises(ValueError):
            rrf([["a"]], weights=[1, 2])

    def test_normalisers(self):
        self.assertEqual(min_max({"a": 2, "b": 4, "c": 3}), {"a": 0.0, "b": 1.0, "c": 0.5})
        self.assertEqual(min_max({"a": 5, "b": 5}), {"a": 1.0, "b": 1.0})
        z = z_score({"a": 1, "b": 2, "c": 3})
        self.assertAlmostEqual(z["b"], 0.5)
        self.assertTrue(all(0 < v < 1 for v in z.values()))
        self.assertEqual(min_max({}), {})

    def test_weighted_sum_missing_doc_gets_zero(self):
        out = dict(weighted_sum([{"a": 1, "b": 0}, {"c": 1, "b": 0}], [0.5, 0.5]))
        self.assertEqual(out, {"a": 0.5, "c": 0.5, "b": 0.0})
        with self.assertRaises(ValueError):
            weighted_sum([{}], [1], norm="nope")


class TestFilters(unittest.TestCase):
    META = {"lang": "en", "year": 2025, "tags": ["rag", "llm"], "tier": None}

    def test_basic(self):
        self.assertTrue(match_filters(self.META, {"lang": "en"}))
        self.assertFalse(match_filters(self.META, {"lang": "es"}))
        self.assertTrue(match_filters(self.META, {"tags": "rag"}))
        self.assertTrue(match_filters(self.META, None))

    def test_operators(self):
        self.assertTrue(match_filters(self.META, {"year": {"$gte": 2025, "$lt": 2026}}))
        self.assertFalse(match_filters(self.META, {"year": {"$gt": 2025}}))
        self.assertTrue(match_filters(self.META, {"tags": {"$in": ["llm", "x"]}}))
        self.assertTrue(match_filters(self.META, {"lang": {"$nin": ["fr"]}}))
        self.assertTrue(match_filters(self.META, {"tier": {"$exists": False}}))
        self.assertFalse(match_filters(self.META, {"missing": {"$gt": 1}}))
        self.assertFalse(match_filters(self.META, {"lang": {"$gt": 3}}))  # type mismatch -> no match

    def test_logic_and_callable(self):
        self.assertTrue(match_filters(self.META, {"$or": [{"lang": "fr"}, {"year": 2025}]}))
        self.assertFalse(match_filters(self.META, {"$and": [{"lang": "en"}, {"year": 2020}]}))
        self.assertTrue(match_filters(self.META, lambda m: "llm" in m["tags"]))

    def test_unknown_operator(self):
        with self.assertRaises(ValueError):
            match_filters(self.META, {"year": {"$regex": "2"}})


class TestHybrid(unittest.TestCase):
    def setUp(self):
        self.hs = HybridSearch()
        self.hs.add_many(load_jsonl("docs.jsonl"))

    def test_exact_code_and_typo_queries(self):
        self.assertEqual(self.hs.search("E1042", k=1)[0].id, "kb-02")
        self.assertEqual(self.hs.search("webhok signatur", k=1)[0].id, "kb-05")

    def test_alpha_extremes_use_one_retriever(self):
        h = self.hs.search("rotate api key", k=3, alpha=0.0)
        self.assertTrue(all(x.dense_rank is None for x in h))
        h = self.hs.search("rotate api key", k=3, alpha=1.0)
        self.assertTrue(all(x.sparse_rank is None for x in h))

    def test_filters(self):
        hits = self.hs.search("api key", k=10, filters={"section": "security"})
        self.assertTrue(hits)
        self.assertTrue(all(h.meta["section"] == "security" for h in hits))
        self.assertEqual(self.hs.search("api key", filters={"section": "nope"}), [])

    def test_weighted_method_and_explain(self):
        hits = self.hs.search("too many requests 429", k=2, method="weighted")
        self.assertEqual({h.id for h in hits}, {"kb-03", "kb-10"})
        self.assertIn("bm25 #", hits[0].explain())
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_delete_and_replace(self):
        self.assertTrue(self.hs.delete("kb-02"))
        self.assertNotIn("kb-02", [h.id for h in self.hs.search("E1042", k=5)])
        self.hs.add("kb-02", "brand new content about E9999")
        self.assertEqual(self.hs.search("E9999", k=1)[0].id, "kb-02")
        self.assertEqual(len(self.hs), 12)

    def test_custom_embedder_and_precomputed_vectors(self):
        calls = []

        def emb(texts):
            calls.append(len(texts))
            return [[float("cat" in t), float("dog" in t), 0.1] for t in texts]

        hs = HybridSearch(emb)
        hs.add_many([{"id": "1", "text": "a cat"}, {"id": "2", "text": "a dog"},
                     {"id": "3", "text": "pre", "vector": [0, 0, 1]}])
        self.assertEqual(calls, [2])  # one batch, precomputed vector not re-embedded
        self.assertEqual(hs.search("cat", k=1, alpha=1.0)[0].id, "1")

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "idx.json")
            self.hs.save(p)
            hs2 = HybridSearch.load(p)
            q = "how do I change my api key"
            self.assertEqual([h.id for h in self.hs.search(q)], [h.id for h in hs2.search(q)])
            with open(p, "w") as f:
                json.dump({"format": "other"}, f)
            with self.assertRaises(ValueError):
                HybridSearch.load(p)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.hs.add_many([{"text": "no id"}])
        with self.assertRaises(ValueError):
            HybridSearch(alpha=2)
        with self.assertRaises(ValueError):
            self.hs.search("x", method="max")

    def test_empty_index(self):
        self.assertEqual(HybridSearch().search("anything"), [])


class TestEvaluate(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(recall_at_k(["a", "b"], {"b", "c"}, 2), 0.5)
        self.assertEqual(reciprocal_rank(["x"], {"a"}), 0.0)
        self.assertAlmostEqual(ndcg_at_k(["a", "x", "b"], {"a", "b"}, 3), (1 + 0.5) / (1 + 1 / math.log2(3)))
        self.assertEqual(ndcg_at_k(["a"], set(), 3), 0.0)

    def test_compare_on_example_set(self):
        hs = HybridSearch()
        hs.add_many(load_jsonl("docs.jsonl"))
        res = compare(hs, load_jsonl("queries.jsonl"), k=3)
        self.assertEqual(set(res), {"bm25", "dense", "hybrid-rrf", "hybrid-weighted"})
        self.assertGreater(res["hybrid-rrf"]["recall@3"], res["bm25"]["recall@3"])
        with self.assertRaises(ValueError):
            evaluate(hs, [], 3)


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(list(args))
        return code, buf.getvalue()

    def test_index_query_eval(self):
        with tempfile.TemporaryDirectory() as d:
            idx = os.path.join(d, "idx.json")
            code, out = self.run_cli("index", str(EXAMPLES / "docs.jsonl"), idx)
            self.assertEqual(code, 0)
            self.assertIn("indexed 12", out)
            code, out = self.run_cli("query", idx, "E1042", "-k", "1", "--json", "--filter", '{"year": {"$gte": 2025}}')
            self.assertEqual(json.loads(out)["id"], "kb-02")
            code, out = self.run_cli("eval", idx, str(EXAMPLES / "queries.jsonl"), "-k", "3")
            self.assertIn("hybrid-rrf", out)

    def test_missing_file(self):
        self.assertEqual(main(["query", "/nonexistent/idx.json", "x"]), 1)


if __name__ == "__main__":
    unittest.main()
