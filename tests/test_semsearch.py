"""Tests for brain/semsearch.py — semantic search & embedding eval."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import semsearch as ss


def _store():
    s = ss.VectorStore()
    s.add("d1", "python list comprehension tutorial",
          owner="u1", workspace="w1", tags=["code"])
    s.add("d2", "how to bake sourdough bread",
          owner="u1", workspace="w1", tags=["food"])
    s.add("d3", "javascript async await explained",
          owner="u1", workspace="w1", tags=["code"])
    s.add("d4", "secret doc", owner="u2", workspace="w1")
    return s


class TestEmbedder(unittest.TestCase):
    def test_deterministic(self):
        e = ss.HashEmbedder()
        a = e.embed(["hello world"])[0]
        b = e.embed(["hello world"])[0]
        self.assertEqual(a, b)

    def test_similar_texts_closer(self):
        e = ss.HashEmbedder()
        v1 = e.embed(["python coding tutorial"])[0]
        v2 = e.embed(["python programming guide"])[0]
        v3 = e.embed(["bread baking recipe"])[0]
        self.assertGreater(ss._cosine(v1, v2), ss._cosine(v1, v3))

    def test_l2_normalized(self):
        e = ss.HashEmbedder()
        v = e.embed(["test"])[0]
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=5)

    def test_compat_key_versioned(self):
        e = ss.HashEmbedder()
        self.assertIn("1.0", e.compat_key())


class TestStoreAndACL(unittest.TestCase):
    def test_add_and_search(self):
        s = _store()
        r = s.search("python tutorial", owner="u1", workspace="w1")
        self.assertTrue(r)
        self.assertEqual(r[0]["id"], "d1")

    def test_acl_blocks_other_owner(self):
        s = _store()
        r = s.search("secret", owner="u1", workspace="w1")
        self.assertFalse(any(x["id"] == "d4" for x in r))
        r2 = s.search("secret", owner="u2", workspace="w1")
        self.assertTrue(any(x["id"] == "d4" for x in r2))

    def test_workspace_boundary(self):
        s = _store()
        s.add("d5", "other ws doc", owner="u1", workspace="w2")
        r = s.search("doc", owner="u1", workspace="w1")
        self.assertFalse(any(x["id"] == "d5" for x in r))

    def test_tag_filter(self):
        s = _store()
        r = s.search("code", owner="u1", workspace="w1",
                     tag_filter=["code"])
        self.assertTrue(all("code" in x["tags"] for x in r))

    def test_provenance_in_results(self):
        s = _store()
        r = s.search("python", owner="u1", workspace="w1")
        self.assertIn("strategy", r[0])
        self.assertIn("snippet", r[0])
        self.assertIn("similarity", r[0]["note"])


class TestStrategies(unittest.TestCase):
    def test_strategies_return_results(self):
        s = _store()
        for strat in ("lexical", "semantic", "hybrid"):
            r = s.search("python list tutorial", strategy=strat,
                         owner="u1", workspace="w1")
            self.assertTrue(r, strat)
            self.assertEqual(r[0]["strategy"], strat)

    def test_hybrid_default(self):
        s = _store()
        r = s.search("python", strategy="hybrid", alpha=0.5,
                     owner="u1", workspace="w1")
        self.assertTrue(r)
        self.assertEqual(r[0]["strategy"], "hybrid")

    def test_unknown_strategy_rejected(self):
        s = _store()
        with self.assertRaises(ss.SearchError):
            s.search("x", strategy="magic", owner="u1",
                     workspace="w1")

    def test_rerank_fn(self):
        s = _store()
        r = s.search("python", owner="u1", workspace="w1",
                     rerank_fn=lambda q, d: 1.0 if "python" in
                     d.text else 0.0)
        self.assertIn("rerank_score", r[0])


class TestVersioning(unittest.TestCase):
    def test_stale_detection(self):
        s = _store()
        # simulate embedder upgrade → old vectors stale
        class NewEmbed(ss.HashEmbedder):
            version = "2.0"
        s.embedder = NewEmbed()
        rep = s.check_compat()
        self.assertGreater(rep["n_stale"], 0)

    def test_reembed_fixes(self):
        s = _store()
        class NewEmbed(ss.HashEmbedder):
            version = "2.0"
        s.embedder = NewEmbed()
        s.reembed()
        self.assertEqual(s.check_compat()["n_stale"], 0)


class TestEvaluation(unittest.TestCase):
    def test_eval_metrics(self):
        s = _store()
        ds = [
            {"query": "python tutorial", "relevant": ["d1"]},
            {"query": "bread recipe", "relevant": ["d2"]},
            {"query": "javascript async", "relevant": ["d3"]},
        ]
        r = ss.evaluate(s, ds, strategy="hybrid", k=3)
        for m in ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k",
                  "latency_ms_mean"):
            self.assertIn(m, r)
        self.assertGreaterEqual(r["recall_at_k"], 0.0)
        self.assertLessEqual(r["recall_at_k"], 1.0)

    def test_eval_empty(self):
        s = _store()
        r = ss.evaluate(s, [], strategy="hybrid")
        self.assertEqual(r["n_queries"], 0)


if __name__ == "__main__":
    unittest.main()
