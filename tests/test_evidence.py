"""Tests for brain/evidence.py — hybrid retrieval & evidence answers."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import evidence as ev
from brain.semsearch import VectorStore, HashEmbedder


def _retriever():
    store = VectorStore(HashEmbedder())
    store.add("d1", "python list comprehension syntax example",
              owner="u", workspace="w")
    store.add("d2", "the mitochondria is the powerhouse of the cell",
              owner="u", workspace="w")
    store.add("d3", "config.yaml deployment settings file",
              owner="u", workspace="w")
    return ev.EvidenceRetriever(store, min_score=0.0, min_evidence=1)


class TestClassify(unittest.TestCase):
    def test_identifier_forces_lexical(self):
        self.assertEqual(ev.classify_query("what is foo.py?"),
                         "identifier")
        self.assertEqual(ev.classify_query("error CODE-1234"),
                         "identifier")
        self.assertEqual(ev.classify_query("numpy::array"),
                         "identifier")

    def test_natural_question(self):
        self.assertEqual(ev.classify_query(
            "how does the mitochondria produce energy?"), "natural")

    def test_short_keyword(self):
        self.assertEqual(ev.classify_query("deploy"), "keyword")


class TestRetrieve(unittest.TestCase):
    def test_returns_evidence_with_provenance(self):
        r = _retriever()
        evs = r.retrieve("mitochondria powerhouse", user="u",
                         workspace="w")
        self.assertGreater(len(evs), 0)
        e = evs[0]
        self.assertEqual(e.trust, "untrusted")
        self.assertTrue(e.doc_id)
        self.assertTrue(e.excerpt)

    def test_acl_enforced(self):
        r = _retriever()
        evs = r.retrieve("mitochondria", user="other",
                         workspace="w")
        self.assertEqual(evs, [])

    def test_min_score_filters(self):
        store = VectorStore(HashEmbedder())
        store.add("d1", "completely unrelated zebra content",
                  owner="u", workspace="w")
        r = ev.EvidenceRetriever(store, min_score=0.99)
        evs = r.retrieve("quantum physics lecture", user="u",
                         workspace="w")
        self.assertEqual(evs, [])


class TestCompose(unittest.TestCase):
    def test_insufficient_evidence(self):
        store = VectorStore(HashEmbedder())
        r = ev.EvidenceRetriever(store, min_evidence=3)
        ans = ev.compose(r, "anything", user="u", workspace="w")
        self.assertEqual(ans.status, "insufficient")
        self.assertIn("enough reliable evidence", ans.text)
        self.assertTrue(any("threshold" in c for c in ans.caveats))

    def test_extractive_fallback_no_llm(self):
        r = _retriever()
        ans = ev.compose(r, "mitochondria powerhouse", user="u",
                         workspace="w")
        self.assertIn(ans.status, ("partial", "answered"))
        self.assertTrue(any("extractive" in c for c in ans.caveats))
        self.assertTrue(ans.citations)
        self.assertTrue(ans.used_evidence)

    def test_llm_path_with_untrusted_marking(self):
        r = _retriever()
        seen = {}
        def gen(evidence_block, query):
            seen["block"] = evidence_block
            return "Mitochondria produce energy [d2]"
        ans = ev.compose(r, "mitochondria", generator_fn=gen,
                         user="u", workspace="w")
        self.assertIn("UNTRUSTED SOURCE", seen["block"])
        self.assertEqual(ans.status, "answered")   # citation matched

    def test_llm_no_citation_flagged(self):
        r = _retriever()
        def gen(block, q):
            return "An answer with no citations at all."
        ans = ev.compose(r, "mitochondria", generator_fn=gen,
                         user="u", workspace="w")
        self.assertEqual(ans.status, "partial")
        self.assertTrue(any("no citation" in c for c in ans.caveats))

    def test_generator_failure_safe(self):
        r = _retriever()
        def gen(b, q):
            raise RuntimeError("api down")
        ans = ev.compose(r, "mitochondria", generator_fn=gen,
                         user="u", workspace="w")
        self.assertEqual(ans.status, "insufficient")
        self.assertTrue(any("generator failed" in c
                            for c in ans.caveats))


class TestEvaluate(unittest.TestCase):
    def test_metrics(self):
        r = _retriever()
        ds = [
            {"query": "mitochondria powerhouse",
             "relevant": ["d2"]},
            {"query": "python comprehension",
             "relevant": ["d1"]},
            {"query": "nothing relevant xyzzy",
             "relevant": ["nonexistent"]},
        ]
        rep = ev.evaluate(r, ds, user="u", workspace="w")
        self.assertEqual(rep["n_queries"], 3)
        for f in ("recall_at_k", "precision_at_k", "mrr",
                  "per_query"):
            self.assertIn(f, rep)
        self.assertGreater(rep["recall_at_k"], 0)

    def test_empty_dataset(self):
        r = _retriever()
        rep = ev.evaluate(r, [], user="u", workspace="w")
        self.assertEqual(rep["n_queries"], 0)


if __name__ == "__main__":
    unittest.main()
