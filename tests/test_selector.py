"""Tests for brain/selector.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import selector as sel


class TestSelect(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = sel._CFG
        sel._CFG = Path(self.dir.name) / "selector.json"

    def tearDown(self):
        sel._CFG = self._old
        self.dir.cleanup()

    def test_math_gets_deterministic_not_llm(self):
        r = sel.select(text="what is 12*12?")
        self.assertEqual(r["kind"], "deterministic")
        self.assertIn(r["selected"], ("math_solver", "router_meta",
                                      "instant_facts"))
        self.assertIn(r["route"], ("math", "meta", "instant"))

    def test_poem_gets_llm_kind(self):
        r = sel.select(text="write me a poem about the ocean")
        self.assertIn(r["kind"], ("llm_local", "llm_cloud"))
        self.assertEqual(r["route"], "llm")

    def test_local_first_prefers_local_llm(self):
        r = sel.select(text="tell me a story", policy="local_first")
        # local llm should outrank cloud under local_first privacy mult
        kinds = [c["kind"] for c in r["candidates"]]
        self.assertEqual(r["kind"], "llm_local")

    def test_user_override_wins(self):
        r = sel.select(text="what is 2+2?", user_override="cloud_provider")
        self.assertEqual(r["selected"], "cloud_provider")
        self.assertEqual(r["reason"], "user override")
        self.assertEqual(r["score"], 1.0)

    def test_persisted_override_wins(self):
        sel.save({"user_override": "wiki_answer"})
        r = sel.select(text="anything")
        self.assertEqual(r["selected"], "wiki_answer")

    def test_sparse_evidence_flagged_uncertain(self):
        r = sel.select(text="what is 2+2?")
        # deterministic has prior_only unless execution history exists
        self.assertIn(r["evidence"], ("prior_only", "measured"))
        if r["evidence"] == "prior_only":
            self.assertTrue(r["uncertain"])

    def test_explanation_present(self):
        r = sel.select(text="what is 2+2?")
        self.assertTrue(r["reason"])
        self.assertIn("score", r["reason"])

    def test_candidates_ranked(self):
        r = sel.select(text="write a poem")
        self.assertTrue(len(r["candidates"]) >= 1)
        scores = [c["score"] for c in r["candidates"]]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestReplay(unittest.TestCase):
    def test_replay_match_rate(self):
        ds = [
            {"text": "what is 2+2?", "expected_kind": "deterministic"},
            {"text": "what is 5+5?", "expected_kind": "deterministic"},
            {"text": "write a poem", "expected_kind": "llm_local"},
        ]
        r = sel.replay(ds)
        self.assertEqual(r["n"], 3)
        self.assertGreaterEqual(r["match_rate"], 0.0)
        self.assertIn("routing agreement only", r["note"])

    def test_replay_empty(self):
        r = sel.replay([])
        self.assertEqual(r["match_rate"], 0)


class TestPolicies(unittest.TestCase):
    def test_all_policies_accepted(self):
        for p in sel.POLICIES:
            r = sel.select(text="hello there", policy=p)
            self.assertIsNotNone(r["selected"])

    def test_lowest_cost_policy(self):
        r = sel.select(text="write a poem", policy="lowest_cost")
        # local llm (cost .2) should beat cloud (.5) under cost weight
        self.assertEqual(r["kind"], "llm_local")


if __name__ == "__main__":
    unittest.main()
