"""Tests for brain/memresolve.py — memory conflict resolution."""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import memresolve as mr


def _rec():
    return mr.MemoryReconciler()


class TestKinds(unittest.TestCase):
    def test_bad_kind_rejected(self):
        r = _rec()
        with self.assertRaises(mr.MemoryError):
            r.put("k", "v", kind="bogus")

    def test_precedence_user_over_model(self):
        r = _rec()
        r.put("color", "blue", kind="user_statement")
        r.put("color", "green", kind="model_summary",
              source="model")
        best = r.get("color")
        self.assertEqual(best.value, "blue")
        self.assertEqual(best.kind, "user_statement")

    def test_verified_user_never_lost_to_summary(self):
        r = _rec()
        r.put("pref", "dark mode", kind="user_statement",
              last_verified=time.time())
        r.put("pref", "light mode", kind="model_summary",
              source="model")
        # conflict must surface, not silently overwrite
        conf = r.conflicts()
        self.assertTrue(any(c["key"] == "pref" for c in conf))

    def test_model_summary_superseded_by_user(self):
        r = _rec()
        r.put("x", "old", kind="model_summary", source="m")
        r.put("x", "new", kind="user_statement")
        best = r.get("x")
        self.assertEqual(best.value, "new")
        self.assertEqual(best.kind, "user_statement")


class TestDuplicates(unittest.TestCase):
    def test_same_value_deduped(self):
        r = _rec()
        r.put("k", "same", kind="user_statement")
        r.put("k", "same", kind="model_summary", source="m")
        ents = r.entries["k"]
        statuses = {e.status for e in ents}
        self.assertIn("superseded", statuses)
        self.assertEqual(r.get("k").value, "same")


class TestConflicts(unittest.TestCase):
    def test_same_precedence_conflict_flagged(self):
        r = _rec()
        r.put("k", "A", kind="user_statement", source="u1")
        r.put("k", "B", kind="user_statement", source="u2")
        conf = r.conflicts()
        self.assertTrue(any(c["key"] == "k" for c in conf))

    def test_conflict_lists_values(self):
        r = _rec()
        r.put("k", "A", kind="user_statement", source="u1")
        r.put("k", "B", kind="user_statement", source="u2")
        c = [c for c in r.conflicts() if c["key"] == "k"][0]
        vals = {e["value"] for e in c["entries"]}
        self.assertEqual(vals, {"A", "B"})


class TestLifecycle(unittest.TestCase):
    def test_correct_supersedes_and_notifies(self):
        r = _rec()
        notified = []
        r.on_change(lambda k, a: notified.append((k, a)))
        r.put("k", "old", kind="user_statement")
        r.correct("k", "fixed")
        self.assertEqual(r.get("k").value, "fixed")
        self.assertIn(("k", "corrected"), notified)
        # old entry superseded
        old = [e for e in r.entries["k"] if e.value == "old"][0]
        self.assertEqual(old.status, "superseded")

    def test_delete_marks_and_notifies(self):
        r = _rec()
        notified = []
        r.on_change(lambda k, a: notified.append((k, a)))
        r.put("k", "v")
        n = r.delete("k")
        self.assertEqual(n, 1)
        self.assertIsNone(r.get("k"))
        self.assertIn(("k", "deleted"), notified)

    def test_expire(self):
        r = _rec()
        r.put("k", "v", ttl_days=0)   # already expired by age? created now
        # force expiry via sweep with future now
        n = r.sweep_expired(now=time.time() + 400 * 86400)
        self.assertGreaterEqual(n, 1)
        self.assertIsNone(r.get("k"))

    def test_revalidate(self):
        r = _rec()
        e = r.put("k", "v", kind="user_statement")
        self.assertIsNone(e.last_verified)
        r.revalidate("k")
        self.assertIsNotNone(r.entries["k"][-1].last_verified)

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem.jsonl"
            r = mr.MemoryReconciler(path=p)
            r.put("k", "persisted")
            r2 = mr.MemoryReconciler(path=p)
            self.assertEqual(r2.get("k").value, "persisted")


class TestReview(unittest.TestCase):
    def test_review_shows_provenance(self):
        r = _rec()
        r.put("k", "v", kind="inferred", source="behavior",
              confidence=0.4, confidence_basis="pattern_match")
        rev = r.review("k")
        self.assertEqual(rev["current"]["kind"], "inferred")
        self.assertEqual(rev["current"]["confidence_basis"],
                         "pattern_match")
        self.assertIn("precedence_rule", rev)
        self.assertEqual(len(rev["history"]), 1)

    def test_review_unknown_key(self):
        r = _rec()
        rev = r.review("nonexistent")
        self.assertIsNone(rev["current"])
        self.assertEqual(rev["history"], [])


class TestUncertainInference(unittest.TestCase):
    def test_low_confidence_inferred_loses_to_user(self):
        r = _rec()
        r.put("k", "guessed", kind="inferred", source="model",
              confidence=0.3)
        r.put("k", "stated", kind="user_statement", confidence=1.0)
        self.assertEqual(r.get("k").value, "stated")


if __name__ == "__main__":
    unittest.main()
