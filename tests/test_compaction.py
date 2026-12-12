"""Tests for brain/compaction.py — context compaction."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import compaction as cp


def _turns(n=12, prefix="turn"):
    return [cp.Turn("user", f"{prefix} {i} " + "word " * 50)
            for i in range(n)]


class TestBudget(unittest.TestCase):
    def test_under_budget_no_compact(self):
        c = cp.Compactor(token_budget=100000)
        turns = _turns(5)
        r = c.compact(turns)
        self.assertFalse(r["compacted"])

    def test_over_budget_compacts(self):
        c = cp.Compactor(token_budget=200, keep_recent=2)
        turns = _turns(10)
        r = c.compact(turns)
        self.assertTrue(r["compacted"])
        self.assertLess(r["tokens_after"], r["tokens_before"])
        self.assertGreater(r["reduction"], 0)

    def test_recent_turns_kept_verbatim(self):
        c = cp.Compactor(token_budget=100, keep_recent=3)
        turns = _turns(10)
        c.compact(turns)
        # last 3 must remain unsummarized
        self.assertFalse(turns[-1].summarized)
        self.assertFalse(turns[-2].summarized)
        self.assertFalse(turns[-3].summarized)


class TestFactPreservation(unittest.TestCase):
    def _convo(self):
        return [
            cp.Turn("user", "Don't ever delete the production "
                    "database, ok?"),
            cp.Turn("user", "We decided to use Postgres for the "
                    "new service"),
            cp.Turn("user", "Maybe we could add Redis later?"),
            cp.Turn("user", "Actually I meant MongoDB not "
                    "Postgres, scratch that"),
            cp.Turn("user", "See src/main.py for the entry point"),
            cp.Turn("assistant", "Sure, noted all of that."),
            cp.Turn("user", "filler " * 100),
            cp.Turn("user", "filler " * 100),
            cp.Turn("user", "filler " * 100),
            cp.Turn("user", "recent question?"),
            cp.Turn("user", "another recent"),
            cp.Turn("user", "final recent"),
        ]

    def test_constraints_preserved(self):
        c = cp.Compactor(token_budget=10, keep_recent=3)
        turns = self._convo()
        c.compact(turns)
        kinds = {f.kind for f in c.summaries[-1].facts}
        self.assertIn("constraint", kinds)
        self.assertIn("correction", kinds)
        self.assertIn("entity", kinds)

    def test_correction_recorded(self):
        c = cp.Compactor(token_budget=10, keep_recent=3)
        turns = self._convo()
        c.compact(turns)
        s = c.summaries[-1]
        self.assertTrue(len(s.corrections) > 0)

    def test_no_resummarization(self):
        c = cp.Compactor(token_budget=10, keep_recent=2)
        turns = self._convo()
        c.compact(turns)
        n1 = len(c.summaries)
        # second compact may summarize NEWLY aged-out turns, but must
        # never re-cover already-summarized ranges
        c.compact(turns)
        ranges = sorted(s.turn_range for s in c.summaries)
        for a, b in zip(ranges, ranges[1:]):
            self.assertFalse(a[0] < b[1] and b[0] < a[1],
                             f"overlapping ranges {a} {b}")
        # every summarized turn covered exactly once
        covered = set()
        for s in c.summaries:
            for i in range(*s.turn_range):
                self.assertNotIn(i, covered)
                covered.add(i)
        self.assertEqual(len(covered),
                         sum(1 for t in turns if t.summarized))


class TestValidation(unittest.TestCase):
    def test_validate_facts_recoverable(self):
        c = cp.Compactor(token_budget=10, keep_recent=3)
        turns = [
            cp.Turn("user", "Never store passwords in plaintext"),
            cp.Turn("user", "We chose JWT for auth"),
            cp.Turn("user", "Is Redis needed?"),
            cp.Turn("user", "filler " * 200),
            cp.Turn("user", "recent1"), cp.Turn("user", "recent2"),
            cp.Turn("user", "recent3"),
        ]
        c.compact(turns)
        v = c.validate(turns)
        self.assertTrue(v["valid"])
        self.assertGreater(v["coverage"], 0)

    def test_validate_no_summary(self):
        c = cp.Compactor()
        v = c.validate([cp.Turn("user", "hi")])
        self.assertFalse(v["valid"])


class TestInspectCorrect(unittest.TestCase):
    def test_inspect_and_correct(self):
        c = cp.Compactor(token_budget=10, keep_recent=2)
        turns = [cp.Turn("user", "fact one " * 30),
                 cp.Turn("user", "fact two " * 30),
                 cp.Turn("user", "recent a"),
                 cp.Turn("user", "recent b")]
        c.compact(turns)
        self.assertEqual(len(c.inspect()), 1)
        c.correct_summary(0, "edited summary", "user fix")
        self.assertIn("USER EDIT", c.summaries[0].text +
                      str(c.summaries[0].corrections))
        # originals untouched
        self.assertTrue(turns[0].summarized)

    def test_context_for_model_marks_derived(self):
        c = cp.Compactor(token_budget=10, keep_recent=2)
        turns = [cp.Turn("user", "old fact " * 30),
                 cp.Turn("user", "recent a"),
                 cp.Turn("user", "recent b")]
        c.compact(turns)
        ctx = c.context_for_model(turns)
        self.assertIn("derived, not verbatim", ctx)
        self.assertIn("recent a", ctx)


class TestEntities(unittest.TestCase):
    def test_file_paths_and_versions_kept(self):
        c = cp.Compactor(token_budget=5, keep_recent=1)
        turns = [cp.Turn("user", "edit config.yaml and "
                         "https://example.com/docs please"),
                 cp.Turn("user", "recent")]
        c.compact(turns)
        entities = [f.text for f in c.summaries[-1].facts
                    if f.kind == "entity"]
        self.assertTrue(any("config.yaml" in e for e in entities))
        self.assertTrue(any("http" in e for e in entities))


if __name__ == "__main__":
    unittest.main()
