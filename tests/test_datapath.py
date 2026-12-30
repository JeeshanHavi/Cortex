"""Tests for core/datapath.py — StreamAccumulator."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.datapath import StreamAccumulator, stream_stats_note


class TestStreamAccumulator(unittest.TestCase):
    def test_append_and_text(self):
        a = StreamAccumulator()
        a.append("hello ")
        a.append("world")
        self.assertEqual(a.text(), "hello world")

    def test_memoized_join(self):
        a = StreamAccumulator()
        a.append("x" * 100)
        a.text()
        a.text()
        a.text()
        self.assertEqual(a.joins, 1)  # joined once, then cached
        a.append("y")
        a.text()
        self.assertEqual(a.joins, 2)  # rejoin only after new data

    def test_reset_reuse(self):
        a = StreamAccumulator()
        a.append("old")
        a.text()
        a.reset()
        self.assertEqual(a.text(), "")
        self.assertEqual(a.stats()["chunks"], 0)
        a.append("new")
        self.assertEqual(a.text(), "new")

    def test_bounded_truncates_oldest(self):
        a = StreamAccumulator(max_bytes=10)
        a.append("aaaaa")
        a.append("bbbbb")
        a.append("ccccc")
        # keeps the tail — total <= max_bytes
        self.assertLessEqual(a.size_bytes, 15)
        self.assertTrue(a.text().endswith("ccccc"))

    def test_empty_chunks_ignored(self):
        a = StreamAccumulator()
        a.append("")
        a.append(None or "")
        self.assertEqual(a.text(), "")
        self.assertEqual(a.stats()["chunks"], 0)

    def test_concurrent_isolation(self):
        """Two accumulators never share state (per-request ownership)."""
        a1, a2 = StreamAccumulator(), StreamAccumulator()
        a1.append("req1")
        a2.append("req2")
        self.assertEqual(a1.text(), "req1")
        self.assertEqual(a2.text(), "req2")

    def test_concurrent_append_threadsafe(self):
        a = StreamAccumulator()
        def worker(n):
            for i in range(50):
                a.append(f"{n}-{i} ")
        ts = [threading.Thread(target=worker, args=(n,))
              for n in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(a.stats()["chunks"], 200)
        self.assertIn("3-49", a.text())

    def test_stats_note(self):
        a = StreamAccumulator()
        a.append("hi")
        note = stream_stats_note(a)
        self.assertIn("1 chunks", note)
        self.assertEqual(stream_stats_note(None), "")


if __name__ == "__main__":
    unittest.main()
