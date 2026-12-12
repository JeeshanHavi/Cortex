"""Tests for core/async_tasks.py — bounded queue, states, shutdown."""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import async_tasks as tasks


class TestAsyncTasks(unittest.TestCase):
    def setUp(self):
        tasks.shutdown(wait=False)
        tasks._tasks.clear()

    def tearDown(self):
        tasks.shutdown(wait=False)
        tasks._tasks.clear()

    def test_submit_runs_fn(self):
        fut = tasks.submit("t", lambda: 21 * 2)
        self.assertEqual(fut.result(timeout=5), 42)

    def test_states_recorded(self):
        fut = tasks.submit("t", lambda: "x")
        fut.result(timeout=5)
        tl = tasks.list_tasks()
        self.assertEqual(tl[0]["state"], "done")
        self.assertIsNotNone(tl[0]["started"])
        self.assertIsNotNone(tl[0]["finished"])

    def test_failure_propagates_and_recorded(self):
        def boom():
            raise ValueError("nope")
        fut = tasks.submit("t", boom)
        with self.assertRaises(ValueError):
            fut.result(timeout=5)
        time.sleep(0.05)
        self.assertEqual(tasks.list_tasks()[0]["state"], "failed")
        self.assertIn("nope", tasks.list_tasks()[0]["error"])

    def test_queue_bounded(self):
        # Fill workers + queue: MAX_WORKERS=2 running blockers,
        # then MAX_QUEUE pending → next submit raises QueueFull.
        release = threading.Event()

        def block():
            release.wait(5)
            return 1

        futs = []
        # 2 running + 16 queued = 18 submissions fill capacity
        for _ in range(tasks.MAX_WORKERS + tasks.MAX_QUEUE):
            futs.append(tasks.submit("fill", block))
        with self.assertRaises(tasks.QueueFull):
            tasks.submit("overflow", lambda: 1)
        release.set()
        for f in futs:
            f.result(timeout=10)

    def test_cancel_all_marks_queued(self):
        release = threading.Event()
        blockers = [tasks.submit("b", lambda: release.wait(5))
                    for _ in range(tasks.MAX_WORKERS)]
        queued = [tasks.submit("q", lambda: i)
                  for i in range(3)]
        n = tasks.cancel_all()
        self.assertGreaterEqual(n, 3)
        release.set()
        for f in blockers + queued:
            try:
                f.result(timeout=10)
            except Exception:
                pass

    def test_shutdown_releases(self):
        fut = tasks.submit("t", lambda: "ok")
        self.assertEqual(fut.result(timeout=5), "ok")
        tasks.shutdown(wait=True, timeout=2)
        # after shutdown a new submit recreates the executor
        fut2 = tasks.submit("t2", lambda: "again")
        self.assertEqual(fut2.result(timeout=5), "again")
        tasks.shutdown(wait=False)

    def test_stats(self):
        fut = tasks.submit("t", lambda: 1)
        fut.result(timeout=5)
        st = tasks.stats()
        self.assertEqual(st["done"], 1)
        self.assertEqual(st["max_workers"], tasks.MAX_WORKERS)


if __name__ == "__main__":
    unittest.main()
