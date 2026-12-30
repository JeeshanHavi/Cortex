"""Tests for core/inferencesched.py."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import inferencesched as sch


class SchedTest(unittest.TestCase):
    def setUp(self):
        sch.shutdown()
        # reset cumulative stats — module-level, shared across tests
        for k in ("submitted", "completed", "failed", "cancelled",
                  "rejected", "wait_ms_total", "run_ms_total"):
            sch._stats[k] = 0
        sch._stats["peak_queue"] = 0
        sch._stats["by_mode"] = {}
        # fresh small queue + sequential for determinism
        sch.configure(queue_max=4, max_parallel=1, mode="interactive",
                      starve_age_s=0.05, deadline_s=5.0)

    def tearDown(self):
        sch.shutdown()

    def test_submit_and_wait(self):
        job = sch.submit(lambda: 42, mode="interactive")
        sch.wait(job, timeout=5)
        self.assertEqual(job.result, 42)
        self.assertIsNone(job.error)
        self.assertTrue(job.done.is_set())

    def test_queue_full_rejects(self):
        blocker = threading.Event()

        def slow():
            blocker.wait(2)
            return "slow"

        sch.submit(slow)          # occupies the single worker
        time.sleep(0.05)
        for _ in range(4):        # fill queue (maxsize=4)
            sch.submit(lambda: 1)
        with self.assertRaises(Exception):
            sch.submit(lambda: 1)
        s = sch.stats()
        self.assertGreaterEqual(s["rejected"], 1)
        blocker.set()

    def test_cancel_queued_job(self):
        blocker = threading.Event()

        def slow():
            blocker.wait(2)

        sch.submit(slow)
        time.sleep(0.05)
        job = sch.submit(lambda: "x")
        sch.cancel(job)
        blocker.set()
        sch.wait(job, timeout=5)
        self.assertTrue(job.cancelled.is_set())
        self.assertEqual(sch.stats()["cancelled"], 1)

    def test_failure_recorded_not_raised(self):
        def boom():
            raise ValueError("bad")

        job = sch.submit(boom)
        sch.wait(job, timeout=5)
        self.assertIn("ValueError", job.error)
        self.assertEqual(sch.stats()["failed"], 1)

    def test_mode_priority_order(self):
        # background submitted first but interactive should win next slot
        order = []
        ev = threading.Event()

        def mk(name):
            def f():
                order.append(name)
                return name
            return f

        # occupy worker briefly so both queue up
        first = sch.submit(mk("first"))
        time.sleep(0.02)
        bg = sch.submit(mk("bg"), mode="background")
        it = sch.submit(mk("it"), mode="interactive")
        sch.wait(first, timeout=5)
        sch.wait(bg, timeout=5)
        sch.wait(it, timeout=5)
        # interactive must run before background despite later submit
        self.assertLess(order.index("it"), order.index("bg"))

    def test_starvation_aging(self):
        # with tiny starve_age, an old background job should beat a
        # fresh background job submitted later
        blocker = threading.Event()
        results = []

        def mk(name, ev):
            def f():
                results.append(name)
                return name
            return f

        sch.submit(lambda: blocker.wait(1.5))
        time.sleep(0.05)
        old = sch.submit(mk("old", None), mode="background")
        time.sleep(0.12)          # > starve_age_s=0.05 → boost
        new = sch.submit(mk("new", None), mode="background")
        blocker.set()
        sch.wait(old, timeout=5)
        sch.wait(new, timeout=5)
        self.assertLess(results.index("old"), results.index("new"))

    def test_deadline_enforced(self):
        # occupy the single worker so the job sits queued past its
        # deadline → must be rejected pre-start, not run late
        blocker = threading.Event()
        sch.submit(lambda: blocker.wait(2))
        time.sleep(0.05)
        job = sch.submit(lambda: "late", mode="interactive",
                         deadline_s=0.01)
        time.sleep(0.05)      # deadline passes while queued
        blocker.set()
        sch.wait(job, timeout=5)
        self.assertIsNone(job.result)
        self.assertIn("deadline", job.error)

    def test_stats_track_wait_and_run(self):
        job = sch.submit(lambda: "ok")
        sch.wait(job, timeout=5)
        s = sch.stats()
        self.assertGreaterEqual(s["completed"], 1)
        self.assertGreaterEqual(s["avg_wait_ms"], 0)
        self.assertIn("capability", s)
        self.assertIn("queue_depth", s)

    def test_batching_capability_honest(self):
        cap = sch.batching_capability("ollama")
        self.assertFalse(cap["client_batching"])   # ollama has none
        self.assertIn("server_parallel", cap)
        self.assertIn("note", cap)

    def test_unknown_backend_conservative(self):
        cap = sch.batching_capability("mystery_rt")
        self.assertFalse(cap["client_batching"])
        self.assertFalse(cap["server_parallel"])

    def test_settings_roundtrip(self):
        import tempfile, pathlib
        d = tempfile.TemporaryDirectory()
        old = sch.__dict__.get("_settings")
        try:
            # save/load uses real DataBase — just test configure merge
            cfg = sch.configure(max_parallel=2, mode="serving")
            self.assertEqual(cfg["mode"], "serving")
            self.assertEqual(cfg["max_parallel"], 2)
        finally:
            sch.configure(max_parallel=1, mode="interactive")
            d.cleanup()

    def test_modes_validated(self):
        job = sch.submit(lambda: 1, mode="bogus")
        sch.wait(job, timeout=5)
        self.assertEqual(job.mode, "interactive")  # falls back safely


import threading  # noqa: E402  (used by tests above)


if __name__ == "__main__":
    unittest.main()
