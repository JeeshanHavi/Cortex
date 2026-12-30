"""Tests for core/leakcheck.py — resource lifetimes & leak analysis."""
import gc
import unittest

from core import leakcheck as lk


class TestResourceTracker(unittest.TestCase):
    def setUp(self):
        self.tr = lk.ResourceTracker()

    def test_acquire_release(self):
        calls = []
        r = self.tr.acquire("model", "m1",
                            release_fn=lambda: calls.append(1))
        self.assertEqual(len(self.tr.outstanding()), 1)
        self.assertTrue(self.tr.release(r.id))
        self.assertEqual(calls, [1])
        self.assertEqual(self.tr.outstanding(), [])

    def test_double_release_safe(self):
        r = self.tr.acquire("file", "f")
        self.assertTrue(self.tr.release(r.id))
        self.assertFalse(self.tr.release(r.id))

    def test_tracked_context_manager(self):
        calls = []
        with self.tr.tracked("subprocess", "w",
                             release_fn=lambda: calls.append(1)):
            self.assertEqual(len(self.tr.outstanding()), 1)
        self.assertEqual(calls, [1])
        self.assertEqual(self.tr.outstanding(), [])

    def test_context_releases_on_exception(self):
        calls = []
        with self.assertRaises(RuntimeError):
            with self.tr.tracked("thread", "t",
                                 release_fn=lambda: calls.append(1)):
                raise RuntimeError("boom")
        self.assertEqual(calls, [1])

    def test_shutdown_lifo_order(self):
        order = []
        self.tr.acquire("model", "first",
                        release_fn=lambda: order.append("first"))
        self.tr.acquire("model", "second",
                        release_fn=lambda: order.append("second"))
        res = self.tr.shutdown()
        # LIFO: second acquired later → released first
        self.assertEqual(order, ["second", "first"])
        self.assertEqual(res["released"], 2)
        self.assertEqual(res["outstanding_after"], 0)

    def test_shutdown_isolates_failures(self):
        def bad():
            raise RuntimeError("release failed")

        self.tr.acquire("model", "bad", release_fn=bad)
        self.tr.acquire("file", "good",
                        release_fn=lambda: None)
        res = self.tr.shutdown()
        self.assertEqual(len(res["failed"]), 1)
        self.assertIn("release failed", res["failed"][0]["error"])
        # good resource still released despite bad one failing
        self.assertEqual(res["outstanding_after"], 0)

    def test_acquire_after_shutdown_releases_immediately(self):
        self.tr.shutdown()
        calls = []
        r = self.tr.acquire("cache", "c",
                            release_fn=lambda: calls.append(1))
        self.assertTrue(r.released)
        self.assertEqual(calls, [1])
        self.assertIn("shutdown", r.release_error)

    def test_counts_by_kind(self):
        self.tr.acquire("model", "a")
        self.tr.acquire("model", "b")
        self.tr.acquire("file", "c")
        c = self.tr.counts()
        self.assertEqual(c["model"], 2)
        self.assertEqual(c["file"], 1)
        self.assertEqual(c["gpu"], 0)

    def test_unknown_kind_normalized(self):
        r = self.tr.acquire("weird_kind", "x")
        self.assertEqual(r.kind, "other")

    def test_partial_init_cleanup(self):
        """Acquire A ok, B fails mid-init → release A manually."""
        calls = []
        a = self.tr.acquire("model", "a",
                            release_fn=lambda: calls.append("a"))
        try:
            raise RuntimeError("init B failed")
        except RuntimeError:
            self.tr.release(a.id)   # cleanup path
        self.assertEqual(calls, ["a"])
        self.assertEqual(self.tr.outstanding(), [])


class TestSessionProfiler(unittest.TestCase):
    def _fake_measure(self, vals):
        it = iter(vals)

        def m():
            if not vals:
                return None, None
            return next(it, vals[-1]), None
        return m

    def test_stable_trajectory(self):
        p = lk.SessionProfiler(warmup=1)
        # flat RSS → stable
        p.run(lambda i: [0] * 100, cycles=6,
              measure=self._fake_measure([100.0] * 6))
        a = p.analyze()
        self.assertEqual(a["verdict"], "stable")

    def test_growing_trajectory_flagged(self):
        p = lk.SessionProfiler(warmup=1)
        # steadily climbing RSS → leak suspect
        vals = [100 + i * 5 for i in range(8)]
        p.run(lambda i: [0] * 100, cycles=8,
              measure=self._fake_measure(vals))
        a = p.analyze()
        self.assertEqual(a["verdict"], "growing")
        self.assertTrue(a["still_climbing"])

    def test_plateau_is_not_leak(self):
        """Early growth then flat = allocator caching, NOT defect."""
        p = lk.SessionProfiler(warmup=1)
        vals = [100, 110, 115, 116, 116, 116, 116, 116]
        p.run(lambda i: [0] * 100, cycles=8,
              measure=self._fake_measure(vals))
        a = p.analyze()
        self.assertEqual(a["verdict"], "plateau")

    def test_insufficient_data(self):
        p = lk.SessionProfiler()
        p.run(lambda i: None, cycles=2,
              measure=self._fake_measure([]))
        # measure returns (None,None) → no rss samples
        a = p.analyze()
        self.assertEqual(a["verdict"], "insufficient_data")

    def test_gc_between_cycles(self):
        collected = []
        orig = gc.collect
        gc.collect = lambda: collected.append(1) or orig()
        try:
            p = lk.SessionProfiler(warmup=0)
            p.run(lambda i: None, cycles=3,
                  measure=self._fake_measure([1.0] * 3))
            self.assertEqual(len(collected), 3)
        finally:
            gc.collect = orig


class TestDiagnose(unittest.TestCase):
    def test_outstanding_resources_suspect(self):
        tr = lk.ResourceTracker()
        tr.acquire("model", "leaked-model")
        rep = lk.diagnose(tracker=tr)
        self.assertEqual(rep["n_suspects"], 1)
        s = rep["suspects"][0]
        self.assertEqual(s["confidence"], "likely")
        self.assertIn("reproduction", s)
        self.assertIn("model", s["resource_kind"])

    def test_growing_trajectory_suspect(self):
        p = lk.SessionProfiler(warmup=1)
        vals = [float(100 + i * 10) for i in range(8)]
        p.run(lambda i: None, cycles=8,
              measure=lambda: (vals[len(p.samples)], None))
        rep = lk.diagnose(profiler=p)
        kinds = [s["component"] for s in rep["suspects"]]
        self.assertIn("session_workload", kinds)

    def test_plateau_not_a_suspect(self):
        p = lk.SessionProfiler(warmup=1)
        vals = [100, 100, 120, 121, 121, 121, 121, 121]
        state = {"i": 0}

        def m():
            v = vals[min(state["i"], 7)]
            state["i"] += 1
            return v, None
        p.run(lambda i: None, cycles=8, measure=m)
        rep = lk.diagnose(profiler=p)
        # plateau → trajectory says plateau, no session_workload suspect
        self.assertEqual(rep["trajectory"]["verdict"], "plateau")
        comps = [s["component"] for s in rep["suspects"]]
        self.assertNotIn("session_workload", comps)

    def test_report_shape_and_honesty_note(self):
        rep = lk.diagnose()
        self.assertIn("note", rep)
        self.assertIn("not a leak", rep["note"])
        self.assertEqual(rep["n_suspects"], 0)


class TestRealMemory(unittest.TestCase):
    """Lightweight real-RSS sanity (no leak claims, just plumbing)."""

    def test_rss_measurement_works(self):
        rss = lk.rss_mb()
        if rss is not None:   # psutil present
            self.assertGreater(rss, 0)

    def test_tracemalloc_top(self):
        import tracemalloc
        tracemalloc.start()
        try:
            _ = [bytearray(1000) for _ in range(10)]
            top = lk.tracemalloc_top(3)
            self.assertIsInstance(top, list)
        finally:
            tracemalloc.stop()


class TestLifecycleScenarios(unittest.TestCase):
    """Repeated-session shapes the spec demands — provider switch,
    model load/unload, restart — modeled via tracker+profiler."""

    def test_model_load_unload_cycles_no_leak(self):
        tr = lk.ResourceTracker()
        leaks = []

        def cycle(i):
            r = tr.acquire("model", f"model-{i % 2}",
                           release_fn=lambda: None)
            # simulate use then release
            tr.release(r.id)

        for i in range(10):
            cycle(i)
        self.assertEqual(tr.outstanding(), [])

    def test_provider_switch_releases_old(self):
        tr = lk.ResourceTracker()
        providers = []

        def switch(to):
            for r in tr.outstanding():
                if r.kind == "connection":
                    tr.release(r.id)
            tr.acquire("connection", to)

        switch("openai"); switch("ollama"); switch("groq")
        self.assertEqual(len(tr.outstanding()), 1)
        self.assertEqual(tr.outstanding()[0].name, "groq")

    def test_shutdown_after_partial_init(self):
        tr = lk.ResourceTracker()
        tr.acquire("model", "loaded")
        tr.acquire("file", "index-partial")
        res = tr.shutdown()
        self.assertEqual(res["outstanding_after"], 0)


if __name__ == "__main__":
    unittest.main()
