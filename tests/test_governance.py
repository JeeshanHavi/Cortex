"""Tests for core/governor.py, brain/policies.py, brain/execution.py."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import execution, policies
from core import governor


class _Tmp:
    def __init__(self, mod, name):
        self.mod, self.name = mod, name
        self.dir = None

    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = getattr(self.mod, self.name)
        setattr(self.mod, self.name,
                Path(self.dir.name) / "data.json")
        return self

    def __exit__(self, *a):
        setattr(self.mod, self.name, self._old)
        self.dir.cleanup()


class TestGovernor(unittest.TestCase):
    def setUp(self):
        self._budget = governor._budget_mb
        self._conc = governor.DEFAULT_LANE_CONCURRENCY
        governor.configure(budget_mb=512, concurrency=2)
        governor.resume()

    def tearDown(self):
        governor.configure(budget_mb=self._budget,
                           concurrency=self._conc)
        governor.resume()

    def test_acquire_release(self):
        with governor.acquire("t1") as ok:
            self.assertTrue(ok)
        st = governor.status()
        self.assertEqual(st["lanes"]["t1"]["active"], 0)

    def test_concurrency_limit(self):
        governor.set_concurrency("t2", 1)
        entered = []
        release = threading.Event()

        def worker():
            with governor.acquire("t2", timeout=2) as ok:
                if ok:
                    entered.append(1)
                    release.wait(2)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        time.sleep(0.1)
        t2.start()
        time.sleep(0.3)
        self.assertEqual(len(entered), 1)  # second blocked
        release.set()
        t1.join(2)
        t2.join(2)
        self.assertEqual(len(entered), 2)

    def test_memory_budget_fail_fast(self):
        with governor.acquire("t3", mem_mb=400):
            with governor.acquire("t3", mem_mb=200, timeout=0.1) as ok:
                self.assertFalse(ok)  # 400+200 > 512

    def test_pause_resume(self):
        governor.pause("t4")
        self.assertTrue(governor.is_paused("t4"))
        governor.resume("t4")
        self.assertFalse(governor.is_paused("t4"))

    def test_global_pause(self):
        governor.pause()
        self.assertTrue(governor.is_paused())
        governor.resume()
        self.assertFalse(governor.is_paused())


class TestPolicies(unittest.TestCase):
    def setUp(self):
        self._p = _Tmp(policies, "DATA_FILE")
        self._p.__enter__()

    def tearDown(self):
        self._p.__exit__()

    def test_profiles_exist(self):
        for name in ("quality", "balanced", "latency", "private",
                     "low_resource"):
            self.assertIn(name, policies.PROFILES)

    def test_active_default(self):
        self.assertEqual(policies.active(), "balanced")

    def test_set_active(self):
        policies.set_active("private")
        self.assertEqual(policies.active(), "private")
        with self.assertRaises(ValueError):
            policies.set_active("bogus")

    def test_private_disallows_cloud(self):
        p = policies.profile_for()
        policies.set_active("private")
        p = policies.profile_for()
        self.assertFalse(p["allow_cloud"])

    def test_task_override(self):
        policies.set_task_profile("chat", "quality")
        self.assertEqual(policies.profile_for("chat")["name"],
                         "quality")
        self.assertEqual(policies.profile_for("other")["name"],
                         "balanced")


class TestExecution(unittest.TestCase):
    def setUp(self):
        self._e = _Tmp(execution, "LOG_PATH")
        self._e.__enter__()

    def tearDown(self):
        self._e.__exit__()

    def test_record_and_read(self):
        execution.record(provider="Ollama", model="m", latency_ms=123.4,
                         ok=True)
        recs = execution.read_records()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["latency_ms"], 123.4)

    def test_no_prompt_content(self):
        execution.record(provider="x", extra={"note": "meta only"})
        raw = execution.LOG_PATH.read_text(encoding="utf-8")
        self.assertNotIn("prompt", raw.lower().split('"task"')[0])
        self.assertIn("meta only", raw)

    def test_stats(self):
        execution.record(provider="A", latency_ms=100, ok=True)
        execution.record(provider="A", latency_ms=200, ok=False,
                         error="x")
        execution.record(provider="B", latency_ms=50, ok=True)
        st = execution.stats(hours=1)
        self.assertEqual(st["total"], 3)
        self.assertEqual(st["ok"], 2)
        self.assertEqual(st["failed"], 1)
        self.assertEqual(st["by_provider"]["A"], 2)


if __name__ == "__main__":
    unittest.main()
