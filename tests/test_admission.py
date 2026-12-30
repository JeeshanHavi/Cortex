"""Tests for core/admission.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import admission as adm


class TestAdmit(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = adm._CFG
        adm._CFG = Path(self.dir.name) / "admission.json"
        adm._STATS.update({"admitted": 0, "deferred": 0, "rejected": 0,
                           "deadline_misses": 0, "decisions": []})

    def tearDown(self):
        adm._CFG = self._old
        self.dir.cleanup()

    def test_accept_normal(self):
        with mock.patch.object(adm, "_free_mb", return_value=8000):
            r = adm.admit("interactive", queue_depth=0)
        self.assertEqual(r["decision"], "accept")
        self.assertEqual(r["reasons"], [])

    def test_reject_low_memory_optional(self):
        with mock.patch.object(adm, "_free_mb", return_value=300):
            r = adm.admit("background", optional=True)
        self.assertEqual(r["decision"], "reject")
        self.assertTrue(any("RAM" in x for x in r["reasons"]))

    def test_defer_low_memory_noninteractive(self):
        with mock.patch.object(adm, "_free_mb", return_value=500):
            r = adm.admit("background", optional=False)
        self.assertEqual(r["decision"], "defer")

    def test_interactive_survives_low_mem(self):
        with mock.patch.object(adm, "_free_mb", return_value=500):
            r = adm.admit("interactive", queue_depth=0)
        self.assertEqual(r["decision"], "accept")
        self.assertTrue(r["reasons"])   # noted but allowed

    def test_queue_saturation_defers_background(self):
        adm.save({"slos": {"background": {"ttft_s": 30, "e2e_s": 600,
                                          "max_queue": 2, "defer_ok": True},
                           "interactive": {"ttft_s": 5, "e2e_s": 60,
                                           "max_queue": 8, "defer_ok": True}}})
        with mock.patch.object(adm, "_free_mb", return_value=8000):
            r = adm.admit("background", queue_depth=5)
        self.assertEqual(r["decision"], "defer")

    def test_queue_saturation_rejects_optional(self):
        adm.save({"slos": {"serving": {"ttft_s": 10, "e2e_s": 120,
                                       "max_queue": 1, "defer_ok": False},
                           "interactive": {"ttft_s": 5, "e2e_s": 60,
                                           "max_queue": 8, "defer_ok": True}}})
        with mock.patch.object(adm, "_free_mb", return_value=8000):
            r = adm.admit("serving", queue_depth=3)
        self.assertEqual(r["decision"], "reject")

    def test_estimate_none_without_history(self):
        with mock.patch.object(adm, "_latency_samples", return_value=[]):
            self.assertIsNone(adm._estimate_e2e("interactive"))

    def test_estimate_uses_p95(self):
        with mock.patch.object(adm, "_latency_samples",
                               return_value=[1.0] * 20):
            est = adm._estimate_e2e("interactive")
        self.assertAlmostEqual(est, 1.0)

    def test_optional_rejected_when_slow_history(self):
        adm.save({"min_samples": 3,
                  "slos": {"background": {"ttft_s": 30, "e2e_s": 10,
                                          "max_queue": 32,
                                          "defer_ok": True},
                           "interactive": {"ttft_s": 5, "e2e_s": 60,
                                           "max_queue": 8,
                                           "defer_ok": True}}})
        with mock.patch.object(adm, "_free_mb", return_value=8000), \
             mock.patch.object(adm, "_estimate_e2e", return_value=50.0):
            r = adm.admit("background", optional=True, queue_depth=0)
        self.assertEqual(r["decision"], "reject")
        self.assertTrue(r["est_is_measured"])

    def test_stats_recording(self):
        adm.record("accept")
        adm.record("defer", task_class="background")
        adm.record("reject", task_class="serving")
        adm.record_miss("interactive")
        s = adm.stats()
        self.assertEqual(s["admitted"], 1)
        self.assertEqual(s["deferred"], 1)
        self.assertEqual(s["rejected"], 1)
        self.assertEqual(s["deadline_misses"], 1)
        self.assertEqual(len(s["decisions"]), 3)

    def test_latency_percentiles(self):
        with mock.patch.object(adm, "_latency_samples",
                               return_value=[1.0, 2.0, 3.0, 4.0, 5.0,
                                             6.0, 7.0, 8.0, 9.0, 10.0]):
            p = adm.latency_percentiles("interactive")
        self.assertEqual(p["n"], 10)
        self.assertIn("p50_s", p)
        self.assertIn("p95_s", p)
        self.assertIn("p99_s", p)

    def test_profile_scales_queue(self):
        adm.save({"profile": "low_end"})
        self.assertEqual(adm._profile_scale(), 0.5)
        adm.save({"profile": "server"})
        self.assertEqual(adm._profile_scale(), 2.0)

    def test_settings_roundtrip(self):
        cfg = adm.save({"memory_headroom_mb": 1234})
        self.assertEqual(cfg["memory_headroom_mb"], 1234)
        self.assertEqual(adm.load()["memory_headroom_mb"], 1234)


if __name__ == "__main__":
    unittest.main()
