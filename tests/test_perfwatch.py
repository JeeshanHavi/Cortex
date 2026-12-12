"""Tests for brain/perfwatch.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import perfwatch as pw


class TestPerfWatch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._b, self._h = pw._BASELINE, pw._HISTORY
        pw._BASELINE = Path(self.dir.name) / "b.json"
        pw._HISTORY = Path(self.dir.name) / "h.jsonl"

    def tearDown(self):
        pw._BASELINE, pw._HISTORY = self._b, self._h
        self.dir.cleanup()

    def test_no_baseline(self):
        r = pw.check()
        self.assertEqual(r["verdict"], "no_baseline")

    def test_insufficient_runs(self):
        pw.set_baseline({"startup_s": 1.0})
        pw.capture({"startup_s": 1.0})
        r = pw.check()
        self.assertEqual(r["verdict"], "insufficient_data")

    def test_baseline_and_ok(self):
        pw.set_baseline({"startup_s": 1.0, "idle_ram_mb": 500})
        for _ in range(4):
            pw.capture({"startup_s": 1.0, "idle_ram_mb": 510})
        r = pw.check()
        self.assertEqual(r["verdict"], "ok")

    def test_sustained_regression_detected(self):
        pw.set_baseline({"startup_s": 1.0})
        for _ in range(4):
            pw.capture({"startup_s": 2.0})   # 2x baseline > 25% tol
        r = pw.check()
        self.assertEqual(r["verdict"], "regression")
        self.assertIn("startup_s", r["breaches"])

    def test_single_spike_not_regression(self):
        pw.set_baseline({"startup_s": 1.0})
        for _ in range(3):
            pw.capture({"startup_s": 1.0})
        pw.capture({"startup_s": 5.0})      # one noisy run
        r = pw.check()
        self.assertEqual(r["verdict"], "ok")  # median still ~1.0

    def test_mem_growth_absolute_threshold(self):
        pw.set_baseline({"mem_growth_mb_per_run": 5.0})
        for _ in range(4):
            pw.capture({"mem_growth_mb_per_run": 50.0})
        r = pw.check()
        self.assertIn("mem_growth_mb_per_run", r["breaches"])

    def test_leak_check_stable_vs_leak(self):
        stable = pw.leak_check(iterations=5,
                               sampler=lambda: 100.0)
        self.assertEqual(stable["verdict"], "stable")
        seq = iter([100, 100, 100, 100, 400])
        leak = pw.leak_check(iterations=5, sampler=lambda: next(seq))
        self.assertEqual(leak["verdict"], "leak_suspected")

    def test_history_preserved_raw(self):
        pw.capture({"startup_s": 1.23, "custom_metric": 42})
        lines = pw._HISTORY.read_text().strip().splitlines()
        rec = json.loads(lines[-1])
        self.assertEqual(rec["metrics"]["custom_metric"], 42)
        self.assertIn("env", rec)

    def test_report_renders(self):
        pw.set_baseline({"startup_s": 1.0}, note="known good")
        for _ in range(4):
            pw.capture({"startup_s": 1.0})
        txt = pw.report()
        self.assertIn("Baseline", txt)
        self.assertIn("Verdict", txt)


if __name__ == "__main__":
    unittest.main()
