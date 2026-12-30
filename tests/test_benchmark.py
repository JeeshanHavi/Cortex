"""Tests for brain/benchmark.py (provider calls mocked)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import benchmark


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = benchmark.DATA_FILE
        benchmark.DATA_FILE = Path(self.dir.name) / "bench.json"

    def tearDown(self):
        benchmark.DATA_FILE = self._old
        self.dir.cleanup()

    def test_successful_run(self):
        with mock.patch.object(benchmark.llm, "invoke",
                               return_value="OK") as inv, \
             mock.patch.object(benchmark.llm, "load_settings",
                               return_value={"model": "m1"}), \
             mock.patch.object(benchmark.llm, "save_settings"):
            res = benchmark.run_benchmark(model="", runs=2)
        self.assertEqual(res["runs"], 2)
        self.assertIsNotNone(res["avg_seconds"])
        self.assertEqual(res["error"], "")
        self.assertEqual(inv.call_count, 2)

    def test_model_override_restored(self):
        saved = []
        with mock.patch.object(benchmark.llm, "invoke",
                               return_value="x"), \
             mock.patch.object(benchmark.llm, "load_settings",
                               return_value={"model": "orig"}), \
             mock.patch.object(benchmark.llm, "save_settings",
                               side_effect=lambda s: saved.append(
                                   dict(s))):
            benchmark.run_benchmark(model="other", runs=1)
        # first save sets override, second restores original
        self.assertEqual(saved[0]["model"], "other")
        self.assertEqual(saved[-1]["model"], "orig")

    def test_provider_failure_recorded(self):
        with mock.patch.object(benchmark.llm, "invoke",
                               side_effect=RuntimeError("down")), \
             mock.patch.object(benchmark.llm, "load_settings",
                               return_value={}), \
             mock.patch.object(benchmark.llm, "save_settings"):
            res = benchmark.run_benchmark(runs=1)
        self.assertEqual(res["runs"], 0)
        self.assertIn("down", res["error"])

    def test_history_and_best(self):
        with mock.patch.object(benchmark.llm, "invoke",
                               return_value="OK"), \
             mock.patch.object(benchmark.llm, "load_settings",
                               return_value={}), \
             mock.patch.object(benchmark.llm, "save_settings"):
            benchmark.run_benchmark(model="fast", runs=1)
            benchmark.run_benchmark(model="slow", runs=1)
        hist = benchmark.history()
        self.assertEqual(len(hist), 2)
        self.assertIsNotNone(benchmark.best())

    def test_compare(self):
        with mock.patch.object(benchmark.llm, "invoke",
                               return_value="OK"), \
             mock.patch.object(benchmark.llm, "load_settings",
                               return_value={}), \
             mock.patch.object(benchmark.llm, "save_settings"):
            res = benchmark.compare(["a", "b"], runs=1)
        self.assertEqual(len(res), 2)


if __name__ == "__main__":
    unittest.main()
