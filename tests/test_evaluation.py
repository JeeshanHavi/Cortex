"""Tests for brain/evaluation.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import evaluation as ev


class _Tmp:
    def __init__(self, name):
        self.name = name
        self.dir = None

    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = getattr(ev, self.name)
        setattr(ev, self.name, Path(self.dir.name) / "f.json")
        return self

    def __exit__(self, *a):
        setattr(ev, self.name, self._old)
        self.dir.cleanup()


def _result(latency=100.0, ttft=50.0, quality=None, model="m1",
            errors=0, runs=3):
    return {
        "spec": {"model": model, "precision": "default",
                 "num_ctx": None, "temperature": None,
                 "prompt_set": "latency", "model_hash": "h"},
        "metrics": {"latency_ms": latency, "ttft_ms": ttft,
                    "tokens_per_second": 10.0,
                    "chars_per_second": 50.0, "peak_rss_mb": 500.0,
                    "errors": errors, "runs": runs},
        "quality": quality,
        "timestamp": "2026-01-01 00:00:00",
    }


class TestQualityChecks(unittest.TestCase):
    def test_check_response_kinds(self):
        self.assertTrue(ev._check_response("contains", "pong",
                                           "say PONG now"))
        self.assertTrue(ev._check_response("exact_word", "YES",
                                           "Yes."))
        self.assertFalse(ev._check_response("exact_word", "YES",
                                            "YES but also more"))
        self.assertTrue(ev._check_response("max_words", 5,
                                           "one two three"))
        self.assertFalse(ev._check_response("max_words", 2,
                                            "one two three four"))
        self.assertTrue(ev._check_response("json_valid", "",
                                           '{"a": 1}'))
        self.assertFalse(ev._check_response("json_valid", "",
                                            "not json"))

    def test_run_quality_mocked(self):
        with mock.patch.object(ev.llm, "invoke",
                               return_value="PONG"):
            r = ev.run_quality("instruction", model="m", runs=1)
        self.assertEqual(r["method"], "automated-heuristic")
        self.assertGreater(r["score"], 0)

    def test_run_quality_unknown_task(self):
        r = ev.run_quality("nonexistent")
        self.assertIn("error", r)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self._b = _Tmp("BASELINE_FILE")
        self._b.__enter__()
        self._r = _Tmp("RESULTS_FILE")
        self._r.__enter__()
        self._t = _Tmp("THRESHOLDS_FILE")
        self._t.__enter__()

    def tearDown(self):
        self._t.__exit__()
        self._r.__exit__()
        self._b.__exit__()

    def test_no_baseline(self):
        v = ev.compare(_result())
        self.assertEqual(v["verdict"], "no_baseline")

    def test_incomparable_configs(self):
        ev.set_baseline(_result(model="m1"))
        v = ev.compare(_result(model="m2"))
        self.assertEqual(v["verdict"], "incomparable")

    def test_accepted_faster(self):
        ev.set_baseline(_result(latency=200.0))
        v = ev.compare(_result(latency=100.0))
        self.assertEqual(v["verdict"], "accepted")
        self.assertLess(v["deltas_pct"]["latency_ms"], 0)

    def test_rejected_quality_regression(self):
        base_q = {"score": 0.9, "task": "coding"}
        cand_q = {"score": 0.5, "task": "coding"}
        ev.set_baseline(_result(quality=base_q))
        v = ev.compare(_result(quality=cand_q))
        self.assertEqual(v["verdict"], "rejected_quality")

    def test_rejected_reliability(self):
        ev.set_baseline(_result(errors=0))
        v = ev.compare(_result(errors=3, runs=3))  # 100% error
        self.assertEqual(v["verdict"], "rejected_reliability")

    def test_rejected_latency(self):
        ev.set_baseline(_result(latency=100.0))
        v = ev.compare(_result(latency=300.0))  # +200% > 50% threshold
        self.assertEqual(v["verdict"], "rejected_latency")

    def test_quality_equal_passes(self):
        q = {"score": 0.9, "task": "coding"}
        ev.set_baseline(_result(quality=q))
        v = ev.compare(_result(quality=dict(q)))
        self.assertEqual(v["verdict"], "accepted")


class TestThresholdsAndReport(unittest.TestCase):
    def setUp(self):
        self._b = _Tmp("BASELINE_FILE")
        self._b.__enter__()
        self._r = _Tmp("RESULTS_FILE")
        self._r.__enter__()
        self._t = _Tmp("THRESHOLDS_FILE")
        self._t.__enter__()

    def tearDown(self):
        self._t.__exit__()
        self._r.__exit__()
        self._b.__exit__()

    def test_threshold_defaults_and_save(self):
        th = ev.load_thresholds()
        self.assertIn("max_quality_drop", th)
        ev.save_thresholds({"max_quality_drop": 0.2,
                           "bogus": 1})
        th2 = ev.load_thresholds()
        self.assertEqual(th2["max_quality_drop"], 0.2)
        self.assertNotIn("bogus", th2)

    def test_export_report(self):
        ev.set_baseline(_result())
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.md"
            p = ev.export_report(str(out))
            self.assertTrue(Path(p).exists())
            txt = Path(p).read_text(encoding="utf-8")
            self.assertIn("automated heuristics", txt)
            self.assertIn("Baseline", txt)


if __name__ == "__main__":
    unittest.main()
