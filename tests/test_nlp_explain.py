"""Tests for brain/nlp_explain.py — explainable decisions & calibration."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import nlp_explain as nx
from brain.neural import intentengine as ie


class _FakeResult:
    def __init__(self, intent="greeting", confidence=0.9,
                 source="rules", is_unknown=False, evidence=None):
        self.intent = intent
        self.confidence = confidence
        self.source = source
        self.is_unknown = is_unknown
        self.evidence = evidence or []


class TestCalibrator(unittest.TestCase):
    def test_unfitted_returns_none(self):
        c = nx.Calibrator()
        self.assertIsNone(c.calibrate(0.9))

    def test_too_few_samples_not_fitted(self):
        c = nx.Calibrator(min_samples=30)
        r = c.fit([{"confidence": 0.9, "correct": True}] * 10)
        self.assertFalse(r["fitted"])

    def test_fit_and_calibrate(self):
        c = nx.Calibrator(min_samples=30)
        # 0.9-confidence bin: 80% correct
        samples = ([{"confidence": 0.9, "correct": i % 5 != 0}
                    for i in range(40)] +
                   [{"confidence": 0.5, "correct": i % 2 == 0}
                    for i in range(40)])
        r = c.fit(samples)
        self.assertTrue(r["fitted"])
        cal = c.calibrate(0.9)
        self.assertIsNotNone(cal)
        self.assertAlmostEqual(cal, 0.8, places=1)

    def test_calibration_error_reported(self):
        c = nx.Calibrator(min_samples=30)
        c.fit([{"confidence": 0.9, "correct": True}] * 40)
        self.assertIsNotNone(c.calibration_error())


class TestExplainer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = nx.Explainer()

    def test_explain_intent_record(self):
        eng = ie.IntentEngine()
        res = eng.classify("hello")
        rec = self.ex.explain_intent("hello", res)
        self.assertEqual(rec.task, "intent")
        self.assertEqual(rec.component, "rules")
        self.assertFalse(rec.calibrated)   # no calibrator fit yet
        self.assertEqual(rec.outcome, "greeting")

    def test_no_raw_text_in_features(self):
        rec = self.ex.explain_intent(
            "my secret password is hunter2",
            _FakeResult())
        blob = str(rec.features)
        self.assertNotIn("hunter2", blob)
        self.assertNotIn("secret password", blob)
        self.assertIn("input_hash", rec.features)

    def test_unknown_outcome_validation(self):
        rec = self.ex.explain_intent(
            "xyzzy", _FakeResult(intent="unknown", confidence=0.1,
                                 source="none", is_unknown=True,
                                 evidence=["no_rule"]))
        self.assertEqual(rec.validation, "unknown")
        self.assertIsNotNone(rec.fallback_reason)

    def test_explain_entities(self):
        ents = ent_list = __import__("brain.entities",
                                     fromlist=["x"]).extract(
            "open file.txt")
        rec = self.ex.explain_entities("open file.txt", ents)
        self.assertEqual(rec.task, "entity")
        self.assertIn("file_path", rec.features["entity_types"])

    def test_calibrated_flag_after_fit(self):
        self.ex.calibrator.fit(
            [{"confidence": 0.9, "correct": True}] * 40)
        rec = self.ex.explain_intent("hi", _FakeResult())
        self.assertTrue(rec.calibrated)
        self.assertIsNotNone(rec.calibrated_confidence)

    def test_confidence_not_correctness(self):
        # high confidence can still be wrong — fields stay separate
        rec = self.ex.explain_intent(
            "hi", _FakeResult(confidence=0.99))
        self.assertIsNone(rec.correct)   # not asserted
        self.assertEqual(rec.validation, "ok")

    def test_accuracy_by_confidence_waits_for_labels(self):
        r = self.ex.accuracy_by_confidence()
        self.assertEqual(r["n"], 0)

    def test_reliability_after_labels(self):
        for i in range(10):
            rec = self.ex.explain_intent(f"t{i}", _FakeResult(
                confidence=0.9))
            rec.correct = i < 8   # 80% correct at 0.9 conf
        r = self.ex.accuracy_by_confidence()
        self.assertEqual(r["n"], 10)

    def test_debug_summary_compact(self):
        for i in range(15):
            self.ex.explain_intent(f"t{i}", _FakeResult())
        s = self.ex.debug_summary(last_n=5)
        self.assertEqual(len(s["recent"]), 5)
        self.assertIn("calibration_error", s)


if __name__ == "__main__":
    unittest.main()
