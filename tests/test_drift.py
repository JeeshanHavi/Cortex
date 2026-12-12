"""Tests for brain/neural/drift.py — drift detection & retraining."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural import drift as dr


def _feed(monitor, n, version="1.0", conf=0.9, words=("hello there",
             "play music", "set alarm"), error_rate=0.0, seed=0):
    import random
    rng = random.Random(seed)
    for i in range(n):
        text = rng.choice(words)
        err = rng.random() < error_rate
        monitor.record(version, text, conf if not err else 0.1,
                       "greeting", software_error=err)


class TestRecording(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.m = dr.DriftMonitor(str(Path(self.tmp) / "log.jsonl"),
                                 str(Path(self.tmp) / "base.json"))

    def test_record_hashes_not_text(self):
        rec = self.m.record("1.0", "secret user text", 0.9, "greeting")
        self.assertIsNone(rec.retained_text)          # privacy default
        self.assertNotIn("secret", rec.input_hash)
        self.assertEqual(len(rec.input_text if hasattr(rec, "input_text")
                             else rec.input_hash), 16)

    def test_retain_examples_opt_in(self):
        m2 = dr.DriftMonitor(str(Path(self.tmp) / "l2.jsonl"),
                             str(Path(self.tmp) / "b2.json"),
                             retain_examples=True)
        rec = m2.record("1.0", "keep me", 0.9, "x")
        self.assertEqual(rec.retained_text, "keep me")


class TestBaselineAndDrift(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.m = dr.DriftMonitor(str(Path(self.tmp) / "log.jsonl"),
                                 str(Path(self.tmp) / "base.json"))

    def test_baseline_requires_min_samples(self):
        _feed(self.m, 10)
        with self.assertRaises(dr.DriftError):
            self.m.establish_baseline()

    def test_no_baseline_status(self):
        _feed(self.m, 30)
        self.assertEqual(self.m.evaluate()["status"], "no_baseline")

    def test_stable_data_no_alert(self):
        _feed(self.m, 100, seed=1)
        self.m.establish_baseline()
        _feed(self.m, 50, seed=1)   # same distribution continues
        ev = self.m.evaluate()
        self.assertEqual(ev["status"], "ok")
        self.assertEqual(ev["cause"], "none")

    def test_software_failure_detected(self):
        _feed(self.m, 100, seed=2)
        self.m.establish_baseline()
        _feed(self.m, 50, error_rate=0.5, seed=3)   # half fail
        ev = self.m.evaluate()
        self.assertEqual(ev["cause"], "software_failure")

    def test_label_drift_detected(self):
        _feed(self.m, 100, words=("a b", "c d"), seed=4)
        self.m.establish_baseline()
        # sudden label distribution shift
        for _ in range(50):
            self.m.record("1.0", "new thing", 0.9, "different_label")
        ev = self.m.evaluate()
        self.assertIn(ev["cause"], ("distribution_drift",
                                    "user_behavior_change"))

    def test_low_confidence_alone_not_alert(self):
        _feed(self.m, 100, conf=0.9, seed=5)
        self.m.establish_baseline()
        _feed(self.m, 50, conf=0.85, seed=5)   # small shift, same labels
        ev = self.m.evaluate()
        # confidence delta 0.05 < CONF_DELTA 0.15 → no drift alert
        self.assertNotEqual(ev.get("cause"), "distribution_drift")

    def test_missing_labels_no_false_degradation(self):
        _feed(self.m, 100, seed=6)
        self.m.establish_baseline()
        # new predictions WITHOUT validated labels → accuracy unknown,
        # must not fabricate degradation
        _feed(self.m, 50, seed=7)
        ev = self.m.evaluate()
        self.assertNotEqual(ev["cause"], "quality_degradation")

    def test_validated_accuracy_degradation(self):
        # baseline with good validated accuracy
        for i in range(100):
            self.m.record("1.0", f"text {i}", 0.9, "correct",
                          validated_label="correct")
        self.m.establish_baseline()
        # degraded window: mostly wrong (validated)
        for i in range(50):
            self.m.record("1.0", f"text {i}", 0.9, "wrong",
                          validated_label="correct")
        ev = self.m.evaluate()
        self.assertEqual(ev["cause"], "quality_degradation")

    def test_unvalidated_feedback_excluded(self):
        for i in range(100):
            self.m.record("1.0", f"t{i}", 0.9, "pred")
        self.m.establish_baseline()
        for i in range(50):
            self.m.record("1.0", f"t{i}", 0.9, "pred",
                          validated_label=None)   # not validated
        ev = self.m.evaluate()
        self.assertIsNone(ev["metrics"]["validated_accuracy"])


class TestCurationAndRetrain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.m = dr.DriftMonitor(str(Path(self.tmp) / "log.jsonl"),
                                 str(Path(self.tmp) / "base.json"))

    def test_curate_requires_reviewer(self):
        with self.assertRaises(dr.DriftError):
            self.m.curate([{"text": "t", "label": "a"}], reviewer="")

    def test_curate_filters_invalid(self):
        out = self.m.curate([
            {"text": "t1", "label": "a"},
            {"text": "", "label": "b"},          # dropped
            {"label": "c"},                       # dropped
        ], reviewer="jeesh")
        self.assertEqual(out["n"], 1)
        self.assertEqual(out["examples"][0]["reviewer"], "jeesh")

    def test_leakage_check(self):
        r = self.m.check_leakage(["hello world", "foo"],
                                 ["hello world", "bar"])
        self.assertFalse(r["leakage_free"])
        self.assertEqual(r["n_overlap"], 1)
        r2 = self.m.check_leakage(["a"], ["b"])
        self.assertTrue(r2["leakage_free"])

    def test_retrain_candidate_gate(self):
        curated = {"examples": [{"text": "t", "label": "a"}]}
        # candidate worse than baseline → not promotable
        r = self.m.retrain_candidate(
            curated,
            train_fn=lambda recs: "model_v2",
            eval_fn=lambda m: 0.80,
            baseline_acc=0.90)
        self.assertFalse(r["promotable"])
        # candidate better → promotable but lifecycle still applies
        r2 = self.m.retrain_candidate(
            curated, train_fn=lambda r: "m", eval_fn=lambda m: 0.95,
            baseline_acc=0.90)
        self.assertTrue(r2["promotable"])
        self.assertIn("registry", r2["note"])

    def test_empty_curated_rejected(self):
        with self.assertRaises(dr.DriftError):
            self.m.retrain_candidate({"examples": []},
                                     train_fn=lambda r: None,
                                     eval_fn=lambda m: 0,
                                     baseline_acc=0.5)


if __name__ == "__main__":
    unittest.main()
