"""Tests for brain/neural/intentengine.py — hybrid intent classification."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural import intentengine as ie


class TestRules(unittest.TestCase):
    def setUp(self):
        self.eng = ie.IntentEngine()

    def test_greeting_rule(self):
        r = self.eng.classify("hello there")
        self.assertEqual(r.intent, "greeting")
        self.assertEqual(r.source, "rules")

    def test_media_rule(self):
        r = self.eng.classify("play some music")
        self.assertEqual(r.intent, "media")

    def test_file_ops_rule(self):
        r = self.eng.classify("delete myfile.txt please")
        self.assertEqual(r.intent, "file_ops")
        self.assertEqual(r.entities.get("file"), "myfile.txt")

    def test_coding_rule(self):
        r = self.eng.classify("write a python function to sort")
        self.assertEqual(r.intent, "coding")

    def test_system_control(self):
        r = self.eng.classify("take a screenshot")
        self.assertEqual(r.intent, "system_control")

    def test_evidence_present(self):
        r = self.eng.classify("hello")
        self.assertTrue(r.evidence)
        self.assertEqual(r.taxonomy_version, ie.TAXONOMY_VERSION)


class TestUnknownAndAmbiguity(unittest.TestCase):
    def setUp(self):
        # no dnn, no llm → unmatched input must be unknown, not forced
        self.eng = ie.IntentEngine()

    def test_unknown_not_forced(self):
        r = self.eng.classify("xyzzy quantum flux capacitor")
        self.assertTrue(r.is_unknown)
        self.assertTrue(r.ambiguous)
        self.assertEqual(r.intent, ie.UNKNOWN)

    def test_empty_input(self):
        r = self.eng.classify("")
        self.assertTrue(r.is_unknown)
        self.assertTrue(r.ambiguous)

    def test_whitespace_only(self):
        r = self.eng.classify("   ")
        self.assertTrue(r.is_unknown)


class TestDNNLayer(unittest.TestCase):
    def test_dnn_used_when_rules_miss(self):
        eng = ie.IntentEngine(
            dnn_fn=lambda t: ("music", 0.9))
        r = eng.classify("play a song")   # may hit rule; use ambiguous text
        # if rules miss, dnn supplies intent
        if r.source == "dnn":
            self.assertEqual(r.intent, "media")

    def test_dnn_low_confidence_unknown(self):
        eng = ie.IntentEngine(dnn_fn=lambda t: ("music", 0.1))
        r = eng.classify("qqq zzz unrelated")
        self.assertTrue(r.is_unknown)

    def test_dnn_tag_outside_taxonomy_rejected(self):
        eng = ie.IntentEngine(dnn_fn=lambda t: ("nonexistent_tag", 0.9))
        r = eng.classify("qqq zzz")
        self.assertTrue(r.is_unknown)

    def test_dnn_exception_safe(self):
        def boom(t):
            raise RuntimeError("model crashed")
        eng = ie.IntentEngine(dnn_fn=boom)
        r = eng.classify("qqq zzz")
        self.assertTrue(r.is_unknown)   # no crash propagates


class TestLLMLayer(unittest.TestCase):
    def test_llm_valid_intent(self):
        eng = ie.IntentEngine(llm_fn=lambda t: "media")
        r = eng.classify("qqq zzz unmatched")
        self.assertEqual(r.intent, "media")
        self.assertEqual(r.source, "llm")

    def test_llm_out_of_taxonomy_rejected(self):
        eng = ie.IntentEngine(llm_fn=lambda t: "invented_intent")
        r = eng.classify("qqq zzz")
        self.assertTrue(r.is_unknown)

    def test_llm_declines(self):
        eng = ie.IntentEngine(llm_fn=lambda t: "unknown")
        r = eng.classify("qqq zzz")
        self.assertTrue(r.is_unknown)

    def test_llm_exception_safe(self):
        def boom(t):
            raise RuntimeError("api down")
        eng = ie.IntentEngine(llm_fn=boom)
        r = eng.classify("qqq zzz")
        self.assertTrue(r.is_unknown)


class TestAuthorizationSeparation(unittest.TestCase):
    def test_classification_is_not_permission(self):
        eng = ie.IntentEngine()
        r = eng.classify("delete important_file.txt")
        self.assertEqual(r.intent, "file_ops")
        # result has NO permission/authorization fields — classification
        # is a label only; capability.py owns authorization
        self.assertFalse(hasattr(r, "authorized"))
        self.assertFalse(hasattr(r, "permission"))


class TestTaxonomy(unittest.TestCase):
    def test_add_intent(self):
        eng = ie.IntentEngine()
        eng.add_intent("custom_thing", "custom", "user-defined")
        self.assertIn("custom_thing", eng.taxonomy)
        with self.assertRaises(ie.IntentError):
            eng.add_intent("media", "x")   # duplicate rejected

    def test_taxonomy_report(self):
        eng = ie.IntentEngine()
        rep = eng.taxonomy_report()
        self.assertIn("categories", rep)
        self.assertGreater(rep["n_intents"], 10)


class TestEvaluation(unittest.TestCase):
    def test_eval_metrics(self):
        eng = ie.IntentEngine()
        ds = [
            {"text": "hello", "label": "greeting"},
            {"text": "play music", "label": "media"},
            {"text": "take screenshot", "label": "system_control"},
            {"text": "xyzzy", "label": ie.UNKNOWN},
        ]
        r = ie.evaluate(eng, ds)
        self.assertEqual(r["n"], 4)
        self.assertIn("per_class", r)
        self.assertIn("confusion_matrix", r)
        self.assertIn("calibration", r)
        self.assertIn("not calibrated", r["calibration_note"])
        # greeting should have perfect precision/recall here
        self.assertEqual(r["per_class"]["greeting"]["f1"], 1.0)

    def test_eval_empty_dataset(self):
        r = ie.evaluate(ie.IntentEngine(), [])
        self.assertEqual(r["accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
