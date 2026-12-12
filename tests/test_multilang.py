"""Tests for brain/neural/multilang.py — multilingual NLP routing."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural import multilang as ml


class TestDetection(unittest.TestCase):
    def test_english(self):
        d = ml.detect_language("hello world this is english")
        self.assertEqual(d["language"], "en")
        self.assertEqual(d["script"], "latin")

    def test_hindi_devanagari(self):
        d = ml.detect_language("नमस्ते दुनिया यह हिन्दी है")
        self.assertEqual(d["script"], "devanagari")
        self.assertIn(d["language"], ("hi", "mr", "ne"))

    def test_chinese_cjk(self):
        d = ml.detect_language("你好世界")
        self.assertEqual(d["script"], "cjk")

    def test_russian_cyrillic(self):
        d = ml.detect_language("приветмир")
        self.assertEqual(d["script"], "cyrillic")

    def test_empty_and_no_letters(self):
        self.assertEqual(ml.detect_language("")["language"], "unknown")
        self.assertEqual(ml.detect_language("123 !!!")["language"],
                         "unknown")

    def test_mixed_detection(self):
        m = ml.detect_mixed("hello नमस्ते world")
        self.assertGreaterEqual(len(m["segments"]), 1)
        self.assertIn("dominant", m)


class TestCapability(unittest.TestCase):
    def test_english_full_support(self):
        s = ml.stage_support("en")
        self.assertEqual(s["stem"], "full")
        self.assertEqual(s["intent_dnn"], "full")
        self.assertEqual(s["pos_tag"], "full")

    def test_hindi_no_stemming(self):
        s = ml.stage_support("hi")
        self.assertEqual(s["stem"], "none")
        self.assertEqual(s["intent_dnn"], "none")
        self.assertEqual(s["pos_tag"], "none")

    def test_protection_language_agnostic(self):
        for lang in ("en", "hi", "zh", "ru"):
            self.assertEqual(ml.capability("protect_spans", lang),
                             "full")


class TestRouting(unittest.TestCase):
    def test_english_routes_all_stages(self):
        r = ml.route("play some music", task="intent")
        self.assertEqual(r.language, "en")
        self.assertEqual(r.stages["stem"], "run")
        self.assertEqual(r.stages["intent_dnn"], "run")
        self.assertFalse(r.warnings)

    def test_hindi_skips_english_only_stages(self):
        r = ml.route("नमस्ते दुनिया", task="intent")
        self.assertEqual(r.stages["stem"], "skip")
        self.assertEqual(r.stages["intent_dnn"], "skip")
        self.assertTrue(r.warnings)   # explains why
        self.assertIn("English-trained", " ".join(r.warnings))

    def test_mixed_language_warns(self):
        r = ml.route("hello नमस्ते world")
        self.assertTrue(any("mixed" in w for w in r.warnings))

    def test_no_auto_translation(self):
        r = ml.route("नमस्ते", allow_translation=False)
        self.assertFalse(r.translate)

    def test_translation_only_when_allowed(self):
        r = ml.route("नमस्ते", allow_translation=True)
        self.assertTrue(r.translate)


class TestEvalReporting(unittest.TestCase):
    def test_per_language_report(self):
        results = [
            {"language": "en", "correct": True},
            {"language": "en", "correct": False},
            {"language": "hi", "correct": True, "error": None},
            {"language": "hi", "error": "unsupported"},
        ]
        r = ml.eval_by_language(results)
        self.assertIn("en", r["per_language"])
        self.assertIn("hi", r["per_language"])
        self.assertEqual(r["per_language"]["en"]["n"], 2)
        self.assertIn("unsupported_ops", r)


if __name__ == "__main__":
    unittest.main()
