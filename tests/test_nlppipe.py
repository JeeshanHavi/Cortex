"""Tests for brain/neural/nlppipe.py — modular NLP pipeline."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural import nlppipe as np_


class TestNormalizeAndSegment(unittest.TestCase):
    def setUp(self):
        self.pipe = np_.NLPPipeline()

    def test_normalize_whitespace(self):
        self.assertEqual(self.pipe.normalize("  a   b\t c  "), "a b c")

    def test_no_normalize_config(self):
        p = np_.NLPPipeline(np_.PipelineConfig(normalize=False))
        self.assertEqual(p.normalize("  a   b  "), "  a   b  ")

    def test_sentence_split(self):
        sents = self.pipe.sentence_segment("Hi there. How are you? Fine!")
        self.assertGreaterEqual(len(sents), 2)

    def test_empty_and_unicode(self):
        doc = self.pipe.process("Héllo wörld — naïve café")
        self.assertTrue(doc.sentences)
        doc2 = self.pipe.process("")
        self.assertTrue(all(not s.tokens for s in doc2.sentences))


class TestTokenize(unittest.TestCase):
    def setUp(self):
        self.pipe = np_.NLPPipeline()

    def test_offsets_valid(self):
        text = "play some music now"
        toks = self.pipe.tokenize_with_offsets(text)
        for t in toks:
            self.assertEqual(text[t.start:t.end], t.text)

    def test_contractions(self):
        toks = self.pipe.tokenize_with_offsets("I don't know")
        texts = [t.text for t in toks]
        # contraction must be SPLIT (do+n't via NLTK, or don+'+t via
        # regex fallback) — never kept as one "don't" token
        self.assertNotIn("don't", texts)
        self.assertGreaterEqual(len(texts), 4)

    def test_punctuation_tokens(self):
        toks = self.pipe.tokenize_with_offsets("Hello, world!")
        texts = [t.text for t in toks]
        self.assertIn(",", texts)
        self.assertIn("!", texts)


class TestProtection(unittest.TestCase):
    def setUp(self):
        self.pipe = np_.NLPPipeline()

    def test_code_not_stemmed(self):
        doc = self.pipe.process("run my_function() please")
        flat = [t for s in doc.sentences for t in s.tokens]
        prot = [t for t in flat if t.protected]
        self.assertTrue(prot)
        self.assertIn("my_function()", prot[0].lemma)

    def test_url_protected(self):
        doc = self.pipe.process("visit https://example.com/path now")
        flat = [t for s in doc.sentences for t in s.tokens]
        prot = [t for t in flat if t.protected]
        self.assertTrue(any("example.com" in (t.lemma or "")
                            for t in prot))

    def test_normal_word_still_stemmed(self):
        doc = self.pipe.process("running quickly")
        flat = [t for s in doc.sentences for t in s.tokens]
        lemmas = [t.lemma for t in flat if t.lemma]
        self.assertTrue(any(l != "running" for l in lemmas))

    def test_stem_disabled_config(self):
        p = np_.NLPPipeline(np_.PipelineConfig(stem=False))
        doc = p.process("running")
        flat = [t for s in doc.sentences for t in s.tokens]
        self.assertTrue(all(t.lemma is None or t.lemma == t.text
                            for t in flat))


class TestMalformed(unittest.TestCase):
    def test_none_rejected(self):
        with self.assertRaises(np_.NLPPipeError):
            np_.NLPPipeline().process(None)

    def test_non_string_rejected(self):
        with self.assertRaises(np_.NLPPipeError):
            np_.NLPPipeline().process(123)

    def test_empty_string_ok(self):
        doc = np_.NLPPipeline().process("")
        self.assertIsNotNone(doc)

    def test_control_chars(self):
        doc = np_.NLPPipeline().process("hello\x00world\x07test")
        self.assertIsNotNone(doc)


class TestProvenance(unittest.TestCase):
    def test_provenance_recorded(self):
        doc = np_.NLPPipeline().process("hello world")
        self.assertIn("pipeline", doc.provenance)
        self.assertIn("config", doc.provenance)
        self.assertIn("resources", doc.provenance)

    def test_resource_status_shape(self):
        s = np_.resource_status()
        self.assertIn("missing", s)
        if "install" in s:
            self.assertIsInstance(s["install"], str)


class TestBench(unittest.TestCase):
    def test_bench_stage(self):
        p = np_.NLPPipeline()
        r = np_.bench_stage(p.normalize, ["hello world"] * 5, n=10)
        self.assertIn("stage_ms_per_text", r)
        self.assertGreaterEqual(r["n"], 1)


class TestTokensAndBoW(unittest.TestCase):
    def test_tokens_flat(self):
        p = np_.NLPPipeline()
        toks = p.tokens("running fast")
        self.assertIsInstance(toks, list)
        self.assertTrue(all(isinstance(t, str) for t in toks))

    def test_bag_words_shape(self):
        import numpy as np
        p = np_.NLPPipeline()
        bag = p.bag_words("play music", ["play", "music", "stop"])
        self.assertEqual(bag.shape, (3,))
        self.assertEqual(bag.sum(), 2)


if __name__ == "__main__":
    unittest.main()
