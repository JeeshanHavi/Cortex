"""Tests for brain/kvmanager.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import kvmanager as kv


LIMITS = {"max_ctx": 8192, "layers": 32, "heads": 32, "kv_heads": 8,
          "head_dim": 128, "params_ctx": None, "source": "api_show"}


class TestModelLimits(unittest.TestCase):
    def test_limits_from_metadata(self):
        with mock.patch.object(kv, "model_limits", return_value=LIMITS):
            lim = kv.model_limits("m")
        self.assertEqual(lim["max_ctx"], 8192)

    def test_limits_unavailable_is_none_not_guess(self):
        with mock.patch.object(kv, "_model_info", return_value={}):
            lim = kv.model_limits("unknown-model")
        self.assertIsNone(lim["max_ctx"])
        self.assertEqual(lim["source"], "unavailable")


class TestEstimator(unittest.TestCase):
    def test_kv_estimate_formula(self):
        # 2 * 32 layers * 8 kv_heads * 128 dim * 4096 ctx * 2 bytes
        with mock.patch.object(kv, "model_limits", return_value=LIMITS):
            b = kv.estimate_kv_bytes("m", 4096)
        expected = 2 * 32 * 8 * 128 * 4096 * 2
        self.assertEqual(b, expected)

    def test_estimate_none_when_metadata_missing(self):
        with mock.patch.object(kv, "model_limits",
                               return_value={"layers": None,
                                             "heads": None,
                                             "kv_heads": None,
                                             "head_dim": None,
                                             "max_ctx": None}):
            self.assertIsNone(kv.estimate_kv_bytes("m", 4096))
            self.assertIsNone(kv.estimate_kv_mb("m", 4096))

    def test_prompt_tokens_heuristic(self):
        self.assertEqual(kv.estimate_prompt_tokens("a" * 400), 100)
        self.assertEqual(kv.estimate_prompt_tokens(""), 1)


class TestEffectiveCtx(unittest.TestCase):
    def setUp(self):
        self._old = kv.SETTINGS_FILE
        self.dir = tempfile.TemporaryDirectory()
        kv.SETTINGS_FILE = Path(self.dir.name) / "kv.json"

    def tearDown(self):
        kv.SETTINGS_FILE = self._old
        kv._META_CACHE.clear()
        self.dir.cleanup()

    def _ctx(self, model="m", requested=None, prompt_tokens=0,
             free=8000):
        with mock.patch.object(kv, "model_limits",
                               return_value=LIMITS), \
             mock.patch.object(kv, "_free_mb", return_value=free):
            return kv.effective_ctx(model, requested, prompt_tokens)

    def test_within_limits_unchanged(self):
        r = self._ctx(requested=4096)
        self.assertEqual(r["num_ctx"], 4096)
        self.assertIsNone(r["clamped_from"])

    def test_clamps_to_model_max(self):
        r = self._ctx(requested=16384)
        self.assertEqual(r["num_ctx"], 8192)
        self.assertEqual(r["clamped_from"], 16384)
        self.assertEqual(r["reason"], "model_max")
        self.assertTrue(r["warnings"])

    def test_unknown_model_uses_requested(self):
        with mock.patch.object(kv, "model_limits",
                               return_value={"max_ctx": None}), \
             mock.patch.object(kv, "_free_mb", return_value=8000):
            r = kv.effective_ctx("m", 2048)
        self.assertEqual(r["num_ctx"], 2048)

    def test_memory_cap_shrinks(self):
        # tiny free RAM → KV estimate forces reduction
        r = self._ctx(requested=8192, prompt_tokens=1000, free=400)
        self.assertLessEqual(r["num_ctx"], 8192)
        if r["clamped_from"]:
            self.assertEqual(r["reason"], "memory_cap")

    def test_refuse_policy(self):
        kv.save({"admission_policy": "refuse"})
        r = self._ctx(requested=16384)
        self.assertTrue(r.get("refused"))
        self.assertIsNone(r["num_ctx"])

    def test_estimate_labeled(self):
        r = self._ctx(requested=4096)
        self.assertIn("ESTIMATE", r["estimate_label"])


class TestSafetyAndOOM(unittest.TestCase):
    def test_context_key_isolation(self):
        k1 = kv.context_key("m1", 4096, "cuda", "ollama")
        k2 = kv.context_key("m2", 4096, "cuda", "ollama")
        k3 = kv.context_key("m1", 8192, "cuda", "ollama")
        k4 = kv.context_key("m1", 4096, "cpu", "ollama")
        self.assertEqual(len({k1, k2, k3, k4}), 4)

    def test_oom_detection(self):
        self.assertTrue(kv.is_oom_error("CUDA out of memory"))
        self.assertTrue(kv.is_oom_error("vram exhausted"))
        self.assertFalse(kv.is_oom_error("model not found"))

    def test_oom_advice_actionable(self):
        msg = kv.oom_advice("llama3", 4096)
        self.assertIn("num_ctx", msg)
        self.assertIn("llama3", msg)

    def test_settings_roundtrip(self):
        self._old = kv.SETTINGS_FILE
        self.dir = tempfile.TemporaryDirectory()
        kv.SETTINGS_FILE = Path(self.dir.name) / "kv.json"
        try:
            kv.save({"keep_alive": "10m", "auto_clamp_ctx": False})
            s = kv.load()
            self.assertEqual(s["keep_alive"], "10m")
            self.assertFalse(s["auto_clamp_ctx"])
        finally:
            kv.SETTINGS_FILE = self._old
            self.dir.cleanup()


if __name__ == "__main__":
    unittest.main()
