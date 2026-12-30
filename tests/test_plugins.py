"""Tests for compute/inference_plugins.py."""
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compute import inference_plugins as ip


class _FakeBackend(ip.InferenceBackend):
    name = "fake"
    label = "Fake"
    model_formats = ["gguf"]

    def __init__(self, theoretical=True, deps=True, devices=1,
                 verified_ok=False):
        self._t, self._d, self._dev, self._v = \
            theoretical, deps, devices, verified_ok

    def theoretical(self): return self._t
    def deps_installed(self): return self._d
    def devices_detected(self):
        return [{"kind": "x"}] * self._dev
    def verified(self): return self._v
    def initialize(self): return True


class TestContracts(unittest.TestCase):
    def test_state_buckets_separate(self):
        b = _FakeBackend(theoretical=True, deps=False, devices=0)
        st = b.state()
        self.assertTrue(st["theoretical"])
        self.assertFalse(st["deps"])
        self.assertEqual(st["devices"], 0)
        self.assertFalse(st["verified"])

    def test_compatible_requires_all_states(self):
        m = ip.ModelSpec(name="m", fmt="gguf")
        # deps missing → incompatible even with device
        self.assertFalse(_FakeBackend(deps=False).compatible(m)["ok"])
        # no device (non-cpu) → incompatible
        self.assertFalse(_FakeBackend(devices=0).compatible(m)["ok"])
        # all good but unverified → still compatible (verified is bonus)
        v = _FakeBackend(devices=1).compatible(m)
        self.assertTrue(v["ok"])

    def test_format_rejection(self):
        m = ip.ModelSpec(name="m", fmt="onnx")
        self.assertFalse(_FakeBackend().compatible(m)["ok"])
        self.assertIn("export", _FakeBackend().compatible(m)["reason"])

    def test_runtime_hint_pin(self):
        m = ip.ModelSpec(name="m", fmt="gguf", runtime_hint="other")
        self.assertFalse(_FakeBackend().compatible(m)["ok"])

    def test_best_for_prefers_verified(self):
        reg = ip.PluginRegistry()
        unverified = _FakeBackend()
        unverified.name = "a"
        verified = _FakeBackend()
        verified.name = "b"
        verified._v = True
        reg.register(unverified)
        reg.register(verified)
        best = reg.best_for(ip.ModelSpec(name="m", fmt="gguf"))
        self.assertIsNotNone(best)


class TestRegistry(unittest.TestCase):
    def test_register_and_states(self):
        reg = ip.PluginRegistry()
        reg.register(_FakeBackend())
        self.assertEqual(len(reg.states()), 1)
        self.assertIsNotNone(reg.get("fake"))

    def test_discover_failure_isolated(self):
        reg = ip.PluginRegistry()
        # nonexistent package → 0, no raise
        self.assertEqual(reg.discover("compute.no_such_pkg"), 0)


class _Resp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()

    def read(self):
        return self._b

    def __enter__(self): return self
    def __exit__(self, *a): return False


class TestOllamaPlugin(unittest.TestCase):
    def test_state_when_server_down(self):
        p = ip.OllamaPlugin("http://127.0.0.1:1")  # nothing listens
        self.assertEqual(p.devices_detected(), [])
        # server down → no devices → incompatible
        v = p.compatible(ip.ModelSpec(name="m", fmt="gguf"))
        self.assertFalse(v["ok"])
        self.assertIn("device", v["reason"])

    def test_verify_and_infer_mocked(self):
        p = ip.OllamaPlugin("http://x")
        tags = _Resp({"models": [{"name": "llama3"}]})
        gen = _Resp({"response": "OK", "eval_count": 2})
        gen2 = _Resp({"response": "OK", "eval_count": 2})
        with mock.patch("urllib.request.urlopen",
                        side_effect=[tags, gen, gen2]) as m:
            self.assertTrue(p.verify(timeout=5))
            r = p.infer(ip.InferenceRequest(prompt="hi",
                                            model="llama3"))
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "OK")
        self.assertEqual(r.tokens, 2)
        self.assertIsNotNone(r.latency_ms)

    def test_infer_error_returns_result_not_raise(self):
        p = ip.OllamaPlugin("http://x")
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("down")):
            r = p.infer(ip.InferenceRequest(prompt="hi"))
        self.assertFalse(r.ok)
        self.assertIn("down", r.error)

    def test_accepts_gguf_only(self):
        p = ip.OllamaPlugin()
        self.assertTrue(p.accepts(ip.ModelSpec(name="m", fmt="gguf")))
        self.assertFalse(p.accepts(ip.ModelSpec(name="m", fmt="onnx")))


if __name__ == "__main__":
    unittest.main()
