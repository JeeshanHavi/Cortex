"""Tests for compute/optadapters.py — contract tests for the
runtime-native optimization framework."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compute import optadapters as oa


class TestDiscovery(unittest.TestCase):
    def test_discover_registers_ollama(self):
        ads = oa.discover()
        self.assertIn("ollama", ads)
        self.assertIsInstance(ads["ollama"], oa.OllamaAdapter)

    def test_capabilities_typed(self):
        caps = oa.capabilities("ollama")
        self.assertTrue(caps)
        for c in caps:
            for k in ("name", "runtime", "available", "reason",
                      "config_scope", "persists", "failure_mode",
                      "resource_cost", "affects_behavior"):
                self.assertIn(k, c)

    def test_unavailable_ops_structured_not_exception(self):
        caps = oa.capabilities("ollama")
        kv = next(c for c in caps if c["name"] == "kv_cache_config")
        self.assertFalse(kv["available"])
        self.assertTrue(kv["reason"])

    def test_behavior_affecting_declared(self):
        caps = oa.capabilities("ollama")
        nc = next(c for c in caps if c["name"] == "num_ctx_clamp")
        self.assertTrue(nc["affects_behavior"])
        ka = next(c for c in caps if c["name"] == "keep_alive")
        self.assertFalse(ka["affects_behavior"])

    def test_find_by_name(self):
        c = oa.find("keep_alive", "ollama")
        self.assertIsNotNone(c)
        self.assertEqual(c["config_scope"], "session")
        self.assertIsNone(oa.find("nonexistent", "ollama"))


class TestApplyHelpers(unittest.TestCase):
    def test_apply_num_ctx_delegates_to_kvmanager(self):
        ad = oa.OllamaAdapter()
        with mock.patch("brain.kvmanager.effective_ctx",
                        return_value={"num_ctx": 4096,
                                      "warnings": ["clamped"]}):
            r = ad.apply_num_ctx({"_model": "m", "num_ctx": 8192}, 8192)
        self.assertEqual(r["options"]["num_ctx"], 4096)
        self.assertEqual(r["warnings"], ["clamped"])

    def test_apply_num_ctx_failure_returns_options(self):
        ad = oa.OllamaAdapter()
        with mock.patch("brain.kvmanager.effective_ctx",
                        side_effect=RuntimeError("x")):
            r = ad.apply_num_ctx({"num_ctx": 1024}, 1024)
        self.assertEqual(r["options"]["num_ctx"], 1024)
        self.assertTrue(r["warnings"])

    def test_apply_keep_alive(self):
        ad = oa.OllamaAdapter()
        p = ad.apply_keep_alive({}, "10m")
        self.assertEqual(p["keep_alive"], "10m")
        p2 = ad.apply_keep_alive({}, None)
        self.assertNotIn("keep_alive", p2)


class TestDocs(unittest.TestCase):
    def test_docs_markdown_generated(self):
        md = oa.docs_markdown()
        self.assertIn("ollama", md.lower())
        self.assertIn("num_ctx_clamp", md)
        self.assertIn("kv_cache_config", md)

    def test_export_docs_writes_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = oa.export_docs(Path(d) / "caps.md")
            self.assertTrue(p.exists())
            self.assertIn("keep_alive", p.read_text("utf-8"))


class TestCustomAdapter(unittest.TestCase):
    def test_register_custom_runtime(self):
        class Fake(oa.RuntimeAdapter):
            runtime = "fake_rt"
            def capabilities(self):
                return [oa.Capability(name="x", runtime="fake_rt",
                                      available=True)]
        oa.register(Fake())
        try:
            caps = oa.capabilities("fake_rt")
            self.assertEqual(caps[0]["name"], "x")
        finally:
            oa._ADAPTERS.pop("fake_rt", None)


if __name__ == "__main__":
    unittest.main()
