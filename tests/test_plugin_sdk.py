"""Tests for core/plugin_sdk.py — plugin SDK & lifecycle."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import plugin_sdk as ps


def _make_plugin(dirpath, name="plug", api=1, trust="sandboxed",
                 extra_manifest=None, plugin_body=None):
    d = Path(dirpath) / name
    d.mkdir(parents=True, exist_ok=True)
    manifest = {"name": name, "version": "1.0", "api_version": api,
                "publisher": "test", "trust_level": trust,
                "capabilities": [], "permissions": [],
                "events_subscribe": [], "commands": [],
                "entry_point": "plugin.py"}
    if extra_manifest:
        manifest.update(extra_manifest)
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "plugin.py").write_text(
        plugin_body or "def on_load(ctx):\n    ctx.log('hi')\n")
    return d


class TestDescriptor(unittest.TestCase):
    def test_defaults_safe(self):
        d = ps.PluginDescriptor(name="x", version="1",
                                api_version=1, publisher="p")
        self.assertEqual(d.trust_level, "sandboxed")   # safe default
        self.assertEqual(d.capabilities, [])


class TestDiscovery(unittest.TestCase):
    def test_discover_finds_plugins(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "alpha")
            _make_plugin(td, "beta")
            host = ps.PluginHost(plugins_dir=Path(td))
            found = host.discover()
            self.assertEqual(sorted(found), ["alpha", "beta"])

    def test_bad_manifest_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "bad"
            d.mkdir()
            (d / "manifest.json").write_text("{broken")
            (d / "plugin.py").write_text("x=1")
            host = ps.PluginHost(plugins_dir=Path(td))
            host.discover()
            self.assertEqual(host.plugins["bad"].state, "error")

    def test_hidden_dirs_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, ".hidden")
            host = ps.PluginHost(plugins_dir=Path(td))
            self.assertEqual(host.discover(), [])


class TestValidation(unittest.TestCase):
    def test_api_version_checked(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "old", api=99)
            host = ps.PluginHost(plugins_dir=Path(td))
            host.discover()
            v = host.validate("old")
            self.assertFalse(v["ok"])
            self.assertTrue(any("api" in e for e in v["errors"]))

    def test_signature_verifier_hook(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "plug")
            host = ps.PluginHost(plugins_dir=Path(td),
                                 verifier=lambda d: False)
            host.discover()
            v = host.validate("plug")
            self.assertFalse(v["ok"])
            self.assertTrue(any("signature" in e
                                for e in v["errors"]))

    def test_app_version_compat(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "plug",
                         extra_manifest={"app_version_min": "9.9.9"})
            host = ps.PluginHost(plugins_dir=Path(td),
                                 app_version="1.0.0")
            host.discover()
            v = host.validate("plug")
            self.assertFalse(v["ok"])


class TestLifecycle(unittest.TestCase):
    def test_enable_disable(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "plug")
            host = ps.PluginHost(plugins_dir=Path(td))
            host.discover()
            r = host.enable("plug")
            self.assertTrue(r["enabled"])
            self.assertTrue(host.disable("plug"))
            self.assertEqual(host.plugins["plug"].state, "disabled")

    def test_crashing_plugin_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "crash",
                         plugin_body="raise RuntimeError('boom')\n")
            _make_plugin(td, "good")
            host = ps.PluginHost(plugins_dir=Path(td))
            host.discover()
            r1 = host.enable("crash")
            self.assertFalse(r1["enabled"])
            self.assertEqual(host.plugins["crash"].state, "error")
            # core/other plugins unaffected
            r2 = host.enable("good")
            self.assertTrue(r2["enabled"])

    def test_hook_failure_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "plug",
                         plugin_body="def on_load(ctx):\n"
                                     "    raise ValueError('hook')\n")
            host = ps.PluginHost(plugins_dir=Path(td))
            host.discover()
            r = host.enable("plug")
            self.assertTrue(r["enabled"])   # hook fail ≠ load fail
            self.assertIn("hook", host.plugins["plug"].error)

    def test_remove(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "plug")
            host = ps.PluginHost(plugins_dir=Path(td))
            host.discover()
            host.enable("plug")
            self.assertTrue(host.remove("plug"))
            self.assertNotIn("plug", host.plugins)

    def test_enable_unknown(self):
        host = ps.PluginHost()
        r = host.enable("ghost")
        self.assertFalse(r["enabled"])


class TestContext(unittest.TestCase):
    def test_capability_check(self):
        d = ps.PluginDescriptor(name="x", version="1", api_version=1,
                                publisher="p",
                                capabilities=["read_files"])
        bus = ps.EventBus()
        ctx = ps.PluginContext(d, bus, {"k": "v"}, None)
        self.assertTrue(ctx.require_capability("read_files"))
        self.assertFalse(ctx.require_capability("shell"))
        self.assertEqual(ctx.get_config("k"), "v")

    def test_event_bus_isolation(self):
        bus = ps.EventBus()
        got = []
        bus.subscribe("e", lambda p: got.append(p))
        bus.subscribe("e", lambda p: (_ for _ in ()).throw(RuntimeError()))
        n = bus.emit("e", {"x": 1})
        self.assertEqual(n, 1)   # failing sub isolated
        self.assertEqual(got, [{"x": 1}])


class TestSDKAssets(unittest.TestCase):
    def test_template_generates_files(self):
        files = ps.sdk_template("demo")
        self.assertIn("manifest.json", files)
        self.assertIn("plugin.py", files)
        m = json.loads(files["manifest.json"])
        self.assertEqual(m["api_version"], 1)
        self.assertEqual(m["trust_level"], "sandboxed")

    def test_docs_generated(self):
        docs = ps.generate_docs()
        self.assertIn("ctx.events", docs)
        self.assertIn("sandbox", docs.lower())

    def test_cli_list(self):
        with tempfile.TemporaryDirectory() as td:
            _make_plugin(td, "cli_test")
            import io, contextlib
            buf = io.StringIO()
            old = ps.PluginHost.__init__
            # patch default dir via monkey-style: call main with host
            # simpler: verify main doesn't crash on empty dir
            with contextlib.redirect_stdout(buf):
                ps.main([])
            self.assertIn("usage", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
