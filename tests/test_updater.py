"""Tests for core/updater.py — secure updates & plugins."""
import hashlib
import hmac
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import updater as up

KEY = b"test-trusted-key-32bytes-padded!!"


def _manifest(**kw):
    base = dict(name="plug1", version="1.0", api_version=1,
                publisher="dev", permissions=[], dependencies=[],
                entry_points=[], files=["main.py"])
    base.update(kw)
    m = up.PluginManifest(**base)
    m.signature = up.sign(m, KEY)
    return m


class TestSignature(unittest.TestCase):
    def test_valid_signature(self):
        m = _manifest()
        self.assertTrue(up.verify_signature(m, KEY))

    def test_tampered_manifest_fails(self):
        m = _manifest()
        m.version = "9.9"   # tamper after signing
        self.assertFalse(up.verify_signature(m, KEY))

    def test_wrong_key_fails(self):
        m = _manifest()
        self.assertFalse(up.verify_signature(m, b"wrong-key"))

    def test_unsigned_fails(self):
        m = up.PluginManifest(name="x", version="1", api_version=1,
                              publisher="p")
        self.assertFalse(up.verify_signature(m, KEY))


class TestVerify(unittest.TestCase):
    def setUp(self):
        self.pm = up.PluginManager(trusted_key=KEY)

    def test_valid_plugin_ok(self):
        r = self.pm.verify_plugin(_manifest())
        self.assertTrue(r["ok"])
        self.assertFalse(r["requires_approval"])

    def test_api_version_mismatch(self):
        r = self.pm.verify_plugin(_manifest(api_version=99))
        self.assertFalse(r["ok"])
        self.assertTrue(any("api_version" in e for e in r["errors"]))

    def test_bad_signature_rejected(self):
        m = _manifest()
        m.signature = "deadbeef" * 8
        r = self.pm.verify_plugin(m)
        self.assertFalse(r["ok"])

    def test_traversal_path_rejected(self):
        r = self.pm.verify_plugin(
            _manifest(files=["../evil.py", "ok.py"]))
        self.assertFalse(r["ok"])
        self.assertTrue(any("unsafe path" in e for e in r["errors"]))

    def test_absolute_path_rejected(self):
        r = self.pm.verify_plugin(_manifest(files=["C:/Windows/x.dll"]))
        self.assertFalse(r["ok"])

    def test_unsatisfied_dependency(self):
        r = self.pm.verify_plugin(_manifest(dependencies=["torch"]))
        self.assertFalse(r["ok"])
        self.assertTrue(any("torch" in e for e in r["errors"]))

    def test_sensitive_permissions_flagged(self):
        m = _manifest(permissions=["file_read", "shell_exec",
                                   "network"])
        r = self.pm.verify_plugin(m)
        self.assertTrue(r["requires_approval"])
        self.assertIn("shell_exec", r["sensitive_permissions"])
        self.assertIn("network", r["sensitive_permissions"])


class TestInstall(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        self.payload = root / "payload"
        self.payload.mkdir()
        (self.payload / "main.py").write_text("print('hi')")
        self.pm = up.PluginManager(
            plugins_dir=root / "plugins",
            trusted_key=KEY)

    def tearDown(self):
        self.td.cleanup()

    def test_install_success(self):
        r = self.pm.install_plugin(_manifest(), self.payload)
        self.assertTrue(r["installed"])
        self.assertTrue((self.pm.plugins_dir / "plug1"
                         / "manifest.json").exists())

    def test_sensitive_needs_approval(self):
        m = _manifest(permissions=["subprocess"])
        r = self.pm.install_plugin(m, self.payload)
        self.assertFalse(r["installed"])
        self.assertTrue(r["requires_approval"])
        self.assertIn("subprocess", r["sensitive_permissions"])
        # with approval → installs
        r2 = self.pm.install_plugin(m, self.payload,
                                    approve_sensitive=True)
        self.assertTrue(r2["installed"])

    def test_missing_payload_file_rolls_back(self):
        m = _manifest(files=["main.py", "ghost.py"])
        r = self.pm.install_plugin(m, self.payload)
        self.assertFalse(r["installed"])
        # nothing left behind
        self.assertFalse((self.pm.plugins_dir / "plug1").exists())

    def test_unverified_plugin_not_installed(self):
        m = _manifest()
        m.signature = "bad" * 16
        r = self.pm.install_plugin(m, self.payload)
        self.assertFalse(r["installed"])

    def test_upgrade_replaces(self):
        self.pm.install_plugin(_manifest(), self.payload)
        m2 = _manifest(version="2.0")
        r = self.pm.install_plugin(m2, self.payload)
        self.assertTrue(r["installed"])
        mf = json.loads((self.pm.plugins_dir / "plug1"
                         / "manifest.json").read_text())
        self.assertEqual(mf["version"], "2.0")

    def test_interrupted_install_recovered(self):
        # simulate crashed staging dir
        stage = self.pm.staging_dir / "plug1"
        stage.mkdir(parents=True)
        (stage / "partial.py").write_text("x")
        pm2 = up.PluginManager(plugins_dir=self.pm.plugins_dir,
                               trusted_key=KEY)
        self.assertFalse(stage.exists())   # cleaned on init


class TestUpdateManager(unittest.TestCase):
    def test_no_fetcher_unavailable(self):
        um = up.UpdateManager()
        r = um.check_update()
        self.assertFalse(r["available"])
        self.assertIn("no update fetcher", r["reason"])

    def test_fetcher_down_graceful(self):
        def fetcher(url, timeout):
            raise ConnectionError("server down")
        um = up.UpdateManager(fetcher=fetcher)
        r = um.check_update()
        self.assertFalse(r["available"])
        self.assertIn("unavailable", r["reason"])

    def test_update_available(self):
        um = up.UpdateManager(fetcher=lambda u, timeout: {
            "version": "2.0", "url": "http://x", "notes": "fix"})
        r = um.check_update()
        self.assertTrue(r["available"])
        self.assertEqual(r["version"], "2.0")

    def test_apply_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "upd.zip"
            with zipfile.ZipFile(zpath, "w") as z:
                z.writestr("f.txt", "data")
            um = up.UpdateManager(app_dir=Path(td) / "app")
            r = um.apply_update(zpath, "0" * 64)
            self.assertFalse(r["applied"])
            self.assertIn("hash mismatch", r["reason"])

    def test_apply_valid_stages(self):
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "upd.zip"
            with zipfile.ZipFile(zpath, "w") as z:
                z.writestr("v2.txt", "new version")
            sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
            um = up.UpdateManager(app_dir=Path(td) / "app")
            r = um.apply_update(zpath, sha)
            self.assertTrue(r["applied"])
            self.assertIn("staged", r)
            self.assertIn("backup", r)

    def test_rollback_no_backup(self):
        um = up.UpdateManager()
        r = um.rollback(Path("/nonexistent/backup"))
        self.assertFalse(r["rolled_back"])


if __name__ == "__main__":
    unittest.main()
