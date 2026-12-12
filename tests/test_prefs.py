"""Tests for core/prefs.py — personalization controls."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import prefs as pf


def _store(td=None, **kw):
    path = Path(td) / "prefs.json" if td else None
    return pf.PreferenceStore(path=path, **kw)


class TestValidation(unittest.TestCase):
    def test_explicit_set_get(self):
        s = _store()
        s.set("response_style", "concise", "style")
        self.assertEqual(s.get("response_style"), "concise")

    def test_bad_category_rejected(self):
        s = _store()
        with self.assertRaises(pf.PrefError):
            s.set("x", "y", "security_settings")

    def test_reserved_key_rejected(self):
        s = _store()
        for key in ("admin_permission", "auth_token",
                    "sandbox_mode", "policy_override"):
            with self.assertRaises(pf.PrefError):
                s.set(key, "x", "style")

    def test_sensitive_attr_rejected(self):
        s = _store()
        with self.assertRaises(pf.PrefError):
            s.set("medical_history", "x", "style")
        with self.assertRaises(pf.PrefError):
            s.set("user_age", "30", "style")

    def test_sensitive_allowed_with_flag(self):
        s = _store()
        s.set("medical_history", "x", "style",
              allow_sensitive=True)
        self.assertEqual(s.get("medical_history"), "x")

    def test_inferred_requires_consent(self):
        s = _store()
        with self.assertRaises(pf.PrefError):
            s.set_inferred("likes_dark", True, "style", consent=False)
        s.set_inferred("likes_dark", True, "style", consent=True)
        self.assertEqual(s.get("likes_dark"), True)


class TestPrecedence(unittest.TestCase):
    def test_explicit_beats_inferred(self):
        s = _store()
        s.set("depth", "detailed", "depth", kind="explicit")
        s.set_inferred("depth", "brief", "depth", consent=True)
        self.assertEqual(s.get("depth"), "detailed")

    def test_inferred_set_first_explicit_wins_later(self):
        s = _store()
        s.set_inferred("depth", "brief", "depth", consent=True)
        s.set("depth", "detailed", "depth")
        self.assertEqual(s.get("depth"), "detailed")


class TestLifecycle(unittest.TestCase):
    def test_disable_enable(self):
        s = _store()
        s.set("k", "v", "style")
        s.disable("k")
        self.assertIsNone(s.get("k"))
        s.enable("k")
        self.assertEqual(s.get("k"), "v")

    def test_personalization_off_returns_none(self):
        s = _store(personalization_enabled=False)
        s.set("k", "v", "style")
        self.assertIsNone(s.get("k"))
        self.assertEqual(s.get_all(), {})

    def test_edit_makes_explicit(self):
        s = _store()
        s.set_inferred("k", "v1", "style", consent=True)
        s.edit("k", "v2")
        self.assertEqual(s.prefs["k"].kind, "explicit")
        self.assertEqual(s.get("k"), "v2")

    def test_delete(self):
        s = _store()
        s.set("k", "v", "style")
        self.assertTrue(s.delete("k"))
        self.assertIsNone(s.get("k"))
        self.assertFalse(s.delete("k"))

    def test_expiry_sweep(self):
        s = _store()
        s.set("k", "v", "style", expires_days=0)
        import time
        # force expired
        s.prefs["k"].created = time.time() - 400 * 86400
        n = s.sweep_expired()
        self.assertEqual(n, 1)
        self.assertIsNone(s.get("k"))

    def test_revalidate_extends(self):
        s = _store()
        s.set("k", "v", "style", expires_days=1)
        import time
        s.prefs["k"].created = time.time() - 2 * 86400
        s.revalidate("k")
        self.assertEqual(s.get("k"), "v")


class TestPersistence(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            s = _store(td)
            s.set("k", "v", "style")
            s2 = _store(td)
            self.assertEqual(s2.get("k"), "v")

    def test_corrupt_file_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prefs.json"
            p.write_text("{not valid json!!!", encoding="utf-8")
            s = _store(td)
            self.assertIsNotNone(s.corrupt_quarantine)
            self.assertTrue((Path(td) / "prefs.json.corrupt").exists()
                            or s.prefs == {})
            # store still usable
            s.set("k", "v", "style")
            self.assertEqual(s.get("k"), "v")

    def test_export_import(self):
        s1 = _store()
        s1.set("style", "brief", "style")
        data = s1.export()
        s2 = _store()
        s2.import_data(data)
        self.assertEqual(s2.get("style"), "brief")


if __name__ == "__main__":
    unittest.main()
