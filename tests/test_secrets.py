"""Tests for core/secrets.py — secrets vault & credential lifecycle."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import secrets as sec


class _FakeBackend:
    """In-memory backend for tests — stands in for keyring/DPAPI."""
    name = "fake"

    def __init__(self):
        self.store = {}

    def set(self, service, key, value):
        self.store[(service, key)] = value

    def get(self, service, key):
        return self.store.get((service, key))

    def delete(self, service, key):
        self.store.pop((service, key), None)


def _vault():
    return sec.SecretsVault(backend=_FakeBackend())


class TestCRUD(unittest.TestCase):
    def setUp(self):
        self.v = _vault()

    def test_set_get_delete(self):
        self.v.set("openai", "main", "sk-abc1234567890", validate=False)
        self.assertEqual(self.v.get("openai", "main"),
                         "sk-abc1234567890")
        self.assertTrue(self.v.delete("openai", "main"))
        self.assertIsNone(self.v.get("openai", "main"))

    def test_masked_display(self):
        self.assertEqual(self.v.mask("sk-abcdef123456"), "sk-a...3456")
        self.assertEqual(self.v.mask("short"), "***")

    def test_list_shows_masked_only(self):
        self.v.set("openai", "k", "sk-abc123456789", validate=False)
        creds = self.v.list()
        self.assertEqual(len(creds), 1)
        self.assertIn("...", creds[0].masked)
        self.assertNotIn("abc123456789", creds[0].masked)

    def test_empty_secret_rejected(self):
        with self.assertRaises(sec.VaultError):
            self.v.set("openai", "k", "", validate=False)


class TestValidation(unittest.TestCase):
    def test_openai_format(self):
        ok, _ = sec.SecretsVault.validate("openai", "sk-abc123")
        self.assertTrue(ok)
        ok2, _ = sec.SecretsVault.validate("openai", "bad-key")
        self.assertFalse(ok2)

    def test_generic_min_length(self):
        ok, _ = sec.SecretsVault.validate("generic", "short")
        self.assertFalse(ok)

    def test_validation_blocks_set(self):
        v = _vault()
        with self.assertRaises(sec.VaultError):
            v.set("openai", "k", "not-an-openai-key")


class TestRedaction(unittest.TestCase):
    def test_redact_known_secret(self):
        v = _vault()
        v.set("openai", "k", "sk-supersecretvalue123", validate=False)
        out = v.redact("error: key sk-supersecretvalue123 failed")
        self.assertNotIn("supersecretvalue123", out)
        self.assertIn("[REDACTED", out)

    def test_redact_key_pattern(self):
        v = _vault()
        out = v.redact("token: sk-proj-abcdef1234567890 here")
        self.assertNotIn("abcdef1234567890", out)


class TestLifecycle(unittest.TestCase):
    def test_rotate(self):
        v = _vault()
        v.set("openai", "k", "sk-old123456789", validate=False)
        cred = v.rotate("openai", "k", "sk-new987654321")
        self.assertEqual(v.get("openai", "k"), "sk-new987654321")
        self.assertIsNotNone(cred.rotated_from)

    def test_shutdown_clears_cache(self):
        v = _vault()
        v.set("openai", "k", "sk-abc123456789", validate=False)
        v.shutdown()
        self.assertEqual(v._secrets, {})
        # backend still has it — get repopulates
        self.assertEqual(v.get("openai", "k"), "sk-abc123456789")


class TestMigration(unittest.TestCase):
    def test_requires_confirmation(self):
        v = _vault()
        r = sec.SecretsVault.migrate_plaintext(
            {"openai_key": "sk-abc"}, v, ["openai_key"])
        self.assertEqual(r["migrated"], [])
        self.assertIn("confirmation", r["reason"])

    def test_confirmed_migration(self):
        v = _vault()
        settings = {"openai_key": "sk-abc123456789",
                    "theme": "dark"}
        r = sec.SecretsVault.migrate_plaintext(
            settings, v, ["openai_key"], confirm=True)
        self.assertIn("openai_key", r["migrated"])
        self.assertNotIn("openai_key", r["remaining_plaintext"])
        # input dict is NOT mutated — new_settings is a separate copy
        self.assertIn("openai_key", settings)
        self.assertIsNotNone(v.get("openai", "openai_key"))

    def test_failed_migration_reported(self):
        class BadBackend(_FakeBackend):
            def set(self, *a):
                raise RuntimeError("disk full")
        v = sec.SecretsVault(backend=BadBackend())
        r = sec.SecretsVault.migrate_plaintext(
            {"k": "secret12345"}, v, ["k"], confirm=True)
        self.assertTrue(r["failed"])
        self.assertIn("k", r["remaining_plaintext"])


class TestBackendDetection(unittest.TestCase):
    def test_no_plaintext_fallback(self):
        # simulate no backends → constructor must raise, not fallback
        import core.secrets as s
        orig = s._detect_backend
        s._detect_backend = lambda: None
        try:
            with self.assertRaises(sec.SecureStorageUnavailable):
                sec.SecretsVault()
        finally:
            s._detect_backend = orig


if __name__ == "__main__":
    unittest.main()
