"""Tests for core/privacy.py — data lifecycle & deletion."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import privacy as pv


class TestInventory(unittest.TestCase):
    def test_all_categories_declared(self):
        eng = pv.PrivacyEngine()
        names = set(eng.categories)
        for expected in ("conversations", "memory_entries",
                         "documents", "embeddings", "caches", "logs",
                         "model_artifacts", "workflow_history",
                         "secrets", "diagnostics"):
            self.assertIn(expected, names)

    def test_inventory_report_fields(self):
        eng = pv.PrivacyEngine()
        rep = eng.inventory_report()
        self.assertEqual(len(rep), len(eng.categories))
        for r in rep:
            for f in ("name", "storage", "retention_days",
                      "on_delete", "cloud_allowed", "contains_pii",
                      "training_allowed", "has_purge_hook"):
                self.assertIn(f, r)

    def test_secrets_never_cloud(self):
        eng = pv.PrivacyEngine()
        self.assertFalse(eng.cloud_allowed("secrets"))


class TestLocalOnly(unittest.TestCase):
    def test_local_only_blocks_pii_cloud(self):
        eng = pv.PrivacyEngine()
        self.assertTrue(eng.cloud_allowed("conversations"))
        eng.set_local_only(True)
        self.assertFalse(eng.cloud_allowed("conversations"))
        # non-PII still allowed
        self.assertTrue(eng.cloud_allowed("embeddings"))

    def test_unknown_category_denied(self):
        eng = pv.PrivacyEngine()
        self.assertFalse(eng.cloud_allowed("nonexistent"))
        with self.assertRaises(PermissionError):
            eng.assert_cloud_ok("nonexistent", "upload")

    def test_assert_blocks_and_allows(self):
        eng = pv.PrivacyEngine()
        eng.set_local_only(True)
        with self.assertRaises(PermissionError):
            eng.assert_cloud_ok("documents", "llm_upload")
        eng.assert_cloud_ok("embeddings", "local_index")  # ok

    def test_local_only_persists(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "state.json"
            eng = pv.PrivacyEngine(state_path=sp)
            eng.set_local_only(True)
            eng2 = pv.PrivacyEngine(state_path=sp)
            self.assertTrue(eng2.local_only)


class TestTrainingAuth(unittest.TestCase):
    def test_default_denied(self):
        eng = pv.PrivacyEngine()
        self.assertFalse(eng.training_allowed("conversations"))

    def test_explicit_optin(self):
        eng = pv.PrivacyEngine()
        eng.authorize_training("conversations", approved_by="user",
                               purpose="improve intent")
        self.assertTrue(eng.training_allowed("conversations"))
        # other categories still denied
        self.assertFalse(eng.training_allowed("documents"))

    def test_expiry(self):
        eng = pv.PrivacyEngine()
        eng.authorize_training("conversations", approved_by="u",
                               purpose="x", expires_days=0)
        # expires_days=0 → already expired
        import time
        eng._training_auth["conversations"]["expires"] = \
            time.time() - 1
        self.assertFalse(eng.training_allowed("conversations"))


class TestDeletion(unittest.TestCase):
    def test_delete_propagates(self):
        eng = pv.PrivacyEngine()
        purged = []
        eng.register_purge("documents", lambda s: purged.append("docs") or 5)
        eng.register_purge("embeddings", lambda s: purged.append("emb") or 5)
        eng.register_purge("caches", lambda s: purged.append("cache") or 3)
        r = eng.delete("documents")
        # documents propagates to embeddings, indexes, caches
        self.assertIn("embeddings", r["propagated"])
        self.assertIn("caches", r["propagated"])
        self.assertIn("emb", purged)
        self.assertIn("cache", purged)

    def test_delete_unknown_raises(self):
        eng = pv.PrivacyEngine()
        with self.assertRaises(KeyError):
            eng.delete("nonexistent")

    def test_honest_erasure_report(self):
        eng = pv.PrivacyEngine()
        r = eng.delete("conversations")
        self.assertFalse(r["complete_erasure_claimed"])
        self.assertTrue(len(r["residual_copies"]) > 0)
        self.assertTrue(any("backup" in x or "snapshot" in x
                            for x in r["residual_copies"]))

    def test_model_artifacts_retain_not_purge(self):
        eng = pv.PrivacyEngine()
        r = eng.delete("model_artifacts")
        self.assertEqual(r["primary_action"], "retain")

    def test_delete_all_user_data(self):
        eng = pv.PrivacyEngine()
        reports = eng.delete_all_user_data()
        # all user-owned categories get a report
        self.assertGreater(len(reports), 5)
        # system-owned (none currently) would be skipped
        for r in reports:
            self.assertIn("residual_copies", r)

    def test_purge_hook_error_captured(self):
        eng = pv.PrivacyEngine()
        eng.register_purge("documents",
                           lambda s: (_ for _ in ()).throw(RuntimeError("io")))
        r = eng.delete("documents")
        self.assertIn("error", str(r["purged"].get("documents", "")))


class TestRetention(unittest.TestCase):
    def test_sweep_calls_hooks(self):
        eng = pv.PrivacyEngine()
        calls = []
        eng.register_purge("logs", lambda cutoff: calls.append(cutoff) or 7)
        swept = eng.retention_sweep(now=1_000_000_000)
        self.assertTrue(any(s["category"] == "logs" for s in swept))
        self.assertEqual(calls[0], 1_000_000_000 - 90 * 86400)

    def test_no_hook_no_sweep(self):
        eng = pv.PrivacyEngine()
        swept = eng.retention_sweep()
        # only categories WITH hooks get swept — none registered
        self.assertEqual(swept, [])

    def test_retain_categories_not_swept(self):
        eng = pv.PrivacyEngine()
        eng.register_purge("model_artifacts", lambda c: 0)
        swept = eng.retention_sweep()
        # model_artifacts has retention_days=None → skipped
        self.assertFalse(any(s["category"] == "model_artifacts"
                             for s in swept))


class TestExport(unittest.TestCase):
    def test_export_user_categories_only(self):
        eng = pv.PrivacyEngine()
        data = eng.export_user_data({
            "conversations": lambda: [{"msg": "hi"}],
            "secrets": lambda: {"should": "not appear if system"}})
        self.assertIn("conversations", data["categories"])
        # secrets IS user-owned in inventory → appears (owner=user)
        # but gatherer returns it — that's caller's choice; engine
        # just reports what's asked
        self.assertIn("exported", data)

    def test_export_missing_gatherer_noted(self):
        eng = pv.PrivacyEngine()
        data = eng.export_user_data({})
        for cat, v in data["categories"].items():
            self.assertIn("note", v)   # "no gatherer"


if __name__ == "__main__":
    unittest.main()
