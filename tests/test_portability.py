"""Tests for core/portability.py — import/export."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import portability as pt


class TestExport(unittest.TestCase):
    def test_package_shape(self):
        pkg = pt.export_package("settings", [{"theme": "dark"}])
        for f in ("format", "format_version", "kind", "records",
                  "checksum", "created"):
            self.assertIn(f, pkg)
        self.assertEqual(pkg["format_version"], pt.FORMAT_VERSION)

    def test_secrets_scrubbed_by_default(self):
        pkg = pt.export_package("settings", [{
            "api_key": "sk-live", "theme": "dark"}])
        rec = pkg["records"][0]
        self.assertEqual(rec["api_key"], "***EXCLUDED***")
        self.assertEqual(rec["theme"], "dark")

    def test_include_secrets_opt_in(self):
        pkg = pt.export_package("settings",
                                [{"api_key": "sk-live"}],
                                include_secrets=True)
        self.assertEqual(pkg["records"][0]["api_key"], "sk-live")

    def test_unknown_kind_rejected(self):
        with self.assertRaises(pt.PortabilityError):
            pt.export_package("evil_kind", [{}])

    def test_checksum_present(self):
        pkg = pt.export_package("memory", [{"key": "k", "value": "v"}])
        self.assertEqual(len(pkg["checksum"]), 64)


class TestImportValidation(unittest.TestCase):
    def _pkg(self, kind="settings", records=None, **kw):
        return pt.export_package(kind, records or [{}], **kw)

    def test_dry_run_default_no_write(self):
        applied = []
        pkg = self._pkg("settings", [{"theme": "dark"}])
        r = pt.import_package(pkg, dry_run=True,
                              apply_fn=lambda rs: applied.extend(rs))
        self.assertTrue(r.dry_run)
        self.assertEqual(applied, [])   # nothing written
        self.assertEqual(r.total_records, 1)

    def test_apply_writes(self):
        applied = []
        pkg = self._pkg("settings", [{"theme": "dark"}])
        r = pt.import_package(pkg, dry_run=False,
                              apply_fn=lambda rs: applied.extend(rs) or len(rs))
        self.assertEqual(r.imported, 1)
        self.assertEqual(len(applied), 1)

    def test_bad_format_rejected(self):
        with self.assertRaises(pt.SchemaError):
            pt.import_package({"format": "evil", "records": []})

    def test_unknown_kind_rejected(self):
        pkg = {"format": "cortex-portability",
               "format_version": 1, "kind": "hack", "records": []}
        with self.assertRaises(pt.SchemaError):
            pt.import_package(pkg)

    def test_checksum_mismatch_detected(self):
        pkg = self._pkg("settings", [{"a": 1}])
        pkg["records"][0]["a"] = 999   # tamper after checksum
        r = pt.import_package(pkg, dry_run=True)
        self.assertFalse(r.checksum_ok)

    def test_checksum_valid(self):
        pkg = self._pkg("settings", [{"a": 1}])
        r = pt.import_package(pkg, dry_run=True)
        self.assertTrue(r.checksum_ok)

    def test_oversized_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.json"
            p.write_bytes(b"x" * (pt.MAX_PACKAGE_BYTES + 1))
            with self.assertRaises(pt.PortabilityError):
                pt.import_package(p)

    def test_malformed_json_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text("{not json")
            with self.assertRaises(Exception):
                pt.import_package(p)


class TestRecordValidation(unittest.TestCase):
    def test_plugin_code_field_rejected(self):
        pkg = pt.export_package("plugins", [{
            "name": "x", "version": "1", "api_version": 1,
            "publisher": "p", "code": "import os"}])
        # export allows it (it's just data) but import validator flags
        pkg["checksum"] = __import__("hashlib").sha256(
            json.dumps(pkg["records"], sort_keys=True,
                       default=str).encode()).hexdigest()
        r = pt.import_package(pkg, dry_run=True)
        self.assertTrue(any("executable" in e for e in r.errors))

    def test_missing_required_field_flagged(self):
        pkg = pt.export_package("plugins",
                                [{"name": "x"}])   # missing fields
        r = pt.import_package(pkg, dry_run=True)
        self.assertTrue(len(r.errors) > 0)

    def test_model_weights_rejected(self):
        pkg = pt.export_package("model_metadata",
                                [{"name": "m", "weights": "blob"}])
        r = pt.import_package(pkg, dry_run=True)
        self.assertTrue(any("weights" in e for e in r.errors))


class TestDedupAndRefs(unittest.TestCase):
    def test_duplicate_skipped(self):
        pkg = pt.export_package("memory",
                                [{"key": "k1", "value": "v"}])
        r = pt.import_package(pkg, dry_run=True,
                              existing_keys={"k1"})
        self.assertEqual(r.skipped_duplicates, 1)
        self.assertTrue(any("duplicate" in c for c in r.conflicts))

    def test_missing_refs_reported(self):
        pkg = pt.export_package("workflows", [{
            "name": "w", "nodes": [{"id": "n1"}],
            "parent_id": "nonexistent_parent"}])
        r = pt.import_package(pkg, dry_run=True)
        self.assertTrue(any("nonexistent_parent" in m
                            for m in r.missing_refs))


class TestMigrationAndRollback(unittest.TestCase):
    def test_unsupported_version_rejected(self):
        pkg = {"format": "cortex-portability", "format_version": 99,
               "kind": "settings", "records": []}
        with self.assertRaises(pt.SchemaError):
            pt.import_package(pkg)

    def test_migration_hook(self):
        pt.MIGRATIONS["settings"] = {0: lambda v, recs:
                                     [{"migrated": True}]}
        try:
            pkg = {"format": "cortex-portability",
                   "format_version": 0, "kind": "settings",
                   "records": [{"old": "format"}]}
            r = pt.import_package(pkg, dry_run=True)
            self.assertEqual(r.total_records, 1)
        finally:
            del pt.MIGRATIONS["settings"]

    def test_rollback_on_apply_failure(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "data"
            target.mkdir()
            (target / "existing.txt").write_text("orig")
            pkg = pt.export_package("settings", [{"a": 1}])
            def bad_apply(rs):
                (target / "existing.txt").write_text("corrupted")
                raise RuntimeError("disk full")
            r = pt.import_package(
                pkg, dry_run=False, apply_fn=bad_apply,
                backup_dir=target)
            self.assertTrue(r.rolled_back)
            self.assertTrue(any("apply failed" in e
                                for e in r.errors))


if __name__ == "__main__":
    unittest.main()
