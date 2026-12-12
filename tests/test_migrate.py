"""Tests for core/migrate.py — atomic stores, locking, migrations."""
import json
import tempfile
import threading
import unittest
from pathlib import Path

from core import migrate as mg


class TestAtomicStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.store = mg.AtomicJSONStore(self.dir / "s.json",
                                        default={})

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_load_roundtrip(self):
        self.store.save({"a": [1, 2, {"b": "c"}]})
        self.assertEqual(self.store.load()["a"][2]["b"], "c")

    def test_missing_returns_default(self):
        self.assertEqual(self.store.load(), {})

    def test_atomic_write_leaves_no_tmp(self):
        self.store.save({"x": 1})
        tmps = list(self.dir.glob("*.tmp"))
        self.assertEqual(tmps, [])

    def test_update_roundtrip(self):
        self.store.save({"n": 1})
        r = self.store.update(lambda d: {**d, "n": d["n"] + 1})
        self.assertEqual(r["n"], 2)
        self.assertEqual(self.store.load()["n"], 2)

    def test_corrupt_quarantined_not_lost(self):
        self.store.path.write_text("{broken json", encoding="utf-8")
        data = self.store.load()
        self.assertEqual(data, {})
        # original preserved as .corrupt-*
        corrupts = list(self.dir.glob("*.corrupt-*"))
        self.assertEqual(len(corrupts), 1)
        self.assertIn("broken", corrupts[0].read_text())
        self.assertIsNotNone(self.store.last_issue)

    def test_transaction_commit(self):
        self.store.save({"a": 1})
        with self.store.transaction() as tx:
            tx["a"] = 2
            tx["b"] = 3
        self.assertEqual(self.store.load(), {"a": 2, "b": 3})

    def test_transaction_rollback_on_error(self):
        self.store.save({"a": 1})
        with self.assertRaises(RuntimeError):
            with self.store.transaction() as tx:
                tx["a"] = 999
                raise RuntimeError("boom")
        self.assertEqual(self.store.load()["a"], 1)

    def test_backup_restore(self):
        self.store.save({"v": "orig"})
        bak = self.store.backup()
        self.store.save({"v": "changed"})
        self.store.restore(bak)
        self.assertEqual(self.store.load()["v"], "orig")

    def test_concurrent_updates_serialized(self):
        """N threads incrementing a counter — lock must prevent
        lost updates."""
        self.store.save({"count": 0})
        errors = []

        def worker():
            try:
                for _ in range(20):
                    self.store.update(
                        lambda d: {**d, "count": d["count"] + 1})
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker)
                   for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.store.load()["count"], 160)


class TestMigrations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.store = mg.AtomicJSONStore(self.dir / "data.json")

    def tearDown(self):
        self.tmp.cleanup()

    def _mig(self, v, fn, name=None):
        return mg.Migration(v, name or f"m{v}", fn)

    def test_no_migrations_needed(self):
        self.store.save({"_migrations": {"version": 2}})
        r = mg.run_migrations(self.store, [self._mig(1, lambda d: d)])
        self.assertEqual(r.applied, [])
        self.assertEqual(r.from_version, 2)

    def test_migration_applies_in_order(self):
        self.store.save({"items": [1, 2, 3]})
        migs = [
            self._mig(1, lambda d: {**d, "m1": True}),
            self._mig(2, lambda d: {**d, "m2": True}),
        ]
        r = mg.run_migrations(self.store, migs)
        self.assertEqual(r.applied, ["m1", "m2"])
        data = self.store.load()
        self.assertTrue(data["m1"] and data["m2"])
        self.assertEqual(data["_migrations"]["version"], 2)

    def test_only_pending_run(self):
        self.store.save({"_migrations": {"version": 1,
                                         "applied": ["m1"]},
                         "x": 1})
        migs = [self._mig(1, lambda d: {**d, "m1": True}),
                self._mig(2, lambda d: {**d, "m2": True})]
        r = mg.run_migrations(self.store, migs)
        self.assertEqual(r.applied, ["m2"])
        self.assertEqual(r.from_version, 1)

    def test_failed_migration_restores_backup(self):
        self.store.save({"safe": "original"})
        migs = [self._mig(1, lambda d: 1 / 0)]
        with self.assertRaises(mg.MigrationError):
            mg.run_migrations(self.store, migs)
        # original restored
        self.assertEqual(self.store.load()["safe"], "original")
        # no .migrating flag left
        self.assertFalse(
            self.store.path.with_suffix(".json.migrating").exists())

    def test_interrupted_migration_recovers(self):
        """Simulate crash: flag + backup present → next run restores."""
        self.store.save({"safe": "original"})
        flag = self.store.path.with_suffix(".json.migrating")
        backup = self.store.path.with_suffix(".json.pre_migration")
        flag.write_text("{}", "utf-8")
        import shutil
        shutil.copy2(self.store.path, backup)
        # corrupt the live file to prove restore works
        self.store.path.write_text('{"safe": "CORRUPTED"}')
        r = mg.run_migrations(self.store, [])
        self.assertTrue(r.recovered)
        self.assertIn("interrupted", r.error)
        self.assertEqual(self.store.load()["safe"], "original")
        self.assertFalse(flag.exists())

    def test_progress_callback(self):
        self.store.save({})
        msgs = []
        mg.run_migrations(
            self.store, [self._mig(1, lambda d: {**d, "v": 1})],
            progress=msgs.append)
        self.assertTrue(any("migration 1" in m for m in msgs))

    def test_checkpoint_each_step(self):
        """save() called per migration — a 2-migration run leaves
        version 2 only after both; intermediate state valid."""
        self.store.save({})
        seen = []

        def m1(d):
            seen.append("m1")
            return {**d, "step": 1}

        def m2(d):
            seen.append("m2")
            return {**d, "step": 2}

        mg.run_migrations(self.store, [self._mig(1, m1),
                                       self._mig(2, m2)])
        self.assertEqual(seen, ["m1", "m2"])
        self.assertEqual(self.store.load()["step"], 2)


class TestAudit(unittest.TestCase):
    def test_audit_classifies(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "a.json").write_text("{}")
            (p / "b.jsonl").write_text("x\n")
            (p / "c.pt").write_bytes(b"weights")
            (p / "sub").mkdir()
            rows = mg.audit_stores(p)
            kinds = {r["name"]: r["kind"] for r in rows}
            self.assertEqual(kinds["a.json"], "structured_file")
            self.assertEqual(kinds["b.jsonl"], "jsonl_log")
            self.assertEqual(kinds["c.pt"], "model_artifact")
            self.assertEqual(kinds["sub"], "directory_store")


if __name__ == "__main__":
    unittest.main()
