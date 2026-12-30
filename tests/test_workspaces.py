"""Tests for core/workspaces.py — workspace isolation."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import workspaces as ws


def _mgr(td):
    return ws.WorkspaceManager(root=Path(td) / "ws")


class TestCRUD(unittest.TestCase):
    def test_create_makes_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("proj-a")
            for kind in ws.WORKSPACE_KINDS:
                self.assertTrue((m.path_for(w.id, kind)).is_dir())

    def test_switch_and_active(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            a = m.create("a"); b = m.create("b")
            m.switch(a.id)
            self.assertEqual(m.active_id, a.id)
            m.switch(b.id)
            self.assertEqual(m.active.name, "b")

    def test_switch_unknown_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            with self.assertRaises(ws.WorkspaceError):
                m.switch("nonexistent")

    def test_switch_archived_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("x")
            m.archive(w.id)
            with self.assertRaises(ws.WorkspaceError):
                m.switch(w.id)

    def test_persistence_across_restart(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("persist")
            m.switch(w.id)
            m2 = _mgr(td)   # reload
            self.assertEqual(m2.active_id, w.id)
            self.assertIn(w.id, m2.workspaces)


class TestIsolation(unittest.TestCase):
    def test_paths_namespaced(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            a = m.create("a"); b = m.create("b")
            pa = m.path_for(a.id, "conversations")
            pb = m.path_for(b.id, "conversations")
            self.assertNotEqual(pa, pb)
            self.assertIn(a.id, str(pa))

    def test_bad_kind_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            with self.assertRaises(ws.WorkspaceError):
                m.path_for(w.id, "model_weights")

    def test_request_scope_pinned(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            a = m.create("a"); b = m.create("b")
            scope = m.for_request(a.id)
            # switch mid-request — scope still points at A
            m.switch(b.id)
            self.assertEqual(scope.workspace_id, a.id)
            self.assertIn(a.id, str(scope.path("memory")))


class TestSettingsPrecedence(unittest.TestCase):
    def test_workspace_overrides_global(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            m.switch(w.id)
            m.set_workspace_setting("theme", "dark")
            self.assertEqual(
                m.resolve_setting("theme", "light"), "dark")

    def test_global_only_keys_refused(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            m.switch(w.id)
            for key in ("api_key", "permissions", "sandbox_mode"):
                with self.assertRaises(ws.WorkspaceError):
                    m.set_workspace_setting(key, "x")
                self.assertEqual(
                    m.resolve_setting(key, "GLOBAL"), "GLOBAL")

    def test_unset_falls_back_global(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            m.switch(w.id)
            self.assertEqual(
                m.resolve_setting("theme", "global-default"),
                "global-default")


class TestLifecycle(unittest.TestCase):
    def test_export_copies(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            (m.path_for(w.id, "memory") / "m.json").write_text("{}")
            dest = Path(td) / "export"
            r = m.export(w.id, dest)
            self.assertTrue((dest / "memory" / "m.json").exists())

    def test_archive_unarchive(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            m.archive(w.id)
            self.assertTrue(m.workspaces[w.id].archived)
            self.assertNotIn(w.id, [x.id for x in m.list()])
            m.unarchive(w.id)
            self.assertIn(w.id, [x.id for x in m.list()])

    def test_delete_requires_confirm(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            m.create("b")
            m.switch("b") if False else None
            with self.assertRaises(ws.WorkspaceError):
                m.delete(w.id, confirm=False)
            r = m.delete(w.id, confirm=True)
            self.assertTrue(r["deleted"])
            self.assertFalse((m.root / w.id).exists())

    def test_cannot_delete_active(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            w = m.create("a")
            m.switch(w.id)
            with self.assertRaises(ws.WorkspaceError):
                m.delete(w.id, confirm=True)


class TestConcurrency(unittest.TestCase):
    def test_concurrent_switch_safe(self):
        with tempfile.TemporaryDirectory() as td:
            m = _mgr(td)
            ids = [m.create(f"w{i}").id for i in range(4)]
            def worker(wid):
                for _ in range(20):
                    m.switch(wid)
            threads = [threading.Thread(target=worker, args=(i,))
                       for i in ids]
            for t in threads: t.start()
            for t in threads: t.join()
            self.assertIn(m.active_id, ids)


if __name__ == "__main__":
    unittest.main()
