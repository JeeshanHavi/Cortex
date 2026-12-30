"""Tests for brain/kb_federation.py — knowledge federation."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import kb_federation as kf
from brain.semsearch import VectorStore, HashEmbedder


def _index():
    return kf.FederatedIndex(VectorStore(HashEmbedder()))


def _src(tmp, sid="s1", **kw):
    base = dict(id=sid, type="local_folder", root=str(tmp),
                owner="alice", workspace="ws1")
    base.update(kw)
    return kf.Source(**base)


class TestSource(unittest.TestCase):
    def test_add_and_health(self):
        with tempfile.TemporaryDirectory() as td:
            idx = _index()
            idx.add_source(_src(Path(td)))
            h = idx.health()
            self.assertIn("s1", h)
            self.assertTrue(h["s1"]["connector_health"]["ok"])

    def test_pause_blocks_sync_and_search(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("hello world")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.pause("s1")
            r = idx.sync("s1")
            self.assertFalse(r["synced"])
            self.assertIn("paused", r["reason"])

    def test_remove_source_purges_docs(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("content here")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            self.assertGreater(len(idx.records), 0)
            r = idx.remove_source("s1")
            self.assertTrue(r["removed"])
            self.assertGreater(r["docs_purged"], 0)
            self.assertEqual(len(idx.records), 0)
            self.assertNotIn("s1", idx.sources)


class TestSync(unittest.TestCase):
    def test_incremental_skips_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("same content")
            idx = _index()
            idx.add_source(_src(Path(td)))
            r1 = idx.sync("s1")
            self.assertEqual(r1["added"], 1)
            r2 = idx.sync("s1")
            self.assertEqual(r2["skipped"], 1)
            self.assertEqual(r2["added"], 0)

    def test_modified_file_updates(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.txt"
            p.write_text("v1")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            p.write_text("v2 changed")
            import os, time
            os.utime(p)
            r = idx.sync("s1")
            self.assertGreaterEqual(r["added"] + r["updated"], 1)

    def test_deleted_file_purged(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.txt"
            p.write_text("gone soon")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            p.unlink()
            r = idx.sync("s1")
            self.assertEqual(r["removed"], 1)
            self.assertEqual(len(idx.records), 0)

    def test_rename_detected_not_duplicated(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "old.txt"
            p.write_text("identical body")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            p.rename(Path(td) / "new.txt")
            r = idx.sync("s1")
            # same content hash → path updated, not duplicated
            self.assertEqual(len(idx.records), 1)
            self.assertTrue(any(rec.path.endswith("new.txt")
                                for rec in idx.records.values()))

    def test_duplicate_content_two_files(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("dup")
            (Path(td) / "b.txt").write_text("dup")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            self.assertEqual(len(idx.records), 2)

    def test_nonexistent_root_health_fails(self):
        idx = _index()
        idx.add_source(_src(Path("/nonexistent/xyz")))
        r = idx.sync("s1")
        self.assertFalse(r["synced"])

    def test_error_file_captured(self):
        with tempfile.TemporaryDirectory() as td:
            idx = _index()
            idx.add_source(_src(Path(td)))
            # connector that fails on read
            class BadConn(kf.LocalConnector):
                def read(self, s, p):
                    raise IOError("locked")
            idx.connectors["s1"] = BadConn()
            (Path(td) / "a.txt").write_text("x")
            r = idx.sync("s1")
            self.assertEqual(r["errors"], 1)


class TestRetrieval(unittest.TestCase):
    def test_search_returns_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "notes.txt").write_text(
                "project zebra migration plan")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            res = idx.search("zebra migration", user="alice",
                             workspace="ws1")
            self.assertGreater(len(res), 0)
            self.assertIn("provenance", res[0])
            self.assertEqual(res[0]["provenance"]["source_id"], "s1")
            self.assertIn("path", res[0]["provenance"])

    def test_acl_blocks_other_user(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "secret.txt").write_text("alice private notes")
            idx = _index()
            idx.add_source(_src(Path(td), owner="alice"))
            idx.sync("s1")
            res = idx.search("private notes", user="bob",
                             workspace="ws1")
            self.assertEqual(res, [])

    def test_paused_source_excluded_from_search(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("findable content")
            idx = _index()
            idx.add_source(_src(Path(td)))
            idx.sync("s1")
            idx.pause("s1")
            res = idx.search("findable", user="alice",
                             workspace="ws1")
            self.assertEqual(res, [])

    def test_read_permission_required(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("findable content")
            idx = _index()
            idx.add_source(_src(Path(td), permissions=["write"]))
            idx.sync("s1")
            res = idx.search("findable", user="alice",
                             workspace="ws1")
            self.assertEqual(res, [])


    def test_local_only_blocks_network_source(self):
        with tempfile.TemporaryDirectory() as td:
            idx = _index()
            idx.add_source(_src(Path(td), sid="ext",
                                type="external",
                                requires_network=True))
            idx.set_local_only(True)
            r = idx.sync("ext")
            self.assertFalse(r["synced"])
            self.assertIn("local_only", r["reason"])
            # local sources unaffected
            idx.add_source(_src(Path(td), sid="loc"))
            (Path(td) / "a.txt").write_text("x")
            self.assertTrue(idx.sync("loc")["synced"])


class TestMultiSource(unittest.TestCase):
    def test_two_sources_isolated(self):
        with tempfile.TemporaryDirectory() as td1, \
                tempfile.TemporaryDirectory() as td2:
            (Path(td1) / "a.txt").write_text("alpha doc")
            (Path(td2) / "b.txt").write_text("beta doc")
            idx = _index()
            idx.add_source(_src(Path(td1), sid="s1", owner="u1"))
            idx.add_source(_src(Path(td2), sid="s2", owner="u2"))
            idx.sync_all()
            r1 = idx.search("alpha", user="u1", workspace="ws1")
            r2 = idx.search("beta", user="u2", workspace="ws1")
            self.assertGreater(len(r1), 0)
            self.assertGreater(len(r2), 0)
            # cross-user blocked
            self.assertEqual(idx.search("alpha", user="u2",
                                        workspace="ws1"), [])


if __name__ == "__main__":
    unittest.main()
