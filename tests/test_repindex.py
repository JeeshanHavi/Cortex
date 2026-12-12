"""Tests for core.repindex — repository intelligence."""
import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from core import repindex as RI


def _repo(td: str):
    root = Path(td)
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "core.py").write_text(textwrap.dedent("""
        import os
        from . import helper
        class Engine:
            def run(self):
                return helper.go()
        def main():
            return Engine().run()
        """))
    (root / "pkg" / "helper.py").write_text(textwrap.dedent("""
        def go():
            return 42
        """))
    (root / "tests").mkdir()
    (root / "tests" / "test_core.py").write_text(textwrap.dedent("""
        def test_engine():
            assert True
        """))
    (root / "tests" / "test_helper.py").write_text("")
    (root / "app.json").write_text('{"a": 1}')
    (root / "bad.json").write_text("{corrupt")
    return root


class TestIndexing(unittest.TestCase):
    def test_build_finds_symbols(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            stats = idx.update()
            self.assertEqual(stats["added"], 5)
            syms = idx.search_symbols("Engine")
            self.assertTrue(any(s["kind"] == "class" and
                                s["file"].endswith("core.py")
                                for s in syms))
            self.assertTrue(all(s["verified"] for s in syms))

    def test_incremental_skips_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            stats = idx.update()
            self.assertEqual(stats["unchanged"], 5)
            self.assertEqual(stats["updated"], 0)
            # touch one file
            (root / "pkg" / "helper.py").write_text(
                "def go():\n    return 43\n")
            stats = idx.update()
            self.assertEqual(stats["updated"], 1)

    def test_removed_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            (root / "pkg" / "helper.py").unlink()
            stats = idx.update()
            self.assertEqual(stats["removed"], 1)

    def test_syntax_error_recorded_not_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            (root / "broken.py").write_text("def (:")
            idx = RI.RepoIndex(root=root)
            stats = idx.update()
            self.assertEqual(stats["errors"], 1)
            self.assertIn("broken.py", idx.files)
            self.assertTrue(idx.files["broken.py"].error)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            s = idx.summary()
            self.assertEqual(s["files"], 5)
            self.assertGreaterEqual(s["symbols"], 5)


class TestGraph(unittest.TestCase):
    def test_import_graph_edges(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            g = idx.import_graph()
            core = g.get("pkg/core.py", [])
            self.assertIn("pkg/helper.py", core)

    def test_dependents(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            deps = idx.dependents("pkg/helper.py")
            self.assertIn("pkg/core.py", deps)

    def test_external_imports_not_edges(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            g = idx.import_graph()
            # 'os' is external — must not appear as an edge
            all_deps = [d for deps in g.values() for d in deps]
            self.assertNotIn("os", all_deps)
            self.assertNotIn("os.py", all_deps)


class TestMapping(unittest.TestCase):
    def test_test_map_heuristic_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            tm = idx.test_map()
            self.assertIn("tests/test_core.py", tm)
            self.assertEqual(tm["tests/test_core.py"]
                             ["confidence"], "heuristic")
            self.assertIn("pkg/core.py",
                          tm["tests/test_core.py"]["candidates"])

    def test_configs_discovered_and_parsed(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            cfgs = {c["path"]: c for c in idx.configs()}
            self.assertIn("app.json", cfgs)
            self.assertTrue(cfgs["app.json"]["verified"])
            self.assertIn("bad.json", cfgs)
            self.assertFalse(cfgs["bad.json"]["verified"])
            self.assertIn("error", cfgs["bad.json"]["parse"])


class TestImpact(unittest.TestCase):
    def test_impact_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            imp = idx.impact("pkg/helper.py")
            self.assertIn("pkg/core.py",
                          imp["verified_dependents"])
            self.assertIn("heuristic", imp["note"])


class TestPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            idx = RI.RepoIndex(root=root)
            idx.update()
            p = Path(td) / "idx.json"
            idx.save(p)
            idx2 = RI.RepoIndex.load(root=root, path=p)
            self.assertEqual(len(idx2.files), 5)
            self.assertIn("pkg/core.py", idx2.files)
            # loaded index resumes incremental behavior
            stats = idx2.update()
            self.assertEqual(stats["unchanged"], 5)


class TestSafety(unittest.TestCase):
    def test_never_executes_code(self):
        """A file with side-effecting top-level code must not run."""
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            marker = Path(td) / "PWNED"
            (root / "evil.py").write_text(
                f"open(r'{marker}','w').write('x')\n"
                "raise RuntimeError('boom')\n")
            idx = RI.RepoIndex(root=root)
            idx.update()
            self.assertFalse(marker.exists())
            self.assertIn("evil.py", idx.files)

    def test_large_file_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            root = _repo(td)
            big = "x = 1\n" + "#" * (RI.MAX_FILE_BYTES + 10)
            (root / "huge.py").write_text(big)
            idx = RI.RepoIndex(root=root)
            idx.update()
            self.assertIn("too large", idx.files["huge.py"].error)


if __name__ == "__main__":
    unittest.main()
