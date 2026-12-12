"""Tests for privacy, memory, model manager, and knowledge base.

All storage is redirected to temp dirs; network calls are mocked.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import llm, memory, privacy
from brain import model_manager
from knowledge import index as kb


class _TmpPaths:
    """Context manager redirecting module storage paths to a temp dir."""

    def __init__(self, *modules_paths):
        self._pairs = modules_paths  # (module, attr, filename)

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old = []
        for mod, attr, fname in self._pairs:
            self._old.append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, Path(self.tmp.name) / fname)
        return self.tmp.name

    def __exit__(self, *a):
        for mod, attr, val in self._old:
            setattr(mod, attr, val)
        self.tmp.cleanup()


class TestPrivacy(unittest.TestCase):
    def setUp(self):
        self._ctx = _TmpPaths((privacy, "SETTINGS_PATH", "priv.json"))
        self._ctx.__enter__()
        self.addCleanup(self._ctx.__exit__)

    def test_defaults(self):
        s = privacy.load()
        self.assertFalse(s["offline_mode"])
        self.assertTrue(s["memory_enabled"])

    def test_offline_roundtrip(self):
        privacy.save({"offline_mode": True})
        self.assertTrue(privacy.offline())

    def test_corrupt_file_safe(self):
        privacy.SETTINGS_PATH.write_text("{bad", encoding="utf-8")
        self.assertFalse(privacy.offline())

    def test_invoke_offline_blocks_cloud(self):
        privacy.save({"offline_mode": True})
        s = llm.load_settings()
        s.update({"mode": "api_only", "provider": "openai",
                  "api_key": "x"})
        # With offline on and api_only cloud provider, chain is empty -> error
        with self.assertRaises(RuntimeError):
            llm.invoke("hi", settings=s)

    def test_invoke_offline_allows_local(self):
        privacy.save({"offline_mode": True})
        s = llm.load_settings()
        s.update({"mode": "local_only", "provider": "ollama"})
        with mock.patch.object(llm, "_invoke_provider",
                               return_value="ok") as m:
            self.assertEqual(llm.invoke("hi", settings=s), "ok")
            self.assertEqual(m.call_args[0][0], "ollama")


class TestMemory(unittest.TestCase):
    def setUp(self):
        self._ctx = _TmpPaths((memory, "MEMORY_PATH", "mem.json"))
        self._ctx.__enter__()
        self.addCleanup(self._ctx.__exit__)
        self._pctx = _TmpPaths((privacy, "SETTINGS_PATH", "priv.json"))
        self._pctx.__enter__()
        self.addCleanup(self._pctx.__exit__)

    def test_crud(self):
        e = memory.add("User likes tea", "pref")
        self.assertTrue(e["id"])
        self.assertEqual(len(memory.list_entries()), 1)
        self.assertEqual(len(memory.list_entries("tea")), 1)
        memory.update(e["id"], enabled=False)
        self.assertEqual(memory.list_entries()[0]["enabled"], False)
        self.assertTrue(memory.delete(e["id"]))
        self.assertEqual(memory.list_entries(), [])

    def test_context_block_respects_privacy(self):
        memory.add("fact one")
        privacy.save({"memory_enabled": True})
        self.assertIn("fact one", memory.context_block())
        privacy.save({"memory_enabled": False})
        self.assertEqual(memory.context_block(), "")

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            memory.add("   ")

    def test_clear_and_export(self):
        memory.add("a"); memory.add("b")
        self.assertEqual(memory.clear(), 2)
        memory.add("x")
        self.assertIn("x", memory.export_text())


class TestModelManager(unittest.TestCase):
    def test_cloud_models_from_providers(self):
        clouds = model_manager.cloud_models()
        self.assertTrue(clouds)
        self.assertTrue(all(m["source"] == "cloud" for m in clouds))
        self.assertTrue(any(m["provider_key"] == "openai" for m in clouds))

    def test_local_models_unreachable_returns_empty(self):
        model_manager.invalidate_models()
        with mock.patch.object(model_manager, "_get", return_value=None):
            self.assertEqual(model_manager.local_models(), [])
            self.assertFalse(model_manager.ollama_reachable())

    def test_local_models_parses_tags(self):
        model_manager.invalidate_models()
        payload = {"models": [{"name": "llama3.2:3b", "size": 2 * 1024**3,
                               "modified_at": "2025-01-01T00:00:00Z",
                               "details": {"family": "llama"}}]}
        with mock.patch.object(model_manager, "_get", return_value=payload):
            models = model_manager.local_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["name"], "llama3.2:3b")
        self.assertAlmostEqual(models[0]["size_mb"], 2048.0)

    def test_set_default_persists(self):
        with tempfile.TemporaryDirectory() as td:
            # redirect llm settings store
            old = llm.SETTINGS_PATH
            llm.SETTINGS_PATH = Path(td) / "llm.json"
            try:
                saved = model_manager.set_default("openai", "gpt-4o")
                self.assertEqual(saved["provider"], "openai")
                self.assertEqual(saved["model"], "gpt-4o")
            finally:
                llm.SETTINGS_PATH = old


class TestKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._old = [(kb, "KB_DIR", kb.KB_DIR), (kb, "DOCS_PATH", kb.DOCS_PATH),
                     (kb, "INDEX_PATH", kb.INDEX_PATH)]
        kb.KB_DIR = root / "kb"
        kb.DOCS_PATH = kb.KB_DIR / "docs.json"
        kb.INDEX_PATH = kb.KB_DIR / "index.pkl"

    def tearDown(self):
        for mod, attr, val in self._old:
            setattr(mod, attr, val)
        self.tmp.cleanup()

    def _doc(self, name="notes.txt", text="The quarterly report shows revenue growth."):
        p = Path(self.tmp.name) / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_import_and_search(self):
        p = self._doc()
        res = kb.import_file(p)
        self.assertTrue(res["ok"])
        hits = kb.search("revenue")
        self.assertTrue(hits)
        self.assertIn("revenue", hits[0]["text"])

    def test_duplicate_import(self):
        p = self._doc()
        kb.import_file(p)
        res = kb.import_file(p)
        self.assertTrue(res["duplicate"])

    def test_unsupported_format(self):
        p = Path(self.tmp.name) / "img.png"
        p.write_bytes(b"\x89PNG")
        with self.assertRaises(ValueError):
            kb.import_file(p)

    def test_remove_document(self):
        p = self._doc()
        doc = kb.import_file(p)["doc"]
        self.assertTrue(kb.remove_document(doc["id"]))
        self.assertEqual(kb.list_documents(), [])
        # original file untouched
        self.assertTrue(p.exists())

    def test_missing_file_skipped_in_index(self):
        p = self._doc()
        kb.import_file(p)
        p.unlink()
        self.assertEqual(kb.search("revenue"), [])

    def test_ask_without_llm_returns_sources_shape(self):
        p = self._doc()
        kb.import_file(p)
        with mock.patch.object(llm, "invoke", return_value="answer"):
            res = kb.ask("revenue")
        self.assertEqual(res["answer"], "answer")
        self.assertTrue(res["sources"])


if __name__ == "__main__":
    unittest.main()
