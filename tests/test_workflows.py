"""Tests for core/workflows.py."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import workflows


def fake_handle(cmd, ask=None, web=False):
    if "fail" in cmd:
        raise RuntimeError("boom")
    return f"reply:{cmd}"


class TestWorkflows(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = workflows.DATA_FILE
        workflows.DATA_FILE = Path(self.dir.name) / "wf.json"

    def tearDown(self):
        workflows.DATA_FILE = self._old
        self.dir.cleanup()

    def test_save_and_get(self):
        w = workflows.save("morning", ["open notepad", "say hello"],
                           "desc")
        self.assertEqual(w["name"], "morning")
        self.assertEqual(len(workflows.list_workflows()), 1)
        self.assertEqual(workflows.get("morning")["steps"][0],
                         "open notepad")

    def test_save_replaces_same_name(self):
        workflows.save("a", ["one"])
        workflows.save("a", ["two", "three"])
        self.assertEqual(len(workflows.list_workflows()), 1)
        self.assertEqual(len(workflows.get("a")["steps"]), 2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            workflows.save("", ["x"])
        with self.assertRaises(ValueError):
            workflows.save("n", [])
        with self.assertRaises(ValueError):
            workflows.save("n", ["  "])
        with self.assertRaises(ValueError):
            workflows.save("n", [f"s{i}" for i in range(60)])

    def test_delete(self):
        workflows.save("x", ["do it"])
        self.assertTrue(workflows.delete("x"))
        self.assertFalse(workflows.delete("x"))
        self.assertIsNone(workflows.get("x"))

    def test_run_success_and_placeholders(self):
        workflows.save("p", ["first cmd", "use {{step_0}} now"])
        res = workflows.run("p", handle=fake_handle)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["steps"]), 2)
        self.assertIn("reply:first cmd", res["steps"][1]["command"])
        self.assertEqual(res["steps"][1]["command"],
                         "use reply:first cmd now")

    def test_run_stops_on_failure(self):
        workflows.save("f", ["ok step", "fail now", "never reached"])
        res = workflows.run("f", handle=fake_handle)
        self.assertFalse(res["ok"])
        self.assertIn("step 2 failed", res["error"])
        self.assertEqual(len(res["steps"]), 2)

    def test_run_missing_workflow(self):
        res = workflows.run("nope", handle=fake_handle)
        self.assertFalse(res["ok"])
        self.assertIn("not found", res["error"])

    def test_run_stats_persist(self):
        workflows.save("s", ["cmd"])
        workflows.run("s", handle=fake_handle)
        self.assertEqual(workflows.get("s")["runs"], 1)
        self.assertEqual(workflows.get("s")["last_status"], "ok")

    def test_export_import_roundtrip(self):
        workflows.save("e", ["a", "b"], "d")
        text = workflows.export("e")
        workflows.delete("e")
        w = workflows.import_json(text)
        self.assertEqual(w["name"], "e")
        self.assertEqual(w["steps"], ["a", "b"])

    def test_corrupt_file_safe(self):
        workflows.DATA_FILE.write_text("{bad json", encoding="utf-8")
        self.assertEqual(workflows.list_workflows(), [])


if __name__ == "__main__":
    unittest.main()
