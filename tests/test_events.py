"""Tests for the structured event log (core/events.py)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import events


class _TmpLog:
    """Point events at a temp file for the duration of a test."""

    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = events.LOG_PATH
        events.LOG_PATH = Path(self.dir.name) / "event_log.jsonl"
        return self

    def __exit__(self, *a):
        events.LOG_PATH = self._old
        self.dir.cleanup()


class TestEvents(unittest.TestCase):
    def test_log_and_read(self):
        with _TmpLog():
            events.info("test", "hello", "world")
            events.warning("gpu", "low_vram")
            events.error("llm", "fail", "boom")
            all_ev = events.read_events()  # newest first
            self.assertEqual(len(all_ev), 3)
            self.assertEqual(all_ev[0]["severity"], "error")
            self.assertIn("llm", [e["component"] for e in all_ev])

    def test_severity_ordering(self):
        with _TmpLog():
            events.info("a", "i")
            events.error("b", "e")
            sev = events.read_events(severity="error")
            self.assertEqual(len(sev), 1)
            self.assertEqual(sev[0]["component"], "b")

    def test_component_filter(self):
        with _TmpLog():
            events.info("alpha", "x")
            events.info("beta", "y")
            evs = events.read_events(component="alpha")
            self.assertEqual(len(evs), 1)

    def test_query_substring(self):
        with _TmpLog():
            events.info("app", "startup_complete")
            events.info("app", "shutdown")
            self.assertEqual(
                len(events.read_events(query="startup")), 1)

    def test_limit(self):
        with _TmpLog():
            for i in range(50):
                events.info("t", f"e{i}")
            self.assertEqual(len(events.read_events(limit=10)), 10)

    def test_corrupt_lines_skipped(self):
        with _TmpLog():
            events.info("ok", "fine")
            with open(events.LOG_PATH, "a", encoding="utf-8") as f:
                f.write("{not json\n")
            evs = events.read_events()
            self.assertEqual(len(evs), 1)

    def test_secret_redaction(self):
        with _TmpLog():
            events.info("api", "key_saved",
                        "api_key=sk-abc123456789 ghp_abcdefghijklmnop")
            events.info("api", "cfg", data={"api_key": "sekret",
                                             "note": "ok"})
            raw = events.LOG_PATH.read_text(encoding="utf-8")
            self.assertNotIn("sk-abc123456789", raw)
            self.assertNotIn("ghp_abcdefghijklmnop", raw)
            self.assertNotIn("sekret", raw)
            self.assertIn('"***"', raw)

    def test_structured_data_redacted_by_key(self):
        with _TmpLog():
            events.info("api", "cfg", data={
                "password": "hunter2", "endpoint": "https://x"})
            evs = events.read_events()
            self.assertEqual(evs[0]["data"]["password"], "***")
            self.assertEqual(evs[0]["data"]["endpoint"], "https://x")

    def test_stats_and_export(self):
        with _TmpLog():
            events.info("a", "one")
            events.warning("b", "two")
            stats = events.stats()
            self.assertGreaterEqual(stats["total"], 2)
            txt = events.export_text()
            self.assertIn("a: one", txt)

    def test_clear(self):
        with _TmpLog():
            events.info("x", "y")
            self.assertGreater(events.clear(), 0)
            self.assertEqual(events.read_events(), [])

    def test_unknown_severity_falls_back(self):
        with _TmpLog():
            events.log("bogus", "c", "e")
            self.assertEqual(events.read_events()[0]["severity"], "info")


if __name__ == "__main__":
    unittest.main()
