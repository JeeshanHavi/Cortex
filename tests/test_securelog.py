"""Tests for core/securelog.py — secure logging & audit."""
import json
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import securelog as sl


def _logger(td, **kw):
    return sl.SecureLogger(log_dir=Path(td), **kw)


class TestSchema(unittest.TestCase):
    def test_entry_fields(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            e = lg.info("app", "app.start", "started")
            self.assertIsNotNone(e)
            for f in ("ts", "level", "component", "event",
                      "correlation_id", "category", "message"):
                self.assertTrue(hasattr(e, f))
            self.assertEqual(e.level, "info")
            self.assertEqual(e.category, "operational")

    def test_bad_level_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            with self.assertRaises(ValueError):
                lg._emit("verbose", "app", "app.start")

    def test_correlation_id_auto(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            e1 = lg.info("app", "app.start")
            e2 = lg.info("app", "app.stop")
            self.assertNotEqual(e1.correlation_id, e2.correlation_id)
            e3 = lg.info("app", "app.start", correlation_id="req-42")
            self.assertEqual(e3.correlation_id, "req-42")

    def test_unregistered_event_downgraded(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            e = lg.info("app", "totally.made.up.event", "x")
            self.assertEqual(e.event, "generic")   # not forged

    def test_newline_injection_safe(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start",
                    "line1\n{\"level\":\"critical\",\"event\":\"x\"}")
            lines = (Path(td) / "operational.jsonl") \
                .read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)   # stays one JSON line
            # raw line must contain the escaped \n, not a real newline
            self.assertIn("\\n", lines[0])


class TestRedaction(unittest.TestCase):
    def test_api_key_redacted(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start",
                    "key is sk-abcdefghijklmnop1234 ok")
            content = (Path(td) / "operational.jsonl").read_text()
            self.assertNotIn("sk-abcdefghijklmnop1234", content)
            self.assertIn("sk-***", content)

    def test_password_field_redacted(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start", "password=hunter2secret")
            content = (Path(td) / "operational.jsonl").read_text()
            self.assertNotIn("hunter2secret", content)

    def test_fields_redacted(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start", fields={
                "token": "ghp_abcdefghijklmnopqrstuvwxyz"})
            content = (Path(td) / "operational.jsonl").read_text()
            self.assertNotIn("ghp_abcdefghijklmnop", content)


class TestSinks(unittest.TestCase):
    def test_security_sink_separate(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start")
            lg.permission_denied("tool", "file_delete",
                                 principal="user")
            self.assertTrue((Path(td) / "operational.jsonl").exists())
            self.assertTrue((Path(td) / "security.jsonl").exists())
            sec = (Path(td) / "security.jsonl").read_text()
            self.assertIn("permission.denied", sec)
            ops = (Path(td) / "operational.jsonl").read_text()
            self.assertNotIn("permission.denied", ops)

    def test_debug_requires_enable(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td, debug_enabled=False)
            self.assertIsNone(lg.debug("app", "app.start"))
            lg2 = _logger(Path(td) / "d2", debug_enabled=True)
            self.assertIsNotNone(lg2.debug("app", "app.start"))

    def test_security_convenience_methods(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.credential_change("vault", "rotate", "openai")
            lg.auth_failure("auth", "user1", "bad password")
            lg.suspicious_tool("sandbox", "shell_exec", "undeclared")
            lg.config_changed("settings", "theme")
            tail = lg.tail("security", 10)
            events = {e.event for e in tail}
            self.assertIn("credential.rotated", events)
            self.assertIn("auth.failure", events)
            self.assertIn("tool.suspicious", events)
            self.assertIn("config.changed", events)


class TestBounded(unittest.TestCase):
    def test_rate_limit_failure_loop(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            for _ in range(sl.RATE_LIMIT + 20):
                lg.error("app", "app.error", "crash")
            # after limit, entries stop being written
            path = Path(td) / "operational.jsonl"
            n = len(path.read_text().strip().splitlines())
            self.assertLessEqual(n, sl.RATE_LIMIT)

    def test_rotation(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            # shrink cap for test
            lg._sinks["operational"].write_text("x" * (
                sl.MAX_FILE_BYTES + 10))
            lg.info("app", "app.start", "after rotation")
            files = list(Path(td).glob("operational*.jsonl"))
            self.assertGreaterEqual(len(files), 1)
            # original rotated away, new file has fresh entry
            content = (Path(td) / "operational.jsonl").read_text()
            self.assertIn("app.start", content)


class TestConcurrency(unittest.TestCase):
    def test_concurrent_writes_no_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            def worker(i):
                for j in range(20):
                    lg.info("app", "app.start",
                            f"t{i}-{j}", correlation_id=f"c{i}")
            threads = [threading.Thread(target=worker, args=(i,))
                       for i in range(5)]
            for t in threads: t.start()
            for t in threads: t.join()
            path = Path(td) / "operational.jsonl"
            lines = path.read_text().strip().splitlines()
            # every line must be valid JSON — no interleaved writes
            for line in lines:
                json.loads(line)
            self.assertGreater(len(lines), 50)


class TestExport(unittest.TestCase):
    def test_export_requires_approval(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start", "key sk-abcdefghijklmnop1234")
            out = Path(td) / "bundle.zip"
            r = lg.export_bundle(out, approved=False)
            self.assertFalse(r["exported"])
            self.assertFalse(out.exists())

    def test_export_redacts_and_zips(self):
        with tempfile.TemporaryDirectory() as td:
            lg = _logger(td)
            lg.info("app", "app.start", "token=abc123secretvalue")
            out = Path(td) / "bundle.zip"
            r = lg.export_bundle(out, approved=True)
            self.assertTrue(r["exported"])
            with zipfile.ZipFile(out) as z:
                names = z.namelist()
                self.assertIn("operational.jsonl", names)
                self.assertIn("manifest.json", names)
                content = z.read("operational.jsonl").decode()
                self.assertNotIn("abc123secretvalue", content)


if __name__ == "__main__":
    unittest.main()
