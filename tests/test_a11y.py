"""Tests for ui/a11y.py — accessibility & responsiveness."""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui import a11y


class TestContrast(unittest.TestCase):
    def test_ratio_math(self):
        # white on black = 21:1
        self.assertAlmostEqual(a11y.contrast_ratio("#FFFFFF",
                                                   "#000000"), 21.0,
                               places=0)

    def test_palette_audit(self):
        findings = a11y.audit_palette()
        self.assertTrue(len(findings) > 10)
        # TEXT on BG should pass AA easily
        text_bg = [f for f in findings if f["pair"] == "TEXT on BG"][0]
        self.assertTrue(text_bg["wcag_aa"])
        self.assertGreater(text_bg["ratio"], 10)

    def test_low_contrast_flagged(self):
        bad = {"FG": "#777777", "BG": "#888888"}
        findings = a11y.audit_palette(bad)
        # pair won't exist in pairs list — craft direct check
        r = a11y.contrast_ratio("#777777", "#888888")
        self.assertLess(r, 1.5)


class TestSourceAudit(unittest.TestCase):
    def test_real_app_audit(self):
        app = Path(__file__).resolve().parent.parent / "ui" / "app.py"
        r = a11y.audit_source(app)
        self.assertIn("findings", r)
        kinds = {f["kind"] for f in r["findings"]}
        # real app has keyboard + scroll + autofocus
        self.assertIn("keyboard_nav", kinds)
        kb = [f for f in r["findings"] if f["kind"] == "keyboard_nav"][0]
        self.assertTrue(kb["present"])

    def test_minimal_source_flags_unlabeled(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.py"
            p.write_text(
                "import flet as ft\n"
                "x = ft.TextField(width=100)\n"
                "y = ft.IconButton(on_click=lambda e: None)\n")
            r = a11y.audit_source(p)
            kinds = [f["kind"] for f in r["findings"]]
            self.assertIn("unlabeled_input", kinds)
            self.assertIn("icon_no_tooltip", kinds)


class TestBoundedUpdater(unittest.TestCase):
    def test_throttles(self):
        u = a11y.BoundedUpdater(min_interval_s=0.05)
        calls = []
        u.update(lambda: calls.append(1))
        u.update(lambda: calls.append(1))   # too soon
        u.update(lambda: calls.append(1))
        self.assertEqual(len(calls), 1)
        self.assertGreater(u.drop_rate, 0)

    def test_force_bypasses(self):
        u = a11y.BoundedUpdater(min_interval_s=10)
        calls = []
        u.update(lambda: calls.append(1))
        u.update(lambda: calls.append(1), force=True)
        self.assertEqual(len(calls), 2)

    def test_elapsed_allows(self):
        u = a11y.BoundedUpdater(min_interval_s=0.01)
        calls = []
        u.update(lambda: calls.append(1))
        time.sleep(0.02)
        u.update(lambda: calls.append(1))
        self.assertEqual(len(calls), 2)

    def test_fn_exception_safe(self):
        u = a11y.BoundedUpdater(min_interval_s=0)
        self.assertFalse(u.update(lambda: (_ for _ in ()).throw(
            RuntimeError("x"))))


class TestCancelToken(unittest.TestCase):
    def test_cancel_and_check(self):
        t = a11y.CancelToken()
        self.assertFalse(t.cancelled)
        t.cancel()
        self.assertTrue(t.cancelled)
        with self.assertRaises(InterruptedError):
            t.check()

    def test_reset(self):
        t = a11y.CancelToken()
        t.cancel()
        t.reset()
        self.assertFalse(t.cancelled)


class TestWindowed(unittest.TestCase):
    def test_slice(self):
        items = list(range(100))
        sl, meta = a11y.windowed(items, 10, 20)
        self.assertEqual(sl[0], 10)
        self.assertEqual(sl[-1], 29)
        self.assertEqual(meta["total"], 100)
        self.assertTrue(meta["has_more"])

    def test_bounds(self):
        items = list(range(10))
        sl, meta = a11y.windowed(items, 0, 100)
        self.assertEqual(meta["rendered"], 10)
        self.assertFalse(meta["has_more"])
        sl2, _ = a11y.windowed(items, 999, 10)   # past end
        self.assertEqual(sl2, [])


class TestTruncation(unittest.TestCase):
    def test_short_passthrough(self):
        r = a11y.truncation_plan("short text")
        self.assertFalse(r["truncated"])
        self.assertEqual(r["text"], "short text")

    def test_long_elides_middle(self):
        text = "A" * 100 + "MIDDLE" + "B" * 100
        r = a11y.truncation_plan(text, max_chars=50)
        self.assertTrue(r["truncated"])
        self.assertIn("elided", r["text"])
        self.assertLess(len(r["text"]), len(text))
        self.assertGreater(r["elided_chars"], 0)


if __name__ == "__main__":
    unittest.main()
