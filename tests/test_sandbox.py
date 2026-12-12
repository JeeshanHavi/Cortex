"""Tests for core/sandbox.py — sandboxed tool execution."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import sandbox as sb


def _spec(**kw):
    base = dict(name="t", fs_roots=[], allow_write=False,
                needs_network=False, needs_subprocess=False,
                destructive=False, timeout_s=5.0)
    base.update(kw)
    return sb.ToolSpec(**base)


class TestPathJail(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.spec = _spec(fs_roots=[self.tmp])

    def test_allowed_path(self):
        p = self.spec and sb.Sandbox().safe_path(
            os.path.join(self.tmp, "f.txt"), self.spec)
        self.assertTrue(str(p).startswith(self.tmp))

    def test_traversal_rejected(self):
        sbx = sb.Sandbox()
        with self.assertRaises(sb.PathEscape):
            sbx.safe_path(os.path.join(self.tmp, "..", "evil"),
                          self.spec)

    def test_outside_root_rejected(self):
        sbx = sb.Sandbox()
        with self.assertRaises(sb.PathEscape):
            sbx.safe_path("C:/Windows/System32", self.spec)

    def test_unc_rejected(self):
        sbx = sb.Sandbox()
        with self.assertRaises(sb.PathEscape):
            sbx.safe_path("\\\\server\\share\\f", self.spec)

    def test_no_roots_declared_denies(self):
        sbx = sb.Sandbox()
        spec = _spec(fs_roots=[])
        with self.assertRaises(sb.PathEscape):
            sbx.safe_path(os.path.join(self.tmp, "f"), spec)

    def test_write_requires_allow_write(self):
        sbx = sb.Sandbox()
        spec = _spec(fs_roots=[self.tmp], allow_write=False)
        with self.assertRaises(sb.PathEscape):
            sbx.safe_path(os.path.join(self.tmp, "f"), spec,
                          for_write=True)


class TestRun(unittest.TestCase):
    def setUp(self):
        self.sbx = sb.Sandbox()

    def test_success(self):
        r = self.sbx.run(_spec(), lambda a: "ok", {})
        self.assertEqual(r, "ok")

    def test_output_cap(self):
        spec = _spec(max_output_bytes=10)
        r = self.sbx.run(spec, lambda a: "x" * 100, {})
        self.assertIn("TRUNCATED", r)
        self.assertLess(len(r), 120)

    def test_audit_recorded(self):
        self.sbx.run(_spec(name="audit_test"), lambda a: 1, {})
        recs = self.sbx.audit()
        self.assertEqual(len(recs), 1)
        self.assertTrue(recs[0].ok)
        self.assertEqual(recs[0].tool, "audit_test")

    def test_exception_recorded(self):
        def boom(a):
            raise RuntimeError("fail")
        with self.assertRaises(RuntimeError):
            self.sbx.run(_spec(), boom, {})
        self.assertFalse(self.sbx.audit()[-1].ok)
        self.assertIn("fail", self.sbx.audit()[-1].error)

    def test_cancel(self):
        self.sbx.cancel()
        with self.assertRaises(sb.Cancelled):
            self.sbx.run(_spec(), lambda a: "x", {})
        self.sbx.reset_cancel()

    def test_validator_rejects(self):
        spec = _spec(validator=lambda a: (_ for _ in ()).throw(
            ValueError("bad args")))
        with self.assertRaises(ValueError):
            self.sbx.run(spec, lambda a: 1, {})


class TestDeadline(unittest.TestCase):
    def test_over_deadline_fails(self):
        import time
        sbx = sb.Sandbox()
        spec = _spec(timeout_s=0.01)
        def slow(a):
            time.sleep(0.05)
            return "done"
        with self.assertRaises(sb.DeadlineExceeded):
            sbx.run(spec, slow, {})
        self.assertTrue(sbx.audit()[-1].timed_out)


class TestConfirmation(unittest.TestCase):
    def test_destructive_needs_confirmation(self):
        sbx = sb.Sandbox()
        spec = _spec(destructive=True)
        with self.assertRaises(sb.SandboxError):
            sbx.run(spec, lambda a: "x", {})
        r = sbx.run(spec, lambda a: "x", {}, confirmation="user_ok")
        self.assertEqual(r, "x")

    def test_external_visible_needs_confirmation(self):
        sbx = sb.Sandbox()
        spec = _spec(external_visible=True)
        with self.assertRaises(sb.SandboxError):
            sbx.run(spec, lambda a: "x", {})


class TestSubprocess(unittest.TestCase):
    def test_subprocess_not_declared_denied(self):
        sbx = sb.Sandbox()
        spec = _spec(needs_subprocess=False)
        with self.assertRaises(sb.SandboxError):
            sbx.run_subprocess(spec, ["python", "-c", "print(1)"])

    def test_subprocess_runs_with_scrubbed_env(self):
        sbx = sb.Sandbox()
        spec = _spec(needs_subprocess=True, timeout_s=10)
        env = sb.Sandbox.scrub_env({"MY_API_KEY": "secret",
                                    "PATH": "x"})
        self.assertNotIn("MY_API_KEY", env)
        self.assertIn("PATH", env)
        r = sbx.run_subprocess(spec, ["python", "-c",
                                      "print('hi')"])
        self.assertTrue(r["ok"])
        self.assertIn("hi", r["output"])

    def test_subprocess_timeout_kills(self):
        sbx = sb.Sandbox()
        spec = _spec(needs_subprocess=True, timeout_s=1)
        with self.assertRaises(sb.DeadlineExceeded):
            sbx.run_subprocess(spec, ["python", "-c",
                                      "import time;time.sleep(10)"])

    def test_argument_injection_safe(self):
        # shell=False + list argv → "; rm -rf" is ONE arg, not a command
        sbx = sb.Sandbox()
        spec = _spec(needs_subprocess=True, timeout_s=10)
        r = sbx.run_subprocess(
            spec, ["python", "-c", "import sys;print(sys.argv[1])",
                   "a; rm -rf /"])
        self.assertIn("a; rm -rf /", r["output"])   # literal arg


if __name__ == "__main__":
    unittest.main()
