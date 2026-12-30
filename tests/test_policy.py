"""Tests for core/policy.py — central security policy engine."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import policy as pol


U = pol.Principal("user1", "user")
TOOL = pol.Principal("tool:x", "tool")
MODEL = pol.Principal("llm", "model_output")
SYS = pol.Principal("system", "system")


class TestBasics(unittest.TestCase):
    def setUp(self):
        self.pe = pol.PolicyEngine()

    def test_general_op_allowed_for_user(self):
        d = self.pe.authorize(U, pol.Operation("chat"))
        self.assertTrue(d.allowed)

    def test_sensitive_denied_by_default(self):
        d = self.pe.authorize(U, pol.Operation("file_write"))
        self.assertFalse(d.allowed)
        self.assertTrue(d.requires_approval)

    def test_always_approval_category(self):
        d = self.pe.authorize(U, pol.Operation("file_delete"))
        self.assertFalse(d.allowed)
        self.assertTrue(d.requires_approval)
        self.assertIn("always", d.reason)

    def test_explicit_deny_beats_everything(self):
        self.pe.deny("user1", "file_write")
        gid = self.pe.grant("user1", "file_write")
        d = self.pe.authorize(U, pol.Operation("file_write"),
                              grant_id=gid)
        self.assertFalse(d.allowed)   # deny rule precedes grant

    def test_unknown_category_denied_for_tool(self):
        d = self.pe.authorize(TOOL, pol.Operation("general_x"))
        self.assertFalse(d.allowed)   # tool kind not in allowlist


class TestApprovals(unittest.TestCase):
    def setUp(self):
        self.pe = pol.PolicyEngine()

    def test_grant_enables_op(self):
        gid = self.pe.grant("user1", "file_write")
        d = self.pe.authorize(U, pol.Operation("file_write"),
                              grant_id=gid)
        self.assertTrue(d.allowed)
        self.assertEqual(d.grant_id, gid)

    def test_wrong_principal_grant_fails(self):
        gid = self.pe.grant("user2", "file_write")
        d = self.pe.authorize(U, pol.Operation("file_write"),
                              grant_id=gid)
        self.assertFalse(d.allowed)

    def test_wrong_category_grant_fails(self):
        gid = self.pe.grant("user1", "file_write")
        d = self.pe.authorize(U, pol.Operation("network_egress"),
                              grant_id=gid)
        self.assertFalse(d.allowed)

    def test_stale_approval_expires(self):
        gid = self.pe.grant("user1", "file_write", ttl_s=-1)  # already dead
        d = self.pe.authorize(U, pol.Operation("file_write"),
                              grant_id=gid)
        self.assertFalse(d.allowed)

    def test_revoked_grant_fails(self):
        gid = self.pe.grant("user1", "file_write")
        self.pe.revoke(gid)
        d = self.pe.authorize(U, pol.Operation("file_write"),
                              grant_id=gid)
        self.assertFalse(d.allowed)

    def test_standing_grant(self):
        self.pe.standing_grant("assistant", "file_write")
        d = self.pe.authorize(
            pol.Principal("assistant", "tool"),
            pol.Operation("file_write"))
        self.assertTrue(d.allowed)


class TestConfusedDeputy(unittest.TestCase):
    """A tool/model must never exceed its principal's authority."""

    def setUp(self):
        self.pe = pol.PolicyEngine()

    def test_model_output_cannot_authorize(self):
        d = self.pe.authorize(MODEL, pol.Operation("file_delete"))
        self.assertFalse(d.allowed)

    def test_model_output_denied_even_general_sensitive(self):
        d = self.pe.authorize(MODEL, pol.Operation("settings_change"))
        self.assertFalse(d.allowed)

    def test_llm_plan_is_not_authorization(self):
        # an LLM-generated "plan" arrives as model_output principal —
        # it cannot self-authorize regardless of content
        plan_op = pol.Operation("shell_exec", action="rm -rf /")
        d = self.pe.authorize(MODEL, plan_op)
        self.assertFalse(d.allowed)
        self.assertTrue(d.requires_approval)

    def test_tool_needs_own_grant_not_users(self):
        # user has approval; tool still needs its own — confused deputy
        gid = self.pe.grant("user1", "file_delete")
        tool = pol.Principal("tool:fs", "tool")
        d = self.pe.authorize(tool, pol.Operation("file_delete"),
                              grant_id=gid)
        self.assertFalse(d.allowed)   # grant is user1's, not tool's


class TestGuardBoundary(unittest.TestCase):
    def setUp(self):
        self.pe = pol.PolicyEngine()

    def test_guard_allows_with_grant(self):
        gid = self.pe.grant("user1", "file_write")
        called = []
        self.pe.guard(lambda: called.append(1), U,
                      pol.Operation("file_write"), grant_id=gid)
        self.assertEqual(called, [1])

    def test_guard_blocks_without_grant(self):
        with self.assertRaises(PermissionError):
            self.pe.guard(lambda: None, U, pol.Operation("file_delete"))

    def test_bypass_via_direct_call_still_guarded(self):
        # "alternate entry point" — workflow node calling fn directly
        # must still go through guard; test that guard is the only path
        fn = lambda: "deleted"
        with self.assertRaises(PermissionError):
            self.pe.guard(fn, MODEL, pol.Operation("file_delete"))


class TestEmergencyDisable(unittest.TestCase):
    def test_killswitch_denies_sensitive(self):
        pe = pol.PolicyEngine()
        gid = pe.grant("user1", "file_write")
        pe.emergency_disable(True)
        d = pe.authorize(U, pol.Operation("file_write"), grant_id=gid)
        self.assertFalse(d.allowed)
        self.assertEqual(d.reason, "emergency_disabled")

    def test_killswitch_allows_general(self):
        pe = pol.PolicyEngine()
        pe.emergency_disable(True)
        d = pe.authorize(U, pol.Operation("chat"))
        self.assertTrue(d.allowed)   # chat isn't sensitive

    def test_reenable(self):
        pe = pol.PolicyEngine()
        pe.emergency_disable(True)
        pe.emergency_disable(False)
        gid = pe.grant("user1", "file_write")
        d = pe.authorize(U, pol.Operation("file_write"), grant_id=gid)
        self.assertTrue(d.allowed)


class TestAudit(unittest.TestCase):
    def test_audit_log_written(self):
        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / "audit.jsonl"
            pe = pol.PolicyEngine(str(ap))
            pe.authorize(U, pol.Operation("file_write"))
            pe.authorize(U, pol.Operation("chat"))
            lines = ap.read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)
            e = json.loads(lines[0])
            self.assertIn("decision", e)
            self.assertIn("principal", e)
            self.assertNotIn("hunter2", json.dumps(e))  # no raw args

    def test_decision_trail_in_memory(self):
        pe = pol.PolicyEngine()
        pe.authorize(U, pol.Operation("chat"))
        self.assertEqual(len(pe.audit_trail()), 1)


if __name__ == "__main__":
    unittest.main()
