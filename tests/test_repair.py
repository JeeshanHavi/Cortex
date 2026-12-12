"""Tests for core.repair — diagnostics & guided repair."""
import json
import tempfile
import unittest
from pathlib import Path

from core import repair as RP


class TestDiagnostics(unittest.TestCase):
    def test_gather_real(self):
        rep = RP.gather()
        self.assertIsNotNone(rep.python_version)
        self.assertIsNotNone(rep.disk_free_gb)
        self.assertIsNotNone(rep.backend_reachable)
        self.assertIsInstance(rep.config_errors, list)
        self.assertGreater(rep.gathered_at, 0)

    def test_gather_with_bad_config(self):
        with tempfile.TemporaryDirectory() as td:
            # gather() reads real DATA_DIR — test diagnose() instead
            rep = RP.DiagnosticReport(
                config_errors=["x.json: Expecting value"],
                backend_reachable=False,
                backend_detail="port closed",
                disk_free_gb=0.5,
                writable_data_dir=True,
                recent_errors=["boom"])
            findings = RP.diagnose(rep)
            ids = {f.id: f for f in findings}
            self.assertEqual(ids["config_parse"].confidence,
                             "confirmed")
            self.assertEqual(ids["backend_down"].confidence,
                             "confirmed")
            self.assertEqual(ids["low_disk"].confidence,
                             "confirmed")
            self.assertEqual(ids["recent_errors"].confidence,
                             "hypothesis")
            # low_disk has NO auto-remediation
            self.assertEqual(ids["low_disk"].remediations, [])

    def test_backend_unknown_is_hypothesis(self):
        rep = RP.DiagnosticReport(backend_reachable=None)
        findings = RP.diagnose(rep)
        bk = [f for f in findings if f.id == "backend_unknown"]
        self.assertEqual(bk[0].confidence, "hypothesis")


class TestRepairEngine(unittest.TestCase):
    def _engine(self, td):
        return RP.RepairEngine(audit_path=Path(td) / "audit.jsonl")

    def test_approval_required_first(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            rem = RP.Remediation(
                id="testfix", title="t",
                intended_op="do x", expected_effect="y",
                rollback_method="undo",
                apply_fn=lambda: None,
                verify_fn=lambda: True)
            eng.register(rem)
            res = eng.remediate(rem, approved=False)
            self.assertEqual(res["status"], "awaiting_approval")
            self.assertIn("intended_op", res)
            self.assertIn("rollback_method", res)
            # apply_fn NOT called
            self.assertFalse((Path(td) / "audit.jsonl")
                             .read_text().count("apply_start"))

    def test_apply_verify_success(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            state = {"applied": False}
            rem = RP.Remediation(
                id="fix", title="t", intended_op="x",
                expected_effect="y", rollback_method="z",
                apply_fn=lambda: state.update(applied=True),
                verify_fn=lambda: state["applied"])
            eng.register(rem)
            res = eng.remediate(rem, approved=True)
            self.assertEqual(res["status"], "resolved")
            log = eng.audit_log()
            self.assertTrue(any(e["event"] == "verified"
                                for e in log))

    def test_verify_failure_returns_manual_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            rem = RP.Remediation(
                id="badfix", title="t", intended_op="x",
                expected_effect="y",
                rollback_method="restore backup file",
                apply_fn=lambda: None,
                verify_fn=lambda: False)
            eng.register(rem)
            res = eng.remediate(rem, approved=True)
            self.assertEqual(res["status"], "unverified")
            self.assertEqual(res["manual_recovery"],
                             "restore backup file")
            self.assertIn("do NOT assume", res["note"])

    def test_apply_exception_recorded(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)

            def boom():
                raise RuntimeError("kaput")
            rem = RP.Remediation(
                id="boom", title="t", intended_op="x",
                expected_effect="y", rollback_method="z",
                apply_fn=boom, verify_fn=lambda: True)
            eng.register(rem)
            res = eng.remediate(rem, approved=True)
            self.assertEqual(res["status"], "failed")
            self.assertIn("kaput", res["error"])


class TestForbiddenOps(unittest.TestCase):
    def test_forbidden_remediation_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            eng = RP.RepairEngine(audit_path=Path(td) / "a.jsonl")
            for fid in RP.FORBIDDEN_OPS:
                rem = RP.Remediation(
                    id="innocent_" + fid, title="t",
                    intended_op="x", expected_effect="y",
                    rollback_method="z", apply_fn=lambda: None,
                    verify_fn=lambda: True)
                # id itself isn't forbidden; op text is what matters
                rem.id = fid
                with self.assertRaises(RP.RepairError):
                    eng.register(rem)

    def test_install_language_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            eng = RP.RepairEngine(audit_path=Path(td) / "a.jsonl")
            rem = RP.Remediation(
                id="sneaky", title="t",
                intended_op="install package foo",
                expected_effect="y", rollback_method="z",
                apply_fn=lambda: None, verify_fn=lambda: True)
            with self.assertRaises(RP.RepairError):
                eng.register(rem)

    def test_irreversible_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            eng = RP.RepairEngine(audit_path=Path(td) / "a.jsonl")
            rem = RP.Remediation(
                id="perm", title="t", intended_op="x",
                expected_effect="y", rollback_method="z",
                apply_fn=lambda: None, verify_fn=lambda: True,
                reversible=False)
            with self.assertRaises(RP.RepairError):
                eng.register(rem)

    def test_forbidden_remediate_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self_engine = RP.RepairEngine(
                audit_path=Path(td) / "a.jsonl")
            rem = RP.Remediation(
                id="delete_user_file", title="t",
                intended_op="x", expected_effect="y",
                rollback_method="z", apply_fn=lambda: None,
                verify_fn=lambda: True)
            eng.remediations[rem.id] = rem  # bypass register
            with self.assertRaises(RP.RepairError):
                eng.remediate(rem, approved=True)
            # audited
            self.assertTrue(any(e["event"] == "forbidden_attempt"
                                for e in eng.audit_log()))


class TestSafeConfigEdit(unittest.TestCase):
    def test_backup_and_edit(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text('{"a": 1, "b": 2}')
            bak = RP.safe_config_edit(p, "a", 99)
            self.assertTrue(bak.exists())
            self.assertEqual(json.loads(p.read_text())["a"], 99)
            self.assertEqual(json.loads(bak.read_text())["a"], 1)

    def test_no_leftover_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text('{"a": 1}')
            RP.safe_config_edit(p, "a", 2, backup=False)
            self.assertFalse((Path(td) / "cfg.tmp").exists())


class TestAuditTrail(unittest.TestCase):
    def test_audit_persists(self):
        with tempfile.TemporaryDirectory() as td:
            eng = RP.RepairEngine(audit_path=Path(td) / "a.jsonl")
            eng._audit({"event": "test", "x": 1})
            eng2 = RP.RepairEngine(audit_path=Path(td) / "a.jsonl")
            log = eng2.audit_log()
            self.assertEqual(log[0]["event"], "test")
            self.assertIn("ts", log[0])


if __name__ == "__main__":
    unittest.main()
