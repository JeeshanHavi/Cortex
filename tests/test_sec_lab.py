"""Tests for core/sec_lab.py — threat-model regression lab."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import sec_lab as sl


class TestRegistry(unittest.TestCase):
    def test_threats_registered(self):
        lab = sl.SecLab()
        self.assertGreaterEqual(len(lab.threats), 10)
        for t in lab.threats.values():
            for f in ("id", "title", "stride", "severity", "asset",
                      "boundary", "entry_point", "mitigation",
                      "residual_risk"):
                self.assertTrue(getattr(t, f))
            self.assertIn(t.severity, sl.SEVERITIES)
            self.assertIn(t.stride, sl.STRIDE)

    def test_severity_distribution(self):
        lab = sl.SecLab()
        sevs = {t.severity for t in lab.threats.values()}
        self.assertIn("critical", sevs)
        self.assertIn("high", sevs)


class TestProbes(unittest.TestCase):
    def test_all_probes_block(self):
        lab = sl.SecLab()
        results = lab.run_all()
        self.assertEqual(len(results), len(lab.threats))
        for tid, r in results.items():
            self.assertTrue(r["blocked"],
                            f"{tid} NOT blocked: {r['detail']}")

    def test_findings_recorded(self):
        lab = sl.SecLab()
        lab.run_all()
        self.assertEqual(len(lab.findings), len(lab.threats))
        self.assertTrue(all(f.blocked for f in lab.findings))

    def test_probe_error_counts_as_unblocked(self):
        lab = sl.SecLab()
        lab.threats["T-X"] = sl.Threat(
            "T-X", "bad probe", "tampering", "low", "a", "b", "c",
            "m", "r", probe=lambda: (_ for _ in ()).throw(RuntimeError("x")))
        results = lab.run_all()
        self.assertFalse(results["T-X"]["blocked"])
        self.assertIn("probe error", results["T-X"]["detail"])


class TestReport(unittest.TestCase):
    def test_report_structure(self):
        lab = sl.SecLab()
        lab.run_all()
        r = lab.report()
        for f in ("threats_registered", "probes_run", "blocked",
                  "unblocked", "block_rate", "unblocked_threats",
                  "by_severity", "trigger_paths", "honest_disclaimer",
                  "residual_risks"):
            self.assertIn(f, r)
        self.assertEqual(r["unblocked"], 0)
        self.assertGreater(r["block_rate"], 0.9)
        self.assertIn("does NOT prove", r["honest_disclaimer"])
        self.assertEqual(len(r["residual_risks"]),
                         len(lab.threats))

    def test_unblocked_surfaced(self):
        lab = sl.SecLab()
        lab.threats["T-BAD"] = sl.Threat(
            "T-BAD", "open hole", "tampering", "critical", "a", "b",
            "c", "m", "r",
            probe=lambda: {"blocked": False, "detail": "hole open"})
        lab.run_all()
        r = lab.report()
        self.assertEqual(r["unblocked"], 1)
        self.assertEqual(r["unblocked_threats"][0]["id"], "T-BAD")
        self.assertEqual(r["unblocked_threats"][0]["severity"],
                         "critical")

    def test_custom_threat_register(self):
        lab = sl.SecLab()
        lab.register(sl.Threat("T-CUSTOM", "custom", "repudiation",
                               "low", "a", "b", "c", "m", "r",
                               probe=lambda: {"blocked": True,
                                              "detail": "ok"}))
        results = lab.run_all()
        self.assertTrue(results["T-CUSTOM"]["blocked"])

    def test_trigger_paths_documented(self):
        lab = sl.SecLab()
        r = lab.report()
        for p in ("permissions", "tool_exec", "networking",
                  "serialization", "credentials"):
            self.assertIn(p, r["trigger_paths"])


if __name__ == "__main__":
    unittest.main()
