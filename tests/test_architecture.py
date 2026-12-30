"""Architecture governance tests — audit + rules.

Static checks only: AST scans, no imports executed, no network.
"""
import re
import unittest
from pathlib import Path

import archmap

ROOT = Path(__file__).resolve().parent.parent


class TestScan(unittest.TestCase):
    def test_scan_finds_all_packages(self):
        mods = archmap.scan(ROOT)
        tops = {m.split(".")[0] for m in mods}
        for pkg in ("core", "brain", "compute", "ui", "tools",
                    "voice"):
            self.assertIn(pkg, tops)
        self.assertGreater(len(mods), 100)

    def test_scan_deterministic(self):
        a = archmap.scan(ROOT)
        b = archmap.scan(ROOT)
        self.assertEqual({k: v.lines for k, v in a.items()},
                         {k: v.lines for k, v in b.items()})
        self.assertEqual(
            {k: sorted(v.imports) for k, v in a.items()},
            {k: sorted(v.imports) for k, v in b.items()})

    def test_no_import_time_cycles(self):
        self.assertEqual(archmap.cycles(archmap.scan(ROOT)), [])

    def test_edges_resolve(self):
        mods = archmap.scan(ROOT)
        e = archmap.edges(mods)
        for src, dsts in e.items():
            for d in dsts:
                self.assertIn(d, mods)


class TestBoundaryRules(unittest.TestCase):
    """The enforced dependency rules — violations = test failure."""

    @classmethod
    def setUpClass(cls):
        cls.violations = archmap.check_rules(archmap.scan(ROOT))

    def test_zero_error_violations(self):
        errs = self.violations["error"]
        self.assertEqual(
            errs, [],
            "boundary violations:\n" +
            "\n".join(f"  {v['rule']}: {v['from']} -> {v['to']}"
                      for v in errs))

    def test_no_ui_imports_anywhere(self):
        e = archmap.edges(archmap.scan(ROOT))
        for src, dsts in e.items():
            if src.startswith("ui."):
                continue
            for d in dsts:
                self.assertFalse(
                    d == "ui" or d.startswith("ui."),
                    f"{src} imports UI module {d}")

    def test_voice_is_leaf(self):
        e = archmap.edges(archmap.scan(ROOT))
        for src, dsts in e.items():
            if src.startswith("voice."):
                for d in dsts:
                    top = d.split(".")[0]
                    self.assertIn(top, ("paths",),
                                  f"voice.{src} imports {d}")

    def test_tools_never_import_compute_or_ui(self):
        e = archmap.edges(archmap.scan(ROOT))
        for src, dsts in e.items():
            if src.startswith("tools."):
                for d in dsts:
                    self.assertNotIn(d.split(".")[0],
                                     ("ui", "compute", "devkit"),
                                     f"{src} -> {d}")


class TestAnalysisOutputs(unittest.TestCase):
    def test_oversized_reports_app(self):
        over = archmap.oversized(archmap.scan(ROOT))
        names = [m for _, m in over]
        self.assertIn("ui.app", names)   # known monolith

    def test_duplicates_flags_known_pairs(self):
        dups = archmap.duplicates(archmap.scan(ROOT))
        self.assertIn("privacy.py", dups)
        self.assertIn("runtime.py", dups)

    def test_report_shape(self):
        r = archmap.report(ROOT)
        for k in ("n_modules", "n_edges", "cycles",
                  "deferred_cycles", "oversized", "duplicates",
                  "violations", "layers"):
            self.assertIn(k, r)
        self.assertGreater(r["n_modules"], 100)

    def test_markdown_renders_ascii(self):
        md = archmap.report_markdown(ROOT)
        self.assertIn("Architecture Report", md)
        # must be cp1252-safe for Windows consoles
        md.encode("cp1252")


class TestModuleTestCoverage(unittest.TestCase):
    """Every core/brain/compute module must be referenced by ≥1 test
    file. tools/* is hardware-tier (exempt, documented in LAYERS.md)."""

    EXEMPT = {"__init__"}

    @classmethod
    def setUpClass(cls):
        cls.mods = archmap.scan(ROOT)
        cls.test_text = ""
        tdir = ROOT / "tests"
        for f in tdir.glob("test_*.py"):
            cls.test_text += f.read_text(encoding="utf-8",
                                         errors="replace")

    def _untested(self, pkg):
        out = []
        for name, info in self.mods.items():
            if not name.startswith(pkg + "."):
                continue
            short = name.split(".")[-1]
            if short in self.EXEMPT:
                continue
            # module referenced by dotted path or bare name in tests
            if not re.search(rf"\b{re.escape(short)}\b",
                             self.test_text):
                out.append(name)
        return sorted(out)

    def test_core_modules_have_tests(self):
        missing = self._untested("core")
        self.assertEqual(missing, [],
                         f"untested core modules: {missing}")

    def test_brain_modules_have_tests(self):
        missing = self._untested("brain")
        self.assertEqual(missing, [],
                         f"untested brain modules: {missing}")

    def test_compute_modules_have_tests(self):
        missing = self._untested("compute")
        self.assertEqual(missing, [],
                         f"untested compute modules: {missing}")

    def test_ui_modules_have_tests(self):
        missing = self._untested("ui")
        self.assertEqual(missing, [],
                         f"untested ui modules: {missing}")


class TestNoNetworkInTests(unittest.TestCase):
    """CI must not depend on network/paid APIs/GPU/models.
    Heuristic scan: flag real network primitives in test files;
    localhost probes in devkit/support are allowlisted."""

    ALLOWLIST = {"test_devkit.py"}   # localhost:11434 probes, 1-2s
                                     # timeout, degrade gracefully

    PATTERNS = [
        r"urllib\.request\.urlopen\(",
        r"requests\.(get|post|put|delete)\(",
        r"socket\.create_connection\(",
        r"httpx\.",
        r"api\.openai\.com",
        r"huggingface\.co",
    ]

    def test_no_external_network_calls(self):
        tdir = ROOT / "tests"
        offenders = []
        for f in tdir.glob("test_*.py"):
            if f.name in self.ALLOWLIST:
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            for pat in self.PATTERNS:
                if re.search(pat, text):
                    offenders.append(f"{f.name}: {pat}")
        self.assertEqual(offenders, [],
                         "network calls in unit tests:\n" +
                         "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
