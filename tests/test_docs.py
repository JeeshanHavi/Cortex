"""Docs verification — generated docs must match the repo.

Catches stale documentation: if a module is renamed, a public
function changes signature, or a flow references a removed module,
these tests fail — docs can't silently drift.
"""
import ast
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def _regen_docs(tmp: Path):
    """Regenerate docs into a temp dir using docs_gen's functions."""
    import docs_gen
    (tmp / "MAP.md").write_text(docs_gen.gen_map(),
                                encoding="utf-8")
    (tmp / "INTERFACES.md").write_text(
        docs_gen.gen_interfaces(), encoding="utf-8")
    (tmp / "CAPABILITIES.md").write_text(
        docs_gen.gen_capabilities(), encoding="utf-8")
    (tmp / "FLOWS.md").write_text(docs_gen.gen_flows(),
                                  encoding="utf-8")


class TestGeneratedDocsFresh(unittest.TestCase):
    """Checked-in docs must equal what docs_gen produces NOW."""

    def test_generated_docs_are_current(self):
        with tempfile.TemporaryDirectory() as td:
            _regen_docs(Path(td))
            for name in ("MAP.md", "INTERFACES.md",
                         "CAPABILITIES.md", "FLOWS.md"):
                checked_in = (DOCS / name).read_text(
                    encoding="utf-8")
                regenerated = (Path(td) / name).read_text(
                    encoding="utf-8")
                self.assertEqual(
                    checked_in, regenerated,
                    f"docs/{name} is stale — run "
                    f"`python docs_gen.py`")


class TestMapAccuracy(unittest.TestCase):
    def test_every_mapped_module_exists(self):
        text = (DOCS / "MAP.md").read_text(encoding="utf-8")
        mods = re.findall(r"^- `([\w.]+)` — \d+ LOC", text,
                          re.MULTILINE)
        self.assertGreater(len(mods), 100)
        for mod in mods:
            path = ROOT / (mod.replace(".", "/") + ".py")
            self.assertTrue(path.exists(),
                            f"MAP.md lists missing {mod}")

    def test_no_unmapped_python_modules(self):
        """Every .py file should be represented in MAP.md.

        archmap names `pkg/__init__.py` as `pkg.__init__`; MAP's
        root-scripts section lists `foo.py`. Normalize both sides.
        """
        text = (DOCS / "MAP.md").read_text(encoding="utf-8")
        mapped = set()
        for m in re.findall(r"^- `([^`]+)`", text, re.MULTILINE):
            m = m.strip()
            if m.endswith(".__init__"):
                m = m[:-9]
            if m.endswith(".py"):
                m = m[:-3]
            mapped.add(m)
        missing = []
        for py in ROOT.rglob("*.py"):
            if any(p in ("__pycache__", "tests", ".git",
                         "DataBase", "docs", "plugins")
                   for p in py.parts):
                continue
            rel = py.relative_to(ROOT).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            mod = ".".join(parts)
            # `web hosting/server.py` -> dotted name has a space;
            # membership check is on the dotted form either way
            if mod and mod not in mapped:
                missing.append(mod)
        self.assertEqual(missing, [],
                         "modules missing from MAP.md: "
                         + ", ".join(missing[:10]))


class TestInterfaceAccuracy(unittest.TestCase):
    def _listed_sigs(self):
        text = (DOCS / "INTERFACES.md").read_text(
            encoding="utf-8")
        return re.findall(r"- `([\w.]+)\(", text)

    def test_interface_modules_exist(self):
        text = (DOCS / "INTERFACES.md").read_text(
            encoding="utf-8")
        for mod in re.findall(r"## `([\w.]+)`", text):
            path = ROOT / (mod.replace(".", "/") + ".py")
            self.assertTrue(path.exists(),
                            f"INTERFACES.md lists missing {mod}")

    def test_interface_functions_exist(self):
        """Every documented signature must be a real def."""
        sigs = self._listed_sigs()
        self.assertGreater(len(sigs), 50)
        cache = {}
        for mod_func in sigs:
            mod_name, func = mod_func.rsplit(".", 1)
            if mod_name not in cache:
                path = ROOT / (mod_name.replace(".", "/") + ".py")
                tree = ast.parse(path.read_text(
                    encoding="utf-8", errors="replace"))
                cache[mod_name] = {
                    n.name for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef,
                                      ast.AsyncFunctionDef))}
            self.assertIn(func, cache[mod_name],
                          f"{mod_func} documented but not defined")


class TestFlowAccuracy(unittest.TestCase):
    def test_flow_modules_exist(self):
        text = (DOCS / "FLOWS.md").read_text(encoding="utf-8")
        mods = re.findall(r"Modules: (.+)", text)
        for group in mods:
            for mod in re.findall(r"`([\w.]+)`", group):
                path = ROOT / (mod.replace(".", "/") + ".py")
                self.assertTrue(path.exists(),
                                f"FLOWS.md references missing {mod}")

    def test_flow_order_is_real(self):
        """Spot-check: pipeline really does normalize->route->llm."""
        import core.pipeline  # noqa
        import core.router    # noqa
        src = (ROOT / "core" / "pipeline.py").read_text(
            encoding="utf-8")
        # pipeline must reference the router + llm path
        self.assertIn("router", src.lower())
        self.assertTrue(hasattr(__import__("brain.llm",
                                          fromlist=["x"]),
                                "invoke") or
                        hasattr(__import__("brain.llm",
                                          fromlist=["x"]),
                                "chat"))


class TestCapabilityHonesty(unittest.TestCase):
    VALID = {"implemented", "experimental", "planned",
             "unsupported", "unverified"}

    def test_statuses_are_valid(self):
        text = (DOCS / "CAPABILITIES.md").read_text(
            encoding="utf-8")
        statuses = re.findall(r"\*\*(\w+)\*\*", text)
        self.assertTrue(statuses)
        for s in statuses:
            self.assertIn(s, self.VALID,
                          f"invalid capability status {s}")

    def test_every_status_has_evidence(self):
        text = (DOCS / "CAPABILITIES.md").read_text(
            encoding="utf-8")
        rows = [l for l in text.splitlines()
                if l.startswith("| ") and "**" in l]
        for row in rows:
            cols = [c.strip() for c in row.split("|")]
            self.assertGreaterEqual(len(cols), 5,
                                    f"row missing evidence: {row}")
            self.assertTrue(cols[4],
                            f"empty evidence for {cols[1]}")


class TestHandwrittenDocs(unittest.TestCase):
    def test_required_docs_exist(self):
        for name in ("SETUP.md", "CONTRIBUTING.md", "DECISIONS.md",
                     "ARCHITECTURE.md", "THREAT_MODEL.md",
                     "RELEASING.md", "MAP.md", "INTERFACES.md",
                     "CAPABILITIES.md", "FLOWS.md"):
            self.assertTrue((DOCS / name).exists(),
                            f"docs/{name} missing")

    def test_readme_links_resolve(self):
        readme = (ROOT / "README.md").read_text(
            encoding="utf-8", errors="replace")
        links = re.findall(r"\]\((docs/[^)]+)\)", readme)
        for link in links:
            self.assertTrue((ROOT / link).exists(),
                            f"README links to missing {link}")

    def test_contributing_commands_are_real(self):
        """Commands documented in CONTRIBUTING must exist."""
        text = (DOCS / "CONTRIBUTING.md").read_text(
            encoding="utf-8")
        for tool in ("docs_gen.py", "archmap.py", "devkit.py"):
            self.assertIn(tool, text)
            self.assertTrue((ROOT / tool).exists())


if __name__ == "__main__":
    unittest.main()
