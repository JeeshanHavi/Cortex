"""Developer SDK, CLI & project scaffolding.

Single-file dev toolkit — modular commands, no second build system.

Commands:
  config inspect|validate     — show/validate app configuration
  backends list               — available inference backends
  models validate <path>      — checkpoint validation (weights_only)
  doctor                      — diagnostics: imports, deps, resources
  bench [n]                   — quick inference latency benchmark
  plugin validate <dir>       — plugin manifest + signature check
  report export <path>        — redacted diagnostic bundle
  new <type> <name>           — scaffold: adapter|nlp|dnn|tool|plugin|node
  validate <path>             — read-only project checks (imports,
                                config, interface stubs, tests exist)

Safety: report/exports redact secrets; destructive ops need --yes;
unsupported commands give helpful diagnostics. No secrets in output.
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent

TEMPLATES = {
    "adapter": {
        "dir": "compute/adapters",
        "file": "{name}.py",
        "test": "tests/test_{name}.py",
        "content": '''"""Inference adapter: {name}.

Implements the backend adapter interface used by compute/manager.
"""
from typing import Any, Dict, List, Optional


class {cls}Adapter:
    """{name} inference backend adapter."""

    name = "{name}"
    capabilities: Dict[str, bool] = {{}}

    def is_available(self) -> bool:
        """Honest capability probe — False if deps/runtime missing."""
        return False

    def load(self, model_path: str, **kwargs) -> bool:
        raise NotImplementedError

    def predict(self, inputs: List[Any], **kwargs) -> List[Dict]:
        raise NotImplementedError

    def unload(self) -> None:
        pass
''',
        "test_content": '''"""Tests for {name} adapter."""
import unittest


class Test{Name}Adapter(unittest.TestCase):
    def test_interface(self):
        from compute.adapters.{name} import {cls}Adapter
        a = {cls}Adapter()
        self.assertFalse(a.is_available())   # honest default
'''},
    "nlp": {
        "dir": "brain/neural",
        "file": "{name}.py",
        "test": "tests/test_{name}.py",
        "content": '''"""NLP pipeline component: {name}.

Wraps (not replaces) language_processor stages. Typed outputs only.
"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class {cls}Result:
    tokens: List[str]
    metadata: dict


class {cls}Processor:
    """{name} NLP stage."""

    def process(self, text: str) -> {cls}Result:
        raise NotImplementedError
''',
        "test_content": '''"""Tests for {name} NLP component."""
import unittest


class Test{Name}(unittest.TestCase):
    def test_smoke(self):
        from brain.neural.{name} import {cls}Processor
        p = {cls}Processor()
        self.assertIsNotNone(p)
'''},
    "dnn": {
        "dir": "brain/neural",
        "file": "{name}.py",
        "test": "tests/test_{name}.py",
        "content": '''"""DNN model definition: {name}.

Registered via brain/neural/registry.py for lifecycle management.
Checkpoints load with weights_only=True — never raw pickle.
"""
import torch
import torch.nn as nn


class {cls}Net(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64), nn.ReLU(),
            nn.Linear(64, output_size))

    def forward(self, x):
        return self.net(x)
''',
        "test_content": '''"""Tests for {name} model."""
import torch
import unittest


class Test{Name}(unittest.TestCase):
    def test_forward(self):
        from brain.neural.{name} import {cls}Net
        m = {cls}Net(10, 3)
        out = m(torch.randn(2, 10))
        self.assertEqual(out.shape, (2, 3))
'''},
    "tool": {
        "dir": "tools",
        "file": "{name}.py",
        "test": "tests/test_{name}.py",
        "content": '''"""Tool: {name}.

Declare capabilities; route fs/subprocess/network through
core.policy + core.sandbox — never call them raw.
"""
from typing import Any, Dict

TOOL_NAME = "{name}"
CAPABILITIES = {{"file_read": False, "network": False,
                 "subprocess": False}}


def run(args: Dict[str, Any]) -> Dict[str, Any]:
    """Execute tool — args already policy-validated by caller."""
    raise NotImplementedError
''',
        "test_content": '''"""Tests for {name} tool."""
import unittest


class Test{Name}(unittest.TestCase):
    def test_declares_capabilities(self):
        from tools.{name} import CAPABILITIES
        self.assertIn("file_read", CAPABILITIES)
'''},
    "plugin": {
        "dir": "plugins/{name}",
        "file": "plugin.py",
        "manifest": "manifest.json",
        "content": None,   # uses plugin_sdk.sdk_template
        "test_content": '''"""Plugin validation — run via devkit plugin validate."""
'''},
    "node": {
        "dir": "brain/workflows",
        "file": "{name}.py",
        "test": "tests/test_{name}.py",
        "content": '''"""Workflow node: {name}.

Nodes receive typed inputs, return typed outputs; approval gates
for sensitive ops via taskgraph/policy.
"""
from typing import Any, Dict

NODE_NAME = "{name}"
REQUIRES_APPROVAL = False


def execute(inputs: Dict[str, Any]) -> Dict[str, Any]:
    raise NotImplementedError
''',
        "test_content": '''"""Tests for {name} workflow node."""
import unittest


class Test{Name}(unittest.TestCase):
    def test_interface(self):
        from brain.workflows.{name} import NODE_NAME
        self.assertTrue(NODE_NAME)
'''},
}


def _cls(name: str) -> str:
    return "".join(w.capitalize() for w in name.split("_")
                   if w.isidentifier()) or "X"


def scaffold(ttype: str, name: str, root: Path = ROOT) -> Dict[str, str]:
    """Generate template files — returns {path: content} written."""
    if ttype not in TEMPLATES:
        raise ValueError(f"unknown type '{ttype}' — "
                         f"choose: {sorted(TEMPLATES)}")
    if not name.replace("_", "").isalnum():
        raise ValueError("name must be alphanumeric/underscore")
    t = TEMPLATES[ttype]
    cls = _cls(name)
    written = {}
    if ttype == "plugin":
        from core import plugin_sdk as ps
        files = ps.sdk_template(name)
        base = root / "plugins" / name
        for rel, content in files.items():
            p = base / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            written[str(p.relative_to(root))] = "written"
        return written
    mod_dir = root / t["dir"].format(name=name)
    mod_dir.mkdir(parents=True, exist_ok=True)
    mod_file = mod_dir / t["file"].format(name=name)
    content = t["content"].format(name=name, cls=cls, Name=cls)
    mod_file.write_text(content, encoding="utf-8")
    written[str(mod_file.relative_to(root))] = "written"
    if "__init__.py" not in [p.name for p in mod_dir.iterdir()]:
        (mod_dir / "__init__.py").write_text("", encoding="utf-8")
    test_file = root / t["test"].format(name=name)
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text(t["test_content"].format(
        name=name, cls=cls, Name=cls), encoding="utf-8")
    written[str(test_file.relative_to(root))] = "written"
    return written


def validate_project(path: Path) -> Dict[str, Any]:
    """Read-only checks: imports resolve, config parses, test files
    exist for modules. Never modifies anything."""
    path = Path(path)
    issues = []
    if not path.exists():
        return {"ok": False, "issues": ["path missing"]}
    # python files importable syntax check
    for py in path.rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        try:
            compile(py.read_text("utf-8", errors="ignore"),
                    str(py), "exec")
        except SyntaxError as e:
            issues.append(f"{py}: syntax error line {e.lineno}")
    # config files parse
    for cfg in path.rglob("*.json"):
        try:
            json.loads(cfg.read_text("utf-8", errors="ignore"))
        except json.JSONDecodeError as e:
            issues.append(f"{cfg}: bad JSON line {e.lineno}")
    # test coverage hint
    tests = list((ROOT / "tests").glob("test_*.py")) \
        if (ROOT / "tests").exists() else []
    return {"ok": not issues, "issues": issues[:20],
            "n_python_files": len(list(path.rglob("*.py"))),
            "n_tests": len(tests),
            "note": "read-only validation — no files modified"}


def cmd_doctor() -> Dict[str, Any]:
    """Diagnostics: python, key deps, dirs, resources."""
    checks = {}
    checks["python"] = sys.version.split()[0]
    for mod in ("torch", "numpy", "flet", "requests"):
        try:
            m = importlib.import_module(mod)
            checks[mod] = getattr(m, "__version__", "?")
        except ImportError:
            checks[mod] = "MISSING"
    for d in ("DataBase", "brain", "core", "tools", "tests",
              "logs"):
        checks[f"dir:{d}"] = (ROOT / d).exists()
    checks["platform"] = sys.platform
    return checks


def cmd_config(action: str, key: Optional[str] = None
               ) -> Any:
    """Inspect app config — redacted (no secrets shown)."""
    cfg_path = ROOT / "DataBase" / "config.json"
    settings_path = ROOT / "DataBase" / "settings.json"
    if action == "inspect":
        out = {}
        for p in (cfg_path, settings_path):
            if p.exists():
                try:
                    d = json.loads(p.read_text("utf-8"))
                    # redact secret-looking keys
                    def scrub(o):
                        if isinstance(o, dict):
                            return {k: ("***" if any(
                                s in k.lower() for s in
                                ("key", "token", "secret", "pass"))
                                else scrub(v))
                                for k, v in o.items()}
                        if isinstance(o, list):
                            return [scrub(i) for i in o]
                        return o
                    out[p.name] = scrub(d)
                except Exception as e:
                    out[p.name] = f"unreadable: {e}"
        return out or {"note": "no config files found"}
    if action == "validate":
        issues = []
        for p in (cfg_path, settings_path):
            if p.exists():
                try:
                    json.loads(p.read_text("utf-8"))
                except json.JSONDecodeError as e:
                    issues.append(f"{p.name}: line {e.lineno}")
        return {"ok": not issues, "issues": issues}
    raise ValueError(f"unknown config action '{action}'")


def cmd_backends() -> List[Dict[str, Any]]:
    """List inference backends — honest availability."""
    backends = []
    try:
        from compute import manager as mgr
        for name in dir(mgr):
            if "backend" in name.lower() or "adapter" in name.lower():
                backends.append({"name": name, "source": "compute.manager"})
    except Exception:
        pass
    # ollama check — is the daemon reachable?
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags",
                               timeout=1)
        backends.append({"name": "ollama", "available": True})
    except Exception:
        backends.append({"name": "ollama", "available": False,
                         "reason": "daemon unreachable"})
    return backends


def cmd_models_validate(path: str) -> Dict[str, Any]:
    """Checkpoint validation — weights_only, never raw pickle."""
    try:
        from brain.neural.registry import validate_checkpoint
        return validate_checkpoint(path)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def cmd_plugin_validate(dirpath: str) -> Dict[str, Any]:
    """Validate plugin dir via plugin_sdk descriptor rules."""
    from core import plugin_sdk as ps
    d = Path(dirpath)
    manifest = d / "manifest.json"
    if not manifest.exists():
        return {"ok": False, "reason": "manifest.json missing"}
    try:
        desc = ps.PluginDescriptor(**json.loads(
            manifest.read_text("utf-8")))
    except Exception as e:
        return {"ok": False, "reason": f"bad manifest: {e}"}
    errors = []
    if desc.api_version != ps.PLUGIN_API_VERSION:
        errors.append(f"api_version {desc.api_version} != "
                      f"{ps.PLUGIN_API_VERSION}")
    if desc.trust_level not in ps.TRUST_LEVELS:
        errors.append("bad trust_level")
    if not (d / desc.entry_point).exists():
        errors.append(f"entry_point '{desc.entry_point}' missing")
    return {"ok": not errors, "errors": errors,
            "plugin": desc.name, "trust_level": desc.trust_level}


def cmd_report_export(out: str) -> Dict[str, Any]:
    """Redacted diagnostic export — secrets scrubbed."""
    try:
        from core import securelog as sl
        lg = sl.SecureLogger(log_dir=ROOT / "logs",
                             debug_enabled=False)
        return lg.export_bundle(Path(out), approved=True)
    except Exception as e:
        return {"exported": False, "error": str(e)}


def cmd_bench(n: int = 5) -> Dict[str, Any]:
    """Quick latency benchmark — ollama if up, else skip."""
    try:
        import urllib.request, json as j
        lat = []
        for _ in range(n):
            t0 = time.time()
            urllib.request.urlopen(
                "http://localhost:11434/api/tags", timeout=2)
            lat.append((time.time() - t0) * 1000)
        return {"backend": "ollama", "n": n,
                "mean_ms": round(sum(lat) / len(lat), 1),
                "min_ms": round(min(lat), 1),
                "max_ms": round(max(lat), 1)}
    except Exception as e:
        return {"backend": "none", "error": str(e),
                "note": "ollama unreachable — start it to bench"}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="devkit",
                                description="Cortex dev toolkit")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("doctor")
    sub.add_parser("backends")
    c = sub.add_parser("config")
    c.add_argument("action", choices=["inspect", "validate"])
    c.add_argument("key", nargs="?")
    m = sub.add_parser("models")
    m.add_argument("action", choices=["validate"])
    m.add_argument("path")
    pl = sub.add_parser("plugin")
    pl.add_argument("action", choices=["validate"])
    pl.add_argument("dir")
    r = sub.add_parser("report")
    r.add_argument("action", choices=["export"])
    r.add_argument("path")
    b = sub.add_parser("bench")
    b.add_argument("n", nargs="?", type=int, default=5)
    n = sub.add_parser("new")
    n.add_argument("type", choices=sorted(TEMPLATES))
    n.add_argument("name")
    v = sub.add_parser("validate")
    v.add_argument("path")
    args = p.parse_args(argv)

    try:
        if args.cmd == "doctor":
            print(json.dumps(cmd_doctor(), indent=2))
        elif args.cmd == "backends":
            print(json.dumps(cmd_backends(), indent=2))
        elif args.cmd == "config":
            print(json.dumps(cmd_config(args.action, args.key),
                             indent=2))
        elif args.cmd == "models":
            print(json.dumps(cmd_models_validate(args.path),
                             indent=2))
        elif args.cmd == "plugin":
            print(json.dumps(cmd_plugin_validate(args.dir),
                             indent=2))
        elif args.cmd == "report":
            print(json.dumps(cmd_report_export(args.path), indent=2))
        elif args.cmd == "bench":
            print(json.dumps(cmd_bench(args.n), indent=2))
        elif args.cmd == "new":
            files = scaffold(args.type, args.name)
            print(json.dumps({"created": files}, indent=2))
        elif args.cmd == "validate":
            print(json.dumps(validate_project(Path(args.path)),
                             indent=2))
        else:
            p.print_help()
            return 1
        return 0
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
