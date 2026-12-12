"""docs_gen.py — generate technical docs FROM the actual repository.

Docs are derived, not hand-maintained: module table comes from
archmap.scan + first docstring line; interfaces come from real
``def`` signatures via ast; flows/status are curated but VERIFIED by
tests/test_docs.py (every referenced module/name must exist).

Outputs:
- docs/MAP.md         — module responsibilities + package map
- docs/INTERFACES.md  — public API signatures per stable interface
- docs/CAPABILITIES.md— implemented/experimental/planned/unverified

Run: ``python docs_gen.py`` — deterministic, no network.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import archmap

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"

# Curated execution flows — verified against real call sites by
# tests/test_docs.py (each module named must exist & import path be
# real). Order matters: this IS the request path.
FLOWS = [
    {
        "name": "Chat request (CLI/GUI)",
        "steps": [
            "ui/app.py or cortex.deploy() receives text",
            "core.pipeline.handle_command -> core.intents.normalize",
            "core.router.classify -> route (meta|math|instant|"
            "images|wiki|web|topic|llm)",
            "core.commands.* handlers for deterministic intents",
            "brain.llm.invoke -> provider chain (mode-aware "
            "fallback)",
            "brain.conversation persists turn",
        ],
        "modules": ["ui.app", "cortex", "core.pipeline",
                    "core.intents", "core.router", "core.commands",
                    "brain.llm", "brain.conversation"],
    },
    {
        "name": "Tool execution (sandboxed)",
        "steps": [
            "tool declares ToolSpec capabilities (core.sandbox)",
            "core.policy.authorize -> Decision (deny-by-default)",
            "core.sandbox.safe_path jail for fs access",
            "core.sandbox.run / run_subprocess (shell=False, "
            "scrubbed env)",
            "core.securelog audit record",
        ],
        "modules": ["core.sandbox", "core.policy",
                    "core.securelog", "tools.web_auto"],
    },
    {
        "name": "Rule automation",
        "steps": [
            "core.eventbus publishes typed event",
            "core.rules.handle_event / tick evaluates triggers",
            "conditions checked (whitelist ops, no eval)",
            "privileged actions -> core.policy.authorize",
            "results -> bounded history",
        ],
        "modules": ["core.eventbus", "core.rules",
                    "core.policy"],
    },
    {
        "name": "Plugin lifecycle",
        "steps": [
            "core.plugin_sdk.PluginHost.discover scans plugins/",
            "validate -> api/app-version compat + signature",
            "enable -> hooks isolated per-callback",
            "PluginContext is the ONLY object plugins receive",
        ],
        "modules": ["core.plugin_sdk", "core.eventbus"],
    },
    {
        "name": "DNN training (brain/neural)",
        "steps": [
            "brain.neural.datapipe prepares tensors",
            "brain.neural.engine wraps torch training loop",
            "gradcheck validates gradients",
            "export serializes weights_only-safe",
        ],
        "modules": ["brain.neural.engine",
                    "brain.neural.datapipe",
                    "brain.neural.gradcheck",
                    "brain.neural.export"],
    },
]

# Capability status — the honest implemented/experimental/planned/
# unverified split. Verified by tests where marked.
CAPABILITIES = [
    # (area, feature, status, evidence)
    ("inference", "Ollama/LM Studio local", "implemented",
     "brain.llm PROVIDERS + compute.backends"),
    ("inference", "10 OpenAI-compatible cloud providers",
     "implemented", "brain.llm PROVIDERS; compat-tested via "
     "brain.provider_compat mocks — NOT live-verified for all"),
    ("inference", "speculative decoding", "experimental",
     "brain.speculative — capability-gated, ollama unsupported"),
    ("inference", "tensor parallel / multi-GPU", "unsupported",
     "compute.placement.validate_plan rejects for ollama"),
    ("nlp", "intent classification", "implemented",
     "core.intents + DataBase/intents.json"),
    ("nlp", "self-programming codegen", "experimental",
     "brain.self_programmer — LLM-gated, syntax-checked writes"),
    ("dnn", "PyTorch training engine", "implemented",
     "brain.neural.engine + train.py"),
    ("dnn", "CUDA acceleration", "unverified",
     "torch 2.15.0+cpu baseline — no CUDA in test env"),
    ("memory", "conversation persistence", "implemented",
     "brain.conversation + DataBase/ChatData.txt"),
    ("memory", "profile/custom commands", "implemented",
     "brain.user_profile"),
    ("memory", "vector KB search", "implemented",
     "brain.semsearch/VectorStore"),
    ("security", "policy engine", "implemented",
     "core.policy — deny-by-default, approval grants"),
    ("security", "OS-level sandbox", "unsupported",
     "core.sandbox is API-boundary enforcement, NOT OS isolation "
     "(documented limitation)"),
    ("security", "signed plugin updates", "implemented",
     "core.updater HMAC — symmetric key, integrity not "
     "authenticity"),
    ("automation", "rule engine", "implemented",
     "core.rules — triggers/conditions/actions, policy-gated"),
    ("automation", "scheduled workflows", "implemented",
     "core.scheduler + core.workflows"),
    ("tools", "web/media/iot automation", "implemented",
     "tools/* — hardware-dependent, manual-tier tested"),
    ("tools", "CCTV/vision pipelines", "experimental",
     "tools.cctv, vision/* — device-dependent"),
    ("plugins", "local plugin SDK", "implemented",
     "core.plugin_sdk — sandboxed trust default"),
    ("plugins", "remote marketplace", "planned",
     "deferred — would reuse updater signature verification"),
    ("ui", "Flet desktop app", "implemented",
     "ui/app.py 4.6k LOC monolith + ui.tabs + ui.a11y"),
    ("ui", "screen-reader verified", "unverified",
     "static a11y audit only — needs runtime validation"),
]


def _docstring_summary(path: Path) -> str:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8",
                                        errors="replace"))
        doc = ast.get_docstring(tree) or ""
        first = doc.strip().splitlines()[0] if doc.strip() else ""
        return first[:110]
    except Exception:
        return ""


def _public_functions(path: Path, module: str
                      ) -> List[Tuple[str, str]]:
    """Public top-level functions with signatures — the real API."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8",
                                        errors="replace"))
    except Exception:
        return []
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and not node.name.startswith("_"):
            args = [a.arg for a in node.args.args]
            ret = ""
            if node.returns is not None:
                try:
                    ret = " -> " + ast.unparse(node.returns)
                except Exception:
                    ret = ""
            out.append((node.name,
                        f"{module}.{node.name}({', '.join(args)})"
                        f"{ret}"))
    return out


def gen_map() -> str:
    mods = archmap.scan(ROOT)
    lines = ["# Cortex Module Map", "",
             "Generated by `docs_gen.py` from archmap — do not edit "
             "manually. Regenerate: `python docs_gen.py`", ""]
    by_pkg: Dict[str, List] = {}
    for name, info in mods.items():
        pkg = name.split(".")[0]
        by_pkg.setdefault(pkg, []).append((name, info))
    for pkg in sorted(by_pkg):
        lines.append(f"## `{pkg}/` ({len(by_pkg[pkg])} modules)")
        lines.append("")
        for name, info in sorted(by_pkg[pkg]):
            summary = _docstring_summary(ROOT / info.path)
            lines.append(f"- `{name}` — {info.lines} LOC — {summary}")
        lines.append("")
    # Root-level entry-point scripts (not inside SCAN_PACKAGES)
    scripts = sorted(f.name for f in ROOT.glob("*.py"))
    if scripts:
        lines.append("## Root scripts (entry points)")
        lines.append("")
        for s in scripts:
            summary = _docstring_summary(ROOT / s)
            lines.append(f"- `{s}` — {summary}")
        lines.append("")
    # Packages outside archmap's SCAN_PACKAGES — still documented
    skip = {"core", "brain", "compute", "ui", "tools", "voice",
            "tests", "docs", "DataBase", ".git", "__pycache__",
            ".idea", "plugins", ".github"}
    others = []
    for d in ROOT.iterdir():
        if not d.is_dir() or d.name in skip:
            continue
        pys = [p for p in d.rglob("*.py")
               if "__pycache__" not in p.parts]
        if pys:
            others.append((d.name, len(pys)))
    if others:
        lines.append("## Packages outside archmap scan")
        lines.append("")
        lines.append("Not covered by `archmap` layering rules "
                     "(hardware/device-dependent or legacy):")
        lines.append("")
        for dname, count in sorted(others):
            lines.append(f"### `{dname}/` — {count} modules")
            lines.append("")
            for p in sorted((ROOT / dname).rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(ROOT).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                mod = ".".join(parts)
                summary = _docstring_summary(p)
                lines.append(f"- `{mod}` — {summary}")
            lines.append("")
    return "\n".join(lines)


def gen_interfaces() -> str:
    """Public functions of the STABLE interface modules only —
    matches docs/ARCHITECTURE.md's interface list."""
    stable = {
        "brain.llm": "inference entry",
        "compute.manager": "backend management",
        "core.policy": "authorization",
        "core.sandbox": "tool execution boundary",
        "core.securelog": "audit logging",
        "core.eventbus": "typed events",
        "core.plugin_sdk": "plugin API surface",
        "core.contracts": "boundary validation",
        "core.migrate": "persistence reliability",
        "core.pipeline": "command pipeline",
        "core.router": "intent routing",
        "core.rules": "automation rules",
        "core.workspaces": "workspace isolation",
        "brain.provider_compat": "provider contracts",
        "core.command_palette": "command registry",
        "core.portability": "import/export",
        "brain.kg": "knowledge graph",
        "brain.memresolve": "memory reconciliation",
        "brain.citecheck": "citation verification",
        "brain.compaction": "context compaction",
        "brain.evidence": "evidence retrieval",
        "core.prefs": "user preferences",
        "core.privacy": "data categories",
        "core.support": "diagnostics bundles",
        "core.failinject": "resilience testing",
        "core.leakcheck": "resource lifetimes",
        "devkit": "developer CLI",
        "release": "release engineering",
        "archmap": "architecture audit",
    }
    lines = ["# Public Interfaces", "",
             "Generated by `docs_gen.py` — signatures extracted "
             "from AST, verified by tests/test_docs.py", ""]
    for mod_name, desc in stable.items():
        path = ROOT / (mod_name.replace(".", "/") + ".py")
        if not path.exists():
            lines.append(f"## `{mod_name}` — MISSING ({desc})")
            continue
        lines.append(f"## `{mod_name}` — {desc}")
        lines.append("")
        funcs = _public_functions(path, mod_name)
        if funcs:
            for _name, sig in funcs:
                lines.append(f"- `{sig}`")
        else:
            lines.append("- *(class-based API — see module docstring)*")
        lines.append("")
    return "\n".join(lines)


def gen_capabilities() -> str:
    lines = ["# Capability Status", "",
             "Honest split: implemented / experimental / planned / "
             "unsupported / unverified. Verified by "
             "tests/test_docs.py.", "",
             "| Area | Feature | Status | Evidence |",
             "|---|---|---|---|"]
    for area, feat, status, ev in CAPABILITIES:
        lines.append(f"| {area} | {feat} | **{status}** | {ev} |")
    lines.append("")
    return "\n".join(lines)


def gen_flows() -> str:
    lines = ["# Execution Flows", "",
             "Verified call paths — module names checked against the "
             "real tree by tests/test_docs.py.", ""]
    for f in FLOWS:
        lines.append(f"## {f['name']}")
        lines.append("")
        for i, s in enumerate(f["steps"], 1):
            lines.append(f"{i}. {s}")
        lines.append("")
        lines.append("Modules: " + ", ".join(
            f"`{m}`" for m in f["modules"]))
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    DOCS.mkdir(exist_ok=True)
    (DOCS / "MAP.md").write_text(gen_map(), encoding="utf-8")
    (DOCS / "INTERFACES.md").write_text(gen_interfaces(),
                                        encoding="utf-8")
    (DOCS / "CAPABILITIES.md").write_text(gen_capabilities(),
                                          encoding="utf-8")
    (DOCS / "FLOWS.md").write_text(gen_flows(), encoding="utf-8")
    print("generated: MAP.md INTERFACES.md CAPABILITIES.md FLOWS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
