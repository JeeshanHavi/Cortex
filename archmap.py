"""archmap.py — repository architecture mapper & dependency governance.

Static AST analysis (no imports executed — safe, fast, deterministic):

- ``scan()``        — every module: path, LOC, resolved internal imports
- ``edges()``       — module → module dependency graph
- ``cycles()``      — strongly-connected components (real import cycles)
- ``oversized()``   — modules over a line threshold
- ``duplicates()``  — same-basename files / parallel-implementation hints
- ``check_rules()`` — enforceable boundary rules (violations = errors)
- ``report()``      — markdown + JSON architecture report

Boundary policy lives in ``RULES`` below. Rules marked ``advisory``
document known debt; ``error`` rules must stay green — enforced by
tests/test_architecture.py.

Layer model (bottom → top):
    paths/stdlib  <  voice  <  tools  <  compute  <  brain
                                      |      |
                                       core (orchestration)
                                       policy, sandbox, eventbus...)
                                          |
                                         ui (composition root - the
                                         ONLY layer allowed to wire
                                         everything together)
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent
SCAN_PACKAGES = ("core", "brain", "compute", "ui", "tools", "voice")
OVERSIZED_LINES = 800

# ---------------------------------------------------------------- rules
# Each rule: id, description, predicate(mod_src, mod_dst) -> violation?
# "error" rules are enforced by tests; "advisory" rules document debt.

RULES: List[Dict[str, Any]] = [
    # --- hard boundaries (enforced) -------------------------------------
    {"id": "no-ui-imports",
     "level": "error",
     "desc": "nothing may import ui.* — UI is the top layer",
     "check": lambda s, d: d == "ui" or d.startswith("ui.")},
    {"id": "tools-no-upward",
     "level": "error",
     "desc": "tools.* must not import ui/compute/devkit",
     "check": lambda s, d: s.startswith("tools.") and
              (d == "ui" or d.startswith(("ui.", "compute", "devkit"))
               or d.split(".")[0] in ("ui", "compute", "devkit"))},
    {"id": "compute-no-ui-tools",
     "level": "error",
     "desc": "compute.* must not import ui/tools/devkit",
     "check": lambda s, d: s.startswith("compute.") and
              d.split(".")[0] in ("ui", "tools", "devkit")},
    {"id": "brain-no-ui-tools",
     "level": "error",
     "desc": "brain.* must not import ui/tools/devkit",
     "check": lambda s, d: s.startswith("brain.") and
              d.split(".")[0] in ("ui", "tools", "devkit")},
    {"id": "voice-stdlib-only",
     "level": "error",
     "desc": "voice.* may only depend on paths + stdlib",
     "check": lambda s, d: s.startswith("voice.") and
              d.split(".")[0] not in ("paths",) and
              not _is_stdlib(d)},
    {"id": "no-devkit-imports",
     "level": "error",
     "desc": "runtime packages must not import devkit (dev-only tool)",
     "check": lambda s, d: d.split(".")[0] == "devkit" and
              not s.startswith("tests")},
    {"id": "no-cycles",
     "level": "error",
     "desc": "no import cycles between modules",
     "check": None},   # handled specially via cycles()
    # --- advisory: known layering debt ------------------------------------
    {"id": "adv-compute-to-brain",
     "level": "advisory",
     "desc": "compute.* importing brain.* inverts layering — "
             "brain should depend on compute, not vice versa",
     "check": lambda s, d: s.startswith("compute.") and
              d.split(".")[0] == "brain"},
    {"id": "adv-brain-to-compute",
     "level": "advisory",
     "desc": "brain.* importing compute.* — acceptable today but "
             "watch for growth",
     "check": lambda s, d: s.startswith("brain.") and
              d.split(".")[0] == "compute"},
    {"id": "adv-tools-to-brain",
     "level": "advisory",
     "desc": "tools.* importing brain.user_profile couples leaf "
             "tools to user state — prefer injected config",
     "check": lambda s, d: s.startswith("tools.") and
              d.split(".")[0] == "brain"},
    {"id": "adv-ui-monolith",
     "level": "advisory",
     "desc": "ui.app.py is a 4.6k-line composition root importing "
             "every layer — acceptable as app shell; new ui modules "
             "must stay thin",
     "check": lambda s, d: s == "ui.app"},
]

_STDLIB = set()


def _is_stdlib(mod: str) -> bool:
    """Best-effort stdlib check — known third-party/first-party roots
    are excluded; everything else assumed stdlib (sys.stdlib_module_names
    on 3.10+)."""
    root = mod.split(".")[0]
    if root in SCAN_PACKAGES or root in ("paths", "devkit", "cortex",
                                         "tests", "plugins"):
        return False
    try:
        import sys
        return root in sys.stdlib_module_names
    except Exception:
        return True   # conservative: treat unknown as stdlib → fewer
                      # false violations for voice rule


# ------------------------------------------------------------------ scan

@dataclass
class ModuleInfo:
    name: str
    path: str
    lines: int
    imports: Set[str] = field(default_factory=set)
    # imports executed at module load (function bodies excluded) —
    # only these can cause import-time cycles
    imports_toplevel: Set[str] = field(default_factory=set)


def _module_name(path: Path, root: Path) -> str:
    return ".".join(path.relative_to(root).with_suffix("")
                    .parts)


def _import_names(node: ast.AST) -> List[str]:
    out = []
    if isinstance(node, ast.Import):
        out += [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom) and node.level == 0 \
            and node.module:
        out.append(node.module)
        out += [f"{node.module}.{a.name}" for a in node.names]
    return out


def _module_scope_imports(tree: ast.AST) -> Set[str]:
    """Imports that run at module load: everything except those inside
    function bodies. Class bodies and top-level if/try DO execute at
    import time, so they're included."""
    out: Set[str] = set()

    def visit(node: ast.AST, in_function: bool = False):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue          # deferred — cannot cycle at import
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                out.update(_import_names(child))
            visit(child, in_function)

    visit(tree)
    return out


def scan(root: Optional[Path] = None) -> Dict[str, ModuleInfo]:
    """Parse every .py under SCAN_PACKAGES. No code is executed."""
    root = Path(root) if root else ROOT
    out: Dict[str, ModuleInfo] = {}
    for pkg in SCAN_PACKAGES:
        base = root / pkg
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            try:
                src = f.read_text(encoding="utf-8",
                                  errors="replace")
                tree = ast.parse(src)
            except Exception:
                continue
            imps: Set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        imps.add(a.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        imps.add(node.module)
                        # from pkg import sub → also record pkg.sub
                        for a in node.names:
                            imps.add(f"{node.module}.{a.name}")
            n_lines = src.count("\n") + 1
            out[_module_name(f, root)] = ModuleInfo(
                name=_module_name(f, root),
                path=str(f.relative_to(root)).replace("\\", "/"),
                lines=n_lines, imports=imps,
                imports_toplevel=_module_scope_imports(tree))
    return out


def _resolve(mod: str, known: Set[str]) -> Optional[str]:
    """Resolve an import string to a scanned module name, or None."""
    if mod in known:
        return mod
    # pkg.mod could be pkg/__init__ re-export — try parent chain
    parts = mod.split(".")
    for i in range(len(parts), 0, -1):
        cand = ".".join(parts[:i])
        if cand in known:
            return cand
    return None


def edges(mods: Optional[Dict[str, ModuleInfo]] = None,
          top_level: bool = False) -> Dict[str, Set[str]]:
    """Module → set of scanned modules it imports.
    ``top_level=True`` restricts to import-time edges (function-body
    imports excluded) — the graph that can actually deadlock."""
    mods = mods or scan()
    known = set(mods)
    out: Dict[str, Set[str]] = {}
    for name, info in mods.items():
        dsts = set()
        src_imps = info.imports_toplevel if top_level \
            else info.imports
        for imp in src_imps:
            r = _resolve(imp, known)
            if r and r != name:
                dsts.add(r)
        out[name] = dsts
    return out


# ---------------------------------------------------------------- cycles

def cycles(mods: Optional[Dict[str, ModuleInfo]] = None
           ) -> List[List[str]]:
    """Import-time cycles via Tarjan SCC — only module-scope imports
    count (function-level imports cannot deadlock at import)."""
    e = edges(mods, top_level=True)
    index = 0
    stack: List[str] = []
    onstack: Set[str] = set()
    idx: Dict[str, int] = {}
    low: Dict[str, int] = {}
    sccs: List[List[str]] = []

    def strong(v: str):
        nonlocal index
        idx[v] = low[v] = index
        index += 1
        stack.append(v)
        onstack.add(v)
        for w in e.get(v, ()):
            if w not in idx:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in onstack:
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            s = []
            while True:
                w = stack.pop()
                onstack.discard(w)
                s.append(w)
                if w == v:
                    break
            if len(s) > 1:
                sccs.append(sorted(s))

    for v in e:
        if v not in idx:
            strong(v)
    return sccs


# ------------------------------------------------------------- analysis

def oversized(mods: Optional[Dict[str, ModuleInfo]] = None,
              limit: int = OVERSIZED_LINES
              ) -> List[Tuple[int, str]]:
    mods = mods or scan()
    return sorted(((m.lines, m.name) for m in mods.values()
                   if m.lines > limit), reverse=True)


def duplicates(mods: Optional[Dict[str, ModuleInfo]] = None
               ) -> Dict[str, List[str]]:
    """Same basename in different dirs — possible parallel impls."""
    mods = mods or scan()
    by_base: Dict[str, List[str]] = {}
    for m in mods.values():
        base = Path(m.path).name
        by_base.setdefault(base, []).append(m.name)
    return {b: ns for b, ns in by_base.items() if len(ns) > 1}


def check_rules(mods: Optional[Dict[str, ModuleInfo]] = None
                ) -> Dict[str, List[Dict[str, str]]]:
    """Run RULES against the graph. Returns {level: [violations]}.
    ``no-cycles`` is evaluated via cycles() separately."""
    mods = mods or scan()
    known = set(mods)
    violations: Dict[str, List[Dict[str, str]]] = {
        "error": [], "advisory": []}
    e = edges(mods)
    for src, dsts in e.items():
        for dst in dsts:
            for rule in RULES:
                if rule["check"] is None:
                    continue
                try:
                    if rule["check"](src, dst):
                        violations[rule["level"]].append({
                            "rule": rule["id"], "from": src,
                            "to": dst, "desc": rule["desc"]})
                except Exception:
                    continue
    # cycles → error violations
    for cyc in cycles(mods):
        violations["error"].append({
            "rule": "no-cycles", "from": " / ".join(cyc[:3]),
            "to": cyc[-1], "desc": f"import cycle of {len(cyc)} "
                                   f"modules"})
    return violations


def deferred_cycles(mods: Optional[Dict[str, ModuleInfo]] = None
                    ) -> List[List[str]]:
    """Cycles formed ONLY by function-level (lazy) imports — cannot
    deadlock at import time, but still coupling worth documenting."""
    e = edges(mods, top_level=False)
    # reuse Tarjan via a lightweight SCC on full graph minus pure
    # top-level structure: just run cycles() logic on full edges
    index = 0
    stack: List[str] = []
    onstack: Set[str] = set()
    idx: Dict[str, int] = {}
    low: Dict[str, int] = {}
    sccs: List[List[str]] = []

    def strong(v: str):
        nonlocal index
        idx[v] = low[v] = index
        index += 1
        stack.append(v)
        onstack.add(v)
        for w in e.get(v, ()):
            if w not in idx:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in onstack:
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            s = []
            while True:
                w = stack.pop()
                onstack.discard(w)
                s.append(w)
                if w == v:
                    break
            if len(s) > 1:
                sccs.append(sorted(s))

    for v in e:
        if v not in idx:
            strong(v)
    return sccs


# ---------------------------------------------------------------- report

def report(root: Optional[Path] = None) -> Dict[str, Any]:
    mods = scan(root)
    e = edges(mods)
    v = check_rules(mods)
    return {
        "n_modules": len(mods),
        "n_edges": sum(len(s) for s in e.values()),
        "cycles": cycles(mods),
        "deferred_cycles": deferred_cycles(mods),
        "oversized": [{"lines": n, "module": m}
                      for n, m in oversized(mods)],
        "duplicates": duplicates(mods),
        "violations": v,
        "layers": _layer_summary(mods, e),
    }


def _layer_summary(mods, e) -> Dict[str, Any]:
    layers: Dict[str, Dict[str, int]] = {}
    for name in mods:
        top = name.split(".")[0]
        layers.setdefault(top, {"modules": 0, "imports_out": 0})
        layers[top]["modules"] += 1
        for d in e.get(name, ()):
            if d.split(".")[0] != top:
                layers[top]["imports_out"] += 1
    return layers


def report_markdown(root: Optional[Path] = None) -> str:
    r = report(root)
    lines = ["# Architecture Report", ""]
    lines.append(f"- modules scanned: **{r['n_modules']}**")
    lines.append(f"- internal edges: **{r['n_edges']}**")
    lines.append(f"- import cycles: **{len(r['cycles'])}**")
    lines.append(f"- oversized (>{OVERSIZED_LINES} LOC): "
                 f"**{len(r['oversized'])}**")
    lines.append("")
    lines.append("## Layers (imports leaving package)")
    for layer, s in sorted(r["layers"].items()):
        lines.append(f"- `{layer}`: {s['modules']} modules, "
                     f"{s['imports_out']} cross-package imports")
    lines.append("\n## Boundary violations")
    for level in ("error", "advisory"):
        vs = r["violations"][level]
        lines.append(f"\n### {level.upper()} ({len(vs)})")
        for x in vs[:50]:
            lines.append(f"- `{x['rule']}`: {x['from']} -> {x['to']}")
    if r["cycles"]:
        lines.append("\n## Import-time cycles")
        for c in r["cycles"]:
            lines.append(f"- {' -> '.join(c)}")
    if r.get("deferred_cycles"):
        lines.append("\n## Lazy-import cycles (cannot deadlock, "
                     "still coupling)")
        for c in r["deferred_cycles"]:
            lines.append(f"- {' -> '.join(c)}")
    lines.append("\n## Oversized modules")
    for o in r["oversized"]:
        lines.append(f"- {o['lines']} LOC - `{o['module']}`")
    if r["duplicates"]:
        lines.append("\n## Duplicate basenames (parallel-impl "
                     "candidates - verify before consolidating)")
        for base, mods_ in r["duplicates"].items():
            lines.append(f"- `{base}`: {', '.join(mods_)}")
    return "\n".join(lines) + "\n"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Architecture map")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fail-on-error", action="store_true")
    args = ap.parse_args()
    if args.json:
        print(json.dumps(report(), indent=2, default=str))
    else:
        print(report_markdown())
    if args.fail_on_error and \
            report()["violations"]["error"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
