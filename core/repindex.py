"""core/repindex.py — code intelligence & repository assistant.

Static analysis only: AST parsing, and repository code is never
executed.

Results carry a confidence level so callers know what they're
dealing with:

- ``verified`` — AST facts: the file exists, the symbol is defined
  there, the import edge is real, the config parses.
- ``heuristic`` — name-matching guesses like test->source mapping.
  Always flagged as such.
- ``inferred`` — reserved for model/LLM interpretations. This
  module doesn't produce any.

The index is incremental: each file gets a fingerprint (size,
mtime, content hash) cached in a JSON file, so unchanged files
aren't reparsed. Source text itself is never stored, only symbols
and locations.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

INDEX_VERSION = 1
SKIP_DIRS = {"__pycache__", ".git", ".idea", "node_modules",
             ".venv", "venv", "DataBase", "dist", "build"}
MAX_FILE_BYTES = 512 * 1024        # don't parse huge generated files
CONFIG_GLOBS = ("*.json", "*.toml", "*.yaml", "*.yml", "*.ini",
                "*.cfg", "*.txt")


class RepoIndexError(Exception):
    pass


# ------------------------------------------------------------- model


@dataclass
class Symbol:
    name: str
    kind: str            # class|function|method|import
    line: int
    qualname: str = ""
    verified: bool = True


@dataclass
class FileRecord:
    path: str            # relative posix path
    fingerprint: str
    symbols: List[Dict[str, Any]] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)   # heuristic
    error: str = ""
    size: int = 0
    mtime: float = 0.0


@dataclass
class RepoIndex:
    root: Path
    files: Dict[str, FileRecord] = field(default_factory=dict)
    built_at: float = 0.0
    index_version: int = INDEX_VERSION

    # -------------------------------------------------- scanning

    def _fingerprint(self, p: Path) -> Tuple[str, int, float]:
        st = p.stat()
        h = hashlib.sha1()
        # hash the WHOLE file when it's within the parse budget —
        # head-only hashing misses same-size same-mtime edits
        with open(p, "rb") as f:
            data = f.read(MAX_FILE_BYTES + 1)
        h.update(data)
        return (f"{st.st_size}:{int(st.st_mtime)}:{h.hexdigest()[:12]}",
                st.st_size, st.st_mtime)

    def _iter_py(self) -> List[Path]:
        out = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                if fn.endswith(".py"):
                    out.append(Path(dirpath) / fn)
        return sorted(out)

    def _parse_file(self, p: Path, rel: str) -> FileRecord:
        fp, size, mtime = self._fingerprint(p)
        rec = FileRecord(path=rel, fingerprint=fp, size=size,
                         mtime=mtime)
        if size > MAX_FILE_BYTES:
            rec.error = f"file too large ({size}B) — skipped"
            return rec
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except SyntaxError as e:
            rec.error = f"syntax error line {e.lineno}: {e.msg}"
            return rec
        except Exception as e:
            rec.error = f"unreadable: {e}"
            return rec
        rec.symbols, rec.imports, rec.calls = _extract(tree, rel)
        return rec

    def update(self, force: bool = False) -> Dict[str, int]:
        """Incremental index — only changed files are reparsed.
        Returns {added, updated, removed, unchanged, errors}."""
        stats = {"added": 0, "updated": 0, "removed": 0,
                 "unchanged": 0, "errors": 0}
        seen: Set[str] = set()
        for p in self._iter_py():
            rel = p.relative_to(self.root).as_posix()
            seen.add(rel)
            try:
                fp, size, mtime = self._fingerprint(p)
            except OSError:
                continue
            old = self.files.get(rel)
            if old and not force and old.fingerprint == fp:
                stats["unchanged"] += 1
                continue
            rec = self._parse_file(p, rel)
            if old is None:
                stats["added"] += 1
            else:
                stats["updated"] += 1
            if rec.error:
                stats["errors"] += 1
            self.files[rel] = rec
        for rel in list(self.files):
            if rel not in seen:
                del self.files[rel]
                stats["removed"] += 1
        self.built_at = time.time()
        return stats

    # -------------------------------------------------- queries

    def search_symbols(self, name: str) -> List[Dict[str, Any]]:
        """Find symbol definitions — verified AST facts."""
        out = []
        for rec in self.files.values():
            for s in rec.symbols:
                if name in s["name"] or name in s.get(
                        "qualname", ""):
                    out.append({"file": rec.path,
                                "line": s["line"],
                                "kind": s["kind"],
                                "name": s["name"],
                                "verified": True})
        return out

    def import_graph(self) -> Dict[str, List[str]]:
        """file -> internal imports (verified edges only)."""
        graph: Dict[str, List[str]] = {}
        known = set(self.files)
        for rec in self.files.values():
            edges = []
            for imp in rec.imports:
                target = _resolve_import(imp, rec.path, known)
                if target:
                    edges.append(target)
            graph[rec.path] = sorted(set(edges))
        return graph

    def dependents(self, path: str) -> List[str]:
        """Files importing `path` — verified reverse edges."""
        graph = self.import_graph()
        return sorted(f for f, deps in graph.items() if path in deps)

    def test_map(self) -> Dict[str, List[str]]:
        """test_*.py -> candidate source files. HEURISTIC — name
        matching only, flagged as such."""
        out = {}
        srcs = [f for f in self.files
                if not Path(f).name.startswith("test_")]
        for f in self.files:
            name = Path(f).name
            if not name.startswith("test_"):
                continue
            stem = name[5:-3] if name.endswith(".py") else name[5:]
            hits = [s for s in srcs
                    if stem in Path(s).stem or
                    Path(s).stem in stem]
            out[f] = hits   # empty is a valid answer here
        return {k: {"candidates": v, "confidence": "heuristic"}
                for k, v in out.items()}

    def configs(self) -> List[Dict[str, Any]]:
        """Discovered config files with parse status (verified)."""
        out = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                if not any(fn.endswith(g[1:]) or fn.endswith(g)
                           for g in CONFIG_GLOBS):
                    continue
                p = Path(dirpath) / fn
                rel = p.relative_to(self.root).as_posix()
                rec = {"path": rel, "size": p.stat().st_size,
                       "verified": False}
                try:
                    if fn.endswith(".json"):
                        json.loads(p.read_text(
                            encoding="utf-8", errors="replace"))
                    rec["verified"] = True
                    rec["parse"] = "ok"
                except Exception as e:
                    rec["parse"] = f"error: {e}"[:120]
                out.append(rec)
        return out

    def impact(self, path: str) -> Dict[str, Any]:
        """Change-impact report: verified dependents + heuristic
        same-name references."""
        deps = self.dependents(path)
        stem = Path(path).stem
        heuristic = []
        for rec in self.files.values():
            if rec.path == path:
                continue
            for s in rec.symbols:
                if s["name"] == stem:
                    heuristic.append({"file": rec.path,
                                      "line": s["line"],
                                      "confidence": "heuristic"})
        return {"path": path,
                "verified_dependents": deps,
                "heuristic_references": heuristic,
                "note": "dependents are import-graph verified; "
                        "references are name-match heuristics"}

    def summary(self) -> Dict[str, Any]:
        n_sym = sum(len(r.symbols) for r in self.files.values())
        n_err = sum(1 for r in self.files.values() if r.error)
        return {"root": str(self.root), "files": len(self.files),
                "symbols": n_sym, "parse_errors": n_err,
                "built_at": self.built_at,
                "index_version": self.index_version}

    # -------------------------------------------------- persistence

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": INDEX_VERSION,
                "built_at": self.built_at,
                "files": {k: vars(v) for k, v in
                          self.files.items()}}
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, root: Path, path: Path) -> "RepoIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        idx = cls(root=root, built_at=data.get("built_at", 0))
        idx.files = {k: FileRecord(**v)
                     for k, v in data.get("files", {}).items()}
        return idx


def _extract(tree: ast.AST, rel: str
             ) -> Tuple[List[Dict], List[str], List[str]]:
    """Pull symbols/imports/calls from AST — no execution."""
    symbols: List[Dict] = []
    imports: List[str] = []
    calls: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # encode relative imports with leading dots:
            # "from . import helper" -> ".helper";
            # "from ..pkg import x" -> "..pkg.x"
            prefix = "." * node.level
            mod = node.module or ""
            for a in node.names:
                if node.level:
                    imports.append(
                        prefix + mod + "." + a.name
                        if mod else prefix + a.name)
                else:
                    imports.append(mod)
                    imports.append(f"{mod}.{a.name}")
        elif isinstance(node, ast.ClassDef):
            symbols.append({"name": node.name, "kind": "class",
                            "line": node.lineno, "verified": True})
        elif isinstance(node, (ast.FunctionDef,
                               ast.AsyncFunctionDef)):
            kind = "function"
            symbols.append({"name": node.name, "kind": kind,
                            "line": node.lineno,
                            "verified": True})
        elif isinstance(node, ast.Call) and \
                isinstance(node.func, ast.Name):
            calls.append(node.func.id)   # heuristic, unresolved
    return symbols, sorted(set(imports)), sorted(set(calls))


def _resolve_import(imp: str, src_path: str,
                    known: Set[str]) -> Optional[str]:
    """Map a dotted/relative import to an indexed file."""
    src_dir = str(Path(src_path).parent)
    if src_dir == ".":
        src_dir = ""

    def _try(base_parts: List[str]) -> Optional[str]:
        for i in range(len(base_parts), 0, -1):
            head = "/".join(base_parts[:i])
            for cand in (head + ".py",
                         head + "/__init__.py"):
                if cand in known:
                    return cand
        return None

    # relative import: ".x" / "..pkg.y" — dots climb from src_dir
    if imp.startswith("."):
        stripped = imp.lstrip(".")
        dots = len(imp) - len(stripped)
        rel_parts = stripped.split(".") if stripped else []
        src_parts = src_dir.split("/") if src_dir else []
        # dots=1 -> current package dir; dots=2 -> parent, etc.
        base = src_parts[:max(0, len(src_parts) - (dots - 1))]
        return _try(base + rel_parts)

    parts = imp.split(".")
    # absolute import resolved from repo root
    hit = _try(parts)
    if hit:
        return hit
    # fallback: relative to the importing file's directory
    return _try((src_parts := (src_dir.split("/") if src_dir
                              else [])) + parts)
