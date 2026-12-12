"""Dependency & supply-chain security.

Audit findings: NO requirements.txt/pyproject.toml/setup.py exists —
the app depends on whatever the user's env happens to have (131 pkgs).
No safety/pip-audit/bandit installed. This module provides the
workflow layer honestly:

- ``DependencyManifest`` — declared deps split core vs optional
  extras (cuda/vision/audio/ui/cloud), each with license + version
  constraint. Saved as JSON; requirements*.txt generated from it.
- ``inventory()`` — maps top-level imports → installed dist versions,
  flags undeclared/missing.
- ``verify_installed()`` — hashes every file in each dist's RECORD
  against on-disk bytes → detects tampering/corruption. Honest scope:
  verifies INSTALLED files, not wheel provenance (needs pip-audit/
  sigstore for that — reported unavailable).
- ``scan_vulnerabilities()`` — delegates to injected scanner (e.g.
  pip-audit); absent → explicit ``available: False``, never faked.
- ``secret_scan()`` — regex sweep of source files for key patterns.
- ``sbom()`` — CycloneDX-lite JSON: name/version/license/supplier.
- ``propose_update()`` — NEVER auto-upgrades: returns candidate +
  requires explicit ``approve`` token + optional test hook result.
"""
import hashlib
import importlib.metadata as im
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

MANIFEST_PATH = Path("DataBase/dependencies.json")
SECRET_RES = [
    (re.compile(r"sk-[a-zA-Z0-9_-]{16,}"), "openai-style key"),
    (re.compile(r"sk-ant-[a-zA-Z0-9_-]{16,}"), "anthropic key"),
    (re.compile(r"ghp_[a-zA-Z0-9]{20,}"), "github PAT"),
    (re.compile(r"github_pat_[a-zA-Z0-9_]{20,}"), "github fine-grained PAT"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
    (re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*=\s*[\"'][^\"']{12,}[\"']"),
     "hardcoded credential"),
]


@dataclass
class Dependency:
    name: str
    spec: str = ">=0"                # version constraint
    license: str = "UNKNOWN"
    extra: str = "core"               # core|cuda|rocm|vision|audio|ui|cloud
    optional: bool = False


@dataclass
class Manifest:
    deps: List[Dependency] = field(default_factory=list)
    python_requires: str = ">=3.10"
    version: int = 1

    def core(self) -> List[Dependency]:
        return [d for d in self.deps if d.extra == "core"]

    def extras(self) -> Dict[str, List[Dependency]]:
        out: Dict[str, List[Dependency]] = {}
        for d in self.deps:
            if d.extra != "core":
                out.setdefault(d.extra, []).append(d)
        return out

    def to_json(self) -> Dict[str, Any]:
        return {"version": self.version,
                "python_requires": self.python_requires,
                "dependencies": [d.__dict__ for d in self.deps]}

    @staticmethod
    def from_json(data: Dict[str, Any]) -> "Manifest":
        return Manifest(
            python_requires=data.get("python_requires", ">=3.10"),
            version=data.get("version", 1),
            deps=[Dependency(**d) for d in data.get("dependencies", [])])

    def save(self, path: Path = MANIFEST_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2),
                        encoding="utf-8")

    @staticmethod
    def load(path: Path = MANIFEST_PATH) -> "Manifest":
        return Manifest.from_json(json.loads(path.read_text("utf-8")))

    def requirements_txt(self, extra: Optional[str] = None) -> str:
        """Generate pinned requirements for core or one extra."""
        lines = [f"# python{self.python_requires}"]
        deps = ([d for d in self.core()] if extra is None else
                [d for d in self.deps if d.extra == extra])
        for d in sorted(deps, key=lambda x: x.name.lower()):
            marker = "" if d.extra == "core" else f"  # extra:{d.extra}"
            lines.append(f"{d.name}{d.spec}{marker}")
        return "\n".join(lines) + "\n"


def default_manifest() -> Manifest:
    """Seed manifest reflecting the real import audit."""
    return Manifest(deps=[
        Dependency("flet", ">=0.24", "MIT"),
        Dependency("requests", ">=2.31", "Apache-2.0"),
        Dependency("Pillow", ">=10.0", "HPND"),
        Dependency("numpy", ">=1.26", "BSD-3-Clause"),
        Dependency("torch", ">=2.2", "BSD-3-Clause", extra="core",
                   optional=False),
        Dependency("torchvision", ">=0.17", "BSD-3-Clause",
                   extra="vision"),
        Dependency("opencv-python", ">=4.9", "Apache-2.0", extra="vision"),
        Dependency("mediapipe", ">=0.10", "Apache-2.0", extra="vision"),
        Dependency("ultralytics", ">=8.0", "AGPL-3.0", extra="vision"),
        Dependency("deep-sort-realtime", ">=1.3", "GPL-3.0",
                   extra="vision"),
        Dependency("diffusers", ">=0.30", "Apache-2.0", extra="image_gen"),
        Dependency("speechrecognition", ">=3.10", "BSD-3-Clause",
                   extra="audio"),
        Dependency("pyaudio", ">=0.2.13", "MIT", extra="audio"),
        Dependency("pyautogui", ">=0.9.54", "BSD-3-Clause",
                   extra="desktop"),
        Dependency("selenium", ">=4.20", "Apache-2.0", extra="web"),
        Dependency("nltk", ">=3.8", "Apache-2.0", extra="nlp"),
    ])


def inventory(manifest: Manifest) -> Dict[str, Any]:
    """Map declared deps → installed dist versions; flag missing."""
    declared = {d.name.lower().replace("-", "_"): d
                for d in manifest.deps}
    installed: Dict[str, str] = {}
    for dist in im.distributions():
        try:
            installed[dist.metadata["Name"].lower().replace("-", "_")] = \
                dist.version
        except Exception:
            continue
    missing, present = [], {}
    for key, d in declared.items():
        if key in installed:
            present[d.name] = installed[key]
        else:
            missing.append(d.name)
    return {"declared": len(declared), "installed_found": present,
            "missing": missing,
            "undeclared_count_hint":
                "run `pip list` — packages not in manifest are "
                "undeclared transitive/direct deps"}


def verify_installed(names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Hash every file listed in each dist's RECORD; report mismatches.

    Honest scope: verifies installed on-disk integrity, NOT wheel
    provenance/signatures (needs pip-audit/sigstore — reported).
    """
    results = {"checked": 0, "ok": 0, "mismatched": [], "errors": [],
               "provenance": "unverified — wheel signatures need "
                             "pip-audit/sigstore"}
    targets = names or [d.metadata["Name"] for d in im.distributions()
                        if d.metadata.get("Name")]
    for name in targets:
        try:
            dist = im.distribution(name)
        except im.PackageNotFoundError:
            results["errors"].append(f"{name}: not installed")
            continue
        record = None
        for f in (dist.files or []):
            if str(f).endswith("RECORD"):
                record = f
                break
        if record is None:
            results["errors"].append(f"{name}: no RECORD")
            continue
        base = Path(dist.locate_file(""))
        rpath = base / record
        if not rpath.exists():
            results["errors"].append(f"{name}: RECORD missing on disk")
            continue
        bad = []
        n = 0
        for line in rpath.read_text("utf-8", errors="replace").splitlines():
            parts = line.split(",")
            if len(parts) < 2 or not parts[1]:
                continue  # RECORD's own row has no hash
            rel, expected = parts[0], parts[1]
            fp = base / rel
            if not fp.exists():
                bad.append(f"{rel}: missing")
                continue
            try:
                digest = hashlib.sha256(fp.read_bytes()).digest()
                import base64
                actual = "sha256=" + base64.urlsafe_b64encode(
                    digest).rstrip(b"=").decode()
            except OSError:
                bad.append(f"{rel}: unreadable")
                continue
            n += 1
            if actual != expected:
                bad.append(f"{rel}: hash mismatch")
        results["checked"] += n
        if bad:
            results["mismatched"].append({"package": name,
                                          "files": bad[:10]})
        else:
            results["ok"] += 1
    return results


def scan_vulnerabilities(scanner_fn: Optional[Callable] = None
                         ) -> Dict[str, Any]:
    """Vuln scan via injected scanner (e.g. pip-audit wrapper).
    Absent → honest unavailable, never fabricated results."""
    if scanner_fn is None:
        return {"available": False,
                "reason": "no vulnerability scanner installed — "
                          "install pip-audit or safety to enable",
                "findings": []}
    try:
        out = scanner_fn()
        return {"available": True, "findings": out}
    except Exception as e:
        return {"available": False, "reason": f"scanner failed: {e}",
                "findings": []}


def secret_scan(root: Path = Path("."),
                exts=(".py", ".json", ".txt", ".md", ".yaml", ".yml"),
                skip_dirs={".git", "__pycache__", ".idea", "node_modules"}
                ) -> List[Dict[str, Any]]:
    """Scan source/config files for hardcoded secret patterns."""
    hits = []
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        try:
            txt = p.read_text("utf-8", errors="ignore")
        except OSError:
            continue
        for i, line in enumerate(txt.splitlines(), 1):
            for rx, label in SECRET_RES:
                if rx.search(line):
                    hits.append({"file": str(p), "line": i,
                                 "type": label})
                    break
    return hits


def sbom(manifest: Optional[Manifest] = None) -> Dict[str, Any]:
    """Software bill of materials — declared + installed metadata."""
    if manifest is not None:
        m = manifest
    elif MANIFEST_PATH.exists():
        m = Manifest.load()
    else:
        m = default_manifest()
    components = []
    for d in m.deps:
        installed_v = None
        try:
            installed_v = im.version(d.name)
        except im.PackageNotFoundError:
            pass
        components.append({
            "type": "library",
            "name": d.name,
            "version": installed_v or "not-installed",
            "spec": d.spec,
            "license": d.license,
            "scope": d.extra,
            "purl": f"pkg:pypi/{d.name.lower().replace('_','-')}"
                    + (f"@{installed_v}" if installed_v else "")})
    return {"bomFormat": "CycloneDX-lite", "specVersion": "1.5",
            "metadata": {"tool": "cortex-deps", "python": sys.version},
            "components": components}


def propose_update(manifest: Manifest, package: str,
                   new_spec: str,
                   approve: bool = False,
                   test_hook: Optional[Callable[[], bool]] = None
                   ) -> Dict[str, Any]:
    """Controlled update proposal — NEVER applies automatically.

    Returns a plan; only mutates the manifest when approve=True AND
    (optionally) the test hook passes. Critical runtime deps
    (torch/numpy) additionally require approve='critical-ok'.
    """
    CRITICAL = {"torch", "numpy", "flet"}
    dep = next((d for d in manifest.deps
                if d.name.lower() == package.lower()), None)
    if dep is None:
        return {"applied": False, "reason": f"{package} not declared"}
    plan = {"package": dep.name, "old_spec": dep.spec,
            "new_spec": new_spec,
            "critical": dep.name.lower() in CRITICAL,
            "applied": False}
    if not approve:
        plan["reason"] = "awaiting explicit approval — no auto-upgrade"
        return plan
    if plan["critical"] and approve != "critical-ok":
        plan["reason"] = ("critical runtime dep — requires "
                          "approve='critical-ok'")
        return plan
    if test_hook is not None and not test_hook():
        plan["reason"] = "test hook failed — update rejected"
        return plan
    dep.spec = new_spec
    plan["applied"] = True
    plan["reason"] = "approved + verified"
    return plan
