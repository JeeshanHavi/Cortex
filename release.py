"""release.py — versioned build artifacts & release engineering.

Builds a source artifact zip with a sha256 manifest. NEVER includes
user data or secrets: ``DataBase/`` is excluded entirely (it holds
api.txt keys, profiles, memories — user data, not shipped code).

Channels: ``alpha`` | ``beta`` | ``stable`` — recorded in the manifest
for staged-rollout honesty. Rollback = keep prior artifact + point
the updater at it (see docs/RELEASING.md).

Signing: optional HMAC-SHA256 via env ``CORTEX_RELEASE_KEY`` —
symmetric, same limitation as core/updater.py (documented, not a
real PKI signature). The key is read from env only, never logged.

Claims honesty: the manifest records WHICH validation tiers ran —
``automated`` (unit/contract tests), ``simulated`` (fake providers),
``hardware`` (manual-only, never claimed by CI).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT / "VERSION"
DIST = ROOT / "dist"

CHANNELS = ("alpha", "beta", "stable")

# Never ship: user data/secrets, VCS, caches, binaries/models, IDE,
# build outputs. tests/ IS included — it's part of the source and
# backs the "automated tests" claim.
EXCLUDE_DIRS = {
    "DataBase", ".git", "__pycache__", ".idea", ".venv", "venv",
    "dist", "build", "node_modules", ".pytest_cache", ".mypy_cache",
}
EXCLUDE_SUFFIXES = {
    ".pyc", ".pyo", ".pt", ".pth", ".gguf", ".onnx", ".exe", ".dll",
    ".bat", ".gif", ".png", ".jpg", ".jpeg", ".mp4", ".wav",
    ".zip", ".tar", ".gz",
}
EXCLUDE_NAMES = {"api.txt", "api.key", ".env", "secrets.json"}

SEMVER = re.compile(r"^\d+\.\d+\.\d+(-[a-zA-Z0-9.]+)?$")


class ReleaseError(Exception):
    pass


def read_version() -> str:
    v = VERSION_FILE.read_text("utf-8").strip()
    if not SEMVER.match(v):
        raise ReleaseError(f"VERSION '{v}' is not semver")
    return v


def bump_version(part: str = "patch") -> str:
    """Bump VERSION file. part: major|minor|patch."""
    v = read_version().split("-")[0]
    major, minor, patch = (int(x) for x in v.split("."))
    if part == "major":
        major, minor, patch = major + 1, 0, 0
    elif part == "minor":
        minor, patch = minor + 1, 0
    elif part == "patch":
        patch += 1
    else:
        raise ReleaseError(f"bad bump '{part}'")
    new = f"{major}.{minor}.{patch}"
    VERSION_FILE.write_text(new + "\n", "utf-8")
    return new


def _excluded(rel: Path) -> bool:
    parts = set(rel.parts)
    if parts & EXCLUDE_DIRS:
        return True
    if rel.name in EXCLUDE_NAMES:
        return True
    return rel.suffix.lower() in EXCLUDE_SUFFIXES


def iter_source_files(root: Path = ROOT) -> List[Path]:
    """Walk source tree, pruning excluded dirs during traversal —
    DataBase holds GBs of models/images; rglob would scan them all."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in EXCLUDE_DIRS
                       and not d.startswith(".")]
        for fn in filenames:
            p = Path(dirpath) / fn
            rel = p.relative_to(root)
            if _excluded(rel):
                continue
            out.append(p)
    return sorted(out)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_notes(n: int = 20) -> List[str]:
    try:
        out = subprocess.run(
            ["git", "log", f"-{n}", "--pretty=%h %s"],
            cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines() if out.returncode == 0 \
            else []
    except Exception:
        return []


def build(channel: str = "stable",
          out_dir: Optional[Path] = None,
          claims: Optional[Dict[str, bool]] = None
          ) -> Dict[str, Any]:
    """Build versioned artifact. Returns manifest dict.

    ``claims`` records which validation tiers actually ran — CI passes
    real results; manual builds default to honest 'unverified'."""
    if channel not in CHANNELS:
        raise ReleaseError(f"bad channel '{channel}'")
    version = read_version()
    out_dir = Path(out_dir) if out_dir else DIST
    out_dir.mkdir(parents=True, exist_ok=True)

    files = iter_source_files()
    if not files:
        raise ReleaseError("no source files found")

    plat = f"{platform.system().lower()}-{platform.machine()}"
    artifact = out_dir / f"cortex-{version}-{channel}-{plat}.zip"
    sums = out_dir / f"cortex-{version}-{channel}-SHA256SUMS.txt"

    manifest_files: Dict[str, Dict[str, Any]] = {}
    file_hashes: List[str] = []

    claims = claims or {"automated_tests": False,
                        "simulated_backends": False,
                        "hardware_validated": False}

    with zipfile.ZipFile(artifact, "w",
                         zipfile.ZIP_DEFLATED,
                         strict_timestamps=False) as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            digest = _sha256(p)
            manifest_files[rel] = {"sha256": digest,
                                   "bytes": p.stat().st_size}
            file_hashes.append(f"{digest}  {rel}")
            z.write(p, rel)

        manifest = {
            "artifact": artifact.name,
            "version": version,
            "channel": channel,
            "platform": plat,
            "created": time.time(),
            "python_requires": ">=3.10",
            "n_files": len(files),
            "files": manifest_files,
            "claims": claims,
            "claims_note": "automated=unit/contract tests ran; "
                           "simulated=fake-provider tests; hardware="
                           "physical-device validation (manual only)",
            "secrets_policy": "DataBase/ excluded — api keys, "
                              "profiles, memories never shipped",
            "release_notes_draft": _git_notes(),
        }
        # optional HMAC signature — symmetric, env-key only
        key = os.environ.get("CORTEX_RELEASE_KEY")
        if key:
            body = json.dumps(manifest, sort_keys=True).encode()
            manifest["signature"] = {
                "alg": "hmac-sha256",
                "value": hmac.new(key.encode(), body,
                                  hashlib.sha256).hexdigest(),
                "note": "symmetric key — integrity not "
                        "authenticity (same as core/updater)"}
        z.writestr("release_manifest.json",
                   json.dumps(manifest, indent=2))
        z.writestr("RELEASE_NOTES.md",
                   _notes_markdown(version, channel, claims))

    sums.write_text("\n".join(file_hashes) + "\n", "utf-8")
    return {"artifact": str(artifact), "sums": str(sums),
            "version": version, "channel": channel,
            "n_files": len(files), "manifest": manifest}


def _notes_markdown(version: str, channel: str,
                    claims: Dict[str, bool]) -> str:
    lines = [f"# Cortex {version} ({channel})", ""]
    lines.append("## Validation claims")
    for k, v in claims.items():
        lines.append(f"- {k}: {'PASS' if v else 'not run'}")
    lines.append("")
    lines.append("## Changes")
    notes = _git_notes(30)
    lines += [f"- {n}" for n in notes] or ["- (no vcs history)"]
    lines.append("")
    lines.append("## Rollback")
    lines.append("If this build misbehaves: reinstall the previous "
                 "artifact from dist/ or set the updater channel "
                 "back. See docs/RELEASING.md.")
    return "\n".join(lines) + "\n"


def verify(artifact: Path) -> Dict[str, Any]:
    """Recompute every file hash in an artifact — integrity check."""
    artifact = Path(artifact)
    if not artifact.exists():
        raise ReleaseError(f"no such artifact {artifact}")
    bad, checked = [], 0
    with zipfile.ZipFile(artifact) as z:
        man = json.loads(z.read("release_manifest.json"))
        for rel, meta in man["files"].items():
            data = z.read(rel)
            checked += 1
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                bad.append(rel)
    return {"artifact": artifact.name, "checked": checked,
            "corrupt": bad, "ok": not bad,
            "version": man.get("version"),
            "channel": man.get("channel")}


def list_artifacts(out_dir: Optional[Path] = None) -> List[Dict]:
    d = Path(out_dir) if out_dir else DIST
    if not d.exists():
        return []
    return [{"name": p.name, "bytes": p.stat().st_size,
             "mtime": p.stat().st_mtime}
            for p in sorted(d.glob("cortex-*.zip"))]


def rollback_target(current: str,
                    out_dir: Optional[Path] = None) -> Optional[str]:
    """Given current artifact name, find the previous versioned one —
    the staged-release rollback pointer."""
    arts = [a["name"] for a in list_artifacts(out_dir)]
    others = [a for a in arts if a != current]
    return others[-1] if others else None


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Cortex release tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--channel", default="stable",
                   choices=CHANNELS)
    b.add_argument("--claims-json", default="",
                   help="JSON file with validation-tier results")
    sub.add_parser("version")
    vb = sub.add_parser("bump")
    vb.add_argument("part", choices=["major", "minor", "patch"])
    v = sub.add_parser("verify")
    v.add_argument("artifact")
    sub.add_parser("list")
    rb = sub.add_parser("rollback-target")
    rb.add_argument("current")
    args = ap.parse_args()

    if args.cmd == "build":
        claims = None
        if args.claims_json:
            claims = json.loads(
                Path(args.claims_json).read_text("utf-8"))
        r = build(channel=args.channel, claims=claims)
        print(json.dumps({k: r[k] for k in
                          ("artifact", "version", "channel",
                           "n_files")}, indent=2))
        return 0
    if args.cmd == "version":
        print(read_version())
        return 0
    if args.cmd == "bump":
        print(bump_version(args.part))
        return 0
    if args.cmd == "verify":
        r = verify(Path(args.artifact))
        print(json.dumps(r, indent=2))
        return 0 if r["ok"] else 1
    if args.cmd == "list":
        print(json.dumps(list_artifacts(), indent=2))
        return 0
    if args.cmd == "rollback-target":
        print(rollback_target(args.current) or "none")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
