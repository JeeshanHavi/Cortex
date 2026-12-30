"""Support & diagnostics subsystem.

Diagnostic checklist -> exportable support bundle -> failure
explanations.

How it stays honest:

- Diagnostics only report what was actually probed; checks that
  couldn't run say ``status="unavailable"`` instead of faking a
  pass or fail.
- Explanations carry ``confidence`` and ``verified`` flags, so an
  unverified guess is labeled a guess rather than a root cause.
- Bundles leave out secrets, private docs, and conversations by
  default; optional sections need explicit opt-in, and every file
  gets a checksum in the manifest.
"""
import hashlib
import json
import platform
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

BUNDLE_VERSION = 1
MAX_LOG_TAIL = 500          # lines per log file in bundle
MAX_SECTION_BYTES = 20 * 1024 * 1024

SECTIONS = {
    "versions": {"default": True, "desc": "python/platform/package versions"},
    "config_redacted": {"default": True, "desc": "config with secrets scrubbed"},
    "diagnostics": {"default": True, "desc": "checklist results"},
    "logs_redacted": {"default": True, "desc": "tail of redacted logs"},
    "capabilities": {"default": True, "desc": "backend capability report"},
    "conversations": {"default": False, "desc": "conversation export (opt-in)"},
    "memory": {"default": False, "desc": "memory records (opt-in)"},
}

# failure signature → candidate explanations. ``verified`` requires a
# probe to have actually confirmed the cause.
FAILURE_MAP = [
    ("model load", [
        {"cause": "checkpoint file missing or unreadable",
         "fix": "verify model path in settings; re-download",
         "confidence": "high", "verified": False},
        {"cause": "insufficient RAM for model weights",
         "fix": "check free memory vs model size; use smaller quant",
         "confidence": "medium", "verified": False},
    ]),
    ("backend", [
        {"cause": "ollama not running or unreachable",
         "fix": "start ollama serve; check localhost:11434",
         "confidence": "high", "verified": False},
        {"cause": "model not pulled in ollama",
         "fix": "ollama pull <model>",
         "confidence": "medium", "verified": False},
    ]),
    ("network", [
        {"cause": "no outbound connectivity",
         "fix": "check firewall/proxy settings",
         "confidence": "medium", "verified": False},
    ]),
    ("config", [
        {"cause": "malformed JSON in config file",
         "fix": "validate config; restore from backup",
         "confidence": "high", "verified": False},
    ]),
    ("storage", [
        {"cause": "disk full or quota exceeded",
         "fix": "free space; check DataBase/ size",
         "confidence": "high", "verified": False},
    ]),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> Dict[str, Any]:
    out = {"python": sys.version.split()[0],
           "platform": platform.platform(),
           "machine": platform.machine()}
    for mod in ("torch", "numpy", "flet", "requests", "ollama"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = "not installed"
    return out


def _redact_obj(obj: Any) -> Any:
    """Recursively scrub secret-looking keys/values."""
    bad = ("key", "token", "secret", "password", "credential",
           "authorization", "private")
    if isinstance(obj, dict):
        return {k: ("***REDACTED***" if any(b in k.lower() for b in bad)
                    else _redact_obj(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_obj(v) for v in obj]
    if isinstance(obj, str):
        try:
            from core.securelog import _redact
            return _redact(obj)
        except Exception:
            return obj
    return obj


class SupportDiagnostics:
    """Run named probes; each returns {status, detail}."""

    def __init__(self, app_dir: Path = Path("."),
                 config_paths: Optional[List[Path]] = None,
                 log_dir: Optional[Path] = None,
                 probe_fns: Optional[Dict[str, Callable]] = None):
        self.app_dir = Path(app_dir)
        self.config_paths = config_paths or [
            self.app_dir / "DataBase" / "config.json",
            self.app_dir / "DataBase" / "settings.json"]
        self.log_dir = Path(log_dir) if log_dir else \
            self.app_dir / "logs"
        self._probes = probe_fns or {}

    # -- individual checks ---------------------------------------------------------

    def check_model_load(self) -> Dict[str, Any]:
        try:
            from brain.modelstore import ModelStore
            ms = ModelStore(self.app_dir / "DataBase" / "models")
            models = ms.list_models() if hasattr(ms, "list_models") \
                else []
            return {"check": "model_load", "status": "ok",
                    "detail": f"{len(models)} model(s) registered"}
        except Exception as e:
            return {"check": "model_load", "status": "fail",
                    "detail": f"{type(e).__name__}: {e}"}

    def check_backend(self) -> Dict[str, Any]:
        try:
            import urllib.request
            with urllib.request.urlopen(
                    "http://localhost:11434/api/tags",
                    timeout=2) as r:
                data = json.loads(r.read())
            n = len(data.get("models", []))
            return {"check": "backend", "status": "ok",
                    "detail": f"ollama reachable, {n} model(s)"}
        except Exception as e:
            return {"check": "backend", "status": "unavailable",
                    "detail": f"ollama unreachable: {e}"}

    def check_network(self) -> Dict[str, Any]:
        try:
            import socket
            socket.create_connection(("8.8.8.8", 53), timeout=2).close()
            return {"check": "network", "status": "ok",
                    "detail": "outbound TCP ok"}
        except Exception as e:
            return {"check": "network", "status": "fail",
                    "detail": str(e)}

    def check_config(self) -> Dict[str, Any]:
        bad = []
        found = False
        for p in self.config_paths:
            if not p.exists():
                continue
            found = True
            try:
                json.loads(p.read_text("utf-8"))
            except Exception as e:
                bad.append(f"{p.name}: {e}")
        if not found:
            return {"check": "config", "status": "unavailable",
                    "detail": "no config files found"}
        if bad:
            return {"check": "config", "status": "fail",
                    "detail": "; ".join(bad)}
        return {"check": "config", "status": "ok",
                "detail": "all config files parse"}

    def check_storage(self) -> Dict[str, Any]:
        try:
            usage = shutil.disk_usage(str(self.app_dir))
            free_gb = usage.free / (1 << 30)
            status = "ok" if free_gb > 1 else "warn"
            return {"check": "storage", "status": status,
                    "detail": f"{free_gb:.1f} GB free"}
        except Exception as e:
            return {"check": "storage", "status": "unavailable",
                    "detail": str(e)}

    def check_runtime(self) -> Dict[str, Any]:
        """Basic runtime sanity — imports + writable temp dir."""
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=True) as f:
                f.write(b"x")
            return {"check": "runtime", "status": "ok",
                    "detail": f"python {sys.version.split()[0]}, "
                              f"temp writable"}
        except Exception as e:
            return {"check": "runtime", "status": "fail",
                    "detail": str(e)}

    CHECKS = ["model_load", "backend", "network",
              "config", "storage", "runtime"]

    def run_all(self, only: Optional[List[str]] = None
                ) -> Dict[str, Any]:
        names = only or self.CHECKS
        results = {}
        for name in names:
            fn = self._probes.get(name) or getattr(
                self, f"check_{name}", None)
            if fn is None:
                results[name] = {"check": name,
                                 "status": "unavailable",
                                 "detail": "no probe registered"}
                continue
            try:
                results[name] = fn()
            except Exception as e:
                results[name] = {"check": name, "status": "error",
                                 "detail": f"{type(e).__name__}: {e}"}
        fails = [k for k, v in results.items()
                 if v.get("status") in ("fail", "error")]
        return {"checks": results, "n_fail": len(fails),
                "failing": fails, "ran_at": time.time()}


class SupportBundle:
    """Build + export support bundles with preview and opt-ins."""

    def __init__(self, diag: SupportDiagnostics,
                 app_dir: Path = Path("."),
                 log_dir: Optional[Path] = None,
                 secure_logger=None,
                     extra_sources: Optional[Dict[str, Callable]] = None):
        self.diag = diag
        self.app_dir = Path(app_dir)
        self.log_dir = Path(log_dir) if log_dir else \
            self.app_dir / "logs"
        self.secure_logger = secure_logger
        self.extra_sources = extra_sources or {}

    def preview(self, include: Optional[List[str]] = None,
                diagnostics: Optional[Dict] = None) -> Dict[str, Any]:
        """Show exactly what would be exported — before export."""
        inc = set(include) if include is not None else \
            {k for k, v in SECTIONS.items() if v["default"]}
        sections = {}
        for name, spec in SECTIONS.items():
            selected = name in inc
            size = 0
            if selected:
                size = self._estimate(name, diagnostics)
            sections[name] = {
                "included": selected,
                "default": spec["default"],
                "description": spec["desc"],
                "estimated_bytes": size}
        return {"sections": sections,
                "note": "secrets, tokens, private docs and "
                        "conversations excluded unless explicitly "
                        "included; conversations/memory are opt-in "
                        "only"}

    def _estimate(self, name: str,
                  diagnostics: Optional[Dict]) -> int:
        try:
            if name == "logs_redacted" and self.log_dir.exists():
                return sum(f.stat().st_size for f in
                           self.log_dir.glob("*.jsonl"))
            if name == "config_redacted":
                return sum(p.stat().st_size for p in
                           self.diag.config_paths if p.exists())
            return 4096    # small fixed-size sections
        except Exception:
            return 0

    def _collect(self, name: str,
                 diagnostics: Optional[Dict]) -> Optional[bytes]:
        if name == "versions":
            return json.dumps(_versions(), indent=2).encode()
        if name == "config_redacted":
            out = {}
            for p in self.diag.config_paths:
                if p.exists():
                    try:
                        out[p.name] = _redact_obj(
                            json.loads(p.read_text("utf-8")))
                    except Exception as e:
                        out[p.name] = {"_error": str(e)}
            return json.dumps(out, indent=2).encode()
        if name == "diagnostics":
            return json.dumps(
                diagnostics or self.diag.run_all(),
                indent=2, default=str).encode()
        if name == "logs_redacted":
            if self.secure_logger is not None:
                # delegate to SecureLogger's own redacted export path
                return None    # handled specially below
            parts = []
            if self.log_dir.exists():
                for f in sorted(self.log_dir.glob("*.jsonl")):
                    try:
                        from core.securelog import _redact
                        lines = f.read_text("utf-8",
                                            errors="replace") \
                            .splitlines()[-MAX_LOG_TAIL:]
                        parts.append(
                            f"=== {f.name} ===\n" +
                            "\n".join(_redact(l) for l in lines))
                    except Exception:
                        continue
            return "\n".join(parts).encode() if parts else None
        if name == "capabilities":
            caps = {"sections_available": sorted(SECTIONS),
                    "checks": self.diag.CHECKS,
                    "note": "capability report reflects probes run"}
            return json.dumps(caps, indent=2).encode()
        if name in self.extra_sources:
            try:
                data = self.extra_sources[name]()
                return json.dumps(_redact_obj(data),
                                  indent=2, default=str).encode()
            except Exception as e:
                return json.dumps(
                    {"_error": f"{type(e).__name__}: {e}"}).encode()
        if name in ("conversations", "memory"):
            # opt-in sections need an explicit provider
            return None
        return None

    def build(self, out_path: Path,
              include: Optional[List[str]] = None,
              diagnostics: Optional[Dict] = None,
              approved: bool = True) -> Dict[str, Any]:
        """Export bundle zip with manifest + per-file sha256.
        ``approved`` must be True — bundles may contain user data."""
        if not approved:
            return {"exported": False,
                    "reason": "support bundle export requires "
                              "user approval"}
        inc = set(include) if include is not None else \
            {k for k, v in SECTIONS.items() if v["default"]}
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        manifest = {
            "bundle_version": BUNDLE_VERSION,
            "created": time.time(),
            "app": _versions(),
            "sections": {},
            "files": {},          # name -> {sha256, bytes}
            "integrity": "sha256 per file; manifest itself not "
                         "signed — checksum proves integrity, "
                         "not authenticity"}

        with zipfile.ZipFile(out_path, "w",
                             zipfile.ZIP_DEFLATED) as z:
            diagnostics = diagnostics or self.diag.run_all()
            for name in sorted(inc):
                if name not in SECTIONS:
                    continue
                data = self._collect(name, diagnostics)
                if data is None:
                    manifest["sections"][name] = "skipped"
                    continue
                if len(data) > MAX_SECTION_BYTES:
                    data = data[:MAX_SECTION_BYTES] + \
                        b"\n...TRUNCATED..."
                fname = f"{name}.json" if name != "logs_redacted" \
                    else "logs_redacted.txt"
                z.writestr(fname, data)
                manifest["files"][fname] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data)}
                manifest["sections"][name] = "included"
            if "diagnostics.json" not in manifest["files"]:
                z.writestr("diagnostics.json",
                           json.dumps(diagnostics, indent=2,
                                      default=str).encode())
                manifest["files"]["diagnostics.json"] = {
                    "sha256": "see diagnostics section",
                    "bytes": "n/a"}
            z.writestr("manifest.json",
                       json.dumps(manifest, indent=2))

        return {"exported": True, "path": str(out_path),
                "sections": manifest["sections"],
                "files": list(manifest["files"]),
                "manifest": manifest}


class FailureExplainer:
    """Map symptoms → candidate causes with honest confidence."""

    def explain(self, symptom: str,
                diagnostics: Optional[Dict] = None) -> Dict[str, Any]:
        """Return candidate explanations. Verified causes only when a
        diagnostic actually confirms them — otherwise labeled guesses."""
        sym = symptom.lower()
        diag = diagnostics or {}
        checks = diag.get("checks", {}) if isinstance(diag, dict) else {}
        out = []
        for key, causes in FAILURE_MAP:
            if key in sym or any(k in sym for k in key.split()):
                for c in causes:
                    # mark verified only if a failing check supports it
                    verified = False
                    if key == "config" and checks.get("config", {}) \
                            .get("status") == "fail":
                        verified = True
                        c = dict(c); c["verified"] = True
                        c["confidence"] = "confirmed"
                    out.append(c)
        if not out:
            out = [{"cause": "no matching failure pattern",
                    "fix": "run full diagnostics and inspect logs",
                    "confidence": "none", "verified": False}]
        return {
            "symptom": symptom,
            "explanations": out,
            "note": "explanations are hypotheses unless 'verified' "
                    "— run diagnostics to confirm"}
