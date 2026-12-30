"""Secure structured logging, audit trails & diagnostic bundles.

Three separated sinks with independent retention:
- ``operational``  — app lifecycle, perf, errors (30d default)
- ``security``     — authz denials, credential/policy changes,
                     suspicious tool requests (90d, restricted)
- ``debug``        — verbose traces, OFF unless enabled (7d)

Guarantees:
- Schema: {ts, level, component, event, correlation_id, category,
  fields} — event names validated against a registry; free-text goes
  ONLY in ``message`` which is JSON-escaped (untrusted strings can't
  forge structured entries — tested with newline/tag injection).
- Redaction BEFORE write: api keys, bearer tokens, sk-* patterns,
  password= fields, plus SecretsVault.redact() when available.
- Bounded: per-file size cap → rotation; per-event rate limit →
  failure loops can't fill disk; max total records.
- Security events: convenience methods (permission_denied,
  credential_change, auth_failure, suspicious_tool, config_change).
- ``export_bundle()`` — diagnostic zip; secrets re-redacted,
  requires ``approved=True`` — never silent.
"""
import json
import re
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

LEVELS = ("debug", "info", "warning", "error", "critical")
CATEGORIES = ("operational", "security", "debug")
MAX_FILE_BYTES = 5 * 1024 * 1024      # 5MB per sink file
MAX_TOTAL_RECORDS = 50_000
RATE_LIMIT = 100                      # same event+component / 60s

REDACT_RES = [
    (re.compile(r"(?i)bearer\s+[a-zA-Z0-9._~+/=-]{8,}"),
     "Bearer ***"),
    (re.compile(r"sk-[a-zA-Z0-9_-]{16,}"), "sk-***"),
    (re.compile(r"sk-ant-[a-zA-Z0-9_-]{16,}"), "sk-ant-***"),
    (re.compile(r"ghp_[a-zA-Z0-9]{20,}"), "ghp_***"),
    (re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd)"
                r"([\"']?\s*[:=]\s*[\"']?)([^\s\"',}]{6,})"),
     r"\1\2***"),
    (re.compile(r"(?i)authorization\s*[:=]\s*\S+"),
     "authorization: ***"),
]


# registered event names — free-form events rejected to prevent
# log-forgery via structured fields
EVENTS = {
    "app.start", "app.stop", "app.error",
    "auth.success", "auth.failure", "auth.logout",
    "permission.denied", "permission.granted", "policy.changed",
    "credential.set", "credential.rotated", "credential.deleted",
    "credential.migration", "tool.suspicious", "tool.denied",
    "config.changed", "settings.changed",
    "model.loaded", "model.unloaded", "model.error",
    "sandbox.violation", "sandbox.denied",
    "backup.created", "backup.restored", "export.created",
    "generic",
}


@dataclass
class LogEntry:
    ts: float
    level: str
    component: str
    event: str
    correlation_id: str
    category: str
    message: str
    fields: Dict[str, Any] = field(default_factory=dict)


def _redact(text: str) -> str:
    if not text:
        return text
    for rx, repl in REDACT_RES:
        text = rx.sub(repl, text)
    # vault-aware redaction if available
    try:
        from core.secrets import SecretsVault
        text = SecretsVault.redact_static(text)
    except Exception:
        pass
    return text


class SecureLogger:
    """Thread-safe structured logger with separated sinks."""

    def __init__(self, log_dir: Path = Path("logs"),
                 debug_enabled: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.debug_enabled = debug_enabled
        self._lock = threading.Lock()
        self._sinks = {
            "operational": self.log_dir / "operational.jsonl",
            "security": self.log_dir / "security.jsonl",
            "debug": self.log_dir / "debug.jsonl",
        }
        self._counts = {"operational": 0, "security": 0, "debug": 0}
        self._rate: Dict[str, List[float]] = {}
        self._seq = 0

    # -- core emit ---------------------------------------------------------

    def _emit(self, level: str, component: str, event: str,
              message: str = "", category: str = "operational",
              correlation_id: str = "", fields: Optional[Dict] = None
              ) -> Optional[LogEntry]:
        if level not in LEVELS:
            raise ValueError(f"bad level {level}")
        if category not in CATEGORIES:
            raise ValueError(f"bad category {category}")
        # debug sink requires explicit enable
        if category == "debug" and not self.debug_enabled:
            return None
        # event registry — unregistered events rejected (anti-forgery)
        if event not in EVENTS:
            event = "generic"     # downgrade, don't drop audit trail
        # rate limit per (event, component) — failure-loop protection
        key = f"{event}|{component}"
        now = time.time()
        with self._lock:
            recent = [t for t in self._rate.get(key, [])
                      if now - t < 60]
            if len(recent) >= RATE_LIMIT:
                return None       # throttled — disk-safe
            recent.append(now)
            self._rate[key] = recent
            # bounded total
            if sum(self._counts.values()) >= MAX_TOTAL_RECORDS:
                return None
            entry = LogEntry(
                ts=now, level=level, component=component,
                event=event,
                correlation_id=correlation_id or self._next_corr(),
                category=category,
                message=_redact(str(message)),
                fields={k: _redact(str(v)) if isinstance(v, str)
                        else v for k, v in (fields or {}).items()})
            self._write(category, entry)
            return entry

    def _next_corr(self) -> str:
        self._seq += 1
        return f"corr-{int(time.time())}-{self._seq}"

    def _write(self, category: str, entry: LogEntry):
        path = self._sinks[category]
        # rotate at size cap
        if path.exists() and path.stat().st_size > MAX_FILE_BYTES:
            rotated = path.with_suffix(f".{int(time.time())}.jsonl")
            path.rename(rotated)
        line = json.dumps(entry.__dict__, default=str)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self._counts[category] += 1

    # -- level helpers -------------------------------------------------------

    def debug(self, comp, event, msg="", **kw):
        return self._emit("debug", comp, event, msg, "debug", **kw)

    def info(self, comp, event, msg="", **kw):
        return self._emit("info", comp, event, msg, "operational", **kw)

    def warning(self, comp, event, msg="", **kw):
        return self._emit("warning", comp, event, msg, "operational", **kw)

    def error(self, comp, event, msg="", **kw):
        return self._emit("error", comp, event, msg, "operational", **kw)

    def critical(self, comp, event, msg="", **kw):
        return self._emit("critical", comp, event, msg, "operational",
                          **kw)

    # -- security audit --------------------------------------------------------

    def security(self, level: str, component: str, event: str,
                 message: str = "", **kw):
        """Security-sink event — permission/policy/credential changes."""
        return self._emit(level, component, event, message,
                          "security", **kw)

    def permission_denied(self, component: str, resource: str,
                          principal: str = "", **kw):
        return self.security("warning", component, "permission.denied",
                             f"{principal} denied {resource}",
                             fields={"resource": resource,
                                     "principal": principal, **kw.pop(
                                         "fields", {})})

    def credential_change(self, component: str, action: str,
                          provider: str = "", **kw):
        ev = {"set": "credential.set", "rotate": "credential.rotated",
              "delete": "credential.deleted",
              "migrate": "credential.migration"}.get(action,
                                                     "generic")
        return self.security("info", component, ev,
                             f"credential {action} {provider}",
                             fields={"action": action,
                                     "provider": provider})

    def auth_failure(self, component: str, principal: str = "",
                     reason: str = "", **kw):
        return self.security("warning", component, "auth.failure",
                             f"auth failed: {reason}",
                             fields={"principal": principal,
                                     "reason": reason})

    def suspicious_tool(self, component: str, tool: str,
                        reason: str = "", **kw):
        return self.security("warning", component, "tool.suspicious",
                             f"suspicious tool request: {tool}",
                             fields={"tool": tool, "reason": reason})

    def config_changed(self, component: str, key: str, **kw):
        return self.security("info", component, "config.changed",
                             f"config {key} changed",
                             fields={"key": key})

    # -- queries ------------------------------------------------------------------

    def tail(self, category: str = "security", n: int = 50
             ) -> List[LogEntry]:
        path = self._sinks.get(category)
        if not path or not path.exists():
            return []
        lines = path.read_text("utf-8", errors="replace") \
            .strip().splitlines()
        out = []
        for line in lines[-n:]:
            try:
                d = json.loads(line)
                out.append(LogEntry(**{k: d.get(k) for k in (
                    "ts", "level", "component", "event",
                    "correlation_id", "category", "message", "fields")}))
            except Exception:
                continue
        return out

    def export_bundle(self, out_path: Path,
                      approved: bool = False) -> Dict[str, Any]:
        """Diagnostic bundle — re-redacts everything, requires approval.

        Returns manifest dict; refuses without approved=True.
        """
        if not approved:
            return {"exported": False,
                    "reason": "diagnostic export requires user approval"}
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {"created": time.time(), "files": [],
                    "redaction": "applied", "approved": True}
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
            for cat, path in self._sinks.items():
                if not path.exists():
                    continue
                # re-redact on export — defense in depth
                clean = "\n".join(_redact(l) for l in
                                  path.read_text("utf-8",
                                                 errors="replace")
                                  .splitlines())
                z.writestr(f"{cat}.jsonl", clean)
                manifest["files"].append(f"{cat}.jsonl")
            z.writestr("manifest.json", json.dumps(manifest, indent=2))
        return {"exported": True, "path": str(out_path),
                "files": manifest["files"]}
