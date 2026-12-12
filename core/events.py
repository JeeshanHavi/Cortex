"""Structured event log for the Developer Console.

Events are appended to ``DataBase/event_log.jsonl`` — one JSON object per
line. Secrets are redacted before anything is written: API keys, bearer
tokens, passwords, and anything matching common credential patterns.
Conversation contents are never logged, only event metadata.

The log is rotated when it exceeds ``MAX_BYTES`` — the oldest half is
dropped so the file stays bounded.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths

LOG_PATH = paths.DATA_DIR / "event_log.jsonl"
MAX_BYTES = 1_000_000          # rotate at ~1 MB
KEEP_BYTES = 400_000           # keep the newest ~400 KB on rotation

SEVERITIES = ("debug", "info", "warning", "error", "critical")

_LOCK = threading.Lock()

# credential-ish key names and inline patterns
_SECRET_KEYS = re.compile(
    r"(api[_-]?key|apikey|token|secret|password|passwd|authorization|"
    r"bearer|credential|private[_-]?key)", re.I)
_SECRET_VALUE = re.compile(
    r"(bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9]{8,}|"
    r"ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{10,}|"
    r"[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,})")


def _redact(obj: Any) -> Any:
    """Recursively redact secret-looking keys/values."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if _SECRET_KEYS.search(str(k)):
                out[k] = "***"
            else:
                out[k] = _redact(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_redact(v) for v in obj]
    if isinstance(obj, str):
        return _SECRET_VALUE.sub("***", obj)
    return obj


def _rotate_if_needed() -> None:
    try:
        if LOG_PATH.stat().st_size <= MAX_BYTES:
            return
        data = LOG_PATH.read_bytes()[-KEEP_BYTES:]
        # drop the first partial line so every kept line is valid JSON
        nl = data.find(b"\n")
        if nl != -1:
            data = data[nl + 1:]
        tmp = LOG_PATH.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(LOG_PATH)
    except OSError:
        pass


def log(severity: str, component: str, event: str,
        detail: str = "", data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Append one event. Returns the recorded event dict. Never raises."""
    if severity not in SEVERITIES:
        severity = "info"
    record = {
        "ts": round(time.time(), 3),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "severity": severity,
        "component": component[:60],
        "event": event[:120],
        "detail": _SECRET_VALUE.sub("***", str(detail))[:500],
    }
    if data:
        record["data"] = _redact(data)
    try:
        with _LOCK:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            _rotate_if_needed()
    except OSError:
        pass
    return record


def info(component: str, event: str, detail: str = "",
         data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return log("info", component, event, detail, data)


def warning(component: str, event: str, detail: str = "",
            data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return log("warning", component, event, detail, data)


def error(component: str, event: str, detail: str = "",
          data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return log("error", component, event, detail, data)


def read_events(limit: int = 500, severity: str = "",
                component: str = "", query: str = "") -> List[Dict[str, Any]]:
    """Read recent events newest-first with optional filters."""
    events: List[Dict[str, Any]] = []
    try:
        with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    if severity:
        events = [e for e in events if e.get("severity") == severity]
    if component:
        events = [e for e in events if e.get("component") == component]
    if query:
        q = query.lower()
        events = [e for e in events
                  if q in str(e.get("event", "")).lower()
                  or q in str(e.get("detail", "")).lower()
                  or q in str(e.get("component", "")).lower()]
    return list(reversed(events))[:limit]


def components() -> List[str]:
    """Distinct component names present in the log (for filter UI)."""
    seen = []
    for e in read_events(limit=5000):
        c = e.get("component", "")
        if c and c not in seen:
            seen.append(c)
    return sorted(seen)


def stats() -> Dict[str, Any]:
    """Aggregate counts for the console header."""
    evs = read_events(limit=10000)
    by_sev: Dict[str, int] = {}
    by_comp: Dict[str, int] = {}
    for e in evs:
        by_sev[e.get("severity", "?")] = by_sev.get(
            e.get("severity", "?"), 0) + 1
        c = e.get("component", "?")
        by_comp[c] = by_comp.get(c, 0) + 1
    try:
        size = LOG_PATH.stat().st_size
    except OSError:
        size = 0
    return {"total": len(evs), "by_severity": by_sev,
            "by_component": by_comp, "bytes": size}


def clear() -> int:
    """Delete the log; returns number of bytes removed."""
    try:
        size = LOG_PATH.stat().st_size
        LOG_PATH.unlink()
        return size
    except OSError:
        return 0


def export_text(limit: int = 5000) -> str:
    lines = []
    for e in reversed(read_events(limit=limit)):
        lines.append(f"[{e.get('time', '')}] {e.get('severity', '?').upper():8} "
                     f"{e.get('component', '?')}: {e.get('event', '')}"
                     + (f" — {e.get('detail')}" if e.get("detail") else ""))
    return "\n".join(lines)
