"""Execution records — one structured record per inference request.

Every ``llm.invoke`` call appends a record to
``DataBase/executions.jsonl`` capturing the routing decision, timing,
provider, and outcome. This is the observability layer required by the
hardware-optimization spec: measured vs estimated vs unavailable are
distinguished explicitly.

Records never contain prompt or reply text — only metadata.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths

LOG_PATH = paths.DATA_DIR / "executions.jsonl"
MAX_BYTES = 2_000_000
KEEP_BYTES = 800_000

_lock = threading.Lock()


def record(task_kind: str = "chat",
           provider: str = "", model: str = "",
           runtime: str = "", device: str = "",
           policy: str = "", reason: str = "",
           latency_ms: Optional[float] = None,
           first_token_ms: Optional[float] = None,
           tokens: Optional[int] = None,
           ok: bool = True,
           error: str = "",
           extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Append one execution record. Never raises."""
    rec = {
        "ts": round(time.time(), 3),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": task_kind[:40],
        "provider": provider[:40],
        "model": model[:80],
        "runtime": runtime[:40],
        "device": device[:80],
        "policy": policy[:40],
        "reason": reason[:300],
        "latency_ms": (round(latency_ms, 1)
                       if latency_ms is not None else None),
        "first_token_ms": (round(first_token_ms, 1)
                           if first_token_ms is not None else None),
        "tokens": tokens,
        "ok": bool(ok),
        "error": str(error)[:300],
    }
    if extra:
        rec["extra"] = extra
    try:
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _rotate()
    except OSError:
        pass
    return rec


def _rotate() -> None:
    try:
        if LOG_PATH.stat().st_size <= MAX_BYTES:
            return
        data = LOG_PATH.read_bytes()[-KEEP_BYTES:]
        nl = data.find(b"\n")
        if nl != -1:
            data = data[nl + 1:]
        tmp = LOG_PATH.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(LOG_PATH)
    except OSError:
        pass


def read_records(limit: int = 200, task: str = "",
                 provider: str = "", ok_only: bool = False
                 ) -> List[Dict[str, Any]]:
    """Recent records, newest first."""
    out: List[Dict[str, Any]] = []
    try:
        with open(LOG_PATH, "r", encoding="utf-8",
                  errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    if task:
        out = [r for r in out if r.get("task") == task]
    if provider:
        out = [r for r in out if r.get("provider") == provider]
    if ok_only:
        out = [r for r in out if r.get("ok")]
    return list(reversed(out))[:limit]


def stats(hours: int = 24) -> Dict[str, Any]:
    """Aggregate stats over recent records."""
    cutoff = time.time() - hours * 3600
    recs = [r for r in read_records(limit=10000)
            if r.get("ts", 0) >= cutoff]
    lat = [r["latency_ms"] for r in recs
           if r.get("latency_ms") is not None]
    by_prov: Dict[str, int] = {}
    for r in recs:
        p = r.get("provider") or "?"
        by_prov[p] = by_prov.get(p, 0) + 1
    return {
        "total": len(recs),
        "ok": sum(1 for r in recs if r.get("ok")),
        "failed": sum(1 for r in recs if not r.get("ok")),
        "avg_latency_ms": (round(sum(lat) / len(lat), 1)
                           if lat else None),
        "p50_latency_ms": (sorted(lat)[len(lat) // 2]
                           if lat else None),
        "by_provider": by_prov,
    }
