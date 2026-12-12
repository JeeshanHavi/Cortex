"""Scheduler for workflow triggers.

Workflows may carry a ``schedule`` block::

    {"kind": "interval", "minutes": 30}
    {"kind": "daily", "time": "08:30"}

The scheduler is a daemon thread that wakes every ``TICK_SECONDS``, asks
``workflows.due()`` which workflows are ready, and runs them sequentially
through the normal pipeline. Next-run timestamps persist in the workflow
record so restarts don't retrigger immediately.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from core import workflows

TICK_SECONDS = 30

_started = False
_lock = threading.Lock()


def _parse_hhmm(text: str) -> Optional[tuple]:
    try:
        h, m = text.strip().split(":")
        h, m = int(h), int(m)
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h, m
    except Exception:
        pass
    return None


def next_run_for(wf: Dict[str, Any],
                 now: Optional[datetime] = None) -> Optional[str]:
    """ISO-ish 'YYYY-MM-DD HH:MM:SS' of the next scheduled run, or None."""
    sched = wf.get("schedule") or {}
    kind = sched.get("kind")
    now = now or datetime.now()
    if kind == "interval":
        minutes = int(sched.get("minutes", 0) or 0)
        if minutes <= 0:
            return None
        last = wf.get("last_scheduled") or wf.get("last_run") or ""
        if not last:
            # never ran on a schedule → due immediately
            return now.strftime("%Y-%m-%d %H:%M:%S")
        try:
            base = datetime.strptime(last[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            base = now
        nxt = base + timedelta(minutes=minutes)
        # if the computed time already passed, report "now" so due() fires
        return (nxt if nxt > now else now).strftime(
            "%Y-%m-%d %H:%M:%S")
    if kind == "daily":
        hm = _parse_hhmm(str(sched.get("time", "")))
        if not hm:
            return None
        cand = now.replace(hour=hm[0], minute=hm[1], second=0,
                           microsecond=0)
        if cand <= now:
            cand += timedelta(days=1)
        return cand.strftime("%Y-%m-%d %H:%M:%S")
    return None


def due(now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Workflows whose schedule says they should run now."""
    now = now or datetime.now()
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    out = []
    for wf in workflows.list_workflows():
        if not wf.get("schedule"):
            continue
        nxt = next_run_for(wf, now)
        if nxt and nxt <= stamp:
            out.append(wf)
    return out


def _mark_scheduled(name: str) -> None:
    """Record that a scheduled run just happened (prevents re-trigger)."""
    try:
        data = workflows._load()
        for w in data["workflows"]:
            if w.get("name") == name:
                w["last_scheduled"] = time.strftime("%Y-%m-%d %H:%M:%S")
                break
        workflows._save(data)
    except Exception:
        pass


def tick(handle=None, ask=None, web: bool = False,
         on_result: Optional[Callable[[Dict[str, Any]], None]] = None
         ) -> List[Dict[str, Any]]:
    """Run every due workflow once. Returns their results."""
    results = []
    for wf in due():
        name = wf["name"]
        _mark_scheduled(name)  # mark before run to avoid double-fire
        try:
            res = workflows.run(name, handle=handle, ask=ask, web=web)
        except Exception as e:
            res = {"ok": False, "error": str(e), "steps": [],
                   "workflow": name}
        res["scheduled"] = True
        results.append(res)
        if on_result:
            try:
                on_result(res)
            except Exception:
                pass
    return results


def start(handle=None, ask=None, web: bool = False,
          on_result: Optional[Callable[[Dict[str, Any]], None]] = None
          ) -> bool:
    """Start the daemon scheduler thread (idempotent)."""
    global _started
    with _lock:
        if _started:
            return False
        _started = True

    def loop():
        while True:
            try:
                tick(handle=handle, ask=ask, web=web,
                     on_result=on_result)
            except Exception:
                pass
            time.sleep(TICK_SECONDS)

    t = threading.Thread(target=loop, daemon=True,
                         name="cortex-scheduler")
    t.start()
    return True
