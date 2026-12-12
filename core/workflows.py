"""Automation workflows — saved, runnable sequences of commands.

A workflow is a named list of steps. Each step is either:

- a natural-language command routed through ``core.pipeline.handle_command``
  (same path as typed chat input), or
- a raw tool invocation ``tool:<module>.<func>`` is NOT supported — steps are
  always pipeline commands so permissions/confirmations behave identically.

Workflows persist in ``DataBase/workflows.json`` with atomic writes. A run
executes steps sequentially, captures each reply, and stops on the first
step that raises. Steps may use ``{{var}}`` placeholders filled from earlier
step outputs or run inputs.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths

DATA_FILE = paths.DATA_DIR / "workflows.json"

MAX_STEPS = 50
MAX_NAME = 80

_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def _load() -> Dict[str, Any]:
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("workflows"), list):
            return data
    except Exception:
        pass
    return {"workflows": []}


def _save(data: Dict[str, Any]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(DATA_FILE)


def list_workflows() -> List[Dict[str, Any]]:
    return [dict(w) for w in _load()["workflows"]]


def get(name: str) -> Optional[Dict[str, Any]]:
    for w in _load()["workflows"]:
        if w.get("name") == name:
            return dict(w)
    return None


def _validate(name: str, steps: List[str]) -> str:
    if not name or not name.strip():
        return "name required"
    if len(name) > MAX_NAME:
        return f"name too long (max {MAX_NAME})"
    if not steps:
        return "at least one step required"
    if len(steps) > MAX_STEPS:
        return f"too many steps (max {MAX_STEPS})"
    for i, s in enumerate(steps):
        if not s or not s.strip():
            return f"step {i + 1} is empty"
        if len(s) > 2000:
            return f"step {i + 1} too long (max 2000 chars)"
    return ""


SCHEDULE_KINDS = ("manual", "interval", "daily")


def _validate_schedule(schedule: Any) -> Dict[str, Any]:
    """Normalize a schedule spec; returns {} for manual/none."""
    if not schedule:
        return {}
    kind = schedule.get("kind", "manual")
    if kind == "interval":
        try:
            minutes = int(schedule.get("minutes", 0))
        except (TypeError, ValueError):
            minutes = 0
        if minutes < 1:
            raise ValueError("interval must be >= 1 minute")
        return {"kind": "interval", "minutes": minutes}
    if kind == "daily":
        t = str(schedule.get("time", "")).strip()
        try:
            h, m = t.split(":")
            int(h), int(m)
        except Exception:
            raise ValueError("daily schedule needs HH:MM time")
        return {"kind": "daily", "time": t}
    return {}  # manual or unknown → no schedule


def save(name: str, steps: List[str],
         description: str = "",
         schedule: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Create or replace a workflow. Returns the stored record."""
    name = name.strip()
    steps = [s.strip() for s in steps if s and s.strip()]
    err = _validate(name, steps)
    if err:
        raise ValueError(err)
    sched = _validate_schedule(schedule)
    data = _load()
    # preserve run history + scheduling state when overwriting
    prev = next((w for w in data["workflows"]
                 if w.get("name") == name), {})
    wf = {
        "name": name,
        "description": description.strip()[:500],
        "steps": steps,
        "schedule": sched,
        "created": prev.get("created") or
                   time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": int(prev.get("runs", 0)),
        "last_run": prev.get("last_run", ""),
        "last_status": prev.get("last_status", ""),
        "last_scheduled": prev.get("last_scheduled", ""),
    }
    data["workflows"] = [w for w in data["workflows"]
                         if w.get("name") != name] + [wf]
    _save(data)
    return dict(wf)


def delete(name: str) -> bool:
    data = _load()
    before = len(data["workflows"])
    data["workflows"] = [w for w in data["workflows"]
                         if w.get("name") != name]
    if len(data["workflows"]) == before:
        return False
    _save(data)
    return True


def _fill(template: str, variables: Dict[str, str]) -> str:
    def repl(m):
        return variables.get(m.group(1), m.group(0))
    return _PLACEHOLDER.sub(repl, template)


def run(name: str, variables: Optional[Dict[str, str]] = None,
        ask=None, web: bool = False,
        handle=None) -> Dict[str, Any]:
    """Execute a workflow. Returns a result dict, never raises.

    ``handle`` may be injected for tests; defaults to
    ``core.pipeline.handle_command``.
    """
    wf = get(name)
    if wf is None:
        return {"ok": False, "error": f"workflow '{name}' not found",
                "steps": []}
    if handle is None:
        from core.pipeline import handle_command as handle
    variables = dict(variables or {})
    results: List[Dict[str, Any]] = []
    ok = True
    error = ""
    for i, step in enumerate(wf["steps"]):
        cmd = _fill(step, variables)
        entry = {"index": i, "command": cmd}
        try:
            reply = handle(cmd, ask=ask, web=web)
            entry["ok"] = True
            entry["reply"] = str(reply)[:2000]
            # expose reply as {{step_N}} for later steps
            variables[f"step_{i}"] = str(reply)[:500]
        except Exception as e:
            entry["ok"] = False
            entry["error"] = str(e)[:500]
            results.append(entry)
            ok = False
            error = f"step {i + 1} failed: {e}"
            break
        results.append(entry)

    # persist run stats
    data = _load()
    for w in data["workflows"]:
        if w.get("name") == name:
            w["runs"] = int(w.get("runs", 0)) + 1
            w["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
            w["last_status"] = "ok" if ok else "failed"
            break
    try:
        _save(data)
    except Exception:
        pass
    return {"ok": ok, "error": error, "steps": results,
            "workflow": name}


def export(name: str) -> str:
    """Serialize a workflow to portable JSON text."""
    wf = get(name)
    if wf is None:
        return ""
    return json.dumps({k: wf[k] for k in
                       ("name", "description", "steps")},
                      indent=2, ensure_ascii=False)


def import_json(text: str) -> Dict[str, Any]:
    """Import a workflow from exported JSON. Returns the stored record."""
    data = json.loads(text)
    return save(data.get("name", "imported"),
                data.get("steps", []),
                data.get("description", ""))
