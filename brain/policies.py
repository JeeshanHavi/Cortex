"""Quality profiles and routing policies.

A *profile* describes the user's quality/latency/privacy posture for a
class of work. Profiles never silently change model, precision, or
context — they only influence which provider/backend is *eligible* and
how aggressively the governor budgets resources.

Persisted in ``DataBase/policies.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths

DATA_FILE = paths.DATA_DIR / "policies.json"

PROFILES: Dict[str, Dict[str, Any]] = {
    # name -> constraints. All fields optional; absent = unconstrained.
    "quality": {
        "label": "High quality",
        "description": "Best answers; may use cloud providers and "
                       "larger local models. No latency pressure.",
        "allow_cloud": True,
        "prefer_local": False,
        "max_concurrency": 2,
        "governor_tier": "normal",
    },
    "balanced": {
        "label": "Balanced",
        "description": "Default. Local-first with cloud fallback.",
        "allow_cloud": True,
        "prefer_local": True,
        "max_concurrency": 2,
        "governor_tier": "normal",
    },
    "latency": {
        "label": "Low latency",
        "description": "Fastest eligible provider; smaller/faster local "
                       "models preferred. Same model quality contract — "
                       "only scheduling changes.",
        "allow_cloud": True,
        "prefer_local": True,
        "prefer_fast": True,
        "max_concurrency": 4,
        "governor_tier": "interactive",
    },
    "private": {
        "label": "Private / offline",
        "description": "Local providers only. No cloud egress ever.",
        "allow_cloud": False,
        "prefer_local": True,
        "max_concurrency": 1,
        "governor_tier": "conservative",
    },
    "low_resource": {
        "label": "Low-resource device",
        "description": "Conservative budgets, deferred background work, "
                       "single inference at a time. Output quality "
                       "requirements are unchanged.",
        "allow_cloud": True,
        "prefer_local": True,
        "max_concurrency": 1,
        "governor_tier": "conservative",
    },
}

DEFAULT_PROFILE = "balanced"

DEFAULTS: Dict[str, Any] = {
    "active": DEFAULT_PROFILE,
    "per_task": {},          # task_kind -> profile name
}


def _load() -> Dict[str, Any]:
    try:
        from core import jsoncache
        data = jsoncache.load_json(DATA_FILE)
        if isinstance(data, dict):
            out = dict(DEFAULTS)
            out.update({k: v for k, v in data.items()
                        if k in DEFAULTS})
            if out["active"] not in PROFILES:
                out["active"] = DEFAULT_PROFILE
            return out
    except Exception:
        pass
    return dict(DEFAULTS)


def _save(data: Dict[str, Any]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(DATA_FILE)
    try:
        from core import jsoncache
        jsoncache.invalidate(DATA_FILE)
    except Exception:
        pass


def active() -> str:
    return _load()["active"]


def set_active(name: str) -> str:
    if name not in PROFILES:
        raise ValueError(f"unknown profile '{name}'")
    data = _load()
    data["active"] = name
    _save(data)
    return name


def profile_for(task_kind: str = "") -> Dict[str, Any]:
    """Resolve the effective profile for a task kind.

    ``per_task`` overrides the global active profile.
    """
    data = _load()
    name = data.get("per_task", {}).get(task_kind) or data["active"]
    if name not in PROFILES:
        name = DEFAULT_PROFILE
    p = dict(PROFILES[name])
    p["name"] = name
    return p


def set_task_profile(task_kind: str, profile: str) -> None:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'")
    data = _load()
    data.setdefault("per_task", {})[task_kind] = profile
    _save(data)


def all_profiles() -> Dict[str, Dict[str, Any]]:
    return {k: dict(v, name=k) for k, v in PROFILES.items()}


def describe(profile: Optional[Dict[str, Any]] = None) -> str:
    p = profile or profile_for()
    bits = [p.get("label", p.get("name", "?"))]
    if not p.get("allow_cloud", True):
        bits.append("local-only")
    if p.get("prefer_local"):
        bits.append("local-first")
    bits.append(f"conc<={p.get('max_concurrency', '?')}")
    return " · ".join(bits)
