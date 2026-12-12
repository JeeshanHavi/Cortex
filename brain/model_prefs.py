"""Per-model inference preferences.

Stored in ``DataBase/model_prefs.json`` as ``{model_name: {...}}`` —
kept separate from global LLM settings and API credentials. Only knobs
the active runtime actually honours are applied (see brain/llm.py).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import paths

PREFS_PATH = paths.DATA_DIR / "model_prefs.json"

DEFAULTS: Dict[str, Any] = {
    "temperature": None,   # None = use global setting
    "num_ctx": None,       # Ollama context window override
}


def _load_all() -> Dict[str, Dict[str, Any]]:
    try:
        data = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_all(data: Dict[str, Dict[str, Any]]) -> None:
    PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PREFS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(PREFS_PATH)


def for_model(model: str) -> Dict[str, Any]:
    """Return cleaned prefs for ``model`` (empty dict if none)."""
    raw = _load_all().get(model) or {}
    out = {}
    try:
        if raw.get("temperature") is not None:
            out["temperature"] = float(raw["temperature"])
    except (TypeError, ValueError):
        pass
    try:
        if raw.get("num_ctx"):
            out["num_ctx"] = int(raw["num_ctx"])
    except (TypeError, ValueError):
        pass
    return out


def save_for_model(model: str, prefs: Dict[str, Any]) -> Dict[str, Any]:
    """Persist prefs for one model; empty values clear the override."""
    all_p = _load_all()
    clean = {}
    try:
        if prefs.get("temperature") not in (None, ""):
            clean["temperature"] = float(prefs["temperature"])
    except (TypeError, ValueError):
        pass
    try:
        if prefs.get("num_ctx") not in (None, "", 0):
            clean["num_ctx"] = int(prefs["num_ctx"])
    except (TypeError, ValueError):
        pass
    if clean:
        all_p[model] = clean
    else:
        all_p.pop(model, None)
    _save_all(all_p)
    return clean
