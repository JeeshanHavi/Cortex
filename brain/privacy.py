"""Privacy & offline-mode settings.

Stored separately from API credentials in
``DataBase/privacy_settings.json``. When offline mode is on,
``brain.llm.invoke`` restricts itself to local providers — cloud APIs
are never contacted.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import paths

SETTINGS_PATH = paths.DATA_DIR / "privacy_settings.json"

DEFAULTS: Dict[str, Any] = {
    "offline_mode": False,        # block all cloud inference requests
    "memory_enabled": True,       # inject saved memories into prompts
    "cloud_fallback": False,      # allow cloud fallback when local fails
    "keep_chat_log": True,        # persist conversation history
}


def _clean(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (data or {}).items() if k in DEFAULTS})
    for k in out:
        out[k] = bool(out[k])
    return out


def load() -> Dict[str, Any]:
    try:
        from core import jsoncache
        data = jsoncache.load_json(SETTINGS_PATH)
        if isinstance(data, dict):
            return _clean(data)
    except (OSError, json.JSONDecodeError):
        pass
    return dict(DEFAULTS)


def save(settings: Dict[str, Any]) -> Dict[str, Any]:
    data = _clean(settings)
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_PATH)
    try:
        from core import jsoncache
        jsoncache.invalidate(SETTINGS_PATH)
    except Exception:
        pass
    return data


def offline() -> bool:
    return bool(load()["offline_mode"])


def memory_enabled() -> bool:
    return bool(load()["memory_enabled"])
