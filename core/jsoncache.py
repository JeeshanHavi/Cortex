"""Tiny mtime-keyed JSON file cache.

Settings files are small but are re-read on *every* LLM request
(llm_settings, policies, privacy, profile). Caching by path+mtime gives
correct invalidation (any write bumps mtime) with zero staleness risk —
if mtime is unchanged the bytes are identical.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

_cache: Dict[str, Dict[str, Any]] = {}


def load_json(path, default=None):
    """Read+parse a JSON file, cached by mtime. Returns ``default`` on
    any error (missing file, bad JSON, permission)."""
    p = Path(path)
    try:
        mtime = p.stat().st_mtime_ns
    except OSError:
        return default if default is not None else {}
    key = str(p)
    ent = _cache.get(key)
    if ent and ent["mtime"] == mtime:
        return ent["data"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default if default is not None else {}
    _cache[key] = {"mtime": mtime, "data": data}
    return data


def invalidate(path=None) -> None:
    """Drop cached entries — call after writing a settings file."""
    if path is None:
        _cache.clear()
    else:
        _cache.pop(str(Path(path)), None)
