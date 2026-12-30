"""Application memory — explicit facts the user asks Cortex to remember.

Separate from conversation history (ChatData.txt) and the static profile
(user_profile.json). Entries live in ``DataBase/memory.json`` and are
injected into LLM prompts only when memory is enabled in privacy
settings. Nothing is stored silently — entries are added explicitly.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

import paths

MEMORY_PATH = paths.DATA_DIR / "memory.json"


def _load() -> List[Dict[str, Any]]:
    try:
        data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save(entries: List[Dict[str, Any]]) -> None:
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEMORY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    tmp.replace(MEMORY_PATH)


def list_entries(query: str = "") -> List[Dict[str, Any]]:
    q = query.strip().lower()
    entries = _load()
    if not q:
        return entries
    return [e for e in entries
            if q in str(e.get("text", "")).lower()
            or q in str(e.get("category", "")).lower()]


def add(text: str, category: str = "fact") -> Dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("Memory text cannot be empty")
    entry = {
        "id": uuid.uuid4().hex[:12],
        "text": text[:500],
        "category": (category or "fact").strip()[:40] or "fact",
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "enabled": True,
    }
    entries = _load()
    entries.append(entry)
    _save(entries)
    return entry


def update(entry_id: str, **fields) -> Optional[Dict[str, Any]]:
    entries = _load()
    for e in entries:
        if e.get("id") == entry_id:
            for k in ("text", "category", "enabled"):
                if k in fields:
                    e[k] = fields[k]
            e["modified"] = time.strftime("%Y-%m-%d %H:%M")
            _save(entries)
            return e
    return None


def delete(entry_id: str) -> bool:
    entries = _load()
    kept = [e for e in entries if e.get("id") != entry_id]
    if len(kept) == len(entries):
        return False
    _save(kept)
    return True


def clear() -> int:
    entries = _load()
    _save([])
    return len(entries)


def export_text() -> str:
    lines = []
    for e in _load():
        state = "" if e.get("enabled", True) else " [disabled]"
        lines.append(f"[{e.get('created', '?')}] ({e.get('category', 'fact')}) "
                     f"{e.get('text', '')}{state}")
    return "\n".join(lines)


def context_block(max_entries: int = 20, max_chars: int = 1200) -> str:
    """Formatted block for prompt injection; '' when disabled/empty."""
    try:
        from brain import privacy
        if not privacy.memory_enabled():
            return ""
    except Exception:
        pass
    entries = [e for e in _load() if e.get("enabled", True)]
    if not entries:
        return ""
    lines = ["Remembered facts:"]
    for e in entries[-max_entries:]:
        lines.append(f"- {e.get('text', '')}")
    return "\n".join(lines)[:max_chars]
