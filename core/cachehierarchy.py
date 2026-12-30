"""Adaptive inference cache hierarchy.

Unified caching for the layers that are *actually* safe to cache in this
architecture (inference itself runs inside Ollama/cloud — there are no
in-process tensors, KV caches, or tokenizers to cache):

- ``prefix``   — assembled prompt context (profile + conversation tail),
                 keyed by source-file signatures. Rebuilt per LLM call
                 otherwise.
- ``retrieval``— knowledge-base query → chunk results, keyed by index
                 mtime + normalized query.
- ``response`` — EXACT-match deterministic answers only (math/instant
                 class). Disabled by default; never caches generative
                 chat — a similar question is NOT a cache hit.
- ``http``     — short-TTL provider model lists (already in
                 model_manager; registered here for unified stats).

Every layer has: capacity limit, TTL, LRU eviction, hit/miss/eviction
counters, invalidation reasons, and a privacy policy. Persistent layers
are versioned + checksum-guarded; sensitive content is memory-only
unless the user explicitly enables persistence.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import paths

_STORE_FILE = paths.DATA_DIR / "cache_store.json"
_STORE_VERSION = 1

_lock = threading.Lock()
_layers: Dict[str, "CacheLayer"] = {}


class CacheLayer:
    """One named cache with bounded LRU + TTL + stats."""

    def __init__(self, name: str, max_entries: int = 128,
                 ttl: float = 300.0, persist: bool = False,
                 sensitive: bool = False):
        self.name = name
        self.max_entries = max_entries
        self.ttl = ttl
        self.persist = persist          # may write to disk at all
        self.sensitive = sensitive      # needs explicit user opt-in
        self._data: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self.stats = {"hits": 0, "misses": 0, "evictions": 0,
                      "invalidations": 0, "sets": 0,
                      "last_invalid_reason": ""}

    # -- core ops ---------------------------------------------------------
    def get(self, key: str) -> Any:
        with _lock:
            ent = self._data.get(key)
            if ent is None:
                self.stats["misses"] += 1
                return None
            ts, val = ent
            if self.ttl and time.time() - ts > self.ttl:
                del self._data[key]
                self.stats["misses"] += 1
                self.stats["invalidations"] += 1
                self.stats["last_invalid_reason"] = "ttl_expired"
                return None
            self._data.move_to_end(key)
            self.stats["hits"] += 1
            return val

    def set(self, key: str, value: Any) -> None:
        with _lock:
            self._data[key] = (time.time(), value)
            self._data.move_to_end(key)
            self.stats["sets"] += 1
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self.stats["evictions"] += 1
                self.stats["last_invalid_reason"] = "lru_capacity"

    def invalidate(self, reason: str = "manual") -> int:
        with _lock:
            n = len(self._data)
            self._data.clear()
            self.stats["invalidations"] += n
            self.stats["last_invalid_reason"] = reason
            return n

    def invalidate_key(self, key: str, reason: str = "manual") -> bool:
        with _lock:
            if key in self._data:
                del self._data[key]
                self.stats["invalidations"] += 1
                self.stats["last_invalid_reason"] = reason
                return True
            return False

    def clear(self) -> int:
        return self.invalidate("user_clear")

    # -- diagnostics -------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        with _lock:
            return {
                "name": self.name, "entries": len(self._data),
                "max_entries": self.max_entries, "ttl": self.ttl,
                "persist": self.persist, "sensitive": self.sensitive,
                "stats": dict(self.stats),
            }

    def estimate_bytes(self) -> int:
        """Rough in-memory footprint (keys+repr sizes)."""
        with _lock:
            return sum(len(k) + len(repr(v))
                       for k, (_, v) in self._data.items())


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def layer(name: str, max_entries: int = 128, ttl: float = 300.0,
          persist: bool = False, sensitive: bool = False
          ) -> CacheLayer:
    """Get-or-create a named layer (idempotent)."""
    with _lock:
        if name not in _layers:
            _layers[name] = CacheLayer(name, max_entries, ttl,
                                       persist, sensitive)
        return _layers[name]


def all_layers() -> List[CacheLayer]:
    return list(_layers.values())


def stats() -> Dict[str, Any]:
    return {l.name: l.snapshot() for l in all_layers()}


def clear_all() -> Dict[str, int]:
    return {l.name: l.clear() for l in all_layers()}


def hit_rate(name: str) -> Optional[float]:
    l = _layers.get(name)
    if not l:
        return None
    s = l.stats
    total = s["hits"] + s["misses"]
    return round(s["hits"] / total, 3) if total else None


# ---------------------------------------------------------------------------
# Key builders — every input that affects validity is in the key
# ---------------------------------------------------------------------------

def key_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


def prefix_key(profile_sig: str, conv_sig: str,
               model: str, settings_sig: str) -> str:
    """Prompt-context cache key — invalidates on ANY source change."""
    return key_hash("prefix", profile_sig, conv_sig, model,
                    settings_sig)


def retrieval_key(index_sig: str, query: str) -> str:
    return key_hash("retrieval", index_sig, query.strip().lower())


def response_key(model: str, settings_sig: str, prompt: str) -> str:
    """Exact-match ONLY — hash of the full prompt, never fuzzy."""
    return key_hash("response", model, settings_sig, prompt)


# ---------------------------------------------------------------------------
# Persistence — versioned + checksummed, corruption-safe
# ---------------------------------------------------------------------------

def _persist_allowed(layer_: CacheLayer) -> bool:
    """Disk writes need: layer.persist AND (not sensitive OR user opt-in)."""
    if not layer_.persist:
        return False
    if not layer_.sensitive:
        return True
    try:
        from brain import privacy
        return bool(privacy.load().get("cache_persist", False))
    except Exception:
        return False


def save_persistent() -> int:
    """Write persist-eligible layers to disk. Returns bytes written."""
    out = {"version": _STORE_VERSION, "ts": time.time(), "layers": {}}
    n = 0
    for l in all_layers():
        if not _persist_allowed(l):
            continue
        with _lock:
            out["layers"][l.name] = {
                k: {"ts": ts, "value": v}
                for k, (ts, v) in l._data.items()}
            n += len(l._data)
    try:
        _STORE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(out, ensure_ascii=False)
        # checksum guard against corruption
        payload = json.dumps({
            "version": _STORE_VERSION, "checksum": hashlib.sha256(
                payload.encode()).hexdigest()[:16],
            "data": json.loads(payload)}, ensure_ascii=False)
        tmp = _STORE_FILE.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(_STORE_FILE)
        return n
    except (OSError, TypeError, ValueError):
        return 0


def load_persistent() -> Dict[str, int]:
    """Restore persist-eligible layers. Corrupt file → ignored safely."""
    restored: Dict[str, int] = {}
    try:
        raw = json.loads(_STORE_FILE.read_text(encoding="utf-8"))
        if raw.get("version") != _STORE_VERSION:
            return restored
        payload = json.dumps(raw.get("data", {}),
                             ensure_ascii=False)
        if hashlib.sha256(payload.encode()).hexdigest()[:16] \
                != raw.get("checksum"):
            return restored  # checksum mismatch → treat as corrupt
        for name, entries in raw.get("data", {}).get(
                "layers", {}).items():
            l = _layers.get(name)
            if l is None or not _persist_allowed(l):
                continue
            count = 0
            with _lock:
                for k, ent in entries.items():
                    if time.time() - ent.get("ts", 0) > l.ttl:
                        continue
                    l._data[k] = (ent["ts"], ent["value"])
                    count += 1
                l._data.move_to_end  # keep OrderedDict type
            restored[name] = count
    except Exception:
        pass
    return restored


# ---------------------------------------------------------------------------
# Memory-pressure hook — called by governor/monitor when RAM is tight
# ---------------------------------------------------------------------------

def memory_pressure_shrink(free_mb: int) -> Dict[str, int]:
    """Drop half of each layer's entries when free RAM is low.

    LRU order means the oldest (coldest) half goes first.
    """
    dropped: Dict[str, int] = {}
    if free_mb >= 800:
        return dropped
    for l in all_layers():
        with _lock:
            n = len(l._data) // 2
            for _ in range(n):
                l._data.popitem(last=False)
            if n:
                l.stats["evictions"] += n
                l.stats["last_invalid_reason"] = "memory_pressure"
                dropped[l.name] = n
    return dropped
