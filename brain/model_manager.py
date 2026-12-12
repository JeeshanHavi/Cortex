"""Model manager — inspects local models (Ollama) and cloud providers.

Local model data comes from the runtime's own API (``/api/tags``,
``/api/show``) — nothing is invented. Cloud "models" are the configured
provider defaults from ``brain.llm.PROVIDERS``.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Dict, List, Optional

from brain import llm

OLLAMA_BASE = "http://localhost:11434"
TIMEOUT = 5


def _get(path: str) -> Optional[dict]:
    try:
        with urllib.request.urlopen(OLLAMA_BASE + path,
                                    timeout=TIMEOUT) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def _post(path: str, payload: dict, timeout: int = TIMEOUT * 4) -> bool:
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(OLLAMA_BASE + path, data=body,
                                     method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
        return True
    except Exception:
        return False


def _delete(path: str, payload: dict) -> bool:
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(OLLAMA_BASE + path, data=body,
                                     method="DELETE")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            r.read()
        return True
    except Exception:
        return False


def ollama_reachable() -> bool:
    return _get("/api/version") is not None


_MODELS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_MODELS_TTL = 20.0  # seconds — Models tab/toolbar/benchmark all call this


def invalidate_models() -> None:
    _MODELS_CACHE["data"] = None


def local_models() -> List[Dict[str, Any]]:
    """Installed Ollama models with real size/modified metadata.

    Cached for ``_MODELS_TTL`` seconds — this does a localhost HTTP fetch
    and is called from several UI views per render; mutations
    (pull/delete/set-default) invalidate explicitly.
    """
    now = time.time()
    if _MODELS_CACHE["data"] is not None and \
            now - _MODELS_CACHE["ts"] < _MODELS_TTL:
        return list(_MODELS_CACHE["data"])
    data = _get("/api/tags")
    if not data:
        # serve stale cache rather than nothing when Ollama is briefly down
        if _MODELS_CACHE["data"] is not None:
            return list(_MODELS_CACHE["data"])
        return []
    out = []
    for m in data.get("models", []):
        size = m.get("size") or 0
        out.append({
            "name": m.get("name", "?"),
            "size_mb": round(size / (1024 * 1024), 1) if size else None,
            "modified": str(m.get("modified_at", ""))[:19],
            "details": m.get("details") or {},
            "source": "ollama",
            "installed": True,
        })
    _MODELS_CACHE.update(ts=now, data=list(out))
    return out


def cloud_models() -> List[Dict[str, Any]]:
    """Configured cloud providers and their default models."""
    out = []
    for key, p in llm.PROVIDERS.items():
        if p.get("local"):
            continue
        out.append({
            "name": p["model"],
            "provider": p["label"],
            "provider_key": key,
            "size_mb": None,
            "modified": "",
            "details": {},
            "source": "cloud",
            "installed": True,   # API-accessible, not downloaded
        })
    return out


def all_models() -> Dict[str, List[Dict[str, Any]]]:
    return {"local": local_models(), "cloud": cloud_models()}


def model_details(name: str) -> Optional[Dict[str, Any]]:
    """Ollama /api/show — capabilities, params, template when available."""
    try:
        body = json.dumps({"name": name}).encode()
        req = urllib.request.Request(OLLAMA_BASE + "/api/show",
                                     data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=TIMEOUT * 2) as r:
            raw = r.read().decode("utf-8")
        # Response is a single JSON object (possibly pretty-printed)
        return json.loads(raw)
    except Exception:
        return None


def delete_model(name: str) -> bool:
    ok = _delete("/api/delete", {"name": name})
    if ok:
        invalidate_models()
    return ok


def pull_model(name: str) -> bool:
    """Start an Ollama pull. Returns True if the request was accepted —
    the download itself continues server-side."""
    ok = _post("/api/pull", {"name": name, "stream": False},
               timeout=30)
    if ok:
        invalidate_models()
    return ok


def set_default(provider_key: str, model: str) -> Dict[str, Any]:
    """Persist a model choice into the existing llm settings."""
    s = llm.load_settings()
    s["provider"] = provider_key if provider_key in llm.PROVIDERS else s["provider"]
    s["model"] = model
    return llm.save_settings(s)


def active_model() -> str:
    s = llm.load_settings()
    provider = llm.PROVIDERS.get(s["provider"], {})
    return s.get("model") or provider.get("model", "?")
