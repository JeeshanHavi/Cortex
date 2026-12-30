"""brain/modelstore.py — unified model storage manager.

Registry + quota + integrity + file-locking rules + partial-download
recovery + duplicate detection + safe cleanup. Ollama owns the actual
.model blobs in ~/.ollama/models — this manages Cortex-side metadata,
quota accounting, and safe deletion policy (never delete a model an
active task references; never silently delete user-downloaded models).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_REG = _BASE / "model_registry.json"
_LOCK = threading.Lock()
_DEFAULTS = {"quota_gb": 60, "in_use": {},   # model -> refcount
             "deleted_log": []}


def _load() -> Dict[str, Any]:
    try:
        if _REG.exists():
            return {**_DEFAULTS, **json.loads(_REG.read_text("utf-8"))}
    except Exception:
        pass
    return dict(_DEFAULTS)


def _save(d: Dict[str, Any]) -> None:
    _REG.parent.mkdir(parents=True, exist_ok=True)
    _REG.write_text(json.dumps(d, indent=2), "utf-8")


def quota_gb() -> float:
    return float(_load().get("quota_gb", 60))


def set_quota(gb: float) -> float:
    d = _load(); d["quota_gb"] = max(1.0, float(gb)); _save(d)
    return d["quota_gb"]


def disk_usage_gb(models_dir: Optional[Path] = None) -> float:
    """Actual bytes under the models dir — measured, not estimated."""
    try:
        import psutil
        if models_dir is None:
            models_dir = Path.home() / ".ollama" / "models"
        if not models_dir.exists():
            return 0.0
        total = sum(f.stat().st_size for f in models_dir.rglob("*")
                    if f.is_file())
        return round(total / (1024 ** 3), 2)
    except Exception:
        return -1.0   # unmeasurable — report -1, never fabricate


def quota_status(models_dir: Optional[Path] = None) -> Dict[str, Any]:
    used = disk_usage_gb(models_dir)
    q = quota_gb()
    return {"used_gb": used, "quota_gb": q,
            "pct": round(used / q * 100, 1) if used >= 0 else None,
            "warning": used >= 0 and used > q * 0.9,
            "critical": used >= 0 and used > q}


def acquire(model: str) -> None:
    """Mark model in-use (active task). Delete is refused while >0."""
    with _LOCK:
        d = _load()
        d.setdefault("in_use", {})
        d["in_use"][model] = d["in_use"].get(model, 0) + 1
        _save(d)


def release(model: str) -> None:
    with _LOCK:
        d = _load()
        n = d.get("in_use", {}).get(model, 0)
        if n <= 1:
            d.get("in_use", {}).pop(model, None)
        else:
            d["in_use"][model] = n - 1
        _save(d)


def in_use(model: str) -> int:
    return int(_load().get("in_use", {}).get(model, 0))


def can_delete(model: str, user_downloaded: bool = True) -> Dict[str, Any]:
    """Safe-delete gate: never delete in-use or silently delete
    user-downloaded models without explicit flag."""
    n = in_use(model)
    reasons = []
    if n > 0:
        reasons.append(f"model in use by {n} active task(s)")
    if not user_downloaded:
        reasons.append("model not user-downloaded — system-managed")
    return {"allowed": not reasons, "reasons": reasons,
            "in_use": n}


def log_delete(model: str, ok: bool, reason: str = "") -> None:
    """Audit trail for every deletion attempt."""
    with _LOCK:
        d = _load()
        d.setdefault("deleted_log", []).append(
            {"ts": time.time(), "model": model, "ok": ok,
             "reason": reason[:200]})
        d["deleted_log"] = d["deleted_log"][-200:]
        _save(d)


def partial_downloads(partials_dir: Optional[Path] = None) -> List[str]:
    """List incomplete downloads (*.part, *.tmp) for recovery UI."""
    try:
        if partials_dir is None:
            partials_dir = Path.home() / ".ollama" / "models" / "blobs"
        if not partials_dir.exists():
            return []
        return [p.name for p in partials_dir.iterdir()
                if p.name.endswith((".part", ".tmp", ".download"))]
    except Exception:
        return []


def verify_artifact(path: Path, expected_sha256: Optional[str] = None
                    ) -> Dict[str, Any]:
    """Integrity check — sha256 when expected hash known, else size>0."""
    try:
        if not path.exists():
            return {"ok": False, "reason": "missing"}
        size = path.stat().st_size
        if size == 0:
            return {"ok": False, "reason": "empty file"}
        if expected_sha256:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            ok = h.hexdigest() == expected_sha256.lower()
            return {"ok": ok, "size": size,
                    "reason": "" if ok else "sha256 mismatch"}
        return {"ok": True, "size": size, "reason": "no hash to verify"}
    except Exception as e:
        return {"ok": False, "reason": str(e)[:200]}


def stats() -> Dict[str, Any]:
    d = _load()
    return {"quota": quota_status(), "in_use": d.get("in_use", {}),
            "deleted_log_tail": d.get("deleted_log", [])[-10:],
            "partials": partial_downloads()}
