"""ComputeSettingsStore — persists compute preferences.

Stored in ``DataBase/compute_settings.json`` alongside the existing
``llm_settings.json``. Backward compatible: missing keys get defaults,
unknown values are sanitized on load. Never stores credentials.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import paths
from compute.models import BackendKind, ComputeSelection

SETTINGS_PATH = paths.DATA_DIR / "compute_settings.json"

DEFAULTS: Dict[str, Any] = {
    "mode": "auto",            # auto | manual | cpu_only
    "backend": "auto",         # BackendKind value or "auto"
    "device_id": "",
    "cpu_threads": 0,
    "fallback_to_cpu": True,
    "runtime": "auto",         # auto | ollama | lmstudio
}

VALID_MODES = ("auto", "manual", "cpu_only")
VALID_BACKENDS = {"auto"} | {k.value for k in BackendKind}
VALID_RUNTIMES = ("auto", "ollama", "lmstudio")


def _clean(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in data.items() if k in DEFAULTS})
    if out["mode"] not in VALID_MODES:
        out["mode"] = "auto"
    if out["backend"] not in VALID_BACKENDS:
        out["backend"] = "auto"
    if out["runtime"] not in VALID_RUNTIMES:
        out["runtime"] = "auto"
    try:
        out["cpu_threads"] = max(0, int(out["cpu_threads"]))
    except (TypeError, ValueError):
        out["cpu_threads"] = 0
    out["fallback_to_cpu"] = bool(out["fallback_to_cpu"])
    out["device_id"] = str(out["device_id"] or "")
    return out


def exists() -> bool:
    """True once the user has saved compute preferences at least once."""
    return SETTINGS_PATH.exists()


def load() -> Dict[str, Any]:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return _clean(data)
    except (OSError, json.JSONDecodeError):
        pass
    return dict(DEFAULTS)


def save(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and persist settings atomically (temp file + replace) so a
    crash mid-write can't leave a corrupt JSON file."""
    data = _clean(settings)
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_PATH)
    return data


def reset() -> Dict[str, Any]:
    """Restore defaults and persist them."""
    return save({})


def to_selection(settings: Dict[str, Any]) -> ComputeSelection:
    return ComputeSelection(
        mode=settings["mode"],
        backend=settings["backend"],
        device_id=settings["device_id"],
        cpu_threads=settings["cpu_threads"],
        fallback_to_cpu=settings["fallback_to_cpu"],
        runtime=settings["runtime"],
    )


def describe(settings: Dict[str, Any]) -> str:
    s = _clean(settings)
    mode = {"auto": "Auto", "manual": "Manual",
            "cpu_only": "CPU only"}[s["mode"]]
    backend = s["backend"]
    label = backend.replace("_", " ").title() if backend != "auto" else "Auto"
    return f"{mode} · {label}" + (f" · device {s['device_id']}"
                                  if s["device_id"] else "")
