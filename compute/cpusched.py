"""compute/cpusched.py — CPU workload audit + oversubscription policy.

Audit reality: Python threads (async_tasks bounded runner,
inferencesched workers, kb-rebuild), native pools (Ollama's own
OLLAMA_NUM_THREAD — server-side, NOT controllable per-request), BLAS
(numpy in TF-IDF — usually single-threaded ops here). Oversubscription
risk is real but modest on this workload; the policy caps OUR pools and
reports native settings honestly.

Thread-count tuning is backend-specific: OLLAMA_NUM_THREAD is a SERVER
env var set at ollama start — we can only REPORT it, not change a
running server. Scoped env changes happen before subprocess spawn only.
"""
from __future__ import annotations

import os
from typing import Any, Dict

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

# our known pools — name → (module, getter)
_POOLS = {
    "async_tasks": ("core.async_tasks", "stats"),
    "inferencesched": ("core.inferencesched", "stats"),
    "governor": ("core.governor", "status"),
}


def logical_cpus() -> int:
    return os.cpu_count() or 1


def audit() -> Dict[str, Any]:
    """Snapshot of Python-side pools + native thread hints."""
    pools = {}
    for name, (mod_name, fn) in _POOLS.items():
        try:
            mod = __import__(mod_name, fromlist=[fn])
            pools[name] = getattr(mod, fn)()
        except Exception as e:
            pools[name] = {"error": str(e)[:100]}
    native = {
        "ollama_num_thread": os.environ.get("OLLAMA_NUM_THREAD"),
        "ollama_num_parallel": os.environ.get("OLLAMA_NUM_PARALLEL"),
        "note": "OLLAMA_* are SERVER-start env vars — changing them "
                "requires restarting ollama; we report, not mutate",
    }
    return {"logical_cpus": logical_cpus(),
            "python_pools": pools, "native_env": native,
            "oversubscription_risk": _risk(pools)}


def _risk(pools: Dict[str, Any]) -> str:
    """Heuristic: many queued+running workers vs cores → risk."""
    total_workers = 0
    for p in pools.values():
        if isinstance(p, dict):
            total_workers += int(p.get("workers", p.get("active", 0)) or 0)
    cores = logical_cpus()
    if total_workers > cores * 2:
        return "high"
    if total_workers > cores:
        return "moderate"
    return "low"


def recommended_threads(kind: str = "ollama") -> Dict[str, Any]:
    """Backend-specific suggestion — NOT applied automatically.
    For CPU inference on N cores, ~N threads is typical; SMT/hyperthread
    gains are sublinear, so N (not 2N) is the honest default."""
    cores = logical_cpus()
    if kind == "ollama":
        return {"env": "OLLAMA_NUM_THREAD", "suggest": max(1, cores),
                "range": [max(1, cores // 2), cores],
                "note": "set before ollama start; physical cores often "
                        "beat logical count on i3/i5"}
    return {"env": None, "suggest": None,
            "note": f"no thread tuning known for {kind}"}


def apply_scoped_env(env: Dict[str, str], threads: int) -> Dict[str, str]:
    """Return a COPY of env with thread vars set — never mutates
    os.environ globally (other libs unaffected)."""
    out = dict(env)
    out["OLLAMA_NUM_THREAD"] = str(max(1, int(threads)))
    return out


def stats() -> Dict[str, Any]:
    a = audit()
    cpu = None
    if psutil:
        try:
            cpu = psutil.cpu_percent(interval=0.1)
        except Exception:
            pass
    return {**a, "cpu_percent": cpu}
