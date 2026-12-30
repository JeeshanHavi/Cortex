"""compute/autotune.py — bounded hardware auto-tuning.

Generates a SMALL validated search space (never exhaustive), runs
short low-risk probes, aborts on instability/memory-pressure/regression,
caches results by hardware+runtime+model fingerprint, and separates
quality-neutral knobs (thread counts, ctx size within limits, keep_alive)
from quality-affecting ones (temperature, precision — require eval +
approval).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_CACHE = _BASE / "autotune.json"

# candidate space — deliberately small; each entry is quality-neutral
# UNLESS marked quality_affecting=True
SEARCH_SPACE = [
    {"knob": "num_ctx", "values": [2048, 4096, 8192],
     "quality_affecting": False},
    {"knob": "cpu_threads", "values": [0, 2, 4],
     "quality_affecting": False},
    {"knob": "keep_alive", "values": ["5m", "30m"],
     "quality_affecting": False},
    {"knob": "temperature", "values": [0.6, 0.8],
     "quality_affecting": True},   # NEVER auto-applied
]
MAX_PROBES = 6          # hard bound — no exhaustive search
ABORT_FREE_MB = 500     # stop if free RAM drops below this


_hw_cache: Dict[str, Any] = {"parts": None, "t": 0.0}


def _hw_fingerprint_parts() -> List[str]:
    """Stable hardware identity, memoized — GPU inventory calls shell
    out and must not make the fingerprint flaky within a session."""
    now = time.time()
    if _hw_cache["parts"] is not None and \
            now - _hw_cache["t"] < _OLLAMA_VER_TTL:
        return _hw_cache["parts"]
    parts: List[str] = []
    try:
        from compute import detector
        gpus, _notes = detector.detect_gpus()
        for g in gpus:
            parts.append("|".join(str(x) for x in (
                g.device_id, g.name, g.vendor, g.vram_total_mb,
                g.is_integrated, g.driver_version)))
    except Exception:
        pass
    if not parts:
        try:
            from compute import detector
            s = detector.summary() if hasattr(detector, "summary") \
                else None
            if isinstance(s, dict):
                parts = [str(s)]
        except Exception:
            pass
    _hw_cache["parts"] = parts
    _hw_cache["t"] = now
    return parts


def fingerprint() -> str:
    """Hardware+runtime+model identity for cache keys.

    Uses only STABLE identity fields (device id/name/vendor/total
    VRAM/driver) — volatile readings like vram_used or free RAM must
    never enter the fingerprint or the cache would miss constantly.
    Both hardware and ollama-version components are briefly memoized
    so transient probe failures can't flip the fingerprint mid-run.
    """
    hw_parts = _hw_fingerprint_parts()
    if not hw_parts:
        try:
            from compute import detector
            s = detector.summary() if hasattr(detector, "summary") \
                else None
            if isinstance(s, dict):
                hw_parts = [str(s)]
        except Exception:
            pass
    parts = hw_parts + ["ollama:" + _ollama_ver()]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


_OLLAMA_VER_TTL = 30.0        # fingerprint must be stable within a session
_ollama_ver_cache: Dict[str, Any] = {"v": None, "t": 0.0}


def _ollama_ver() -> str:
    """Ollama version for fingerprinting. Memoized briefly — a
    transient timeout flipping reachable/unreachable between two
    tune() calls must not change the cache fingerprint (that was a
    real flake source: cache misses under load)."""
    now = time.time()
    if _ollama_ver_cache["v"] is not None and \
            now - _ollama_ver_cache["t"] < _OLLAMA_VER_TTL:
        return _ollama_ver_cache["v"]
    try:
        import urllib.request, json
        v = json.load(urllib.request.urlopen(
            "http://localhost:11434/api/version", timeout=2)).get(
                "version", "?")
    except Exception:
        v = "unreachable"
    _ollama_ver_cache["v"] = v
    _ollama_ver_cache["t"] = now
    return v


def _load_cache() -> Dict[str, Any]:
    try:
        if _CACHE.exists():
            return json.loads(_CACHE.read_text("utf-8"))
    except Exception:
        pass
    return {}


def _save_cache(d: Dict[str, Any]) -> None:
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    _CACHE.write_text(json.dumps(d, indent=2), "utf-8")


def candidates(model: str) -> List[Dict[str, Any]]:
    """Validated search space for a model — excludes quality-affecting
    knobs from auto-tuning (they need eval+approval separately)."""
    return [{"model": model, **c} for c in SEARCH_SPACE
            if not c["quality_affecting"]]


def probe_config(cfg: Dict[str, Any], fn, timeout_s: float = 30.0) -> Dict[str, Any]:
    """Run ONE short low-risk probe. Returns metrics or abort signal."""
    import psutil
    free0 = psutil.virtual_memory().available / 1048576
    t0 = time.time()
    try:
        res = fn(cfg)
        ms = (time.time() - t0) * 1000
        free1 = psutil.virtual_memory().available / 1048576
        return {"ok": True, "ms": round(ms, 1),
                "free_mb_delta": round(free0 - free1, 1),
                "result": res}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200],
                "ms": round((time.time() - t0) * 1000, 1)}


def tune(model: str, probe_fn, max_probes: int = MAX_PROBES) -> Dict[str, Any]:
    """Bounded tuning run: try candidates, abort on instability,
    cache by fingerprint. probe_fn(cfg)->result is caller-supplied so
    tests can mock; real use wraps llm.invoke timing."""
    fp = fingerprint() + "|" + model
    cache = _load_cache()
    if fp in cache and cache[fp].get("complete"):
        return {"cached": True, "profile": cache[fp]}

    results, tested = [], []
    aborted = None
    for cand in candidates(model)[:max_probes]:
        tested.append(cand["knob"])
        r = probe_config(cand, probe_fn)
        # probe_fn may signal failure via {"ok": False} in its result
        inner = r.get("result") if isinstance(r.get("result"), dict) else {}
        if not r["ok"] or inner.get("ok") is False:
            aborted = f"probe failed: {r.get('error') or inner.get('error')}"
            results.append({"config": cand, **{k: v for k, v in r.items()
                                                if k != "result"},
                            "inner_ok": inner.get("ok")})
            break
        results.append({"config": cand, **{k: v for k, v in r.items()
                                            if k != "result"}})
        try:
            import psutil
            if psutil.virtual_memory().available / 1048576 < ABORT_FREE_MB:
                aborted = "memory pressure — aborting tuning"
                break
        except Exception:
            pass
        if r.get("free_mb_delta", 0) > 2000:
            aborted = "large memory delta — possible leak, aborting"
            break

    best = min((r for r in results if r["ok"]),
               key=lambda r: r["ms"], default=None)
    profile = {"fingerprint": fp, "model": model,
               "tested": tested, "results": results,
               "best": best["config"] if best else None,
               "aborted": aborted, "complete": aborted is None,
               "ts": time.time(),
               "note": "quality-affecting knobs excluded — see "
                       "SEARCH_SPACE quality_affecting=True entries"}
    cache[fp] = profile
    _save_cache(cache)
    return {"cached": False, "profile": profile}


def report() -> str:
    cache = _load_cache()
    lines = ["# Auto-tune report", ""]
    for fp, p in cache.items():
        lines.append(f"## {p.get('model','?')} ({fp[:12]})")
        lines.append(f"- tested: {', '.join(p.get('tested', []))}")
        if p.get("aborted"):
            lines.append(f"- ABORTED: {p['aborted']}")
        if p.get("best"):
            lines.append(f"- best: {p['best']}")
        lines.append(f"- complete: {p.get('complete')}")
        lines.append("")
    return "\n".join(lines) if len(lines) > 2 else "No tuning runs yet."
