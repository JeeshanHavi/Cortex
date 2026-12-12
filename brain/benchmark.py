"""Model benchmarking — real latency measurements against the active
provider chain.

A benchmark sends a small fixed prompt through ``llm.invoke`` and measures
wall-clock time and (when the provider reports it) token counts. Results
are stored per-model in ``DataBase/benchmarks.json`` so the Models tab can
show comparative numbers.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths
from brain import llm

DATA_FILE = paths.DATA_DIR / "benchmarks.json"

# Fixed probe prompts — short, deterministic-ish, cheap on every provider.
PROBES = {
    "latency": "Reply with exactly: OK",
    "throughput": ("Count from 1 to 30, one number per line, "
                   "no other text."),
}

DEFAULT_RUNS = 3


def _load() -> Dict[str, Any]:
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"results": {}}


def _save(data: Dict[str, Any]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(DATA_FILE)


def _settings_snapshot() -> Dict[str, Any]:
    try:
        return llm.load_settings()
    except Exception:
        return {}


def run_benchmark(model: str = "", runs: int = DEFAULT_RUNS,
                  probe: str = "latency") -> Dict[str, Any]:
    """Benchmark ``model`` (or the active default) ``runs`` times.

    Temporarily points the provider's model at ``model`` if given, restores
    settings afterwards. Returns a result dict; never raises for provider
    errors — they are recorded in the result.
    """
    s = _settings_snapshot()
    original_model = s.get("model", "")
    prompt = PROBES.get(probe, PROBES["latency"])
    timings: List[float] = []
    chars = 0
    error = ""
    try:
        if model:
            s["model"] = model
            llm.save_settings(s)
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            try:
                resp = llm.invoke(prompt, s)
                dt = time.perf_counter() - t0
                timings.append(dt)
                chars += len(resp or "")
            except Exception as e:
                error = str(e)[:300]
                break
    finally:
        if model:
            s["model"] = original_model
            try:
                llm.save_settings(s)
            except Exception:
                pass

    if timings:
        avg = statistics.mean(timings)
        result = {
            "model": model or s.get("model", "(default)"),
            "probe": probe,
            "runs": len(timings),
            "avg_seconds": round(avg, 3),
            "min_seconds": round(min(timings), 3),
            "max_seconds": round(max(timings), 3),
            "chars_per_second": round(chars / sum(timings), 1)
            if sum(timings) > 0 else 0,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "error": error,
        }
    else:
        result = {
            "model": model or original_model or "(default)",
            "probe": probe,
            "runs": 0,
            "avg_seconds": None, "min_seconds": None,
            "max_seconds": None, "chars_per_second": 0,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "error": error or "no successful runs",
        }
    _store(result)
    return result


def _store(result: Dict[str, Any]) -> None:
    data = _load()
    key = f"{result['model']}|{result['probe']}"
    data.setdefault("results", {})[key] = result
    _save(data)


def history(model: str = "", limit: int = 50) -> List[Dict[str, Any]]:
    """All stored benchmark results, newest first."""
    data = _load()
    out = [r for r in data.get("results", {}).values()
           if not model or r.get("model") == model]
    out.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return out[:limit]


def best(probe: str = "latency") -> Optional[Dict[str, Any]]:
    """Fastest successful benchmark for a probe."""
    cands = [r for r in history(limit=500)
             if r.get("probe") == probe
             and r.get("avg_seconds") is not None]
    return min(cands, key=lambda r: r["avg_seconds"], default=None)


def compare(models: List[str], runs: int = DEFAULT_RUNS,
            probe: str = "latency") -> List[Dict[str, Any]]:
    """Benchmark several models sequentially; returns per-model results."""
    return [run_benchmark(m, runs=runs, probe=probe) for m in models]
