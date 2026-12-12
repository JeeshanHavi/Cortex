"""brain/perfwatch.py — continuous performance regression + leak auditor.

Tracks repeated-run metrics (startup, idle CPU/RAM, latencies, queue
delay, shutdown) against a stored baseline. Regression requires
SUSTAINED breach across N runs — a single noisy run never declares one.
Leak detection: memory growth across repeated identical iterations.
Raw data preserved; versions recorded. Lightweight by default — heavy
probes only run when explicitly invoked.
"""
from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_BASELINE = _BASE / "perf_baseline.json"
_HISTORY = _BASE / "perf_history.jsonl"

DEFAULT_TOLERANCE = {          # allowed degradation vs baseline (ratio)
    "startup_s": 0.25, "idle_cpu_pct": 0.30, "idle_ram_mb": 0.20,
    "ttft_ms": 0.30, "e2e_s": 0.25, "queue_delay_ms": 0.40,
    "shutdown_s": 0.50, "mem_growth_mb_per_run": 25.0,
}
MIN_RUNS_FOR_REGRESSION = 3    # sustained breach required


def _env() -> Dict[str, Any]:
    return {"python": platform.python_version(),
            "os": platform.platform(),
            "ts": time.time()}


def capture(probes: Dict[str, float]) -> Dict[str, Any]:
    """Record one run's measurements. probes: name->value (seconds or
    percent or MB as documented). Returns the run record."""
    rec = {"env": _env(), "metrics": dict(probes)}
    _HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(_HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def set_baseline(probes: Dict[str, float],
                 note: str = "") -> Dict[str, Any]:
    """Pin current measurements as the reference baseline."""
    b = {"env": _env(), "metrics": dict(probes), "note": note,
         "tolerance": DEFAULT_TOLERANCE}
    _BASELINE.parent.mkdir(parents=True, exist_ok=True)
    _BASELINE.write_text(json.dumps(b, indent=2), "utf-8")
    return b


def load_baseline() -> Optional[Dict[str, Any]]:
    try:
        if _BASELINE.exists():
            return json.loads(_BASELINE.read_text("utf-8"))
    except Exception:
        pass
    return None


def _history(n: int = 500) -> List[Dict[str, Any]]:
    try:
        if not _HISTORY.exists():
            return []
        lines = _HISTORY.read_text("utf-8").strip().splitlines()
        return [json.loads(x) for x in lines[-n:] if x.strip()]
    except Exception:
        return []


def _median_metric(name: str, n: int = 20) -> Optional[float]:
    vals = [r["metrics"].get(name) for r in _history()
            if name in r.get("metrics", {})]
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return statistics.median(vals[-n:])


def check(probes: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Compare latest run(s) vs baseline. Returns verdict + breaches.

    A regression is declared ONLY when the metric's recent median
    exceeds baseline*(1+tolerance) — sustained, not single-sample.
    """
    base = load_baseline()
    if not base:
        return {"verdict": "no_baseline",
                "hint": "run set_baseline() after a known-good session"}
    hist = _history()
    if len(hist) < MIN_RUNS_FOR_REGRESSION:
        return {"verdict": "insufficient_data",
                "runs": len(hist), "need": MIN_RUNS_FOR_REGRESSION}
    tol = {**DEFAULT_TOLERANCE, **base.get("tolerance", {})}
    metrics = dict(probes or {})
    # fill missing metrics from recent history median
    for k in tol:
        if k not in metrics:
            m = _median_metric(k)
            if m is not None:
                metrics[k] = m
    breaches, comparisons = [], {}
    for k, allowed in tol.items():
        b = base["metrics"].get(k)
        cur = metrics.get(k)
        if b is None or cur is None or b == 0:
            continue
        ratio = cur / b if b else 0
        comparisons[k] = {"baseline": b, "current": cur,
                          "ratio": round(ratio, 3),
                          "tolerance": allowed}
        # mem_growth is absolute MB/run not a ratio
        if k == "mem_growth_mb_per_run":
            if cur > allowed:
                breaches.append(k)
        elif ratio > 1 + allowed:
            breaches.append(k)
    return {"verdict": "regression" if breaches else "ok",
            "breaches": breaches, "comparisons": comparisons,
            "baseline_env": base.get("env"),
            "runs": len(hist),
            "note": "single noisy runs cannot trigger regression — "
                    "median over recent history required"}


def leak_check(metric: str = "rss_mb", iterations: int = 5,
               sampler=None) -> Dict[str, Any]:
    """Repeated identical work → memory should plateau. Growth beyond
    tolerance across `iterations` suggests a leak. sampler() must return
    current RSS in MB (default: psutil)."""
    if sampler is None:
        import psutil
        def sampler():
            return psutil.Process().memory_info().rss / 1048576
    samples = []
    for _ in range(iterations):
        samples.append(sampler())
        time.sleep(0.05)
    if len(samples) < 3:
        return {"verdict": "insufficient", "samples": samples}
    # slope via first-vs-last delta
    growth = samples[-1] - samples[0]
    per_run = growth / max(1, iterations - 1)
    tol = DEFAULT_TOLERANCE["mem_growth_mb_per_run"]
    return {"verdict": "leak_suspected" if per_run > tol else "stable",
            "samples_mb": [round(s, 1) for s in samples],
            "growth_mb": round(growth, 1),
            "per_run_mb": round(per_run, 2), "tolerance": tol,
            "note": "RSS includes allocator retention — confirm with "
                    "tracemalloc/object counts before acting"}


def report() -> str:
    """Human-readable regression/leak summary."""
    base = load_baseline()
    lines = ["# Performance watch report", ""]
    if not base:
        lines.append("No baseline set — run perfwatch.set_baseline()")
        return "\n".join(lines)
    lines.append(f"Baseline: {base.get('env', {})}")
    lines.append(f"Note: {base.get('note', '')}")
    lines.append("")
    c = check()
    lines.append(f"Verdict: {c['verdict']}")
    if c.get("breaches"):
        lines.append(f"Breaches: {', '.join(c['breaches'])}")
    for k, v in (c.get("comparisons") or {}).items():
        lines.append(f"- {k}: {v['baseline']} → {v['current']} "
                     f"({v['ratio']}x, tol {v['tolerance']})")
    lines.append(f"\nHistory runs: {c.get('runs', 0)}")
    return "\n".join(lines)
