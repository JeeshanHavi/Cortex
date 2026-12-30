"""core/admission.py — SLO-based admission controller.

Decides accept / defer / reject for incoming work using queue state,
memory headroom, and historical latency percentiles. Never promises
completion times it can't measure — estimates are labeled and based on
recorded execution history only.

SLOs are per task-class; policies differ for low-end vs server without
hard-coding CPU models — thresholds are config, not processor checks.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_CFG = _BASE / "admission.json"
_LOCK = threading.Lock()

# SLO targets per task class (seconds) — configurable, not hardware-keyed
DEFAULT_SLOS = {
    "interactive": {"ttft_s": 5.0, "e2e_s": 60.0, "max_queue": 8,
                    "defer_ok": True},
    "background":  {"ttft_s": 30.0, "e2e_s": 600.0, "max_queue": 32,
                    "defer_ok": True},
    "serving":     {"ttft_s": 10.0, "e2e_s": 120.0, "max_queue": 64,
                    "defer_ok": False},
}
DEFAULTS = {
    "slos": DEFAULT_SLOS,
    "memory_headroom_mb": 800,     # refuse new work below this free RAM
    "mem_pressure_mb": 400,        # defer non-interactive below this
    "percentile": 0.95,            # p95 latency estimate for admission
    "min_samples": 5,              # need this many records before
                                   # latency estimates are trusted
    "overload_policy": "defer_background",  # defer_background|reject_optional|queue
    "profile": "auto",             # auto|low_end|server — adjusts
                                   # queue/slo multipliers, not CPU checks
}


def load() -> Dict[str, Any]:
    try:
        if _CFG.exists():
            d = json.loads(_CFG.read_text("utf-8"))
            return {**DEFAULTS, **d}
    except Exception:
        pass
    return dict(DEFAULTS)


def save(cfg: Dict[str, Any]) -> Dict[str, Any]:
    _CFG.parent.mkdir(parents=True, exist_ok=True)
    merged = {**DEFAULTS, **cfg}
    _CFG.write_text(json.dumps(merged, indent=2), "utf-8")
    return merged


def _profile_scale() -> float:
    """Queue/deadline scale by profile — policy, not hardware detection."""
    p = load().get("profile", "auto")
    return {"low_end": 0.5, "server": 2.0}.get(p, 1.0)


def _latency_samples(task_class: str, limit: int = 200) -> List[float]:
    """Recent successful latencies (ms→s) for this class from
    executions.jsonl — returns [] if insufficient history."""
    try:
        from brain import execution
        recs = execution.recent(limit=limit)
    except Exception:
        return []
    out = []
    for r in recs:
        if not r.get("ok"):
            continue
        lat = r.get("latency_ms")
        kind = (r.get("task_kind") or "chat")
        # map recorded kinds onto slo classes
        cls = ("interactive" if kind in ("chat", "instant", "math")
               else "background" if kind in ("index", "bench", "workflow")
               else "serving")
        if cls == task_class and lat:
            out.append(lat / 1000.0)
    return out


def _estimate_e2e(task_class: str) -> Optional[float]:
    """pN estimate of e2e seconds; None when history insufficient —
    callers must treat None as 'unknown', never as 'fast'."""
    cfg = load()
    samples = _latency_samples(task_class)
    if len(samples) < cfg["min_samples"]:
        return None
    samples.sort()
    idx = min(len(samples) - 1,
              int(len(samples) * cfg["percentile"]))
    return samples[idx]


def _free_mb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:
        return 99999.0   # can't measure → don't block on it


def admit(task_class: str = "interactive", *,
          est_tokens: int = 0, optional: bool = False,
          queue_depth: Optional[int] = None) -> Dict[str, Any]:
    """Admission decision: {decision: accept|defer|reject, reason, ...}

    Never fabricates ETA — `est_e2e_s` is None unless p95 history exists.
    """
    cfg = load()
    slo = dict(cfg["slos"].get(task_class) or cfg["slos"]["interactive"])
    scale = _profile_scale()
    slo["max_queue"] = max(1, int(slo["max_queue"] * scale))

    free = _free_mb()
    est = _estimate_e2e(task_class)
    decision, reasons = "accept", []

    # memory gates — critical (<pressure floor) vs low (<headroom)
    if free < cfg["mem_pressure_mb"]:
        if task_class == "interactive":
            reasons.append(f"critical RAM {free:.0f}MB — interactive "
                           "allowed")
        elif optional:
            decision, reasons = "reject", reasons + [
                f"critical RAM {free:.0f}MB < pressure floor "
                f"{cfg['mem_pressure_mb']}MB — optional work refused"]
        else:
            decision, reasons = "defer", reasons + [
                f"critical RAM {free:.0f}MB < pressure floor "
                f"{cfg['mem_pressure_mb']}MB"]
    elif free < cfg["memory_headroom_mb"]:
        if task_class == "interactive":
            reasons.append(f"low RAM {free:.0f}MB — interactive allowed")
        elif optional:
            decision, reasons = "reject", reasons + [
                f"free RAM {free:.0f}MB < headroom "
                f"{cfg['memory_headroom_mb']}MB — optional refused"]
        else:
            decision, reasons = "defer", reasons + [
                f"free RAM {free:.0f}MB < headroom "
                f"{cfg['memory_headroom_mb']}MB"]

    # queue gate (caller may pass live depth; else consult scheduler)
    depth = queue_depth
    if depth is None:
        try:
            from core import inferencesched as sched
            depth = sched.stats().get("queue_depth", 0)
        except Exception:
            depth = 0
    if decision == "accept" and depth >= slo["max_queue"]:
        if slo["defer_ok"] and cfg["overload_policy"] == "defer_background":
            decision = "defer" if task_class != "interactive" else "accept"
            if decision == "defer":
                reasons.append(
                    f"queue depth {depth} >= SLO max {slo['max_queue']}")
        elif optional or not slo["defer_ok"]:
            decision = "reject"
            reasons.append(
                f"queue saturated ({depth}/{slo['max_queue']})")

    # latency-history gate: if p95 estimate exceeds e2e SLO and work is
    # optional → reject; if deferable → defer
    if decision == "accept" and est is not None \
            and est > slo["e2e_s"] and optional:
        decision = "reject"
        reasons.append(
            f"p95 e2e {est:.1f}s exceeds SLO {slo['e2e_s']}s")

    return {
        "decision": decision,
        "task_class": task_class,
        "reasons": reasons,
        "free_mb": round(free, 1),
        "queue_depth": depth,
        "slo_max_queue": slo["max_queue"],
        "est_e2e_s": est,               # None = unknown, not 'fast'
        "est_is_measured": est is not None,
        "overload_policy": cfg["overload_policy"],
        "profile": cfg["profile"],
    }


# ---------- stats: percentiles, misses, rejects ----------
_STATS = {"admitted": 0, "deferred": 0, "rejected": 0,
          "deadline_misses": 0, "decisions": []}


def record(decision: str, **kw) -> None:
    with _LOCK:
        _STATS[{"accept": "admitted", "defer": "deferred",
                "reject": "rejected"}.get(decision, "admitted")] += 1
        _STATS["decisions"].append(
            {"ts": time.time(), "decision": decision, **kw})
        _STATS["decisions"] = _STATS["decisions"][-500:]


def record_miss(task_class: str) -> None:
    with _LOCK:
        _STATS["deadline_misses"] += 1


def stats() -> Dict[str, Any]:
    with _LOCK:
        s = {k: (dict(v) if isinstance(v, dict) else v)
             for k, v in _STATS.items()}
    s["deferred"] = _STATS["deferred"]
    s["rejected"] = _STATS["rejected"]
    return s


def latency_percentiles(task_class: str = "interactive") -> Dict[str, Any]:
    """p50/p95/p99 from recorded latencies — slow/timeout records are
    included (they carry ok=False but latency_ms if they ran)."""
    samples = _latency_samples(task_class, limit=500)
    if not samples:
        return {"n": 0}
    samples.sort()
    def pct(p):
        return round(samples[min(len(samples) - 1,
                                 int(len(samples) * p))], 3)
    return {"n": len(samples), "p50_s": pct(0.50),
            "p95_s": pct(0.95), "p99_s": pct(0.99),
            "mean_s": round(statistics.mean(samples), 3)}
