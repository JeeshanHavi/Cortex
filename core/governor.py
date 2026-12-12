"""Resource governor — shared budgets and concurrency limits for all
background work: inference, model loading, indexing, embeddings, plugins.

Design:
- Named *lanes* (e.g. "llm", "index", "vision") each get a semaphore
  sized by the active quality profile's ``max_concurrency``.
- A global memory budget (MB) is tracked via estimates; acquisition
  fails fast when the budget is exhausted rather than thrashing.
- Pause/resume is supported per lane and globally.
- Everything degrades gracefully: when psutil is missing or budgets are
  unset, lanes still work with a conservative default.

This is a *policy* layer, not a hard real-time scheduler — it prevents
monopolization, it does not guarantee latency.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

DEFAULT_BUDGET_MB = 2048          # conservative default for 8 GB machines
DEFAULT_LANE_CONCURRENCY = 2

_lanes: Dict[str, Dict[str, Any]] = {}
_lock = threading.RLock()
_paused = False
_in_use_mb = 0
_budget_mb = DEFAULT_BUDGET_MB


def _lane(name: str) -> Dict[str, Any]:
    with _lock:
        lane = _lanes.get(name)
        if lane is None:
            lane = {
                "sem": threading.Semaphore(DEFAULT_LANE_CONCURRENCY),
                "paused": threading.Event(),
                "active": 0,
                "name": name,
            }
            lane["paused"].set()  # set = not paused (Event semantics)
            _lanes[name] = lane
        return lane


def configure(budget_mb: Optional[int] = None,
              concurrency: Optional[int] = None) -> None:
    """Apply governor budgets. ``concurrency`` sets every existing lane's
    limit; new lanes use it as their default."""
    global _budget_mb
    with _lock:
        if budget_mb:
            _budget_mb = max(64, int(budget_mb))
        if concurrency:
            DEFAULT_LANE_CONCURRENCY = max(1, int(concurrency))
            for lane in _lanes.values():
                lane["sem"] = threading.Semaphore(
                    DEFAULT_LANE_CONCURRENCY)


def set_concurrency(lane: str, n: int) -> None:
    """Set a specific lane's concurrency limit."""
    global DEFAULT_LANE_CONCURRENCY
    l = _lane(lane)
    with _lock:
        l["sem"] = threading.Semaphore(max(1, int(n)))


def pause(lane: Optional[str] = None) -> None:
    """Pause a lane (or everything when lane=None)."""
    global _paused
    with _lock:
        if lane is None:
            _paused = True
        else:
            _lane(lane)["paused"].clear()


def resume(lane: Optional[str] = None) -> None:
    global _paused
    with _lock:
        if lane is None:
            _paused = False
        else:
            _lane(lane)["paused"].set()


def is_paused(lane: Optional[str] = None) -> bool:
    if _paused:
        return True
    if lane is None:
        return False
    return not _lane(lane)["paused"].is_set()


def _system_free_mb() -> Optional[int]:
    """Free physical RAM in MB via psutil; None when unavailable."""
    try:
        import psutil
        return int(psutil.virtual_memory().available / (1024 * 1024))
    except Exception:
        return None


def effective_budget_mb() -> int:
    """Configured budget clamped to ~60% of currently-free RAM.

    Prevents the governor from handing out memory the OS doesn't have.
    """
    free = _system_free_mb()
    if free is None:
        return _budget_mb
    # never let the budget exceed what the machine can actually spare
    return max(64, min(_budget_mb, int(free * 0.6)))


def _gpu_snapshot() -> Optional[Dict[str, Any]]:
    """Best-effort GPU memory snapshot via compute.monitor.

    Informational only — discrete VRAM is NOT subtracted from the RAM
    budget (they're separate pools; subtracting would double-count on
    iGPUs that share system memory, which monitor marks explicitly).
    """
    try:
        from compute import monitor
        sample = monitor.sample_cached() \
            if hasattr(monitor, "sample_cached") else monitor.sample()
        gpus = sample.get("gpus") if isinstance(sample, dict) else None
        if not gpus:
            return None
        out = []
        for g in gpus:
            out.append({
                "name": g.get("name", "?")[:40],
                "vram_used_mb": g.get("vram_used_mb"),
                "vram_total_mb": g.get("vram_total_mb"),
                "util": g.get("util"),
            })
        return out
    except Exception:
        return None


def status() -> Dict[str, Any]:
    """Snapshot for the UI/diagnostics."""
    with _lock:
        return {
            "paused": _paused,
            "budget_mb": _budget_mb,
            "effective_budget_mb": effective_budget_mb(),
            "free_mb": _system_free_mb(),
            "in_use_mb": _in_use_mb,
            "gpu": _gpu_snapshot(),
            "lanes": {n: {"active": l["active"],
                          "paused": not l["paused"].is_set()}
                      for n, l in _lanes.items()},
        }


@contextmanager
def acquire(lane: str = "default",
            mem_mb: int = 0,
            timeout: Optional[float] = None) -> Iterator[bool]:
    """Acquire a lane slot + optional memory budget.

    Yields True when acquired, False on timeout/budget exhaustion.
    Blocks up to ``timeout`` seconds (None = wait indefinitely for the
    semaphore, but memory budget failure returns immediately).
    """
    global _in_use_mb
    l = _lane(lane)
    # wait out global/lane pauses BEFORE taking a slot
    deadline = None if timeout is None else time.monotonic() + timeout
    while is_paused(lane):
        if deadline is not None and time.monotonic() >= deadline:
            if mem_mb > 0:
                with _lock:
                    _in_use_mb = max(0, _in_use_mb - mem_mb)
            yield False
            return
        time.sleep(0.1)
    # memory budget check — fail fast, never block on RAM
    if mem_mb > 0:
        with _lock:
            if _in_use_mb + mem_mb > effective_budget_mb():
                yield False
                return
            _in_use_mb += mem_mb
    remaining = None if deadline is None else max(
        0.0, deadline - time.monotonic())
    got = l["sem"].acquire(timeout=remaining)
    if not got:
        if mem_mb > 0:
            with _lock:
                _in_use_mb = max(0, _in_use_mb - mem_mb)
        yield False
        return
    try:
        with _lock:
            l["active"] += 1
        yield True
    finally:
        with _lock:
            l["active"] = max(0, l["active"] - 1)
        l["sem"].release()
        if mem_mb > 0:
            with _lock:
                _in_use_mb = max(0, _in_use_mb - mem_mb)


def lane_stats(lane: str) -> Dict[str, Any]:
    l = _lane(lane)
    return {"name": lane, "active": l["active"],
            "paused": not l["paused"].is_set()}
