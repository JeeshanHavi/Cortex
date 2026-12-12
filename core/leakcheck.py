"""core/leakcheck.py — memory-leak & resource-lifetime analyzer.

Two parts:

1. ``ResourceTracker`` — a small registry for long-lived things
   (model handles, GPU contexts, files, subprocesses, threads,
   subscriptions, caches). Each acquisition can carry a release
   callable, and shutdown drains them in LIFO order with failures
   isolated per resource.

2. ``SessionProfiler`` — runs a workload repeatedly, samples
   process RSS (plus tracemalloc when wanted), forces gc between
   rounds, and classifies the memory trajectory:

     stable   — flat after warmup, no leak evidence
     plateau  — grew early then flattened, which is normal
                allocator/runtime caching rather than a defect
     growing  — still climbing after warmup and gc, so it's a leak
                suspect worth reproducing — still not proof on its
                own

Nothing here claims a leak just because memory stays allocated —
allocator caches, Python object pools, and driver-level VRAM
caches all legitimately hold on to memory.
"""
from __future__ import annotations

import gc
import os
import threading
import time
import tracemalloc
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import psutil
except Exception:
    psutil = None


class LeakError(Exception):
    pass


RESOURCE_KINDS = ("model", "gpu", "file", "subprocess", "thread",
                  "subscription", "cache", "connection", "other")


# ------------------------------------------------------- resource tracker

@dataclass
class TrackedResource:
    id: str
    kind: str
    name: str
    acquired_at: float
    release_fn: Optional[Callable[[], Any]]
    released: bool = False
    release_error: Optional[str] = None


class ResourceTracker:
    """Registry of live resources with ordered shutdown.

    Usage::

        with tracker.acquire("model", "llama3.2", release_fn=unload):
            ...
        tracker.shutdown()          # drains everything, LIFO
    """

    def __init__(self):
        self._resources: Dict[str, TrackedResource] = {}
        self._lock = threading.Lock()
        self._shutdown_done = False

    def acquire(self, kind: str, name: str,
                release_fn: Optional[Callable] = None
                ) -> TrackedResource:
        if kind not in RESOURCE_KINDS:
            kind = "other"
        r = TrackedResource(
            id=uuid.uuid4().hex[:10], kind=kind, name=name,
            acquired_at=time.time(), release_fn=release_fn)
        with self._lock:
            if self._shutdown_done:
                # releasing immediately is safer than tracking a
                # resource that will never be drained
                if release_fn:
                    try:
                        release_fn()
                    except Exception:
                        pass
                r.released = True
                r.release_error = "acquired after shutdown"
                return r
            self._resources[r.id] = r
        return r

    @contextmanager
    def tracked(self, kind: str, name: str,
                release_fn: Optional[Callable] = None):
        """Context manager — releases on exit even on exception."""
        r = self.acquire(kind, name, release_fn)
        try:
            yield r
        finally:
            self.release(r.id)

    def release(self, rid: str) -> bool:
        with self._lock:
            r = self._resources.get(rid)
        if r is None or r.released:
            return False
        if r.release_fn is not None:
            try:
                r.release_fn()
            except Exception as e:
                r.release_error = f"{type(e).__name__}: {e}"
        r.released = True
        return True

    def outstanding(self) -> List[TrackedResource]:
        with self._lock:
            return [r for r in self._resources.values()
                    if not r.released]

    def counts(self) -> Dict[str, int]:
        out = {k: 0 for k in RESOURCE_KINDS}
        for r in self.outstanding():
            out[r.kind] += 1
        return out

    def shutdown(self) -> Dict[str, Any]:
        """LIFO drain — later acquisitions released first (correct
        dependency order). Per-resource failures isolated & reported,
        never abort the sequence."""
        with self._lock:
            self._shutdown_done = True
            items = sorted(self._resources.values(),
                           key=lambda r: r.acquired_at,
                           reverse=True)
        released, failed = 0, []
        for r in items:
            if r.released:
                continue
            try:
                ok = self.release(r.id)
                if ok:
                    released += 1
                if r.release_error:
                    failed.append({"id": r.id, "kind": r.kind,
                                   "name": r.name,
                                   "error": r.release_error})
            except Exception as e:
                failed.append({"id": r.id, "kind": r.kind,
                               "name": r.name,
                               "error": str(e)})
        return {"released": released, "failed": failed,
                "outstanding_after": len(self.outstanding())}


# --------------------------------------------------------- memory measure

def rss_mb() -> Optional[float]:
    """Current process RSS in MB — None if psutil unavailable."""
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / 1048576
    except Exception:
        return None


def tracemalloc_top(n: int = 5) -> List[Tuple[str, int]]:
    """Top tracemalloc allocations — (trace, size)."""
    if not tracemalloc.is_tracing():
        return []
    snap = tracemalloc.take_snapshot()
    return [(str(st.traceback), st.size)
            for st in snap.statistics("lineno")[:n]]


# --------------------------------------------------------- session profile

@dataclass
class CycleSample:
    cycle: int
    rss_mb: Optional[float]
    python_alloc_mb: Optional[float]


class SessionProfiler:
    """Run a workload repeatedly; classify memory trajectory.

    ``measure`` returns (rss_mb, py_alloc_mb) — injectable for tests.
    ``gc_between`` forces collection before post-cycle sampling so
    cyclic garbage doesn't masquerade as a leak.
    """

    def __init__(self, warmup: int = 2):
        self.warmup = warmup
        self.samples: List[CycleSample] = []

    def measure_default(self) -> Tuple[Optional[float],
                                       Optional[float]]:
        py = None
        if tracemalloc.is_tracing():
            cur, _peak = tracemalloc.get_traced_memory()
            py = cur / 1048576
        return rss_mb(), py

    def run(self, workload: Callable[[int], Any], cycles: int,
            measure: Optional[Callable] = None,
            gc_between: bool = True) -> List[CycleSample]:
        measure = measure or self.measure_default
        self.samples = []
        for i in range(cycles):
            workload(i)
            if gc_between:
                gc.collect()
            rss, py = measure()
            self.samples.append(CycleSample(i, rss, py))
        return self.samples

    def analyze(self) -> Dict[str, Any]:
        """Classify trajectory — plateau vs growing vs stable.

        Method: compare mean RSS of first-half vs second-half of
        POST-WARMUP samples, plus check whether the last quarter is
        still strictly increasing. Allocator caches plateau; leaks
        keep climbing.
        """
        vals = [s.rss_mb for s in self.samples
                if s.rss_mb is not None]
        if len(vals) < 4:
            return {"verdict": "insufficient_data",
                    "n_samples": len(vals)}
        post = vals[self.warmup:] if len(vals) > self.warmup \
            else vals
        if len(post) < 3:
            return {"verdict": "insufficient_data",
                    "n_samples": len(vals)}
        half = len(post) // 2
        first, second = post[:half], post[half:]
        mean_first = sum(first) / len(first)
        mean_second = sum(second) / len(second)
        growth = mean_second - mean_first
        # last-quarter slope: still climbing?
        tail = post[-max(2, len(post) // 4):]
        still_climbing = all(b >= a for a, b in
                             zip(tail, tail[1:])) and \
            tail[-1] > tail[0]
        total_growth = post[-1] - post[0]

        if growth < 1.0 and not still_climbing:
            verdict = "stable"
        elif still_climbing and growth > 2.0:
            verdict = "growing"      # leak SUSPECT
        else:
            verdict = "plateau"     # early growth then flat = cache
        return {
            "verdict": verdict,
            "n_samples": len(vals),
            "post_warmup_mean_first_mb": round(mean_first, 1),
            "post_warmup_mean_second_mb": round(mean_second, 1),
            "growth_mb": round(growth, 2),
            "total_growth_mb": round(total_growth, 2),
            "still_climbing": still_climbing,
            "note": "growing = SUSPECT not proof — allocator/driver "
                    "caches also retain memory; reproduce with the "
                    "workload + tracemalloc before claiming a leak"}


# --------------------------------------------------------- leak report

@dataclass
class LeakSuspect:
    component: str
    resource_kind: str
    evidence: str
    reproduction: str
    confidence: str          # suspect|likely|confirmed


def diagnose(tracker: Optional[ResourceTracker] = None,
             profiler: Optional[SessionProfiler] = None,
             extra: Optional[List[LeakSuspect]] = None
             ) -> Dict[str, Any]:
    """Diagnostic report — likely leaks WITH evidence and the test
    needed to reproduce. Never asserts 'leak' without trajectory
    evidence."""
    suspects: List[LeakSuspect] = list(extra or [])
    outstanding = tracker.outstanding() if tracker else []
    if outstanding:
        by_kind: Dict[str, int] = {}
        for r in outstanding:
            by_kind[r.kind] = by_kind.get(r.kind, 0) + 1
        suspects.append(LeakSuspect(
            component="resource_tracker",
            resource_kind=",".join(sorted(by_kind)),
            evidence=f"{len(outstanding)} unreleased resources: "
                     f"{by_kind}",
            reproduction="shutdown() then check outstanding() — "
                         "any remainder is a real leak candidate",
            confidence="likely"))
    if profiler is not None:
        a = profiler.analyze()
        if a.get("verdict") == "growing":
            suspects.append(LeakSuspect(
                component="session_workload",
                resource_kind="memory",
                evidence=f"RSS grew {a['growth_mb']}MB post-warmup "
                         f"and still climbing across "
                         f"{a['n_samples']} cycles",
                reproduction="rerun profiler with tracemalloc "
                             "tracing; diff top allocations",
                confidence="suspect"))
        # plateau/stable are NOT suspects — they go in the report's
        # trajectory field only; allocator caching is not a defect
    return {"suspects": [s.__dict__ for s in suspects],
            "n_suspects": len(suspects),
            "outstanding_resources": len(outstanding),
            "trajectory": profiler.analyze() if profiler else None,
            "note": "suspects require reproduction — memory retained "
                    "by allocators/caches is not a leak"}
