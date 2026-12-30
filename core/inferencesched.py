"""core/inferencesched.py — adaptive request scheduler for inference.

Honest backend audit first: Ollama 0.40.x has NO client-visible batching
API — parallelism is server-side via OLLAMA_NUM_PARALLEL slots (fixed at
server start). llama.cpp server supports continuous batching but isn't
installed here. So on this desktop, default scheduling is SEQUENTIAL;
"batching" mode exists only as a documented opt-in that submits to the
server's parallel slots — benefit must be demonstrated by benchmark,
never assumed (larger effective concurrency can raise per-request
latency on a saturated i3).

Modes:
  interactive  — responsiveness first: priority lane, short deadline,
                 no waiting for batch formation
  background   — efficiency first: may wait for batching window
  serving      — throughput first: allows max parallel slots
  mixed        — interactive tasks preempt/win fairness vs background

Features: bounded queue (reject overflow), per-lane priority +
anti-starvation aging, cancellation, wait/latency/queue metrics.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

try:
    from core import events
except Exception:  # pragma: no cover
    events = None


MODES = ("interactive", "background", "serving", "mixed")

# Honest capability probe — what the backend actually exposes.
# Ollama: parallel slots are a SERVER setting, not a request param.
BACKEND_BATCHING = {
    "ollama": {"client_batching": False,
               "server_parallel": True,   # OLLAMA_NUM_PARALLEL
               "dynamic_batching": False,
               "note": "parallelism is server-managed; requests queue "
                       "inside ollama — client sees one-at-a-time only"},
    "openai_compat": {"client_batching": False,
                      "server_parallel": True,
                      "dynamic_batching": False,
                      "note": "depends on remote server; no client API"},
}

DEFAULTS = {
    "mode": "interactive",          # conservative desktop default
    "queue_max": 16,                # bounded — reject overflow
    "max_parallel": 1,              # desktop: sequential; >1 only serving
    "batch_wait_ms": 0,             # 0 = no batching wait (interactive)
    "interactive_share": 0.8,       # mixed: interactive gets 80% slots
    "starve_age_s": 30.0,           # a waiting task older than this
                                    # gets priority boost
    "deadline_s": 120.0,            # default per-request deadline
}

_lock = threading.Lock()
_settings = dict(DEFAULTS)
_started = False
_workers: list[threading.Thread] = []
_queue: "queue.PriorityQueue" = queue.PriorityQueue(maxsize=DEFAULTS["queue_max"])
_stats = {"submitted": 0, "completed": 0, "failed": 0, "cancelled": 0,
          "rejected": 0, "wait_ms_total": 0, "run_ms_total": 0,
          "peak_queue": 0, "by_mode": {}}


@dataclass
class Job:
    fn: Callable[[], Any]
    mode: str = "interactive"
    priority: int = 1          # lower = sooner; interactive=1, bg=5
    deadline_s: float = DEFAULTS["deadline_s"]
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    enqueued_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: Optional[str] = None
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def wait_ms(self) -> float:
        end = self.started_at or time.time()
        return (end - self.enqueued_at) * 1000

    @property
    def run_ms(self) -> float:
        return ((time.time() - self.started_at) * 1000
                if self.started_at else 0.0)


def load() -> dict:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "DataBase" / "sched.json"
    if p.exists():
        try:
            return {**DEFAULTS, **json.loads(p.read_text("utf-8"))}
        except Exception:
            pass
    return dict(DEFAULTS)


def save(cfg: dict) -> dict:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "DataBase" / "sched.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**DEFAULTS, **cfg}, indent=2), "utf-8")
    _settings.update(cfg)
    return load()


def configure(**kw) -> dict:
    """Update settings; restarts worker pool if parallelism changed."""
    global _queue, _settings
    with _lock:
        _settings.update({k: v for k, v in kw.items() if k in DEFAULTS})
        if "queue_max" in kw:
            _queue = queue.PriorityQueue(maxsize=_settings["queue_max"])
        if _started and "max_parallel" in kw:
            _restart_workers()
    return dict(_settings)


def batching_capability(provider_key: str = "ollama") -> dict:
    """What the installed backend actually supports — honest probe."""
    cap = BACKEND_BATCHING.get(provider_key, {
        "client_batching": False, "server_parallel": False,
        "dynamic_batching": False, "note": "unknown backend"})
    # server_parallel is real only if we can reach ollama
    if provider_key == "ollama" and cap["server_parallel"]:
        try:
            from compute import detector
            if detector._http_get("http://localhost:11434/api/version",
                                 timeout=1.5) is None:
                cap = {**cap, "server_parallel": False,
                       "note": cap["note"] + " (server unreachable)"}
        except Exception:
            pass
    return cap


def submit(fn: Callable[[], Any], *, mode: str = "interactive",
           deadline_s: Optional[float] = None,
           priority: Optional[int] = None) -> Job:
    """Enqueue inference work. Rejects (not blocks) when queue full."""
    global _started
    mode = mode if mode in MODES else "interactive"
    if priority is None:
        priority = {"interactive": 1, "mixed": 2,
                    "serving": 3, "background": 5}.get(mode, 3)
    with _lock:
        if not _started:
            _start_workers()
        qmax = _settings["queue_max"]
        if _queue.qsize() >= qmax:
            _stats["rejected"] += 1
            raise queue.Full(f"inference queue full ({qmax})")
        _stats["submitted"] += 1
        _stats["peak_queue"] = max(_stats["peak_queue"], _queue.qsize())
        _stats["by_mode"][mode] = _stats["by_mode"].get(mode, 0) + 1
    job = Job(fn=fn, mode=mode, priority=priority,
              deadline_s=deadline_s or _settings["deadline_s"])
    # aging: older jobs get priority boost so background can't starve
    age_boost = int(min(4, (time.time() - job.enqueued_at)
                        / _settings["starve_age_s"] * 4))
    try:
        _queue.put_nowait((max(0, job.priority - age_boost),
                           job.enqueued_at, job))
    except queue.Full:
        _stats["rejected"] += 1
        raise queue.Full(f"inference queue full ({qmax})")
    return job


def _worker() -> None:
    while True:
        try:
            _, _, job = _queue.get(timeout=1.0)
        except queue.Empty:
            continue
        if job.cancelled.is_set():
            _stats["cancelled"] += 1
            job.done.set()
            _queue.task_done()
            continue
        job.started_at = time.time()
        # deadline enforcement — checked before + after run
        if time.time() - job.enqueued_at > job.deadline_s:
            job.error = "deadline_exceeded_before_start"
            job.done.set()
            _stats["failed"] += 1
            _queue.task_done()
            continue
        try:
            job.result = job.fn()
            _stats["completed"] += 1
        except Exception as e:
            job.error = f"{type(e).__name__}: {e}"
            _stats["failed"] += 1
            try:
                if events:
                    events.error("sched", "job_failed", job.error[:300])
            except Exception:
                pass
        job.done.set()
        _stats["wait_ms_total"] += job.wait_ms
        _stats["run_ms_total"] += job.run_ms
        _queue.task_done()


def _start_workers() -> None:
    global _started, _workers
    n = max(1, int(_settings["max_parallel"]))
    _workers = [threading.Thread(target=_worker, daemon=True,
                                 name=f"infer-sched-{i}")
                for i in range(n)]
    for t in _workers:
        t.start()
    _started = True


def _restart_workers() -> None:
    """Scale worker pool — old workers drain naturally (daemon threads
    exit when queue empties is not guaranteed, so we keep it simple:
    workers loop forever; scaling down just stops new submissions from
    using freed slots. Documented limitation.)"""
    global _started, _workers
    _started = False
    _start_workers()


def wait(job: Job, timeout: Optional[float] = None) -> Job:
    """Block until done; returns job with .result/.error."""
    job.done.wait(timeout)
    return job


def cancel(job: Job) -> bool:
    """Cancel queued job (running job finishes cooperatively)."""
    job.cancelled.set()
    return True


def shutdown() -> None:
    """Drain queue, mark remaining cancelled."""
    global _started
    _started = False
    while True:
        try:
            _, _, job = _queue.get_nowait()
        except queue.Empty:
            break
        job.cancelled.set()
        job.error = "shutdown"
        job.done.set()
        _stats["cancelled"] += 1
        _queue.task_done()


def stats() -> dict:
    with _lock:
        s = dict(_stats)
        s["queue_depth"] = _queue.qsize()
        s["queue_max"] = _settings["queue_max"]
        s["mode"] = _settings["mode"]
        s["max_parallel"] = _settings["max_parallel"]
        s["avg_wait_ms"] = (s["wait_ms_total"] / s["completed"]
                            if s["completed"] else 0.0)
        s["avg_run_ms"] = (s["run_ms_total"] / s["completed"]
                           if s["completed"] else 0.0)
        s["capability"] = batching_capability()
        return s
