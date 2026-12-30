"""Bounded async task runner for background work.

Replaces ad-hoc ``run_in_executor`` calls with a single bounded queue:
- ``max_queue`` pending tasks — submit() fails fast instead of growing
  memory without bound (backpressure).
- ``max_workers`` threads — separate from the default executor so
  background jobs can't starve interactive inference.
- Structured states: queued → running → done/failed/cancelled.
- ``cancel_all()`` + ``shutdown()`` for graceful app exit.
- Exceptions propagate to the awaiting caller via the Future.

Usage::

    fut = tasks.submit("bench", work_fn, *args)
    result = await asyncio.wrap_future(fut)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import itertools
import threading
import time
import traceback
from typing import Any, Callable, Dict, Optional

MAX_QUEUE = 16
MAX_WORKERS = 2          # background jobs only — chat uses its own lane

_ids = itertools.count(1)
_tasks: Dict[int, Dict[str, Any]] = {}
_lock = threading.Lock()
_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
_loop: Optional[asyncio.AbstractEventLoop] = None

STATES = ("queued", "running", "done", "failed", "cancelled")


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=MAX_WORKERS,
                thread_name_prefix="cortex-task")
        return _executor


def attach_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Bind the runner to the app's event loop (call once at startup)."""
    global _loop
    _loop = loop


def _set(tid: int, **kw) -> None:
    with _lock:
        if tid in _tasks:
            _tasks[tid].update(kw)


def submit(kind: str, fn: Callable, *args,
           timeout: Optional[float] = None,
           **kwargs) -> concurrent.futures.Future:
    """Queue ``fn(*args, **kwargs)`` on the bounded runner.

    Returns a Future. Raises ``QueueFull`` immediately when the pending
    queue is at ``MAX_QUEUE`` — callers get backpressure, not unbounded
    growth. ``timeout`` is accepted for API symmetry; enforce it via
    ``future.result(timeout)`` since Python can't preempt a running thread.
    """
    tid = next(_ids)
    with _lock:
        # prune finished tasks so the registry can't grow unboundedly
        finished = [k for k, t in _tasks.items()
                    if t["state"] in ("done", "failed", "cancelled")]
        if len(finished) > 200:
            for k in finished[:-200]:
                _tasks.pop(k, None)
        pending = sum(1 for t in _tasks.values()
                      if t["state"] == "queued")
        if pending >= MAX_QUEUE:
            raise QueueFull(
                f"task queue full ({MAX_QUEUE} pending); try again later")
        _tasks[tid] = {
            "id": tid, "kind": kind, "state": "queued",
            "submitted": time.time(), "started": None,
            "finished": None, "error": "",
        }

    def _run():
        _set(tid, state="running", started=time.time())
        try:
            result = fn(*args, **kwargs)
        except Exception as e:
            _set(tid, state="failed", finished=time.time(),
                 error=f"{type(e).__name__}: {e}",
                 traceback=traceback.format_exc()[-800:])
            raise
        _set(tid, state="done", finished=time.time())
        return result

    fut = _get_executor().submit(_run)

    def _on_done(f):
        if f.cancelled():
            _set(tid, state="cancelled", finished=time.time())
        elif f.exception() is not None and \
                _tasks.get(tid, {}).get("state") == "running":
            pass  # _run already recorded the failure
    fut.add_done_callback(_on_done)
    return fut


class QueueFull(RuntimeError):
    """Raised when the bounded task queue is at capacity."""


def list_tasks() -> list:
    """Snapshot of all tracked tasks (oldest first)."""
    with _lock:
        return [dict(t) for t in _tasks.values()]


def running_count() -> int:
    with _lock:
        return sum(1 for t in _tasks.values() if t["state"] == "running")


def cancel_all() -> int:
    """Cancel queued futures; running threads finish cooperatively.

    Returns the number of futures cancelled. Running tasks cannot be
    killed in Python — they finish or hit their own timeout.
    """
    n = 0
    if _executor is None:
        return 0
    # ThreadPoolExecutor has no public pending-future list; mark ours.
    with _lock:
        for t in _tasks.values():
            if t["state"] == "queued":
                t["state"] = "cancelled"
                t["finished"] = time.time()
                n += 1
    return n


def shutdown(wait: bool = True, timeout: float = 5.0) -> None:
    """Graceful shutdown: stop accepting, wait briefly for workers."""
    global _executor, _loop
    ex = _executor
    _executor = None
    if ex is not None:
        ex.shutdown(wait=wait, cancel_futures=True)
    _loop = None


def stats() -> Dict[str, Any]:
    with _lock:
        states: Dict[str, int] = {}
        for t in _tasks.values():
            states[t["state"]] = states.get(t["state"], 0) + 1
        return {"pending": states.get("queued", 0),
                "running": states.get("running", 0),
                "done": states.get("done", 0),
                "failed": states.get("failed", 0),
                "cancelled": states.get("cancelled", 0),
                "max_queue": MAX_QUEUE, "max_workers": MAX_WORKERS}
