"""knowledge/pipeline.py — bounded, coalesced ingestion pipeline.

Fixes the real bottleneck: import_file() used to call rebuild_index()
synchronously per file → N imports = N full-corpus TF-IDF rebuilds.
Now: imports mark the index dirty; a single debounced rebuild runs at
BACKGROUND priority via inferencesched, coalescing bursts into one pass.

Also provides: ingest metrics, cancellation of pending rebuilds,
resume-after-restart (dirty flag persisted), and duplicate detection.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_STATE = _BASE / "ingest_state.json"
_lock = threading.Lock()
_dirty = False
_rebuild_scheduled = False
_metrics = {"imports": 0, "rebuilds": 0, "rebuild_ms_total": 0,
            "duplicates_skipped": 0, "cancellations": 0,
            "failed_docs": []}


def _load_state() -> Dict[str, Any]:
    try:
        if _STATE.exists():
            return json.loads(_STATE.read_text("utf-8"))
    except Exception:
        pass
    return {}


def _save_state() -> None:
    _STATE.parent.mkdir(parents=True, exist_ok=True)
    _STATE.write_text(json.dumps(
        {"dirty": _dirty, "ts": time.time()}), "utf-8")


def mark_dirty() -> None:
    """Called by index.import_file/remove_document instead of a
    synchronous rebuild_index()."""
    global _dirty, _rebuild_scheduled
    with _lock:
        _dirty = True
        _save_state()
        if not _rebuild_scheduled:
            _rebuild_scheduled = True
            _schedule_rebuild()


def _schedule_rebuild() -> None:
    """Debounce: wait briefly so import bursts coalesce, then rebuild
    at background priority."""
    def _run():
        global _dirty, _rebuild_scheduled
        time.sleep(1.5)          # coalesce window
        with _lock:
            if not _dirty:
                _rebuild_scheduled = False
                return
            _dirty = False
        try:
            from core import inferencesched as sched
            job = sched.submit(_do_rebuild, mode="background",
                               deadline_s=600)
            sched.wait(job, timeout=600)
        except Exception:
            _do_rebuild()         # fallback: inline if scheduler absent
        finally:
            with _lock:
                _rebuild_scheduled = False
                _save_state()

    threading.Thread(target=_run, daemon=True,
                     name="kb-rebuild").start()


def _do_rebuild() -> None:
    global _metrics
    from knowledge import index as idx
    t0 = time.time()
    try:
        idx.rebuild_index()
        with _lock:
            _metrics["rebuilds"] += 1
            _metrics["rebuild_ms_total"] += (time.time() - t0) * 1000
    except Exception as e:
        with _lock:
            _metrics["failed_docs"].append(
                {"ts": time.time(), "error": str(e)[:200]})
            _metrics["failed_docs"] = _metrics["failed_docs"][-50:]
        raise


def flush_now() -> bool:
    """Force pending rebuild synchronously (e.g. before search-heavy ops)."""
    global _dirty
    with _lock:
        if not _dirty:
            return False
        _dirty = False
    _do_rebuild()
    return True


def cancel_pending() -> bool:
    """Cancel a scheduled-but-not-started rebuild."""
    global _dirty, _rebuild_scheduled
    with _lock:
        if _rebuild_scheduled and _dirty:
            _dirty = False
            _rebuild_scheduled = False
            _save_state()
            _metrics["cancellations"] += 1
            return True
    return False


def is_dirty() -> bool:
    return _dirty or bool(_load_state().get("dirty"))


def on_import(doc_id: str, duplicate: bool = False) -> None:
    with _lock:
        _metrics["imports"] += 0 if duplicate else 1
        if duplicate:
            _metrics["duplicates_skipped"] += 1


def stats() -> Dict[str, Any]:
    with _lock:
        s = dict(_metrics)
    s["dirty"] = is_dirty()
    s["avg_rebuild_ms"] = (s["rebuild_ms_total"] / s["rebuilds"]
                           if s["rebuilds"] else 0.0)
    return s
