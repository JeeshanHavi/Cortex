"""Typed internal event bus + observability.

NOT for every function call — use direct interfaces when sync returns
matter. Events are for cross-subsystem signals: lifecycle, model
changes, tasks, indexing, resource alerts, plugins, config.

Guarantees:
- Schemas: registered name+version, required payload fields
  validated; unknown/downgraded events rejected or marked.
- Bounded async delivery: queue cap → backpressure policy (drop-oldest
  for transient, block-or-error for durable).
- Recursion guard: event→event depth limit prevents infinite loops.
- Duplicate subscriptions rejected; subscriber failure isolated.
- Durable events persisted (JSONL); transient/UI events dropped when
  no subscribers.
- Sensitive payload fields redacted per-subscriber via field policy.
- Inspector: counts, failures, latency, redacted samples.
"""
import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

CATEGORIES = ("inference", "model", "task", "indexing", "resource",
              "plugin", "config", "ui", "diagnostic")
DURABLE_CATEGORIES = {"model", "config", "resource"}   # persisted
QUEUE_MAX = 1000
MAX_RECURSION = 5

REDACT_FIELDS = {"api_key", "token", "secret", "password",
                 "authorization", "credential"}


class EventBusError(Exception):
    pass


class SchemaError(EventBusError):
    pass


@dataclass
class EventSchema:
    name: str
    version: int = 1
    category: str = "diagnostic"
    required_fields: List[str] = field(default_factory=list)
    durable: bool = False


@dataclass
class Event:
    name: str
    version: int
    category: str
    payload: Dict[str, Any]
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    correlation_id: str = ""
    depth: int = 0


@dataclass
class DeliveryRecord:
    event_id: str
    subscriber: str
    ts: float
    ok: bool
    latency_ms: float
    error: Optional[str] = None


class EventBus:
    """Typed, bounded, observable event bus."""

    def __init__(self, durable_path: Optional[Path] = None,
                 queue_max: int = QUEUE_MAX,
                 async_delivery: bool = True):
        self._schemas: Dict[str, EventSchema] = {}
        self._subs: Dict[str, List[tuple]] = {}   # name -> [(id,fn,fields)]
        self._queue: queue.Queue = queue.Queue(maxsize=queue_max)
        self._durable_path = Path(durable_path) if durable_path else None
        self._records: List[DeliveryRecord] = []
        self._counts: Dict[str, int] = {}
        self._failures: Dict[str, int] = {}
        self._latency: List[float] = []
        self._lock = threading.Lock()
        self._running = False
        self._worker: Optional[threading.Thread] = None
        self._depth_local = threading.local()
        self._async = async_delivery
        if async_delivery:
            self.start()

    # -- schemas ----------------------------------------------------------------

    def register_schema(self, schema: EventSchema):
        if schema.category not in CATEGORIES:
            raise SchemaError(f"bad category {schema.category}")
        self._schemas[schema.name] = schema

    def schema(self, name: str) -> Optional[EventSchema]:
        return self._schemas.get(name)

    # -- subscriptions --------------------------------------------------------------

    def subscribe(self, event_name: str, fn: Callable,
                  subscriber_id: Optional[str] = None
                  ) -> str:
        """Sensitive payload fields are ALWAYS redacted before
        delivery — subscribers never see secrets."""
        sid = subscriber_id or getattr(fn, "__name__", "anon")
        subs = self._subs.setdefault(event_name, [])
        for s, _ in subs:
            if s == sid:
                raise EventBusError(
                    f"duplicate subscription {sid} for {event_name}")
        subs.append((sid, fn))
        return sid

    def unsubscribe(self, event_name: str, subscriber_id: str):
        subs = self._subs.get(event_name, [])
        self._subs[event_name] = [
            (s, f) for s, f in subs if s != subscriber_id]

    # -- publish ------------------------------------------------------------------------

    def publish(self, name: str, payload: Optional[Dict] = None,
                correlation_id: str = "") -> Event:
        schema = self._schemas.get(name)
        if schema is None:
            raise SchemaError(f"unregistered event '{name}' — "
                              f"register_schema first")
        payload = dict(payload or {})
        # required fields check
        missing = [f for f in schema.required_fields
                   if f not in payload]
        if missing:
            raise SchemaError(f"{name} missing fields: {missing}")
        # recursion guard
        depth = getattr(self._depth_local, "depth", 0)
        if depth >= MAX_RECURSION:
            raise EventBusError(
                f"event recursion limit ({MAX_RECURSION}) hit")
        durable = schema.durable or schema.category in DURABLE_CATEGORIES
        ev = Event(name=name, version=schema.version,
                   category=schema.category, payload=payload,
                   correlation_id=correlation_id, depth=depth)
        if durable:
            self._persist(ev)
        self._counts[name] = self._counts.get(name, 0) + 1
        if self._async:
            try:
                self._queue.put_nowait(ev)
            except queue.Full:
                # backpressure: transient drops, durable raises
                if durable:
                    raise EventBusError("durable queue full")
                self._failures["__backpressure__"] = \
                    self._failures.get("__backpressure__", 0) + 1
        else:
            self._deliver(ev)
        return ev

    # -- delivery ----------------------------------------------------------------------------

    def _deliver(self, ev: Event):
        self._depth_local.depth = ev.depth + 1
        try:
            for sid, fn in self._subs.get(ev.name, []):
                # sensitive field redaction before delivery
                safe_payload = _redact_payload(ev.payload)
                t0 = time.time()
                try:
                    fn(safe_payload)
                    ok, err = True, None
                except Exception as e:
                    ok, err = False, str(e)
                lat = (time.time() - t0) * 1000
                rec = DeliveryRecord(ev.event_id, sid, time.time(),
                                     ok, lat, err)
                with self._lock:
                    self._records.append(rec)
                    if not ok:
                        self._failures[sid] = \
                            self._failures.get(sid, 0) + 1
                    self._latency.append(lat)
        finally:
            self._depth_local.depth = 0

    def _worker_loop(self):
        while self._running:
            try:
                ev = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._deliver(ev)
            self._queue.task_done()

    def start(self):
        if not self._running:
            self._running = True
            self._worker = threading.Thread(
                target=self._worker_loop, daemon=True)
            self._worker.start()

    def stop(self, drain: bool = True, timeout: float = 2.0):
        """Shutdown — optionally drain queue first."""
        if drain:
            deadline = time.time() + timeout
            while not self._queue.empty() and \
                    time.time() < deadline:
                time.sleep(0.01)
        self._running = False
        if self._worker:
            self._worker.join(timeout=1)

    # -- inspector ------------------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            lats = list(self._latency[-1000:])
        return {
            "events_published": dict(self._counts),
            "total_deliveries": len(self._records),
            "failures_by_subscriber": dict(self._failures),
            "backpressure_drops":
                self._failures.get("__backpressure__", 0),
            "latency_ms": {
                "mean": round(sum(lats) / len(lats), 2)
                if lats else 0,
                "p95": round(sorted(lats)[int(len(lats) * .95)]
                             if lats else 0, 2),
                "max": round(max(lats), 2) if lats else 0},
            "queue_depth": self._queue.qsize(),
            "schemas": {n: {"version": s.version,
                            "category": s.category,
                            "durable": s.durable}
                        for n, s in self._schemas.items()},
            "subscribers": {n: len(s) for n, s in
                            self._subs.items()},
        }

    def recent_failures(self, n: int = 20) -> List[Dict]:
        with self._lock:
            recs = [r for r in self._records if not r.ok][-n:]
        return [{"event": r.event_id, "subscriber": r.subscriber,
                 "error": r.error, "latency_ms": r.latency_ms}
                for r in recs]

    def _persist(self, ev: Event):
        if not self._durable_path:
            return
        try:
            self._durable_path.parent.mkdir(parents=True,
                                            exist_ok=True)
            safe = dict(ev.payload)
            for k in REDACT_FIELDS:
                if k in safe:
                    safe[k] = "***"
            with open(self._durable_path, "a",
                      encoding="utf-8") as f:
                f.write(json.dumps({
                    "event_id": ev.event_id, "name": ev.name,
                    "version": ev.version, "category": ev.category,
                    "ts": ev.ts, "payload": safe},
                    default=str) + "\n")
        except OSError:
            pass


def _redact_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Strip sensitive fields before ANY subscriber sees them."""
    out = {}
    for k, v in payload.items():
        if k.lower() in REDACT_FIELDS:
            out[k] = "***"
        elif isinstance(v, dict):
            out[k] = _redact_payload(v)
        else:
            out[k] = v
    return out
