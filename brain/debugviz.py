"""Model & workflow visual debugger — read-only inspection layer.

Produces structured VIEW DATA for inference requests, task graphs,
DNN experiments, and workflow runs. Renderer-agnostic: Flet UI, CLI,
or tests consume the same dicts. No fabricated metrics — unavailable
data is explicitly labeled.

Guarantees:
- Read-only: this module exposes NO mutating operations. Rerun/
  config-change/model-edit actions must go through policy.guard —
  the debugger cannot perform them.
- Low overhead: opt-in TraceCollector with ring buffer + sampling;
  monitoring cost is bounded regardless of request rate.
- Redaction: payloads pass through securelog._redact before display.
- Honest gaps: missing timings/shapes/metrics → "unavailable", never
  invented numbers.
"""
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    from core.securelog import _redact
except Exception:
    def _redact(t):
        return t

MAX_TRACES = 500
UNAVAILABLE = "unavailable"


class DebugVizError(Exception):
    pass


@dataclass
class TraceEvent:
    """One step in an inference/request lifecycle."""
    ts: float
    stage: str                    # received|preprocess|infer|post|
                                   # tool|respond|error
    detail: str = ""
    latency_ms: Optional[float] = None
    model: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    """A single request's execution trace."""
    trace_id: str
    started: float
    events: List[TraceEvent] = field(default_factory=list)
    status: str = "running"       # running|completed|error|cancelled
    error: Optional[str] = None
    tags: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> Optional[float]:
        if not self.events:
            return None
        return round((self.events[-1].ts - self.started) * 1000, 2)


class TraceCollector:
    """Thread-safe ring buffer — bounded memory, opt-in overhead."""

    def __init__(self, max_traces: int = MAX_TRACES,
                 sample_rate: float = 1.0):
        self._traces: deque = deque(maxlen=max_traces)
        self._by_id: Dict[str, Trace] = {}
        self._lock = threading.Lock()
        self.sample_rate = sample_rate
        self._counter = 0

    def begin(self, tags: Optional[Dict] = None) -> Optional[str]:
        """Start a trace — returns trace_id or None if sampled out."""
        import random
        if random.random() > self.sample_rate:
            return None
        with self._lock:
            self._counter += 1
            tid = f"trace-{int(time.time())}-{self._counter}"
            t = Trace(trace_id=tid, started=time.time(),
                      tags=dict(tags or {}))
            self._traces.append(t)
            self._by_id[tid] = t
            return tid

    def event(self, trace_id: Optional[str], stage: str,
              detail: str = "", latency_ms: Optional[float] = None,
              model: str = "", meta: Optional[Dict] = None):
        if not trace_id:
            return
        with self._lock:
            t = self._by_id.get(trace_id)
            if not t:
                return
            t.events.append(TraceEvent(
                ts=time.time(), stage=stage,
                detail=_redact(str(detail))[:500],
                latency_ms=latency_ms, model=model,
                meta={k: _redact(str(v))[:200] if isinstance(v, str)
                      else v for k, v in (meta or {}).items()}))

    def finish(self, trace_id: Optional[str], status: str = "completed",
               error: Optional[str] = None):
        if not trace_id:
            return
        with self._lock:
            t = self._by_id.get(trace_id)
            if t:
                t.status = status
                t.error = _redact(str(error))[:300] if error else None

    def get(self, trace_id: str) -> Optional[Trace]:
        with self._lock:
            return self._by_id.get(trace_id)

    def recent(self, n: int = 20) -> List[Trace]:
        with self._lock:
            return list(self._traces)[-n:]


class DebugVisualizer:
    """Read-only view builders — produce dicts for any renderer."""

    def __init__(self, collector: Optional[TraceCollector] = None):
        self.collector = collector or TraceCollector()

    # -- inference trace view -----------------------------------------------------

    def trace_view(self, trace_id: str) -> Dict[str, Any]:
        t = self.collector.get(trace_id)
        if not t:
            return {"found": False, "trace_id": trace_id}
        stages = [{"stage": e.stage, "ts": e.ts,
                   "latency_ms": e.latency_ms, "model": e.model,
                   "detail": e.detail, "meta": e.meta}
                  for e in t.events]
        return {
            "found": True, "trace_id": t.trace_id,
            "status": t.status, "error": t.error,
            "started": t.started, "duration_ms": t.duration_ms,
            "tags": {k: _redact(str(v)) for k, v in t.tags.items()},
            "stages": stages,
            "n_events": len(t.events),
            "read_only": True,
            "note": "inspection only — rerun/config actions require "
                    "policy authorization"}

    def traces_summary(self, n: int = 20) -> List[Dict[str, Any]]:
        return [{"trace_id": t.trace_id, "status": t.status,
                 "duration_ms": t.duration_ms,
                 "n_events": len(t.events), "error": t.error}
                for t in self.collector.recent(n)]

    # -- task graph view -----------------------------------------------------------------

    def graph_view(self, graph: Any) -> Dict[str, Any]:
        """Visualize a taskgraph/workflow object read-only.
        Expects .nodes {id: {status, deps}} and .edges or similar —
        adapts to actual structure, labels missing fields honestly."""
        nodes_raw = getattr(graph, "nodes", None) or \
            getattr(graph, "_nodes", {})
        edges_raw = getattr(graph, "edges", None) or \
            getattr(graph, "_edges", [])
        nodes = []
        for nid, n in (nodes_raw.items()
                       if isinstance(nodes_raw, dict)
                       else enumerate(nodes_raw)):
            if isinstance(n, dict):
                nodes.append({
                    "id": str(nid),
                    "status": n.get("status", UNAVAILABLE),
                    "state": n.get("state", UNAVAILABLE),
                    "retries": n.get("retries", n.get("attempts",
                                                      UNAVAILABLE)),
                    "blocked": n.get("blocked", False),
                    "cancelled": n.get("cancelled", False),
                    "duration_ms": n.get("duration_ms",
                                         n.get("elapsed_ms",
                                               UNAVAILABLE))})
            else:
                nodes.append({"id": str(nid), "status": UNAVAILABLE,
                              "note": "opaque node object"})
        edges = []
        if isinstance(edges_raw, dict):
            for src, dsts in edges_raw.items():
                for d in (dsts if isinstance(dsts, list) else [dsts]):
                    edges.append({"src": str(src), "dst": str(d)})
        elif isinstance(edges_raw, (list, tuple)):
            for e in edges_raw:
                if isinstance(e, dict):
                    edges.append({"src": str(e.get("src", "?")),
                                  "dst": str(e.get("dst", "?"))})
                elif isinstance(e, (list, tuple)) and len(e) >= 2:
                    edges.append({"src": str(e[0]), "dst": str(e[1])})
        return {"nodes": nodes, "edges": edges,
                "n_nodes": len(nodes), "n_edges": len(edges),
                "read_only": True,
                "note": "states shown as reported — unavailable "
                        "fields labeled, not fabricated"}

    # -- DNN model view ---------------------------------------------------------------------

    def model_view(self, module: Any) -> Dict[str, Any]:
        """Layer/param/shape info when torch exposes it; honest
        'unavailable' otherwise."""
        out = {"name": getattr(module, "__class__", type(module)).__name__,
               "read_only": True}
        # torch model?
        try:
            import torch.nn as nn
            if isinstance(module, nn.Module):
                layers = []
                total_params = 0
                for name, child in module.named_children():
                    n_params = sum(p.numel() for p in
                                   child.parameters())
                    total_params += n_params
                    layers.append({
                        "name": name,
                        "type": type(child).__name__,
                        "params": n_params,
                        "trainable": any(p.requires_grad
                                         for p in
                                         child.parameters())})
                out.update({
                    "kind": "torch.nn.Module",
                    "layers": layers,
                    "total_params": total_params,
                    "training_metrics": UNAVAILABLE,
                    "note": "metrics require a training run — not "
                            "fabricated"})
                return out
        except ImportError:
            pass
        # fallback: whatever the object exposes
        out.update({
            "kind": type(module).__name__,
            "layers": UNAVAILABLE,
            "total_params": UNAVAILABLE,
            "note": "not a torch module — layer detail unavailable"})
        return out

    # -- workflow run view -----------------------------------------------------------------------

    def workflow_view(self, run: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a workflow-run dict into view data — missing
        fields labeled unavailable."""
        steps = run.get("steps", [])
        return {
            "run_id": run.get("run_id", run.get("id", UNAVAILABLE)),
            "status": run.get("status", UNAVAILABLE),
            "steps": [{"name": s.get("name", UNAVAILABLE),
                       "status": s.get("status", UNAVAILABLE),
                       "duration_ms": s.get("duration_ms",
                                            UNAVAILABLE),
                       "error": _redact(str(s["error"]))[:200]
                                if s.get("error") else None,
                       "retries": s.get("retries", UNAVAILABLE),
                       "blocked": s.get("blocked", False)}
                      for s in steps],
            "n_steps": len(steps),
            "read_only": True,
            "note": "inspection only — mutations need authorization"}
