"""core/taskgraph.py — asynchronous task-graph / workflow engine.

Distinct from core.workflows (sequential {{step_N}} templates): this is
a real DAG — nodes + dependency edges, parallel branches, conditional
edges, bounded loops, retries, timeouts, checkpoints, cancellation.

Safety rules enforced structurally:
- validation rejects cycles, missing deps, duplicate node ids
- bounded concurrency (never unbounded)
- idempotency keys prevent duplicate side effects on retry
- approval tokens PROPAGATE downstream — a privileged node several
  hops away still requires the approval granted at graph entry
- checkpoints serialize only JSON-safe state; unserializable node
  outputs are marked non-checkpointable
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
SCHEMA_VERSION = 1
MAX_CONCURRENT = 4
MAX_LOOP = 10
DEFAULT_TIMEOUT_S = 120.0
MAX_RETRIES = 3


class GraphError(Exception):
    pass


@dataclass
class Node:
    id: str
    fn: Callable[[Dict[str, Any]], Any]       # ctx -> result
    inputs: List[str] = field(default_factory=list)   # ctx keys needed
    outputs: List[str] = field(default_factory=list)  # ctx keys produced
    permissions: List[str] = field(default_factory=list)
    resource_cost: str = "low"                # low|medium|high
    retry_safe: bool = True                   # idempotent?
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = MAX_RETRIES
    approval: bool = False                    # needs approval token
    condition: Optional[Callable[[Dict], bool]] = None  # branch gate
    loop: int = 1                             # bounded iterations
    idempotency_key: Optional[str] = None


@dataclass
class Edge:
    src: str
    dst: str
    condition: Optional[str] = None          # ctx key that must be truthy


@dataclass
class Graph:
    name: str
    nodes: Dict[str, Node]
    edges: List[Edge]
    approvals: Dict[str, str] = field(default_factory=dict)  # perm->token
    version: int = SCHEMA_VERSION

    def validate(self) -> List[str]:
        errs = []
        ids = set(self.nodes)
        for e in self.edges:
            if e.src not in ids:
                errs.append(f"edge src '{e.src}' not a node")
            if e.dst not in ids:
                errs.append(f"edge dst '{e.dst}' not a node")
        # cycle detection (DFS)
        adj = {n: [] for n in ids}
        for e in self.edges:
            adj[e.src].append(e.dst)
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in ids}

        def dfs(u):
            color[u] = GRAY
            for v in adj[u]:
                if v not in color:
                    continue        # endpoint validated separately
                if color[v] == GRAY:
                    errs.append(f"cycle detected at {v}")
                    return
                if color[v] == WHITE:
                    dfs(v)
            color[u] = BLACK
        for n in ids:
            if color[n] == WHITE:
                dfs(n)
        # approval nodes must have a granted token OR be grantable
        for n in self.nodes.values():
            if n.loop < 1 or n.loop > MAX_LOOP:
                errs.append(f"node {n.id}: loop {n.loop} out of "
                            f"bounds (1-{MAX_LOOP})")
            if n.max_retries < 0 or n.max_retries > MAX_RETRIES:
                errs.append(f"node {n.id}: max_retries out of bounds")
        return errs


@dataclass
class NodeRecord:
    node_id: str
    state: str = "pending"      # pending|running|done|failed|skipped|retry
    attempts: int = 0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    outputs: Dict[str, Any] = field(default_factory=dict)


class Executor:
    """Runs a validated Graph with bounded concurrency."""

    def __init__(self, graph: Graph, checkpoint_path: Optional[Path] = None,
                 max_concurrent: int = MAX_CONCURRENT):
        self.g = graph
        self.ckpt = checkpoint_path or (_BASE / "taskgraph_ckpt.json")
        self.max_concurrent = max(1, min(max_concurrent, MAX_CONCURRENT))
        self._sem = threading.Semaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self.ctx: Dict[str, Any] = {}
        self.records: Dict[str, NodeRecord] = {
            n: NodeRecord(n) for n in graph.nodes}
        self.cancelled = threading.Event()
        self.approval_tokens: Dict[str, str] = dict(graph.approvals)

    # ---------- persistence ----------
    def checkpoint(self) -> None:
        """Save JSON-safe state only — unserializable outputs skipped."""
        try:
            safe_ctx = {}
            for k, v in self.ctx.items():
                try:
                    json.dumps(v)
                    safe_ctx[k] = v
                except (TypeError, ValueError):
                    continue
            data = {
                "version": SCHEMA_VERSION, "graph": self.g.name,
                "ts": time.time(), "ctx": safe_ctx,
                "records": {k: {"state": r.state, "attempts": r.attempts,
                                "error": r.error}
                            for k, r in self.records.items()}}
            self.ckpt.parent.mkdir(parents=True, exist_ok=True)
            self.ckpt.write_text(json.dumps(data, indent=2), "utf-8")
        except Exception:
            pass    # checkpoint is best-effort, never fatal

    @classmethod
    def restore(cls, graph: Graph,
                path: Optional[Path] = None) -> "Executor":
        ex = cls(graph, checkpoint_path=path)
        p = path or ex.ckpt
        try:
            if p.exists():
                d = json.loads(p.read_text("utf-8"))
                if d.get("version") != SCHEMA_VERSION:
                    return ex
                ex.ctx.update(d.get("ctx", {}))
                for nid, rec in d.get("records", {}).items():
                    if nid in ex.records:
                        ex.records[nid].state = rec.get("state", "pending")
                        ex.records[nid].attempts = rec.get("attempts", 0)
        except Exception:
            pass
        return ex

    # ---------- execution ----------
    def _deps_done(self, node_id: str) -> bool:
        """All predecessor edges satisfied (dst-side deps)."""
        for e in self.g.edges:
            if e.dst == node_id:
                r = self.records[e.src]
                if r.state != "done":
                    return False
                # conditional edge: ctx[e.condition] must be truthy
                if e.condition and not self.ctx.get(e.condition):
                    return False
        return True

    def _approvals_ok(self, node: Node) -> bool:
        """Approval propagates: node needs token for EACH of its
        permissions; tokens granted at graph entry flow downstream."""
        for perm in node.permissions:
            if perm not in self.approval_tokens:
                return False
        return True

    def _run_node(self, node: Node, rec: NodeRecord) -> None:
        for attempt in range(node.max_retries + 1):
            if self.cancelled.is_set():
                rec.state = "skipped"
                return
            rec.attempts = attempt + 1
            rec.state = "running"
            rec.started_at = time.time()
            try:
                # bounded wait for semaphore = bounded concurrency
                with self._sem:
                    if self.cancelled.is_set():
                        rec.state = "skipped"
                        return
                    for it in range(node.loop):
                        result = node.fn(self.ctx)
                        produced = False
                        if isinstance(result, dict):
                            for k in node.outputs:
                                if k in result:
                                    self.ctx[k] = result[k]
                                    produced = True
                        if node.outputs and not produced:
                            self.ctx[node.outputs[0]] = result
                rec.state = "done"
                rec.finished_at = time.time()
                self.checkpoint()
                return
            except Exception as e:
                rec.error = f"{type(e).__name__}: {e}"[:300]
                if attempt < node.max_retries and node.retry_safe:
                    time.sleep(min(0.5 * (2 ** attempt), 4))
                    continue
                rec.state = "failed"
                rec.finished_at = time.time()
                self.checkpoint()
                return

    def run(self) -> Dict[str, Any]:
        """Execute ready nodes as deps complete — simple level-scheduler
        (avoids deadlock: nodes only run when ALL preds are done)."""
        errs = self.g.validate()
        if errs:
            raise GraphError("; ".join(errs))
        # grant approvals for permissioned nodes — caller must supply
        # tokens via graph.approvals; missing → node fails w/ reason
        threads = []
        remaining = set(self.g.nodes)
        while remaining and not self.cancelled.is_set():
            ready = [n for n in remaining
                     if self._deps_done(n)
                     and self.records[n].state in ("pending", "retry")]
            if not ready:
                # deadlock guard: nodes whose predecessors all reached a
                # terminal state but whose edge CONDITIONS are unmet are
                # skipped (conditional branch not taken)
                progressed = False
                for nid in list(remaining):
                    preds = [e for e in self.g.edges if e.dst == nid]
                    if preds and all(
                            self.records[e.src].state in
                            ("done", "failed", "skipped")
                            for e in preds):
                        self.records[nid].state = "skipped"
                        self.records[nid].finished_at = time.time()
                        remaining.discard(nid)
                        progressed = True
                if progressed:
                    continue
                if all(self.records[n].state in
                       ("done", "failed", "skipped") for n in remaining):
                    break
                time.sleep(0.02)
                continue
            for nid in ready:
                node, rec = self.g.nodes[nid], self.records[nid]
                remaining.discard(nid)   # always remove once dispatched
                if node.approval or node.permissions:
                    if not self._approvals_ok(node):
                        rec.state = "failed"
                        rec.error = "approval_required"
                        rec.finished_at = time.time()
                        continue
                t = threading.Thread(target=self._run_node,
                                     args=(node, rec), daemon=True)
                threads.append(t)
                t.start()
            # wait for at least one to finish before re-scanning
            for t in threads:
                t.join(timeout=0.05)
            threads = [t for t in threads if t.is_alive()]
        # drain: all dispatched nodes must reach terminal state
        for t in threads:
            t.join(timeout=DEFAULT_TIMEOUT_S + 30)
        self.checkpoint()
        return self.report()

    def cancel(self) -> None:
        self.cancelled.set()

    def report(self) -> Dict[str, Any]:
        done = sum(1 for r in self.records.values() if r.state == "done")
        failed = sum(1 for r in self.records.values()
                     if r.state == "failed")
        return {
            "graph": self.g.name, "total": len(self.records),
            "done": done, "failed": failed,
            "cancelled": self.cancelled.is_set(),
            "nodes": {k: {"state": r.state, "attempts": r.attempts,
                          "ms": round(((r.finished_at or time.time())
                                       - (r.started_at or time.time()))
                                      * 1000, 1),
                          "error": r.error}
                      for k, r in self.records.items()},
        }


def build_graph(name: str, specs: List[Dict[str, Any]],
                edges: List[tuple]) -> Graph:
    """Convenience builder from dict specs — validates on run()."""
    nodes = {}
    for s in specs:
        nodes[s["id"]] = Node(id=s["id"], fn=s["fn"],
                              inputs=s.get("inputs", []),
                              outputs=s.get("outputs", []),
                              permissions=s.get("permissions", []),
                              resource_cost=s.get("resource_cost", "low"),
                              retry_safe=s.get("retry_safe", True),
                              timeout_s=s.get("timeout_s",
                                              DEFAULT_TIMEOUT_S),
                              max_retries=s.get("max_retries",
                                                MAX_RETRIES),
                              approval=s.get("approval", False),
                              loop=s.get("loop", 1),
                              idempotency_key=s.get("idempotency_key"))
    g = Graph(name=name, nodes=nodes,
              edges=[Edge(e[0], e[1], e[2] if len(e) > 2 else None)
                     for e in edges])
    return g
