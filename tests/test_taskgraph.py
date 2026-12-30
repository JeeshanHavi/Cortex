"""Tests for core/taskgraph.py — deterministic graph engine tests."""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import taskgraph as tg


def _node(nid, fn, **kw):
    return {"id": nid, "fn": fn, **kw}


class TestValidation(unittest.TestCase):
    def test_valid_graph_passes(self):
        g = tg.build_graph("g", [_node("a", lambda c: 1)], [])
        self.assertEqual(g.validate(), [])

    def test_cycle_rejected(self):
        g = tg.build_graph("g",
                           [_node("a", lambda c: 1), _node("b", lambda c: 2)],
                           [("a", "b"), ("b", "a")])
        errs = g.validate()
        self.assertTrue(any("cycle" in e for e in errs))

    def test_missing_edge_endpoint_rejected(self):
        g = tg.build_graph("g", [_node("a", lambda c: 1)],
                           [("a", "ghost")])
        errs = g.validate()
        self.assertTrue(any("not a node" in e for e in errs))

    def test_loop_bounds_rejected(self):
        g = tg.build_graph("g", [_node("a", lambda c: 1, loop=99)], [])
        errs = g.validate()
        self.assertTrue(any("loop" in e for e in errs))

    def test_run_raises_on_invalid(self):
        g = tg.build_graph("g",
                           [_node("a", lambda c: 1), _node("b", lambda c: 2)],
                           [("a", "b"), ("b", "a")])
        with self.assertRaises(tg.GraphError):
            tg.Executor(g).run()


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ckpt = Path(self.dir.name) / "ckpt.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_sequential_deps(self):
        order = []
        g = tg.build_graph("g", [
            _node("a", lambda c: order.append("a") or {"x": 1},
                  outputs=["x"]),
            _node("b", lambda c: order.append("b") or {"y": c["x"] + 1},
                  inputs=["x"], outputs=["y"]),
        ], [("a", "b")])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(order, ["a", "b"])
        self.assertEqual(r["done"], 2)
        self.assertEqual(r["failed"], 0)

    def test_parallel_independent(self):
        barrier = threading.Barrier(2, timeout=5)
        def work(c):
            barrier.wait()      # both must run concurrently
            return {"ok": True}
        g = tg.build_graph("g", [
            _node("a", work, outputs=["ra"]),
            _node("b", work, outputs=["rb"]),
        ], [])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["done"], 2)   # barrier proves parallelism

    def test_conditional_edge(self):
        g = tg.build_graph("g", [
            _node("a", lambda c: {"flag": False}, outputs=["flag"]),
            _node("b", lambda c: {"hit": True}, inputs=["flag"],
                  outputs=["hit"]),
            _node("c", lambda c: {"hit": True}, outputs=["hit2"]),
        ], [("a", "b", "flag"), ("a", "c")])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["a"]["state"], "done")
        self.assertEqual(r["nodes"]["c"]["state"], "done")
        self.assertEqual(r["nodes"]["b"]["state"], "skipped")

    def test_retry_on_failure(self):
        calls = {"n": 0}
        def flaky(c):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return {"ok": 1}
        g = tg.build_graph("g", [_node("a", flaky, max_retries=3)], [])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["a"]["state"], "done")
        self.assertEqual(r["nodes"]["a"]["attempts"], 3)

    def test_no_retry_when_unsafe(self):
        calls = {"n": 0}
        def bad(c):
            calls["n"] += 1
            raise RuntimeError("always")
        g = tg.build_graph("g",
                           [_node("a", bad, retry_safe=False,
                                  max_retries=3)], [])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["a"]["state"], "failed")
        self.assertEqual(r["nodes"]["a"]["attempts"], 1)  # no retry

    def test_partial_failure_isolated(self):
        g = tg.build_graph("g", [
            _node("ok", lambda c: {"x": 1}),
            _node("bad", lambda c: 1 / 0),
            _node("after", lambda c: {"y": 2}),
        ], [("ok", "after")])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["ok"]["state"], "done")
        self.assertEqual(r["nodes"]["bad"]["state"], "failed")
        self.assertEqual(r["nodes"]["after"]["state"], "done")
        self.assertEqual(r["failed"], 1)

    def test_cancellation(self):
        started = threading.Event()
        def slow(c):
            started.set()
            time.sleep(5)
            return {}
        g = tg.build_graph("g", [_node("a", slow)], [])
        ex = tg.Executor(g, self.ckpt)
        t = threading.Thread(target=ex.run, daemon=True)
        t.start()
        started.wait(2)
        ex.cancel()
        t.join(timeout=8)
        r = ex.report()
        self.assertTrue(r["cancelled"])

    def test_checkpoint_roundtrip(self):
        g = tg.build_graph("g", [
            _node("a", lambda c: {"x": 42}, outputs=["x"]),
        ], [])
        ex = tg.Executor(g, self.ckpt)
        ex.run()
        # restore gets ctx + record state
        ex2 = tg.Executor.restore(g, self.ckpt)
        self.assertEqual(ex2.ctx.get("x"), 42)
        self.assertEqual(ex2.records["a"].state, "done")

    def test_checkpoint_skips_unserializable(self):
        g = tg.build_graph("g", [
            _node("a", lambda c: {"obj": object()}),
        ], [])
        ex = tg.Executor(g, self.ckpt)
        ex.run()
        d = json.loads(self.ckpt.read_text())
        self.assertNotIn("obj", d["ctx"])   # unserializable dropped

    def test_approval_required_blocks_node(self):
        g = tg.build_graph("g", [
            _node("priv", lambda c: {"done": True},
                  permissions=["admin"], approval=True),
        ], [])
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["priv"]["state"], "failed")
        self.assertEqual(r["nodes"]["priv"]["error"], "approval_required")

    def test_approval_token_allows(self):
        g = tg.Graph(name="g",
                     nodes={"priv": tg.Node(
                         "priv", lambda c: {"ok": 1},
                         permissions=["admin"])},
                     edges=[], approvals={"admin": "tok123"})
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["priv"]["state"], "done")

    def test_approval_propagates_downstream(self):
        # privileged node deep in graph still needs the token —
        # approval isn't bypassed by being 'several nodes downstream'
        g = tg.Graph(name="g",
                     nodes={
                         "a": tg.Node("a", lambda c: {"x": 1}),
                         "b": tg.Node("b", lambda c: {"y": 2}),
                         "priv": tg.Node("priv", lambda c: {"z": 3},
                                         permissions=["admin"]),
                     },
                     edges=[tg.Edge("a", "b"), tg.Edge("b", "priv")],
                     approvals={})   # NO token granted
        r = tg.Executor(g, self.ckpt).run()
        self.assertEqual(r["nodes"]["priv"]["state"], "failed")
        self.assertEqual(r["nodes"]["priv"]["error"], "approval_required")
        # upstream nodes still completed — approval blocks only the
        # privileged node, not the whole graph
        self.assertEqual(r["nodes"]["a"]["state"], "done")
        self.assertEqual(r["nodes"]["b"]["state"], "done")


if __name__ == "__main__":
    unittest.main()
