"""Tests for brain/debugviz.py — visual debugger."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import debugviz as dv


class TestCollector(unittest.TestCase):
    def test_trace_lifecycle(self):
        c = dv.TraceCollector()
        tid = c.begin({"model": "llama"})
        self.assertIsNotNone(tid)
        c.event(tid, "preprocess", "tokenized", latency_ms=12.5)
        c.event(tid, "infer", "forward pass", model="llama")
        c.finish(tid, "completed")
        t = c.get(tid)
        self.assertEqual(t.status, "completed")
        self.assertEqual(len(t.events), 2)
        self.assertIsNotNone(t.duration_ms)

    def test_sampling(self):
        c = dv.TraceCollector(sample_rate=0.0)
        self.assertIsNone(c.begin())

    def test_bounded_buffer(self):
        c = dv.TraceCollector(max_traces=5)
        for i in range(10):
            tid = c.begin()
            c.finish(tid)
        self.assertEqual(len(c.recent(100)), 5)

    def test_concurrent_events(self):
        c = dv.TraceCollector()
        tids = [c.begin() for _ in range(4)]
        def worker(tid):
            for i in range(20):
                c.event(tid, "stage", f"e{i}")
        threads = [threading.Thread(target=worker, args=(t,))
                   for t in tids]
        for t in threads: t.start()
        for t in threads: t.join()
        for tid in tids:
            self.assertEqual(len(c.get(tid).events), 20)

    def test_redaction_in_events(self):
        c = dv.TraceCollector()
        tid = c.begin()
        c.event(tid, "error", "api_key=sk-abcdefghijklmnop1234")
        t = c.get(tid)
        self.assertNotIn("sk-abcdefghijklmnop1234",
                         t.events[0].detail)

    def test_none_trace_id_safe(self):
        c = dv.TraceCollector()
        c.event(None, "x")          # no crash
        c.finish(None)


class TestVisualizer(unittest.TestCase):
    def test_trace_view(self):
        c = dv.TraceCollector()
        v = dv.DebugVisualizer(c)
        tid = c.begin()
        c.event(tid, "infer")
        c.finish(tid)
        view = v.trace_view(tid)
        self.assertTrue(view["found"])
        self.assertEqual(view["status"], "completed")
        self.assertTrue(view["read_only"])
        self.assertIn("authorization", view["note"])

    def test_trace_view_missing(self):
        v = dv.DebugVisualizer()
        view = v.trace_view("nonexistent")
        self.assertFalse(view["found"])

    def test_graph_view_dict(self):
        v = dv.DebugVisualizer()
        class FakeGraph:
            nodes = {"n1": {"status": "done", "duration_ms": 5},
                     "n2": {"status": "blocked", "blocked": True}}
            edges = [{"src": "n1", "dst": "n2"}]
        view = v.graph_view(FakeGraph())
        self.assertEqual(view["n_nodes"], 2)
        self.assertEqual(view["n_edges"], 1)
        self.assertTrue(any(n["blocked"] for n in view["nodes"]))
        self.assertTrue(view["read_only"])

    def test_graph_view_missing_fields_labeled(self):
        v = dv.DebugVisualizer()
        class Empty: pass
        view = v.graph_view(Empty())
        self.assertEqual(view["nodes"], [])
        self.assertTrue(view["read_only"])

    def test_model_view_torch(self):
        import torch.nn as nn
        v = dv.DebugVisualizer()
        m = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
        view = v.model_view(m)
        self.assertEqual(view["kind"], "torch.nn.Module")
        self.assertGreater(view["total_params"], 0)
        self.assertEqual(len(view["layers"]), 3)
        self.assertEqual(view["training_metrics"], "unavailable")

    def test_model_view_non_torch(self):
        v = dv.DebugVisualizer()
        class Plain: pass
        view = v.model_view(Plain())
        self.assertEqual(view["layers"], "unavailable")
        self.assertEqual(view["total_params"], "unavailable")

    def test_workflow_view(self):
        v = dv.DebugVisualizer()
        run = {"run_id": "r1", "status": "running",
               "steps": [{"name": "s1", "status": "done",
                          "duration_ms": 10, "error": None},
                         {"name": "s2", "status": "blocked",
                          "blocked": True}]}
        view = v.workflow_view(run)
        self.assertEqual(view["n_steps"], 2)
        self.assertTrue(view["steps"][1]["blocked"])
        self.assertTrue(view["read_only"])

    def test_workflow_view_missing_fields(self):
        v = dv.DebugVisualizer()
        view = v.workflow_view({})
        self.assertEqual(view["status"], "unavailable")
        self.assertEqual(view["steps"], [])

    def test_traces_summary(self):
        c = dv.TraceCollector()
        v = dv.DebugVisualizer(c)
        for _ in range(3):
            tid = c.begin()
            c.finish(tid, "completed")
        s = v.traces_summary()
        self.assertEqual(len(s), 3)
        self.assertTrue(all("duration_ms" in x for x in s))


if __name__ == "__main__":
    unittest.main()
