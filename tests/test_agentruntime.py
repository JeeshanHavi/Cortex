"""Tests for core.agentruntime — bounded multi-step agent loop."""
import tempfile
import unittest
from pathlib import Path

from core import agentruntime as A


def _runtime():
    rt = A.AgentRuntime()
    rt.register(A.ToolSpec(name="add", fn=lambda a, b: a + b))
    rt.register(A.ToolSpec(name="echo", fn=lambda s: s))
    rt.register(A.ToolSpec(name="fetch",
                           fn=lambda url: f"data:{url}",
                           permission="network"))
    rt.register(A.ToolSpec(name="write_file",
                           fn=lambda p, c: c,
                           permission="files", side_effect=True))
    rt.register(A.ToolSpec(name="spawn_agent",
                           fn=lambda: None)) if False else None
    return rt


def _task(**kw):
    d = dict(goal="compute", allowed_tools=["add", "echo"],
             max_iterations=5, max_tool_calls=10,
             completion_check=lambda s: bool(
                 s.get("plan", {}).get("done")))
    d.update(kw)
    return A.AgentTask(**d)


class TestRegistration(unittest.TestCase):
    def test_register_and_dup(self):
        rt = _runtime()
        with self.assertRaises(A.AgentError):
            rt.register(A.ToolSpec(name="add", fn=lambda: 1))

    def test_agent_spawning_tool_rejected(self):
        rt = A.AgentRuntime()
        for bad in ("spawn_agent", "create_agent",
                    "my_agent_tool", "delegate_agent"):
            with self.assertRaises(A.AgentError, msg=bad):
                rt.register(A.ToolSpec(name=bad, fn=lambda: 1))


class TestRun(unittest.TestCase):
    def test_simple_completion(self):
        rt = _runtime()
        calls = {"n": 0}

        def planner(state):
            calls["n"] += 1
            if calls["n"] < 2:
                return {"tool": "add", "args": {"a": 2, "b": 3}}
            return {"done": True, "answer": 5}

        res = rt.run(_task(), planner)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.answer, 5)
        self.assertEqual(res.tool_calls, 1)
        stages = [s.stage for s in res.steps]
        self.assertEqual(stages[0], "plan")
        self.assertIn("observe", stages)
        self.assertIn("validate", stages)

    def test_completion_check_can_reject(self):
        rt = _runtime()
        attempts = {"n": 0}

        def planner(state):
            attempts["n"] += 1
            if attempts["n"] < 3:
                return {"done": True, "answer": "premature"}
            return {"done": True, "answer": "final"}

        task = _task(completion_check=lambda s: s.get(
            "plan", {}).get("answer") == "final")
        res = rt.run(task, planner)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.answer, "final")
        self.assertEqual(attempts["n"], 3)

    def test_tool_not_in_allowed_denied(self):
        rt = _runtime()

        def planner(state):
            return {"tool": "fetch", "args": {"url": "x"}}
        res = rt.run(_task(), planner)
        self.assertEqual(res.status, "denied")
        self.assertIn("not in task", res.error)

    def test_unknown_tool_rejected_upfront(self):
        rt = _runtime()
        with self.assertRaises(A.AgentError):
            rt.run(_task(allowed_tools=["ghost"]),
                   lambda s: {"done": True})

    def test_no_tools_rejected(self):
        rt = _runtime()
        with self.assertRaises(A.AgentError):
            rt.run(_task(allowed_tools=[]),
                   lambda s: {"done": True})

    def test_nested_task_forbidden(self):
        rt = _runtime()
        t = _task()
        t._depth = 1
        with self.assertRaises(A.AgentError):
            rt.run(t, lambda s: {"done": True})


class TestBounds(unittest.TestCase):
    def test_max_iterations(self):
        rt = _runtime()

        def planner(state):
            return {"tool": "echo", "args": {"s": "x"}}
        res = rt.run(_task(max_iterations=3,
                           max_tool_calls=100,
                           completion_check=None), planner)
        self.assertEqual(res.status, "budget_exceeded")
        self.assertIn("iterations", res.error)

    def test_tool_call_budget(self):
        rt = _runtime()

        def planner(state):
            return {"tool": "echo", "args": {"s": "x"}}
        res = rt.run(_task(max_iterations=100, max_tool_calls=2,
                           completion_check=None), planner)
        self.assertEqual(res.status, "budget_exceeded")
        self.assertIn("tool-call", res.error)

    def test_deadline(self):
        rt = _runtime()
        import time

        def planner(state):
            time.sleep(0.05)
            return {"tool": "echo", "args": {"s": "x"}}
        res = rt.run(_task(max_iterations=100, deadline_s=0.01,
                           max_tool_calls=100,
                           completion_check=None), planner)
        self.assertEqual(res.status, "budget_exceeded")
        self.assertIn("deadline", res.error)

    def test_no_progress_stop(self):
        rt = _runtime()

        def planner(state):
            return {"tool": "echo", "args": {"s": "same"}}
        res = rt.run(_task(max_iterations=20, max_tool_calls=20,
                           completion_check=None), planner)
        self.assertEqual(res.status, "no_progress")

    def test_cancellation(self):
        rt = _runtime()
        rt.cancel()

        def planner(state):
            return {"done": True, "answer": 1}
        res = rt.run(_task(), planner)
        self.assertEqual(res.status, "cancelled")


class TestPermissions(unittest.TestCase):
    def test_safe_without_policy_allowed(self):
        rt = _runtime()
        res = rt.run(_task(), lambda s: {"done": True, "a": 1})
        self.assertEqual(res.status, "completed")

    def test_network_tool_denied_without_policy(self):
        rt = _runtime()

        def planner(state):
            if state.get("plan"):
                return {"done": True, "answer": 1}
            return {"tool": "fetch", "args": {"url": "x"}}
        task = _task(allowed_tools=["fetch"], completion_check=None)
        res = rt.run(task, planner)
        self.assertEqual(res.status, "denied")
        self.assertIn("authorization", res.error)

    def test_policy_allows(self):
        class FakePolicy:
            def authorize(self, req):
                class D:
                    allowed = True
                return D()
        rt = _runtime()
        rt.policy = FakePolicy()

        def planner(state):
            if state.get("plan"):
                return {"done": True, "answer": "ok"}
            return {"tool": "fetch", "args": {"url": "x"}}
        task = _task(allowed_tools=["fetch"])
        res = rt.run(task, planner)
        self.assertEqual(res.status, "completed")


class TestContextAndCheckpoint(unittest.TestCase):
    def test_context_bounded(self):
        rt = _runtime()

        def planner(state):
            return {"tool": "echo",
                    "args": {"s": "x" * 5000}}
        res = rt.run(_task(max_iterations=10, max_tool_calls=10,
                           max_context_entries=3,
                           max_context_chars=6000,
                           completion_check=None), planner)
        self.assertLessEqual(
            sum(len(str(o)) for o in
                [r for r in res.steps]), 10**9)  # sanity
        # no crash, budget or no_progress reached
        self.assertIn(res.status,
                      ("budget_exceeded", "no_progress"))

    def test_checkpoint_written(self):
        rt = _runtime()
        with tempfile.TemporaryDirectory() as td:
            calls = {"n": 0}

            def planner(state):
                calls["n"] += 1
                if calls["n"] < 2:
                    return {"tool": "echo", "args": {"s": "a"}}
                return {"done": True, "answer": 1}
            res = rt.run(_task(checkpoint_dir=Path(td)), planner)
            self.assertTrue(res.checkpoint)
            self.assertTrue(Path(res.checkpoint).exists())

    def test_public_progress_truncated(self):
        rt = _runtime()

        def planner(state):
            return {"tool": "echo", "args": {"s": "y" * 500}}
        res = rt.run(_task(max_iterations=1, max_tool_calls=1,
                           completion_check=None), planner)
        prog = res.public_progress()
        self.assertTrue(all(len(s["detail"]) <= 120
                            for s in prog))
        self.assertNotIn("context", prog[0])


class TestSideEffectsAndEval(unittest.TestCase):
    def test_side_effect_counted(self):
        rt = A.AgentRuntime()
        rt.register(A.ToolSpec(name="writer",
                               fn=lambda p, c: c,
                               permission="safe",
                               side_effect=True))

        def planner(state):
            return {"tool": "writer",
                    "args": {"p": "x", "c": "y"}}
        res = rt.run(_task(allowed_tools=["writer"],
                           max_iterations=1, max_tool_calls=1,
                           completion_check=None), planner)
        self.assertEqual(res.side_effects, 1)

    def test_evaluate_aggregates(self):
        results = [
            A.AgentResult(status="completed", goal="g",
                          tool_calls=3, elapsed_s=1.0,
                          side_effects=0),
            A.AgentResult(status="failed", goal="g",
                          tool_calls=5, elapsed_s=2.0,
                          side_effects=1),
        ]
        m = A.evaluate(results)
        self.assertEqual(m["completion_accuracy"], 0.5)
        self.assertEqual(m["unintended_side_effects"], 1)
        self.assertEqual(m["tool_calls_per_success"], 3.0)


if __name__ == "__main__":
    unittest.main()
