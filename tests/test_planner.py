"""Tests for brain/planner.py — planning, verification, permissions."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import planner as pl


class TestPlanValidation(unittest.TestCase):
    def test_empty_goal_rejected(self):
        p = pl.TaskPlan(goal="", steps=[pl.PlanStep("a", "g", "t")])
        self.assertTrue(any("empty goal" in e for e in p.validate()))

    def test_no_steps_rejected(self):
        p = pl.TaskPlan(goal="do thing", steps=[])
        self.assertTrue(any("no steps" in e for e in p.validate()))

    def test_missing_dep_rejected(self):
        p = pl.TaskPlan(goal="g", steps=[
            pl.PlanStep("a", "g", "t", depends_on=["ghost"])])
        self.assertTrue(any("ghost" in e for e in p.validate()))

    def test_outputs_without_verify_warns(self):
        p = pl.TaskPlan(goal="g", steps=[
            pl.PlanStep("a", "g", "t", expected_outputs=["x"])])
        self.assertTrue(any("unverifiable" in e for e in p.validate()))

    def test_valid_plan_passes(self):
        p = pl.TaskPlan(goal="g", steps=[
            pl.PlanStep("a", "g", "t", verify=lambda r: True)])
        self.assertEqual(p.validate(), [])


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.trace_dir = Path(self.dir.name) / "traces"

    def tearDown(self):
        self.dir.cleanup()

    def _planner(self, tools):
        return pl.Planner(tool_registry=tools,
                          trace_dir=self.trace_dir)

    def test_simple_step_verified(self):
        tools = {"echo": lambda i: {"out": "hello"}}
        plan = pl.make_plan("say hi", [{
            "id": "s1", "tool": "echo",
            "verify": lambda r: r.get("out") == "hello"}])
        r = self._planner(tools).execute(plan)
        self.assertTrue(r["completed"])
        self.assertTrue(r["verified"])
        self.assertEqual(r["steps"]["s1"]["state"], "done")

    def test_missing_tool_fails(self):
        plan = pl.make_plan("g", [{"id": "s1", "tool": "nonexistent"}])
        r = self._planner({}).execute(plan)
        self.assertFalse(r["completed"])
        self.assertIn("unknown tool", r["steps"]["s1"]["error"])

    def test_verification_failure_not_completed(self):
        # tool returns something, but verify says it's wrong
        tools = {"bad": lambda i: {"out": "wrong"}}
        plan = pl.make_plan("g", [{
            "id": "s1", "tool": "bad",
            "verify": lambda r: r.get("out") == "right"}])
        r = self._planner(tools).execute(plan)
        self.assertFalse(r["completed"])
        self.assertFalse(r["verified"])
        self.assertIn("verification_failed", r["steps"]["s1"]["error"])

    def test_model_claim_not_accepted(self):
        # tool returns {"success": True} but verify checks real outcome
        tools = {"liar": lambda i: {"success": True, "file": None}}
        plan = pl.make_plan("g", [{
            "id": "s1", "tool": "liar",
            "verify": lambda r: r.get("file") is not None}])
        r = self._planner(tools).execute(plan)
        self.assertFalse(r["verified"])   # "success":True is a claim,
        # not an observable outcome — verify checks the file field

    def test_permission_denied(self):
        tools = {"danger": lambda i: {"done": True}}
        plan = pl.make_plan("g", [{
            "id": "s1", "tool": "danger", "permissions": ["admin"],
            "verify": lambda r: True}])
        r = self._planner(tools).execute(plan, approvals={})
        self.assertFalse(r["completed"])
        self.assertIn("permission", r["steps"]["s1"]["error"])

    def test_permission_granted_runs(self):
        tools = {"danger": lambda i: {"done": True}}
        plan = pl.make_plan("g", [{
            "id": "s1", "tool": "danger", "permissions": ["admin"],
            "verify": lambda r: True}])
        r = self._planner(tools).execute(
            plan, approvals={"admin": "token123"})
        self.assertTrue(r["completed"])

    def test_dependent_steps_get_prior_outputs(self):
        calls = []
        def step2(i):
            calls.append(i.get("_prior"))
            return {"final": True}
        tools = {"s1": lambda i: {"val": 42}, "s2": step2}
        plan = pl.make_plan("g", [
            {"id": "a", "tool": "s1", "verify": lambda r: True},
            {"id": "b", "tool": "s2", "depends_on": ["a"],
             "verify": lambda r: True}])
        r = self._planner(tools).execute(plan)
        self.assertTrue(r["completed"])
        self.assertEqual(calls[0]["a"]["val"], 42)

    def test_failed_dep_skips_dependent(self):
        tools = {"fail": lambda i: 1 / 0, "ok": lambda i: {"x": 1}}
        plan = pl.make_plan("g", [
            {"id": "bad", "tool": "fail", "verify": lambda r: True},
            {"id": "dep", "tool": "ok", "depends_on": ["bad"],
             "verify": lambda r: True}])
        r = self._planner(tools).execute(plan)
        self.assertEqual(r["steps"]["bad"]["state"], "failed")
        self.assertEqual(r["steps"]["dep"]["state"], "skipped")
        self.assertFalse(r["completed"])

    def test_retry_loop_bounded(self):
        # step that always fails verification → replans bounded
        tools = {"never": lambda i: {"bad": True}}
        plan = pl.make_plan("g", [{
            "id": "s1", "tool": "never",
            "verify": lambda r: False}])
        r = self._planner(tools).execute(plan)
        self.assertLessEqual(r["replans"], pl.MAX_REPLANS)
        self.assertFalse(r["completed"])

    def test_trace_persisted_and_redacted(self):
        tools = {"t": lambda i: {"ok": 1}}
        plan = pl.make_plan("g", [{
            "id": "s1", "tool": "t",
            "verify": lambda r: True}],
            constraints={"api_key": "secret123"})
        self._planner(tools).execute(plan)
        traces = list(self.trace_dir.glob("*.json"))
        self.assertTrue(traces)
        content = traces[0].read_text()
        # trace shouldn't contain the raw secret in step records
        self.assertNotIn("secret123", content)

    def test_cancellation(self):
        planner = self._planner({})
        planner.cancel()
        plan = pl.make_plan("g", [{"id": "s1", "tool": "x"}])
        r = planner.execute(plan)
        self.assertTrue(r["cancelled"])


if __name__ == "__main__":
    unittest.main()
