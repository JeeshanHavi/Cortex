"""brain/planner.py — AI task planning + execution verification. Sits ON TOP of core.taskgraph (the DAG executor) — this
adds typed plans, permission gates, bounded replanning, and
observable-outcome verification.

A plan is INSPECTABLE before execution: goal, expected outputs, deps,
constraints, tools, budget, completion criteria — all typed, not
free-form. Verification checks OBSERVABLE outcomes (file exists, value
in range, tool returned expected shape) — a model saying "done" is
never accepted as proof.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
TRACE_DIR = _BASE / "plan_traces"
MAX_REPLANS = 2
SENSITIVE_KEYS = re.compile(r"key|token|secret|pass|cred|auth",
                            re.I)


class PlanError(Exception):
    pass


@dataclass
class PlanStep:
    """One typed step — inspectable before execution."""
    id: str
    goal: str                          # what this step achieves
    tool: str                          # capability/tool name
    inputs: Dict[str, Any] = field(default_factory=dict)
    expected_outputs: List[str] = field(default_factory=list)
    depends_on: List[str] = field(default_factory=list)
    permissions: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    verify: Optional[Callable[[Any], bool]] = None   # outcome checker
    retry_safe: bool = True
    budget_s: float = 60.0


@dataclass
class TaskPlan:
    """Typed plan — the inspectable contract."""
    goal: str
    steps: List[PlanStep]
    constraints: Dict[str, Any] = field(default_factory=dict)
    resource_budget: Dict[str, Any] = field(default_factory=dict)
    completion_criteria: List[str] = field(default_factory=list)
    plan_id: str = field(
        default_factory=lambda: uuid.uuid4().hex[:10])
    created: float = field(default_factory=time.time)

    def validate(self) -> List[str]:
        errs = []
        ids = {s.id for s in self.steps}
        if not self.goal:
            errs.append("empty goal")
        if not self.steps:
            errs.append("no steps")
        for s in self.steps:
            for d in s.depends_on:
                if d not in ids:
                    errs.append(f"step {s.id}: dep '{d}' not in plan")
            if s.verify is None and s.expected_outputs:
                errs.append(f"step {s.id}: expected_outputs but no "
                            "verify fn — completion unverifiable")
        return errs


@dataclass
class StepRecord:
    step_id: str
    state: str = "pending"       # pending|running|done|failed|skipped
    attempts: int = 0
    started: Optional[float] = None
    finished: Optional[float] = None
    inputs_used: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    verified: Optional[bool] = None
    replans: int = 0


class Planner:
    """Executes a TaskPlan through taskgraph.Executor with verification.

    Permission model: steps declaring permissions need tokens in
    plan.constraints['approvals'] — granted by the CALLER (user/UI),
    never by the planner or a model response.
    """

    def __init__(self, tool_registry: Optional[Dict[str, Callable]] = None,
                 trace_dir: Optional[Path] = None):
        self.tools = tool_registry or {}
        self.trace_dir = trace_dir or TRACE_DIR
        self.records: Dict[str, StepRecord] = {}
        self.trace: List[Dict[str, Any]] = []
        self.cancelled = False

    # ---------- permission gate ----------
    def _check_permissions(self, step: PlanStep,
                           approvals: Dict[str, str]) -> Optional[str]:
        for perm in step.permissions:
            if perm not in approvals:
                return f"permission '{perm}' not granted"
        return None

    # ---------- verification (observable outcomes) ----------
    def _verify_step(self, step: PlanStep, result: Any) -> bool:
        """Check OBSERVABLE outcome — not the model's claim."""
        if step.verify is not None:
            try:
                return bool(step.verify(result))
            except Exception:
                return False
        # default: result must be non-None/non-empty
        return result is not None and result != ""

    # ---------- execution ----------
    def execute(self, plan: TaskPlan,
                approvals: Optional[Dict[str, str]] = None
                ) -> Dict[str, Any]:
        approvals = approvals or {}
        errs = plan.validate()
        if errs:
            raise PlanError("; ".join(errs))
        self.records = {s.id: StepRecord(s.id) for s in plan.steps}
        self.trace = []
        pending = {s.id: s for s in plan.steps}
        outputs: Dict[str, Any] = {}
        replans = 0

        while pending and not self.cancelled and replans <= MAX_REPLANS:
            progressed = False
            for sid in list(pending):
                step = pending[sid]
                rec = self.records[sid]
                # deps satisfied?
                if any(self.records[d].state != "done"
                       for d in step.depends_on):
                    continue
                # permission gate
                deny = self._check_permissions(step, approvals)
                if deny:
                    rec.state = "failed"
                    rec.error = deny
                    self._trace(plan, step, rec, "permission_denied")
                    pending.pop(sid)
                    progressed = True
                    continue
                # execute
                rec.state = "running"
                rec.started = time.time()
                rec.attempts += 1
                rec.inputs_used = dict(step.inputs)
                self._trace(plan, step, rec, "start")
                try:
                    result = self._call_tool(step.tool, step.inputs,
                                             outputs)
                    rec.outputs = result if isinstance(result, dict) \
                        else {"result": result}
                    # observable verification
                    ok = self._verify_step(step, result)
                    rec.verified = ok
                    if not ok:
                        rec.state = "failed"
                        rec.error = "verification_failed — outcome " \
                                    "did not match criteria"
                        self._trace(plan, step, rec, "verify_failed")
                    else:
                        rec.state = "done"
                        outputs[sid] = result
                        self._trace(plan, step, rec, "done_verified")
                except Exception as e:
                    rec.state = "failed"
                    rec.error = f"{type(e).__name__}: {e}"[:300]
                    self._trace(plan, step, rec, "error")
                rec.finished = time.time()
                pending.pop(sid)
                progressed = True
            if not progressed:
                # deadlock or all remaining blocked — bounded replan
                replans += 1
                blocked = [s.id for s in pending.values()
                           if any(self.records[d].state == "failed"
                                  for d in s.depends_on)]
                if blocked and replans <= MAX_REPLANS:
                    # mark dependents of failed steps as skipped
                    for sid in blocked:
                        self.records[sid].state = "skipped"
                        self.records[sid].error = "dependency failed"
                        pending.pop(sid, None)
                    self._trace(plan, None, None,
                                f"replan_{replans}_skip_deps")
                    continue
                break
        # completion check — ALL steps done AND verified
        all_done = all(r.state == "done" and r.verified
                       for r in self.records.values())
        result = {
            "plan_id": plan.plan_id, "goal": plan.goal,
            "completed": all_done and bool(self.records),
            "verified": all(r.verified for r in self.records.values()),
            "steps": {k: {"state": r.state, "attempts": r.attempts,
                          "verified": r.verified, "error": r.error,
                          "ms": round(((r.finished or time.time())
                                       - (r.started or time.time()))
                                      * 1000, 1)}
                      for k, r in self.records.items()},
            "replans": replans,
            "cancelled": self.cancelled,
            "outputs": {k: v for k, v in outputs.items()},
        }
        self._persist_trace(plan, result)
        return result

    def _call_tool(self, tool: str, inputs: Dict[str, Any],
                   prior_outputs: Dict[str, Any]) -> Any:
        fn = self.tools.get(tool)
        if fn is None:
            raise PlanError(f"unknown tool '{tool}'")
        # merge prior step outputs as context for dependent steps
        merged = {**inputs}
        if prior_outputs:
            merged["_prior"] = prior_outputs
        return fn(merged)

    def _trace(self, plan: TaskPlan, step: Optional[PlanStep],
               rec: Optional[StepRecord], event: str) -> None:
        self.trace.append({
            "ts": time.time(), "plan_id": plan.plan_id,
            "step": step.id if step else None,
            "event": event,
            "state": rec.state if rec else None,
            "error": _redact(rec.error) if rec and rec.error else None})

    def _persist_trace(self, plan: TaskPlan,
                       result: Dict[str, Any]) -> None:
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            p = self.trace_dir / f"{plan.plan_id}.json"
            p.write_text(json.dumps(
                {"plan": {"goal": plan.goal,
                          "steps": [{"id": s.id, "tool": s.tool,
                                     "permissions": s.permissions}
                                    for s in plan.steps]},
                 "result": result, "trace": self.trace},
                indent=2, default=str), "utf-8")
        except Exception:
            pass

    def cancel(self) -> None:
        self.cancelled = True


def _redact(s: str) -> str:
    return SENSITIVE_KEYS.sub("[REDACTED]", s)


def make_plan(goal: str, steps: List[Dict[str, Any]],
              constraints: Optional[Dict] = None,
              budget: Optional[Dict] = None,
              criteria: Optional[List[str]] = None) -> TaskPlan:
    """Build a TaskPlan from dict specs — verify fns must be callables
    supplied by caller (can't serialize lambdas into plans)."""
    psteps = []
    for s in steps:
        psteps.append(PlanStep(
            id=s["id"], goal=s.get("goal", s["id"]),
            tool=s["tool"], inputs=s.get("inputs", {}),
            expected_outputs=s.get("expected_outputs", []),
            depends_on=s.get("depends_on", []),
            permissions=s.get("permissions", []),
            constraints=s.get("constraints", {}),
            verify=s.get("verify"),
            retry_safe=s.get("retry_safe", True),
            budget_s=s.get("budget_s", 60.0)))
    return TaskPlan(goal=goal, steps=psteps,
                    constraints=constraints or {},
                    resource_budget=budget or {},
                    completion_criteria=criteria or [])
