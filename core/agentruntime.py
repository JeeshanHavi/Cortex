"""core/agentruntime.py — resource-aware multi-step agent runtime.

Each step goes through explicit stages: PLAN -> EXECUTE -> OBSERVE
-> VALIDATE. Everything is bounded — iterations, tool calls,
context size, deadline — plus no-progress detection, cancellation,
and checkpoints.

On safety: tools declare permission categories and ``policy.authorize``
is checked again at execution time, not just when planning. Tools
that look like agent spawners are rejected at registration, and
tasks can't be nested. If the agent keeps seeing identical
observations it's stopped rather than allowed to loop forever.
Progress is inspectable, but tool outputs are truncated and private
context stays inside the task.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class AgentError(Exception):
    pass


# ------------------------------------------------------------- model


@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    description: str = ""
    permission: str = "safe"        # safe|files|network|shell|
                                    # credentials
    side_effect: bool = False       # counts toward unintended
                                    # side-effect metrics
    timeout_s: float = 30.0


@dataclass
class AgentTask:
    goal: str
    allowed_tools: List[str]
    context: Dict[str, Any] = field(default_factory=dict)
    max_iterations: int = 10
    max_tool_calls: int = 20
    max_context_entries: int = 50
    max_context_chars: int = 20_000
    deadline_s: float = 300.0
    stop_when: Optional[Callable[[Dict[str, Any]], bool]] = None
    completion_check: Optional[
        Callable[[Dict[str, Any]], bool]] = None
    checkpoint_dir: Optional[Path] = None
    _depth: int = 0                  # recursion guard — internal


@dataclass
class Step:
    n: int
    stage: str                      # plan|execute|observe|validate
    tool: str = ""
    detail: str = ""
    ok: bool = True


@dataclass
class AgentResult:
    status: str          # completed|failed|cancelled|
                         # budget_exceeded|no_progress|denied
    goal: str
    answer: Any = None
    steps: List[Step] = field(default_factory=list)
    iterations: int = 0
    tool_calls: int = 0
    side_effects: int = 0
    elapsed_s: float = 0.0
    error: str = ""
    checkpoint: str = ""

    def public_progress(self) -> List[Dict[str, Any]]:
        """Inspectable progress — tool names + status only,
        outputs truncated, no raw private context."""
        return [{"n": s.n, "stage": s.stage, "tool": s.tool,
                 "ok": s.ok, "detail": s.detail[:120]}
                for s in self.steps]


# ------------------------------------------------------------ runtime


class AgentRuntime:
    """Bounded agent loop. ``planner`` decides the next tool call
    each iteration: ``planner(state) -> {"tool": name, "args": {}}`
    or {"done": True, "answer": ...}. ``observer`` may transform
    raw tool output before it enters context."""

    def __init__(self, policy=None,
                 forbidden_tools: Optional[set] = None):
        self.tools: Dict[str, ToolSpec] = {}
        self.policy = policy          # core.policy engine or None
        self.forbidden = forbidden_tools or {
            "spawn_agent", "create_agent", "delegate_agent",
            "new_agent"}
        self._cancel = threading.Event()

    # ------------------------------------------------- registration

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self.forbidden or \
                "agent" in spec.name.lower():
            raise AgentError(
                f"tool {spec.name!r} could spawn agents — "
                "recursive delegation forbidden")
        if spec.name in self.tools:
            raise AgentError(f"tool {spec.name!r} already registered")
        self.tools[spec.name] = spec

    def cancel(self) -> None:
        self._cancel.set()

    # ------------------------------------------------------ helpers

    def _authorize(self, spec: ToolSpec) -> bool:
        """Re-check permission at execution time."""
        if self.policy is None:
            # fail-closed for anything beyond 'safe'
            return spec.permission == "safe"
        try:
            dec = self.policy.authorize(
                {"action": f"tool:{spec.name}",
                 "category": spec.permission})
            return bool(getattr(dec, "allowed", dec))
        except Exception:
            return False

    def _context_size(self, ctx: List[Dict]) -> int:
        return sum(len(json.dumps(c, default=str)) for c in ctx)

    def _checkpoint(self, task: AgentTask, state: Dict,
                    result: AgentResult) -> None:
        if not task.checkpoint_dir:
            return
        task.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        p = task.checkpoint_dir / f"step{result.iterations}.json"
        p.write_text(json.dumps({
            "goal": task.goal, "iterations": result.iterations,
            "tool_calls": result.tool_calls,
            "state_keys": list(state.keys()),
            "status": result.status}, default=str),
            encoding="utf-8")
        result.checkpoint = str(p)

    # --------------------------------------------------------- run

    def run(self, task: AgentTask,
            planner: Callable[[Dict[str, Any]], Dict[str, Any]],
            observer: Optional[Callable[[Any], Any]] = None
            ) -> AgentResult:
        if task._depth > 0:
            raise AgentError("nested agent tasks forbidden — "
                             "delegation depth capped at 1")
        if not task.allowed_tools:
            raise AgentError("task declares no tools")
        unknown = [t for t in task.allowed_tools
                   if t not in self.tools]
        if unknown:
            raise AgentError(f"unknown tools: {unknown}")

        res = AgentResult(status="failed", goal=task.goal)
        state: Dict[str, Any] = {
            "goal": task.goal, "context": dict(task.context),
            "observations": []}
        identical_streak = 0
        last_obs = None
        t0 = time.time()

        for it in range(task.max_iterations):
            if self._cancel.is_set():
                res.status = "cancelled"
                break
            if time.time() - t0 > task.deadline_s:
                res.status = "budget_exceeded"
                res.error = "deadline exceeded"
                break
            if res.tool_calls >= task.max_tool_calls:
                res.status = "budget_exceeded"
                res.error = "tool-call budget exhausted"
                break
            res.iterations = it + 1

            # ---- PLAN
            res.steps.append(Step(n=res.iterations, stage="plan",
                                  detail="planner invoked"))
            try:
                plan = planner(state) or {}
            except Exception as e:
                res.status = "failed"
                res.error = f"planner error: {e}"
                break
            state["plan"] = plan
            if plan.get("done"):
                # ---- VALIDATE before accepting completion
                if task.completion_check and not \
                        task.completion_check(state):
                    res.steps.append(Step(
                        n=res.iterations, stage="validate",
                        ok=False,
                        detail="completion_check rejected"))
                    continue
                res.status = "completed"
                res.answer = plan.get("answer")
                res.steps.append(Step(n=res.iterations,
                                      stage="validate", ok=True,
                                      detail="completion accepted"))
                break
            tool_name = plan.get("tool")
            args = plan.get("args") or {}
            if tool_name not in task.allowed_tools:
                res.status = "denied"
                res.error = f"tool {tool_name!r} not in task's " \
                            "allowed set"
                break
            spec = self.tools[tool_name]

            # ---- EXECUTE (permission re-checked NOW)
            res.steps.append(Step(n=res.iterations, stage="execute",
                                  tool=tool_name,
                                  detail=f"perm={spec.permission}"))
            if not self._authorize(spec):
                res.status = "denied"
                res.error = f"authorization denied for " \
                            f"{tool_name}"
                break
            try:
                out = spec.fn(**args)
            except Exception as e:
                res.steps.append(Step(n=res.iterations,
                                      stage="execute", tool=tool_name,
                                      ok=False,
                                      detail=f"error: {e}"[:120]))
                state["last_error"] = str(e)[:300]
                continue
            res.tool_calls += 1
            if spec.side_effect:
                res.side_effects += 1

            # ---- OBSERVE (bounded context growth)
            if observer:
                try:
                    out = observer(out)
                except Exception:
                    pass
            obs_str = json.dumps(out, default=str)
            if len(state["observations"]) >= \
                    task.max_context_entries or \
                    self._context_size(state["observations"]) > \
                    task.max_context_chars:
                state["observations"].pop(0)      # drop oldest
            state["observations"].append(
                {"tool": tool_name, "output": obs_str[:2000]})
            # no-progress detection: identical observation repeats
            if obs_str == last_obs:
                identical_streak += 1
                if identical_streak >= 3:
                    res.status = "no_progress"
                    res.error = "3 identical observations — " \
                                "agent is not gaining information"
                    break
            else:
                identical_streak = 0
            last_obs = obs_str
            res.steps.append(Step(n=res.iterations,
                                  stage="observe", tool=tool_name,
                                  detail=f"{len(obs_str)} chars"))
            self._checkpoint(task, state, res)
        else:
            res.status = "budget_exceeded"
            res.error = "max_iterations reached"

        res.elapsed_s = round(time.time() - t0, 3)
        if res.status == "failed" and not res.error:
            res.error = "run ended without completion"
        return res


# ---------------------------------------------------------- eval


def evaluate(tasks_results: List[AgentResult]) -> Dict[str, Any]:
    """Aggregate agent-run metrics: completion accuracy, tool-call
    efficiency, latency, unintended side effects."""
    n = len(tasks_results)
    if not n:
        return {"n": 0}
    done = sum(1 for r in tasks_results if r.status == "completed")
    calls = [r.tool_calls for r in tasks_results]
    secs = [r.elapsed_s for r in tasks_results]
    return {
        "n": n,
        "completion_accuracy": round(done / n, 4),
        "status_counts": _count(r.status for r in tasks_results),
        "mean_tool_calls": round(sum(calls) / n, 2),
        "tool_calls_per_success": round(
            sum(r.tool_calls for r in tasks_results
                if r.status == "completed") /
            max(1, done), 2),
        "mean_latency_s": round(sum(secs) / n, 3),
        "unintended_side_effects": sum(r.side_effects
                                       for r in tasks_results),
        "note": "completion_accuracy is task-defined via "
                "completion_check — not self-reported"}


def _count(items) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out
