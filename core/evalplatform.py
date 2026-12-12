"""core/evalplatform.py — evaluation & regression benchmark platform.

Sits on top of task runners like brain.evaluation: this module owns
the platform side — suites, versioned baselines, per-category
reporting, pairwise comparison, error categorization, and explicit
acceptance criteria.

A few ground rules:

- New evaluations are just registered Suites; the runner and
  reporter don't change.
- There's no composite score. Every category reports its own
  metrics so one bad area can't hide behind a good average.
- Model-based scorers are flagged ``imperfect_evaluator`` — they're
  heuristics, not ground truth.
- Promoting a model/runtime/routing change requires declared
  AcceptanceCriteria, checked per category, not just on average.
- Benchmark inputs are marked ``train_disjoint``; suites used for
  training must not reuse them.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import paths

BASELINE_DIR = paths.DATA_DIR / "evalplatform"


class EvalError(Exception):
    pass


# ------------------------------------------------------------- model

ScoreFn = Callable[[Any, Any], Dict[str, Any]]
# scorer(input, output) -> {"score": float, "category": str,
#                           "error": str|None, "imperfect": bool}


@dataclass
class EvalTask:
    id: str
    inputs: List[Any]
    scorer: ScoreFn
    category: str = "general"
    train_disjoint: bool = True


@dataclass
class Suite:
    """A versioned benchmark suite — fixed inputs, declared
    scorers, category labels."""
    name: str
    version: int
    tasks: List[EvalTask]

    def validate(self) -> None:
        if not self.name or self.version < 1:
            raise EvalError("suite needs name + version >= 1")
        if not self.tasks:
            raise EvalError("suite has no tasks")
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise EvalError("duplicate task ids")
        for t in self.tasks:
            if not t.inputs:
                raise EvalError(f"task {t.id} has no fixed inputs")
            if not t.train_disjoint:
                raise EvalError(
                    f"task {t.id} not marked train_disjoint — "
                    "benchmark data must stay out of training")


class SuiteRegistry:
    """Pluggable suite registration — adding evals never touches
    the runner or reporter."""

    def __init__(self):
        self._suites: Dict[str, Suite] = {}

    def register(self, suite: Suite) -> Suite:
        suite.validate()
        key = f"{suite.name}@v{suite.version}"
        if key in self._suites:
            raise EvalError(f"suite {key} already registered")
        self._suites[key] = suite
        return suite

    def get(self, name: str, version: Optional[int] = None
            ) -> Suite:
        if version is not None:
            key = f"{name}@v{version}"
            if key not in self._suites:
                raise EvalError(f"unknown suite {key}")
            return self._suites[key]
        matches = [s for k, s in self._suites.items()
                   if k.startswith(name + "@")]
        if not matches:
            raise EvalError(f"unknown suite {name!r}")
        return max(matches, key=lambda s: s.version)

    def list(self) -> List[str]:
        return sorted(self._suites)


# ------------------------------------------------------------- run


@dataclass
class TaskResult:
    task_id: str
    category: str
    input_index: int
    score: Optional[float]
    latency_ms: float
    error: str = ""
    error_category: str = ""     # timeout|format|incorrect|
                                 # refusal|crash|none
    imperfect_evaluator: bool = False


@dataclass
class RunReport:
    suite: str
    suite_version: int
    target: str
    per_category: Dict[str, Dict[str, Any]] = field(
        default_factory=dict)
    tasks: List[TaskResult] = field(default_factory=list)
    elapsed_s: float = 0.0
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"suite": self.suite,
                "suite_version": self.suite_version,
                "target": self.target,
                "per_category": self.per_category,
                "n_tasks": len(self.tasks),
                "elapsed_s": self.elapsed_s,
                "note": self.note}


def _classify_error(exc: Exception, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    name = type(exc).__name__.lower()
    if "format" in name or "json" in name or "parse" in name:
        return "format"
    if "refus" in name or "policy" in name or "permission" in name:
        return "refusal"
    return "crash"


def run_suite(suite: Suite, target: str,
              fn: Callable[[Any], Any],
              timeout_s: float = 30.0,
              ) -> RunReport:
    """Execute every task input through ``fn`` and score it.

    ``fn`` is the system under test (model, pipeline, classifier...).
    Scoring is per-task via the suite's declared scorer — never a
    hidden composite."""
    suite.validate()
    rep = RunReport(suite=suite.name, suite_version=suite.version,
                    target=target,
                    note="per-category metrics only — no composite "
                         "score; imperfect_evaluator flags "
                         "model-based scorers")
    t0 = time.time()
    for task in suite.tasks:
        for i, inp in enumerate(task.inputs):
            tr = TaskResult(task_id=task.id, category=task.category,
                            input_index=i, score=None,
                            latency_ms=0.0)
            ts = time.time()
            try:
                out = _call_with_timeout(fn, inp, timeout_s)
                sc = task.scorer(inp, out)
                tr.score = sc.get("score")
                tr.imperfect_evaluator = bool(
                    sc.get("imperfect", False))
                if sc.get("error"):
                    tr.error = str(sc["error"])[:200]
                    tr.error_category = sc.get(
                        "error_category", "incorrect")
            except TimeoutError:
                tr.error = f"exceeded {timeout_s}s"
                tr.error_category = "timeout"
            except Exception as e:
                tr.error = f"{type(e).__name__}: {e}"[:200]
                tr.error_category = _classify_error(e, False)
            tr.latency_ms = round((time.time() - ts) * 1000, 1)
            rep.tasks.append(tr)
    rep.elapsed_s = round(time.time() - t0, 2)
    rep.per_category = _aggregate(rep.tasks)
    return rep


def _call_with_timeout(fn, inp, timeout_s):
    """Soft timeout — runs fn in a thread; on timeout raises
    TimeoutError. The thread may linger (documented) but the
    report records the timeout honestly."""
    import threading
    box: Dict[str, Any] = {}

    def work():
        try:
            box["out"] = fn(inp)
        except Exception as e:  # noqa: BLE001
            box["err"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError()
    if "err" in box:
        raise box["err"]
    return box.get("out")


def _aggregate(tasks: List[TaskResult]
               ) -> Dict[str, Dict[str, Any]]:
    """Per-category metrics — accuracy, error rate by class,
    latency p50/p95, imperfect-evaluator share."""
    cats: Dict[str, List[TaskResult]] = {}
    for t in tasks:
        cats.setdefault(t.category, []).append(t)
    out = {}
    for cat, ts in cats.items():
        scored = [t for t in ts if t.score is not None]
        errs: Dict[str, int] = {}
        for t in ts:
            if t.error_category:
                errs[t.error_category] = \
                    errs.get(t.error_category, 0) + 1
        lat = sorted(t.latency_ms for t in ts)
        out[cat] = {
            "n": len(ts),
            "scored": len(scored),
            # errors and crashes count as failures too — they
            # shouldn't quietly leave the denominator
            "accuracy": round(
                sum(1 for t in ts
                    if t.score is not None and t.score >= 1.0) /
                max(1, len(ts)), 4),
            "scored_accuracy": round(
                sum(1 for t in scored if t.score >= 1.0) /
                max(1, len(scored)), 4) if scored else None,
            "mean_score": round(
                statistics.mean(t.score for t in scored), 4)
            if scored else None,
            "errors": errs,
            "error_rate": round(
                sum(1 for t in ts if t.error_category) /
                max(1, len(ts)), 4),
            "latency_p50_ms": _pct(lat, 50),
            "latency_p95_ms": _pct(lat, 95),
            "imperfect_evaluator_share": round(
                sum(1 for t in ts if t.imperfect_evaluator) /
                max(1, len(ts)), 4),
        }
    return out


def _pct(sorted_vals: List[float], p: float) -> Optional[float]:
    if not sorted_vals:
        return None
    k = max(0, min(len(sorted_vals) - 1,
                   math.ceil(p / 100 * len(sorted_vals)) - 1))
    return sorted_vals[k]


# ------------------------------------------------- baselines & gates


def _baseline_path(suite: str, version: int,
                   target: str) -> Path:
    d = BASELINE_DIR / suite
    d.mkdir(parents=True, exist_ok=True)
    return d / f"v{version}_{target}.json"


def save_baseline(report: RunReport) -> Path:
    """Store a run as the versioned baseline for its
    (suite, target) pair."""
    p = _baseline_path(report.suite, report.suite_version,
                       report.target)
    p.write_text(json.dumps(report.to_dict() | {
        "per_category": report.per_category,
        "saved_at": time.time()}, indent=2), encoding="utf-8")
    return p


def load_baseline(suite: str, version: int,
                  target: str) -> Optional[Dict[str, Any]]:
    p = _baseline_path(suite, version, target)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@dataclass
class AcceptanceCriteria:
    """Explicit gate — declared BEFORE comparing. Every listed
    category must pass its own thresholds; a good mean cannot hide
    a failing category."""
    min_accuracy: Dict[str, float] = field(default_factory=dict)
    max_error_rate: Dict[str, float] = field(default_factory=dict)
    max_latency_p95_ms: Dict[str, float] = field(default_factory=dict)
    require_no_regression: bool = True

    def check(self, rep: RunReport,
              baseline: Optional[Dict[str, Any]] = None
              ) -> Dict[str, Any]:
        """Returns {accepted, failures[], per_category_check{}}."""
        failures: List[str] = []
        checks: Dict[str, Any] = {}
        cats = rep.per_category
        for cat, m in cats.items():
            ok = True
            why = []
            need_acc = self.min_accuracy.get(cat)
            if need_acc is not None:
                acc = m.get("accuracy") or 0.0
                if acc < need_acc:
                    ok = False
                    why.append(f"accuracy {acc} < {need_acc}")
            need_err = self.max_error_rate.get(cat)
            if need_err is not None:
                er = m.get("error_rate") or 0.0
                if er > need_err:
                    ok = False
                    why.append(f"error_rate {er} > {need_err}")
            need_lat = self.max_latency_p95_ms.get(cat)
            if need_lat is not None:
                lat = m.get("latency_p95_ms")
                if lat is not None and lat > need_lat:
                    ok = False
                    why.append(f"p95 {lat}ms > {need_lat}ms")
            if self.require_no_regression and baseline:
                bcat = (baseline.get("per_category") or {}).get(cat)
                if bcat:
                    bacc = bcat.get("accuracy") or 0.0
                    cur = m.get("accuracy") or 0.0
                    # allow tiny noise; >2% absolute drop = regression
                    if cur < bacc - 0.02:
                        ok = False
                        why.append(
                            f"regressed vs baseline "
                            f"{bacc}->{cur}")
            checks[cat] = {"ok": ok, "reasons": why}
            if not ok:
                failures.extend(f"{cat}: {w}" for w in why)
        return {"accepted": not failures, "failures": failures,
                "checks": checks}


# ------------------------------------------------------- comparison


def pairwise(a: RunReport, b: RunReport) -> Dict[str, Any]:
    """Per-task pairwise comparison: win/loss/tie on score,
    plus error-category transitions. Same suite+version required."""
    if a.suite != b.suite or a.suite_version != b.suite_version:
        raise EvalError("pairwise requires same suite+version — "
                        "different configs are not comparable")
    ka = {(t.task_id, t.input_index): t for t in a.tasks}
    kb = {(t.task_id, t.input_index): t for t in b.tasks}
    keys = sorted(set(ka) & set(kb))
    wins = losses = ties = 0
    transitions: Dict[str, int] = {}
    diffs = []
    for k in keys:
        ta, tb = ka[k], kb[k]
        sa = ta.score if ta.score is not None else -1
        sb = tb.score if tb.score is not None else -1
        if sa > sb:
            wins += 1
        elif sa < sb:
            losses += 1
        else:
            ties += 1
        if ta.error_category != tb.error_category:
            key = f"{ta.error_category or 'none'}->" \
                  f"{tb.error_category or 'none'}"
            transitions[key] = transitions.get(key, 0) + 1
        if sa != sb:
            diffs.append(sb - sa)
    # normal-approx CI on mean diff — only meaningful for larger n
    n = len(diffs)
    ci = None
    if n >= 20:
        mean = statistics.mean(diffs)
        sd = statistics.stdev(diffs) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n else 0.0
        ci = [round(mean - 1.96 * se, 4),
              round(mean + 1.96 * se, 4)]
    return {"n_paired": len(keys), "a_wins": wins,
            "b_wins": losses, "ties": ties,
            "mean_diff": round(statistics.mean(diffs), 4)
            if diffs else None,
            "ci95_mean_diff": ci,
            "ci_note": "normal approx — treat as indicative, "
                       "not exact" if ci else
                       "n<20: CI not meaningful, reported raw",
            "error_transitions": transitions}


# --------------------------------------------------------- builtins


def exact_match_scorer(expect: Any) -> ScoreFn:
    """Deterministic scorer factory — exact equality."""
    def score(inp, out):
        ok = out == expect if not isinstance(expect, dict) else \
            out == expect
        return {"score": 1.0 if ok else 0.0,
                "error": None if ok else f"got {out!r}"}
    return score


def contains_scorer(*needles: str) -> ScoreFn:
    def score(inp, out):
        text = str(out)
        missing = [n for n in needles if n.lower()
                   not in text.lower()]
        return {"score": 1.0 if not missing else 0.0,
                "error": None if not missing
                else f"missing {missing}"}
    return score


def json_valid_scorer() -> ScoreFn:
    def score(inp, out):
        try:
            obj = json.loads(out) if isinstance(out, str) else out
            return {"score": 1.0 if isinstance(obj, (dict, list))
                    else 0.0,
                    "error": None}
        except Exception as e:
            return {"score": 0.0, "error": f"invalid JSON: {e}",
                    "error_category": "format"}
    return score


def model_judge_scorer(prompt: str) -> ScoreFn:
    """Model-based evaluator — ALWAYS flagged imperfect. Never
    treat its score as ground truth."""
    def score(inp, out):
        return {"score": 0.5,  # placeholder until wired to a judge
                "imperfect": True,
                "error": "model-judge placeholder — wire a real "
                         "judge before trusting scores"}
    return score
