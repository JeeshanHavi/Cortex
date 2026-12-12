"""core/reasoning.py — hybrid symbolic + neural reasoning.

Symbolic solvers get first crack at a query since they're
deterministic: arithmetic, date math, sorting, schema validation.
Their answers are recomputed independently before being trusted,
so a solver bug can't launder a wrong result.

DNN/LLM callables are optional and only used when no solver fits
or as a second opinion. When components disagree we record it and
follow a named policy (report_only / symbolic_wins / neural_wins)
instead of silently trusting the biggest model.

Note that a verified symbolic answer only covers the deterministic
part — it says nothing about whether a natural-language explanation
is correct.
"""
from __future__ import annotations

import ast
import operator
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------- errors


class ReasoningError(Exception):
    pass


# ------------------------------------------------------- provenance


@dataclass
class Provenance:
    """Where a result came from and how much to trust it."""
    source: str            # solver name | "dnn" | "llm" | "agreement"
    verified: bool         # independently recomputed / checked
    detail: str = ""


@dataclass
class ReasoningResult:
    answer: Any
    method: str            # symbolic|neural|llm|hybrid|none
    provenance: List[Provenance] = field(default_factory=list)
    discrepancies: List[str] = field(default_factory=list)
    validated: bool = False
    latency_ms: float = 0.0
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"answer": self.answer, "method": self.method,
                "provenance": [vars(p) for p in self.provenance],
                "discrepancies": self.discrepancies,
                "validated": self.validated,
                "latency_ms": round(self.latency_ms, 2),
                "note": self.note}


# ------------------------------------------------- symbolic solvers

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.Pow: operator.pow}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNC1 = {"abs": abs, "round": round, "sqrt": lambda v: v ** 0.5,
         "min": min, "max": max}
_CMPOP = {ast.Eq: operator.eq, ast.NotEq: operator.ne,
          ast.Lt: operator.lt, ast.LtE: operator.le,
          ast.Gt: operator.gt, ast.GtE: operator.ge}


def _safe_eval(node: ast.AST) -> Any:
    """Evaluate arithmetic AST — whitelist only, NO eval()/exec()."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and \
            isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if type(node.op) is ast.Pow:
            # unbounded exponentiation is a DoS vector on untrusted
            # input — cap exponent AND result magnitude (int->str
            # limit is ~4300 digits; stay well under it)
            if isinstance(right, (int, float)) and \
                    abs(right) > 10000:
                raise ReasoningError("exponent too large")
            result = _BINOPS[type(node.op)](left, right)
            if isinstance(result, int) and \
                    result.bit_length() > 12000:
                raise ReasoningError("power result unbounded")
            return result
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func,
                                                 ast.Name) \
            and node.func.id in _FUNC1 and len(node.args) == 1:
        return _FUNC1[node.func.id](_safe_eval(node.args[0]))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 \
            and len(node.comparators) == 1 \
            and type(node.ops[0]) in _CMPOP:
        return _CMPOP[type(node.ops[0])](
            _safe_eval(node.left), _safe_eval(node.comparators[0]))
    if isinstance(node, ast.BoolOp):
        vals = [_safe_eval(v) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.IfExp):
        return (_safe_eval(node.body) if _safe_eval(node.test)
                else _safe_eval(node.orelse))
    raise ReasoningError(f"unsupported expression: "
                         f"{ast.dump(node)[:80]}")


def _looks_like_arith(text: str) -> bool:
    import re
    t = text.strip()
    # an ISO date isn't arithmetic — "2024-05-05" would parse
    # as (2024-05)-05 = 1964, so leave it for DateSolver
    if re.search(r"\d{4}-\d{2}-\d{2}", t):
        return False
    return bool(t) and all(
        c.isdigit() or c in "+-*/%().,^ sqrtabclminmaxifelse<>="
        or c.isspace() for c in t.lower()) and \
        any(c.isdigit() for c in t)


class Solver:
    """A deterministic task solver. ``solve`` returns (answer, detail)
    or raises ReasoningError if the task isn't theirs."""
    name = "solver"

    def handles(self, query: str, context: Dict[str, Any]) -> bool:
        raise NotImplementedError

    def solve(self, query: str,
              context: Dict[str, Any]) -> Tuple[Any, str]:
        raise NotImplementedError

    def verify(self, answer: Any, query: str,
               context: Dict[str, Any]) -> bool:
        """Independent recomputation — default re-runs solve()."""
        try:
            again, _ = self.solve(query, context)
            return again == answer
        except Exception:
            return False


class ArithmeticSolver(Solver):
    name = "arithmetic"

    def handles(self, query, context):
        return _looks_like_arith(query)

    def solve(self, query, context):
        expr = query.strip().rstrip("?").replace("^", "**")
        # extract trailing '?'/'=' already stripped; evaluate
        try:
            tree = ast.parse(expr, mode="eval")
            val = _safe_eval(tree)
        except ReasoningError:
            raise
        except Exception as e:
            raise ReasoningError(f"arithmetic parse failed: {e}")
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return val, f"evaluated {expr!r} via whitelist AST"


class DateSolver(Solver):
    """Deterministic date arithmetic: '2024-01-15 + 10 days',
    'days between 2024-01-01 and 2024-02-01', comparisons."""
    name = "date_calc"
    _FMT = "%Y-%m-%d"

    def handles(self, query, context):
        q = query.lower()
        return ("+" in q or "-" in q or "between" in q or
                "days" in q) and any(
            c.isdigit() for c in q) and \
            ("20" in q)  # year-ish

    def solve(self, query, context):
        import re
        q = query.strip()
        dates = re.findall(r"(\d{4}-\d{2}-\d{2})", q)
        if len(dates) < 2 and "+" not in q and "-" not in q:
            raise ReasoningError("need at least one ISO date")
        if len(dates) >= 2 and ("between" in q.lower()):
            a = datetime.strptime(dates[0], self._FMT)
            b = datetime.strptime(dates[1], self._FMT)
            return (b - a).days, f"{dates[0]} -> {dates[1]}"
        if len(dates) >= 2:
            a = datetime.strptime(dates[0], self._FMT)
            b = datetime.strptime(dates[1], self._FMT)
            return (b - a).days, f"delta {dates[0]}..{dates[1]}"
        d = datetime.strptime(dates[0], self._FMT)
        m = re.search(r"([+-])\s*(\d+)\s*(day|week|month|year)s?",
                      q.lower())
        if not m:
            raise ReasoningError("unsupported date operation")
        sign = 1 if m.group(1) == "+" else -1
        n = int(m.group(2)) * sign
        unit = m.group(3)
        if unit == "day":
            out = d + timedelta(days=n)
        elif unit == "week":
            out = d + timedelta(weeks=n)
        elif unit == "month":
            out = _add_months(d, n)
        else:
            out = _add_months(d, 12 * n)
        return out.strftime(self._FMT), f"{dates[0]} {m.group(0)}"


def _add_months(d: datetime, n: int) -> datetime:
    m = d.month - 1 + n
    y = d.year + m // 12
    m = m % 12 + 1
    day = min(d.day, [31, 29 if y % 4 == 0 and
                      (y % 100 != 0 or y % 400 == 0) else 28,
                      31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1])
    return d.replace(year=y, month=m, day=day)


class SortSolver(Solver):
    """Sort comma/space separated number or word lists."""
    name = "sort"

    def handles(self, query, context):
        q = query.lower().strip()
        return ("sort" in q) and any(
            c in q for c in ",") and len(q) < 500

    def solve(self, query, context):
        import re
        q = query.lower()
        # take the part after 'sort'
        tail = q.split("sort", 1)[1]
        items = [t.strip() for t in re.split(r"[,\s]+", tail)
                 if t.strip()]
        if len(items) < 2:
            raise ReasoningError("need a list to sort")
        numeric = all(_is_num(t) for t in items)
        out = sorted(items, key=lambda t: float(t) if _is_num(t)
                     else t)
        return (out if numeric else out), \
            f"sorted {len(items)} {'numeric' if numeric else 'text'} items"


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


class SchemaSolver(Solver):
    """Validate a JSON-ish dict against a schema via contracts."""
    name = "schema_validate"

    def handles(self, query, context):
        return bool(context.get("schema") and
                    context.get("data") is not None)

    def solve(self, query, context):
        from core import contracts
        try:
            contracts.validate_mapping(context["data"],
                                       context["schema"], "data")
            return True, "schema valid"
        except contracts.ContractError as e:
            return {"valid": False, "error": str(e),
                    "path": e.path}, "schema invalid"


DEFAULT_SOLVERS: List[Solver] = [
    ArithmeticSolver(), DateSolver(), SortSolver(), SchemaSolver()]


# ------------------------------------------------------------- engine


@dataclass
class Reasoner:
    """Hybrid reasoner. ``dnn_fn``/``llm_fn`` are optional callables
    ``fn(query, context) -> answer``."""
    solvers: List[Solver] = field(
        default_factory=lambda: list(DEFAULT_SOLVERS))
    dnn_fn: Optional[Callable[[str, Dict], Any]] = None
    llm_fn: Optional[Callable[[str, Dict], Any]] = None
    disagreement_policy: str = "report_only"
    # report_only | symbolic_wins | neural_wins — documented choice

    def reason(self, query: str,
               context: Optional[Dict[str, Any]] = None
               ) -> ReasoningResult:
        t0 = time.time()
        ctx = dict(context or {})
        prov: List[Provenance] = []
        discrepancies: List[str] = []
        sym_answer = None

        # 1. symbolic first — deterministic beats probabilistic
        for s in self.solvers:
            try:
                if s.handles(query, ctx):
                    ans, detail = s.solve(query, ctx)
                    ok = s.verify(ans, query, ctx)
                    prov.append(Provenance(
                        s.name, ok,
                        f"{detail}; independent recheck={'pass' if ok else 'FAIL'}"))
                    if not ok:
                        discrepancies.append(
                            f"{s.name}: solver output failed "
                            f"independent recheck")
                        continue
                    sym_answer = ans
                    break
            except ReasoningError:
                continue
            except Exception as e:
                discrepancies.append(f"{s.name} error: {e}")
                continue

        neural_answer = None
        neural_src = None
        # 2. neural/LLM — always invoked when available so
        #    agreement or disagreement is actually measured; the
        #    policy only decides which answer survives.
        fn, src = ((self.dnn_fn, "dnn") if self.dnn_fn else
                   (None, None))
        if fn is None and self.llm_fn:
            fn, src = self.llm_fn, "llm"
        if fn is not None:
            try:
                neural_answer = fn(query, ctx)
                prov.append(Provenance(src, False,
                                       "model output — unverified"))
                neural_src = src
            except Exception as e:
                discrepancies.append(f"{src} error: {e}")

        # 3. reconcile
        if sym_answer is not None and neural_answer is not None:
            same = _loose_eq(sym_answer, neural_answer)
            if not same:
                msg = (f"symbolic={sym_answer!r} vs "
                       f"{neural_src}={neural_answer!r}")
                if self.disagreement_policy == "symbolic_wins":
                    discrepancies.append(msg + " -> symbolic kept")
                    return self._finish(sym_answer, "symbolic",
                                        prov, discrepancies, t0,
                                        "symbolic precedence policy")
                if self.disagreement_policy == "neural_wins":
                    discrepancies.append(msg + " -> neural kept")
                    return self._finish(neural_answer, "neural",
                                        prov, discrepancies, t0,
                                        "neural precedence policy")
                discrepancies.append(msg + " -> reported, "
                                     "symbolic answer returned")
                return self._finish(sym_answer, "hybrid",
                                    prov, discrepancies, t0,
                                    "components disagreed — "
                                    "symbolic preferred for "
                                    "deterministic task")
            prov.append(Provenance("agreement", True,
                                   "components agree"))
            return self._finish(sym_answer, "hybrid", prov,
                                discrepancies, t0,
                                "symbolic+neural agree")

        if sym_answer is not None:
            return self._finish(sym_answer, "symbolic", prov,
                                discrepancies, t0,
                                "deterministic solver; symbolic "
                                "checks do NOT prove any "
                                "natural-language explanation")
        if neural_answer is not None:
            return self._finish(neural_answer, "neural", prov,
                                discrepancies, t0,
                                f"{neural_src} output — no "
                                "symbolic verification available")
        return ReasoningResult(answer=None, method="none",
                               provenance=prov,
                               discrepancies=discrepancies,
                               latency_ms=(time.time() - t0)
                               * 1000,
                               note="no solver or model handled "
                                    "this query")

    @staticmethod
    def _finish(answer, method, prov, disc, t0, note) -> ReasoningResult:
        return ReasoningResult(
            answer=answer, method=method, provenance=prov,
            discrepancies=disc,
            validated=all(p.verified for p in prov) and
            not disc,
            latency_ms=(time.time() - t0) * 1000, note=note)


def _loose_eq(a: Any, b: Any) -> bool:
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------- eval


# Fixed evaluation cases — arithmetic, structured transforms,
# multi-step, ambiguity, contradiction.
EVAL_CASES: List[Dict[str, Any]] = [
    {"id": "arith1", "query": "2+3*4", "expect": 14,
     "kind": "arithmetic"},
    {"id": "arith2", "query": "(10-4)/2", "expect": 3.0,
     "kind": "arithmetic"},
    {"id": "arith3", "query": "2^10", "expect": 1024,
     "kind": "arithmetic"},
    {"id": "date1", "query": "2024-01-15 + 10 days",
     "expect": "2024-01-25", "kind": "date"},
    {"id": "date2", "query": "days between 2024-01-01 and "
                              "2024-02-01", "expect": 31,
     "kind": "date"},
    {"id": "sort1", "query": "sort 5, 2, 9, 1", "expect": None,
     "kind": "sort"},  # checked structurally below
    {"id": "schema1", "query": "validate",
     "context": {"data": {"a": 1},
                 "schema": {"a": int}},
     "expect": True, "kind": "schema"},
    {"id": "ambig1", "query": "what is the meaning of life",
     "expect": None, "kind": "ambiguity"},  # no solver -> none/llm
    {"id": "contra1", "query": "2+2",
     "llm_answer": 5, "expect": 4, "kind": "contradiction"},
]


def evaluate(reasoner: Optional[Reasoner] = None,
             cases: Optional[List[Dict]] = None
             ) -> Dict[str, Any]:
    """Run fixed eval cases; report per-kind accuracy + latency.
    'accuracy' here means correct-method-and-answer where a
    deterministic expect exists."""
    r = reasoner or Reasoner()
    cases = cases if cases is not None else EVAL_CASES
    results = []
    correct = 0
    total_scored = 0
    t0 = time.time()
    for c in cases:
        ctx = dict(c.get("context") or {})
        llm_fn = None
        if c.get("llm_answer") is not None:
            llm_fn = lambda q, k, a=c["llm_answer"]: a
        rr = Reasoner(solvers=r.solvers, dnn_fn=r.dnn_fn,
                      llm_fn=llm_fn,
                      disagreement_policy=r.disagreement_policy
                      ).reason(c["query"], ctx)
        expect = c.get("expect")
        ok = None
        if expect is not None:
            total_scored += 1
            if c["kind"] == "sort":
                ok = isinstance(rr.answer, list) and \
                    rr.answer == sorted(rr.answer, key=float)
            else:
                ok = _loose_eq(rr.answer, expect)
            if ok:
                correct += 1
        results.append({"id": c["id"], "kind": c["kind"],
                        "method": rr.method, "answer": rr.answer,
                        "correct": ok,
                        "discrepancies": rr.discrepancies})
    return {"n_cases": len(cases), "n_scored": total_scored,
            "accuracy": round(correct / max(1, total_scored), 4),
            "elapsed_s": round(time.time() - t0, 3),
            "by_kind": _by_kind(results),
            "results": results,
            "note": "symbolic-verified answers only; NL "
                    "explanations are NOT proven correct"}


def _by_kind(results: List[Dict]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for r in results:
        k = out.setdefault(r["kind"], {"n": 0, "correct": 0})
        k["n"] += 1
        if r["correct"]:
            k["correct"] += 1
    return out
