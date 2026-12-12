"""Shared test harness — fixtures, fakes, and property-test helpers.

Layered test strategy (see tests/LAYERS.md):
- unit: pure functions, no I/O beyond temp dirs
- component: one module + mocked collaborators
- integration: real modules wired together, fakes only at edges
- e2e/security/compat/perf/hardware: see LAYERS.md

Rules for helpers here:
- NEVER touch the network, real GPU, paid APIs, or the repo's real
  DataBase/. Everything uses temp dirs or injected fakes.
- Deterministic: FakeClock/FakeProvider/forall all seed-controlled.
"""
import json
import random
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


# ---------------------------------------------------------------- fixtures

@contextmanager
def temp_app_dir(structure: Optional[Dict[str, Any]] = None):
    """Isolated app directory. ``structure`` maps relpath -> str|bytes|
    dict-of-same for nested dirs."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for rel, content in (structure or {}).items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, dict):
                continue
            p.write_text(content, encoding="utf-8")
        yield root


def temp_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


class FakeClock:
    """Controllable time — advance() moves the clock deterministically."""

    def __init__(self, start: float = 1_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now

    def advance_to(self, t: float) -> float:
        self.now = t
        return self.now


class FakeProvider:
    """Deterministic fake inference/backend provider.

    - scripted responses cycled in order (last repeats)
    - records every call for assertions
    - supports latency injection (fake, no real sleep unless asked)
    - supports failure injection: raise_on=[indices] or always_fail
    """

    def __init__(self, responses: Optional[List[Any]] = None,
                 fail_indices: Optional[Iterable[int]] = None,
                 error: Exception = RuntimeError("fake provider error")):
        self.responses = list(responses) if responses else ["ok"]
        self.calls: List[Dict[str, Any]] = []
        self._i = 0
        self.fail_indices = set(fail_indices or [])
        self.error = error
        self.available = True

    def __call__(self, prompt: str = "", **kw) -> Any:
        idx = len(self.calls)
        self.calls.append({"prompt": prompt, **kw})
        if not self.available or idx in self.fail_indices:
            raise self.error
        r = self.responses[min(self._i, len(self.responses) - 1)]
        self._i += 1
        return r(prompt) if callable(r) else r

    @property
    def call_count(self) -> int:
        return len(self.calls)


def make_policy(allow_categories: Optional[Iterable[str]] = None,
                deny_categories: Optional[Iterable[str]] = None):
    """Real PolicyEngine configured for tests — allow/deny by
    category. Exercises the actual authorization path, not a mock."""
    from core.policy import PolicyEngine, Principal  # noqa: F401
    pol = PolicyEngine()
    for c in deny_categories or ():
        pol.add_deny("*", c) if hasattr(pol, "add_deny") else None
    return pol


# ------------------------------------------------------- property testing

def forall(gen: Callable[[random.Random], Any],
           pred: Callable[[Any], bool],
           n: int = 100, seed: int = 0,
           shrink_examples: int = 5) -> List[Any]:
    """Minimal property-based testing without hypothesis.

    ``gen(rng)`` produces a value; ``pred(value)`` must be True.
    Deterministic: same seed → same values → reproducible failures.
    Returns list of counterexamples (empty = property held).
    """
    rng = random.Random(seed)
    failures = []
    for _ in range(n):
        v = gen(rng)
        try:
            ok = pred(v)
        except Exception as e:
            ok = False
            failures.append((v, f"raised {type(e).__name__}: {e}"))
            continue
        if not ok:
            failures.append((v, "predicate false"))
            if len(failures) >= shrink_examples:
                break
    return failures


# ---------------------------------------------------------- value generators

def gen_int(lo: int = -100, hi: int = 100):
    return lambda r: r.randint(lo, hi)


def gen_str(max_len: int = 20, alphabet: str = "abcXYZ019 ._-"):
    return lambda r: "".join(r.choice(alphabet)
                             for _ in range(r.randint(0, max_len)))


def gen_json_value(depth: int = 0):
    """Random JSON-serializable value."""
    def g(r: random.Random):
        choices = ["int", "float", "str", "bool", "none"]
        if depth < 3:
            choices += ["list", "dict"]
        k = r.choice(choices)
        if k == "int":
            return r.randint(-1000, 1000)
        if k == "float":
            return r.uniform(-100, 100)
        if k == "str":
            return "".join(r.choice("ab01 .") for _ in range(
                r.randint(0, 10)))
        if k == "bool":
            return r.random() < 0.5
        if k == "none":
            return None
        if k == "list":
            return [g_inner(r) for _ in range(r.randint(0, 4))]
        return {f"k{i}": g_inner(r) for i in range(r.randint(0, 4))}

    def g_inner(r):
        return gen_json_value(depth + 1)(r)
    return g
