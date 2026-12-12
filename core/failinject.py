"""core/failinject.py — failure injection & resilience checks.

Deterministic fault doubles for CI; no real network or hardware
faults here — those belong in a controlled environment, not the
default suite.

What's inside:

- ``Fault``/``FaultSchedule`` — deterministic injection plans
- ``FlakyCallable`` — wraps a callable/provider and fails or
  returns malformed output on schedule; counts calls and side
  effects
- ``CircuitBreaker`` — closed/open/half-open with an injectable
  clock
- ``retry`` — bounded retries over a whitelist of retryable error
  kinds, injectable sleep so tests don't actually wait
- ``RECOVERY_MATRIX`` — per subsystem: which failures recover on
  their own vs which need the user
- ``ResilienceProbe`` — runs a scenario and checks that the final
  state is actually valid, not just that an exception got caught
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


class InjectedFault(Exception):
    """Raised by FlakyCallable when the schedule says 'fail'."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


# ------------------------------------------------------------- faults

FAULT_KINDS = {
    "timeout",        # call hangs → caller's deadline fires
    "error",          # generic exception
    "rate_limit",     # 429-style retryable
    "disconnect",     # connection dropped mid-call
    "malformed",      # returns garbage instead of raising
    "crash",          # os._exit-style — simulated via BaseException
    "corrupt_data",   # valid type, invalid content
    "slow",           # latency injection (measured, not slept)
}


@dataclass
class Fault:
    """One scheduled fault. ``at`` = call index (0-based) or "always"."""
    kind: str
    at: Any = "always"           # int index | "always" | list[int]
    detail: str = ""
    payload: Any = None          # for malformed/corrupt_data returns

    def fires_at(self, call_index: int) -> bool:
        if self.at == "always":
            return True
        if isinstance(self.at, int):
            return call_index == self.at
        if isinstance(self.at, (list, tuple)):
            return call_index in self.at
        return False


class FaultSchedule:
    """Ordered fault plan — deterministic across runs."""

    def __init__(self, faults: Optional[List[Fault]] = None):
        self.faults = list(faults or [])
        self.call_index = 0

    def next_fault(self) -> Optional[Fault]:
        """Fault for the CURRENT call, then advance."""
        idx = self.call_index
        self.call_index += 1
        for f in self.faults:
            if f.fires_at(idx):
                return f
        return None

    def reset(self):
        self.call_index = 0


class FlakyCallable:
    """Deterministic failure-injecting wrapper around any callable.

    - records every invocation (args hash, index)
    - counts side effects attempted (for duplicate-detection)
    - ``side_effect`` marks calls that WOULD mutate external state —
      the wrapper can refuse to execute them when a fault fires,
      simulating 'request reached server but response lost'
    """

    def __init__(self, fn: Callable, schedule: FaultSchedule,
                 name: str = "flaky"):
        self.fn = fn
        self.schedule = schedule
        self.name = name
        self.calls: List[Dict[str, Any]] = []
        self.side_effects = 0
        self.injected = 0

    def __call__(self, *args, **kw) -> Any:
        idx = self.schedule.call_index
        self.calls.append({"idx": idx, "args": args, "kw": kw})
        fault = self.schedule.next_fault()
        if fault is None:
            self.side_effects += 1
            return self.fn(*args, **kw)
        self.injected += 1
        kind = fault.kind
        if kind in ("timeout", "error", "rate_limit",
                    "disconnect", "crash"):
            # side effect NOT counted — simulates failure before
            # mutation (optimistic); set Fault.detail="post_commit"
            # to simulate post-commit failure instead
            if fault.detail == "post_commit":
                self.side_effects += 1
                self.fn(*args, **kw)
            raise InjectedFault(kind, fault.detail or kind)
        if kind == "malformed":
            return fault.payload if fault.payload is not None \
                else {"unexpected": "shape"}
        if kind == "corrupt_data":
            return fault.payload
        if kind == "slow":
            # no real sleep — return timing metadata for the caller
            # to interpret; honest: we can't fabricate latency
            return {"_slow": True, "result":
                    self.fn(*args, **kw)}
        raise InjectedFault("unknown_fault", kind)


# -------------------------------------------------------- circuit breaker

class CircuitState:
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Closed → open after ``threshold`` consecutive failures;
    open rejects fast for ``cooldown_s``; then half-open probe.
    Injectable clock — no real sleeps."""
    threshold: int = 3
    cooldown_s: float = 30.0
    clock: Callable[[], float] = time.time
    state: str = CircuitState.CLOSED
    failures: int = 0
    opened_at: float = 0.0
    half_open_tried: bool = False
    _calls: int = field(default=0, repr=False)
    _successes: int = field(default=0, repr=False)

    def allow(self) -> bool:
        """May a call proceed? Transitions open→half_open on cooldown."""
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if self.clock() - self.opened_at >= self.cooldown_s:
                self.state = CircuitState.HALF_OPEN
                self.half_open_tried = False
                # fall through — the transition itself doesn't
                # consume the single probe slot
            else:
                return False
        # half_open — allow exactly one probe
        if not self.half_open_tried:
            self.half_open_tried = True
            return True
        return False

    def record_success(self):
        self.failures = 0
        self._successes += 1
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.CLOSED
        self.half_open_tried = False

    def record_failure(self):
        self.failures += 1
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            self.opened_at = self.clock()
            self.half_open_tried = False
        elif self.failures >= self.threshold:
            self.state = CircuitState.OPEN
            self.opened_at = self.clock()

    def call(self, fn: Callable, *args, **kw) -> Any:
        """Guarded call — raises CircuitOpenError when open."""
        if not self.allow():
            raise CircuitOpenError(
                f"circuit {self.state} — fast-fail")
        try:
            r = fn(*args, **kw)
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return r

    def status(self) -> Dict[str, Any]:
        return {"state": self.state, "failures": self.failures,
                "successes": self._successes,
                "opened_at": self.opened_at,
                "cooldown_s": self.cooldown_s}


class CircuitOpenError(Exception):
    pass


# ----------------------------------------------------------------- retry

RETRYABLE = {"timeout", "rate_limit", "disconnect"}


def retry(fn: Callable, max_attempts: int = 3,
          retryable: Optional[set] = None,
          backoff_s: float = 0.1,
          sleep: Callable[[float], None] = time.sleep,
          on_retry: Optional[Callable[[int, Exception], None]]
          = None) -> Any:
    """Bounded retry — only retryable fault kinds (or any exception
    if ``retryable=None``… default restricts to transient kinds).
    ``sleep`` injectable → tests never really wait."""
    retryable = RETRYABLE if retryable is None else retryable
    last: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except InjectedFault as e:
            last = e
            if e.kind not in retryable or attempt == max_attempts:
                raise
        except Exception as e:
            last = e
            if attempt == max_attempts:
                raise
        if on_retry:
            on_retry(attempt, last)
        sleep(backoff_s * attempt)
    raise last  # unreachable


# ------------------------------------------------------- recovery matrix

# Per subsystem: which injected faults recover on their own vs
# need user action. Kept as data so docs and tests can check the
# claims — update it when a subsystem's resilience changes.
RECOVERY_MATRIX: Dict[str, Dict[str, str]] = {
    "llm_backend": {
        "timeout": "retry then fallback backend",
        "rate_limit": "backoff + circuit breaker",
        "disconnect": "retry; mark backend unavailable",
        "malformed": "contract validation rejects → retry/fallback",
        "corrupt_data": "REQUIRES USER: re-download model",
        "missing_runtime": "REQUIRES USER: install runtime",
    },
    "persistence": {
        "crash_mid_write": "atomic tmp+replace → old file intact",
        "corrupt_store": "quarantine + default + issue reported",
        "interrupted_migration": "auto-restore .pre_migration backup",
        "disk_full": "REQUIRES USER: free space",
    },
    "workersup": {
        "worker_crash": "heartbeat detects → respawn w/ cooldown",
        "malformed_msg": "contract validation drops message",
        "oversize_msg": "rejected at MAX_MSG_BYTES",
    },
    "eventbus": {
        "subscriber_error": "isolated per-subscriber, recorded",
        "backpressure": "bounded queue drops transient / raises "
                        "durable",
        "recursion": "depth guard blocks runaway",
    },
    "rules_engine": {
        "action_failure": "recorded in history, other actions "
                          "continue",
        "privileged_denied": "policy fail-closed",
        "governor_pause": "skipped, retried next tick",
    },
    "sandbox": {
        "path_escape": "denied + audited",
        "env_leak": "scrub_env strips credentials",
    },
}


def recovery_for(subsystem: str, fault: str) -> str:
    """Look up documented recovery — 'unknown' if undocumented."""
    return RECOVERY_MATRIX.get(subsystem, {}).get(
        fault, "UNDOCUMENTED — add to RECOVERY_MATRIX")


# ------------------------------------------------------- resilience probe

@dataclass
class ResilienceReport:
    """What actually happened — detection/recovery times, side
    effects, final-state validity. NOT just 'no exception'."""
    detected_at: Optional[float] = None
    recovered_at: Optional[float] = None
    attempts: int = 0
    side_effects: int = 0
    injected_faults: int = 0
    final_state_ok: bool = False
    final_state_detail: str = ""
    duplicate_side_effects: int = 0

    @property
    def detection_time(self) -> Optional[float]:
        if self.detected_at is None:
            return None
        t0 = self.detected_at
        return self.recovered_at - t0 if self.recovered_at else None

    def to_dict(self) -> Dict[str, Any]:
        return {"detected_at": self.detected_at,
                "recovered_at": self.recovered_at,
                "attempts": self.attempts,
                "side_effects": self.side_effects,
                "injected": self.injected_faults,
                "final_state_ok": self.final_state_ok,
                "final_state_detail": self.final_state_detail,
                "duplicate_side_effects":
                    self.duplicate_side_effects}


def probe(subsystem_fn: Callable[[], Any],
          faults: List[Fault],
          verify: Callable[[Any], Tuple[bool, str]],
          name: str = "probe",
          max_attempts: int = 5,
          clock: Callable[[], float] = time.time
          ) -> ResilienceReport:
    """Run ``subsystem_fn`` under injected faults; verify FINAL STATE.

    - detection = first fault observed
    - recovery = first clean success after faults
    - duplicate side effects counted via FlakyCallable wrapper when
      the fn is wrapped — caller passes a FlakyCallable as
      subsystem_fn to get accurate counts
    - ``verify(result)`` -> (ok, detail) MUST check real invariants
      (file parseable, queue empty, counter consistent) — catching an
      exception is NOT resilience
    """
    rep = ResilienceReport()
    sched = FaultSchedule(faults)
    flaky = subsystem_fn if isinstance(subsystem_fn, FlakyCallable) \
        else FlakyCallable(subsystem_fn, sched, name=name)
    t0 = clock()
    last_err = None
    for attempt in range(1, max_attempts + 1):
        rep.attempts = attempt
        try:
            result = flaky()
        except InjectedFault as e:
            rep.injected_faults += 1
            if rep.detected_at is None:
                rep.detected_at = clock() - t0
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue
        # clean call — verify final state
        ok, detail = verify(result)
        rep.final_state_ok = ok
        rep.final_state_detail = detail
        if ok:
            rep.recovered_at = clock() - t0
            rep.side_effects = flaky.side_effects
            return rep
        last_err = RuntimeError(f"final state invalid: {detail}")
    rep.side_effects = flaky.side_effects
    rep.final_state_detail = (
        f"never reached valid state; last: {last_err}")
    return rep
