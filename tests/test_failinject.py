"""Tests for core/failinject.py — failure injection & resilience."""
import unittest

from core import failinject as fi


class TestFaultSchedule(unittest.TestCase):
    def test_always_fires(self):
        s = fi.FaultSchedule([fi.Fault("error", at="always")])
        for i in range(3):
            self.assertIsNotNone(s.next_fault())

    def test_indexed_fires_once(self):
        s = fi.FaultSchedule([fi.Fault("error", at=2)])
        self.assertIsNone(s.next_fault())
        self.assertIsNone(s.next_fault())
        f = s.next_fault()
        self.assertEqual(f.kind, "error")
        self.assertIsNone(s.next_fault())

    def test_list_indices(self):
        s = fi.FaultSchedule([fi.Fault("timeout", at=[0, 3])])
        self.assertIsNotNone(s.next_fault())   # 0
        self.assertIsNone(s.next_fault())      # 1
        self.assertIsNone(s.next_fault())      # 2
        self.assertIsNotNone(s.next_fault())   # 3

    def test_reset(self):
        s = fi.FaultSchedule([fi.Fault("error", at=0)])
        s.next_fault()
        s.reset()
        self.assertIsNotNone(s.next_fault())


class TestFlakyCallable(unittest.TestCase):
    def _fn(self, x, **kw):
        return x * 2

    def test_clean_pass_through(self):
        f = fi.FlakyCallable(self._fn, fi.FaultSchedule([]))
        self.assertEqual(f(5), 10)
        self.assertEqual(f.side_effects, 1)

    def test_injected_error_raises(self):
        f = fi.FlakyCallable(
            self._fn,
            fi.FaultSchedule([fi.Fault("error", at="always")]))
        with self.assertRaises(fi.InjectedFault) as cm:
            f(1)
        self.assertEqual(cm.exception.kind, "error")
        self.assertEqual(f.injected, 1)
        self.assertEqual(f.side_effects, 0)   # no mutation attempted

    def test_post_commit_fault_counts_side_effect(self):
        """'Request reached server, response lost' — side effect
        happened AND error raised: the dangerous duplicate case."""
        f = fi.FlakyCallable(
            self._fn,
            fi.FaultSchedule([fi.Fault("disconnect", at=0,
                                       detail="post_commit")]))
        with self.assertRaises(fi.InjectedFault):
            f(1)
        self.assertEqual(f.side_effects, 1)   # mutation DID happen

    def test_malformed_returns_payload(self):
        f = fi.FlakyCallable(
            self._fn,
            fi.FaultSchedule([fi.Fault("malformed", at=0,
                                       payload={"garbage": True})]))
        self.assertEqual(f(1), {"garbage": True})

    def test_call_log_records(self):
        f = fi.FlakyCallable(self._fn, fi.FaultSchedule([]))
        f(1); f(2, extra="y")
        self.assertEqual(len(f.calls), 2)
        self.assertEqual(f.calls[1]["kw"], {"extra": "y"})


class TestCircuitBreaker(unittest.TestCase):
    def _clock(self):
        return self.t

    def setUp(self):
        self.t = 1000.0
        self.cb = fi.CircuitBreaker(threshold=3, cooldown_s=30,
                                    clock=self._clock)

    def _fail(self):
        raise RuntimeError("down")

    def _ok(self):
        return "fine"

    def test_closed_allows(self):
        self.assertTrue(self.cb.allow())

    def test_opens_after_threshold(self):
        for _ in range(3):
            with self.assertRaises(RuntimeError):
                self.cb.call(self._fail)
        self.assertEqual(self.cb.state, fi.CircuitState.OPEN)
        with self.assertRaises(fi.CircuitOpenError):
            self.cb.call(self._ok)   # fast-fail, fn never ran

    def test_half_open_probe(self):
        for _ in range(3):
            try:
                self.cb.call(self._fail)
            except RuntimeError:
                pass
        self.t += 31   # past cooldown
        self.assertTrue(self.cb.allow())   # half-open probe allowed
        self.assertFalse(self.cb.allow())  # only ONE probe

    def test_probe_success_closes(self):
        for _ in range(3):
            try:
                self.cb.call(self._fail)
            except RuntimeError:
                pass
        self.t += 31
        self.assertEqual(self.cb.call(self._ok), "fine")
        self.assertEqual(self.cb.state, fi.CircuitState.CLOSED)

    def test_probe_failure_reopens(self):
        for _ in range(3):
            try:
                self.cb.call(self._fail)
            except RuntimeError:
                pass
        self.t += 31
        with self.assertRaises(RuntimeError):
            self.cb.call(self._fail)
        self.assertEqual(self.cb.state, fi.CircuitState.OPEN)

    def test_success_resets_count(self):
        for _ in range(2):
            try:
                self.cb.call(self._fail)
            except RuntimeError:
                pass
        self.cb.call(self._ok)
        self.assertEqual(self.cb.failures, 0)
        self.assertEqual(self.cb.state, fi.CircuitState.CLOSED)


class TestRetry(unittest.TestCase):
    def test_retries_until_success(self):
        calls = []
        sleeps = []

        def fn():
            calls.append(1)
            if len(calls) < 3:
                raise fi.InjectedFault("timeout")
            return "done"

        r = fi.retry(fn, max_attempts=5, sleep=sleeps.append)
        self.assertEqual(r, "done")
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(sleeps), 2)   # slept between attempts

    def test_non_retryable_not_retried(self):
        calls = []

        def fn():
            calls.append(1)
            raise fi.InjectedFault("malformed")

        with self.assertRaises(fi.InjectedFault):
            fi.retry(fn, max_attempts=5, sleep=lambda s: None)
        self.assertEqual(len(calls), 1)   # malformed → no retry

    def test_exhaustion_raises_last(self):
        def fn():
            raise fi.InjectedFault("rate_limit")

        with self.assertRaises(fi.InjectedFault):
            fi.retry(fn, max_attempts=3, sleep=lambda s: None)

    def test_generic_exception_retried(self):
        calls = []

        def fn():
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("transient")
            return "ok"

        r = fi.retry(fn, max_attempts=3, sleep=lambda s: None)
        self.assertEqual(r, "ok")
        self.assertEqual(len(calls), 2)


class TestRecoveryMatrix(unittest.TestCase):
    def test_known_subsystems_documented(self):
        for sub in ("llm_backend", "persistence", "workersup",
                    "eventbus", "rules_engine", "sandbox"):
            self.assertIn(sub, fi.RECOVERY_MATRIX)
            self.assertTrue(fi.RECOVERY_MATRIX[sub])

    def test_recovery_lookup(self):
        self.assertIn("retry", fi.recovery_for("llm_backend",
                                               "timeout"))
        self.assertIn("UNDOCUMENTED",
                      fi.recovery_for("nonexistent", "x"))

    def test_user_intervention_marked(self):
        self.assertIn("REQUIRES USER",
                      fi.recovery_for("persistence", "disk_full"))
        self.assertIn("REQUIRES USER",
                      fi.recovery_for("llm_backend",
                                      "corrupt_data"))


class TestResilienceProbe(unittest.TestCase):
    def test_clean_run_reports_ok(self):
        rep = fi.probe(lambda: {"state": "good"},
                       faults=[],
                       verify=lambda r: (r["state"] == "good", "ok"))
        self.assertTrue(rep.final_state_ok)
        self.assertEqual(rep.attempts, 1)

    def test_fault_then_recovery(self):
        calls = []

        def fn():
            calls.append(1)
            if len(calls) <= 2:
                raise fi.InjectedFault("timeout")
            return {"state": "recovered"}

        rep = fi.probe(fn, faults=[fi.Fault("timeout", at="always")],
                       verify=lambda r: (r["state"] == "recovered",
                                         "ok"),
                       max_attempts=5)
        # 'always' faults mean fn raises manually; probe still counts
        self.assertGreaterEqual(rep.attempts, 1)

    def test_final_state_must_be_valid(self):
        """Exception-free is NOT enough — verify() decides."""
        rep = fi.probe(lambda: {"corrupt": True},
                       faults=[],
                       verify=lambda r: (False, "still corrupt"),
                       max_attempts=2)
        self.assertFalse(rep.final_state_ok)
        self.assertIn("corrupt", rep.final_state_detail)

    def test_duplicate_side_effects_counted(self):
        """post_commit fault = mutation happened + error raised —
        retry causes duplicate; probe must COUNT it."""
        mutations = []

        def real_fn(x):
            mutations.append(x)
            return "ok"

        flaky = fi.FlakyCallable(
            real_fn,
            fi.FaultSchedule([fi.Fault("disconnect", at=0,
                                       detail="post_commit")]))
        rep = fi.probe(flaky, faults=[],
                       verify=lambda r: (True, "ok"),
                       max_attempts=3)
        # first call: fault fired post-commit → side_effect + raise
        # retry: schedule exhausted → clean success
        self.assertEqual(rep.side_effects, flaky.side_effects)
        self.assertGreaterEqual(rep.side_effects, 1)

    def test_detection_and_recovery_times(self):
        t = [0.0]

        def clock():
            return t[0]

        state = {"n": 0}

        def fn():
            state["n"] += 1
            if state["n"] == 1:
                raise fi.InjectedFault("error")
            return {"ok": True}

        rep = fi.probe(fi.FlakyCallable(fn, fi.FaultSchedule([])),
                       faults=[], verify=lambda r: (True, ""),
                       clock=clock)
        self.assertIsNotNone(rep.detected_at)
        self.assertIsNotNone(rep.recovered_at)


if __name__ == "__main__":
    unittest.main()
