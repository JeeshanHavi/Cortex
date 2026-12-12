"""Tests for core.evalplatform — eval & regression platform."""
import json
import tempfile
import unittest
from pathlib import Path

from core import evalplatform as EP


def _suite():
    return EP.Suite(
        name="mathbench", version=1,
        tasks=[
            EP.EvalTask(id="add", inputs=["2+2"], category="arith",
                        scorer=EP.exact_match_scorer(4)),
            EP.EvalTask(id="sub", inputs=["5-3"], category="arith",
                        scorer=EP.exact_match_scorer(2)),
            EP.EvalTask(id="json", inputs=["{}"], category="format",
                        scorer=EP.json_valid_scorer()),
        ])


class TestSuiteValidation(unittest.TestCase):
    def test_valid_suite(self):
        _suite().validate()

    def test_duplicate_task_ids(self):
        s = EP.Suite(name="x", version=1, tasks=[
            EP.EvalTask(id="a", inputs=[1],
                        scorer=EP.exact_match_scorer(1)),
            EP.EvalTask(id="a", inputs=[2],
                        scorer=EP.exact_match_scorer(2))])
        with self.assertRaises(EP.EvalError):
            s.validate()

    def test_empty_inputs_rejected(self):
        s = EP.Suite(name="x", version=1, tasks=[
            EP.EvalTask(id="a", inputs=[],
                        scorer=EP.exact_match_scorer(1))])
        with self.assertRaises(EP.EvalError):
            s.validate()

    def test_not_train_disjoint_rejected(self):
        s = EP.Suite(name="x", version=1, tasks=[
            EP.EvalTask(id="a", inputs=[1], train_disjoint=False,
                        scorer=EP.exact_match_scorer(1))])
        with self.assertRaises(EP.EvalError):
            s.validate()


class TestRegistry(unittest.TestCase):
    def test_register_and_get(self):
        reg = EP.SuiteRegistry()
        reg.register(_suite())
        self.assertEqual(reg.get("mathbench").version, 1)
        self.assertEqual(reg.get("mathbench", 1).name, "mathbench")

    def test_duplicate_rejected(self):
        reg = EP.SuiteRegistry()
        reg.register(_suite())
        with self.assertRaises(EP.EvalError):
            reg.register(_suite())

    def test_unknown_raises(self):
        with self.assertRaises(EP.EvalError):
            EP.SuiteRegistry().get("ghost")


class TestRunSuite(unittest.TestCase):
    def test_perfect_run(self):
        def fn(q):
            return {"2+2": 4, "5-3": 2, "{}": {}}.get(q)
        rep = EP.run_suite(_suite(), "modelA", fn)
        self.assertEqual(rep.per_category["arith"]["accuracy"], 1.0)
        self.assertEqual(rep.per_category["format"]["accuracy"],
                         1.0)
        self.assertIn("no composite", rep.note)

    def test_errors_categorized(self):
        def fn(q):
            if q == "5-3":
                raise ValueError("bad")
            return {"2+2": 4}.get(q)
        rep = EP.run_suite(_suite(), "modelB", fn)
        arith = rep.per_category["arith"]
        self.assertLess(arith["accuracy"], 1.0)
        self.assertIn("crash", arith["errors"])

    def test_format_error_category(self):
        def fn(q):
            return "not json {"
        rep = EP.run_suite(_suite(), "modelC", fn)
        fmt = rep.per_category["format"]
        self.assertEqual(fmt["errors"].get("format"), 1)

    def test_timeout_categorized(self):
        import time
        def fn(q):
            time.sleep(0.3)
            return 1
        rep = EP.run_suite(_suite(), "slow", fn, timeout_s=0.05)
        cats = [t.error_category for t in rep.tasks]
        self.assertIn("timeout", cats)

    def test_imperfect_evaluator_flagged(self):
        s = EP.Suite(name="j", version=1, tasks=[
            EP.EvalTask(id="t", inputs=["x"],
                        scorer=EP.model_judge_scorer("judge"))])
        rep = EP.run_suite(s, "m", lambda q: "y")
        self.assertEqual(
            rep.per_category["general"]["imperfect_evaluator_share"],
            1.0)


class TestAcceptance(unittest.TestCase):
    def _rep(self, acc_map):
        tasks = []
        for cat, acc in acc_map.items():
            for i in range(4):
                tasks.append(EP.TaskResult(
                    task_id=f"{cat}{i}", category=cat,
                    input_index=0,
                    score=1.0 if i < acc * 4 else 0.0,
                    latency_ms=10.0))
        return EP.RunReport(suite="s", suite_version=1,
                            target="t", tasks=tasks,
                            per_category=EP._aggregate(tasks))

    def test_accepts_when_all_pass(self):
        rep = self._rep({"arith": 1.0, "format": 1.0})
        crit = EP.AcceptanceCriteria(
            min_accuracy={"arith": 0.9, "format": 0.9})
        res = crit.check(rep)
        self.assertTrue(res["accepted"])

    def test_rejects_single_category_failure(self):
        """Good mean can't hide a failing category."""
        rep = self._rep({"arith": 1.0, "format": 0.5})
        crit = EP.AcceptanceCriteria(
            min_accuracy={"arith": 0.5, "format": 0.9})
        res = crit.check(rep)
        self.assertFalse(res["accepted"])
        self.assertTrue(any("format" in f
                            for f in res["failures"]))

    def test_regression_vs_baseline(self):
        rep = self._rep({"arith": 0.7})
        base = {"per_category": {"arith": {"accuracy": 0.95}}}
        crit = EP.AcceptanceCriteria(require_no_regression=True)
        res = crit.check(rep, baseline=base)
        self.assertFalse(res["accepted"])
        self.assertIn("regressed", res["failures"][0])

    def test_baseline_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            import core.evalplatform as m
            old = m.BASELINE_DIR
            m.BASELINE_DIR = Path(td)
            try:
                rep = self._rep({"arith": 1.0})
                p = EP.save_baseline(rep)
                self.assertTrue(p.exists())
                got = EP.load_baseline("s", 1, "t")
                self.assertIsNotNone(got)
                self.assertEqual(got["target"], "t")
            finally:
                m.BASELINE_DIR = old


class TestPairwise(unittest.TestCase):
    def test_win_loss_tie(self):
        def mk(scores):
            tasks = [EP.TaskResult(task_id=f"t{i}",
                                   category="c", input_index=0,
                                   score=s, latency_ms=1.0)
                     for i, s in enumerate(scores)]
            return EP.RunReport(suite="s", suite_version=1,
                                target="t", tasks=tasks)
        a = mk([1.0, 0.0, 1.0])
        b = mk([0.0, 1.0, 1.0])
        res = EP.pairwise(a, b)
        self.assertEqual(res["a_wins"], 1)
        self.assertEqual(res["b_wins"], 1)
        self.assertEqual(res["ties"], 1)

    def test_version_mismatch_rejected(self):
        a = EP.RunReport(suite="s", suite_version=1, target="a")
        b = EP.RunReport(suite="s", suite_version=2, target="b")
        with self.assertRaises(EP.EvalError):
            EP.pairwise(a, b)

    def test_ci_only_when_n_large(self):
        def mk():
            return EP.RunReport(
                suite="s", suite_version=1, target="t",
                tasks=[EP.TaskResult(task_id=f"t{i}",
                                     category="c", input_index=0,
                                     score=float(i % 2),
                                     latency_ms=1.0)
                       for i in range(25)])
        res = EP.pairwise(mk(), mk())
        self.assertIsNone(res["ci95_mean_diff"])  # all ties, no diffs


class TestScorers(unittest.TestCase):
    def test_contains(self):
        sc = EP.contains_scorer("hello")
        self.assertEqual(sc(None, "say hello world")["score"], 1.0)
        self.assertEqual(sc(None, "goodbye")["score"], 0.0)

    def test_json_scorer_format_error(self):
        sc = EP.json_valid_scorer()
        bad = sc(None, "{oops")
        self.assertEqual(bad["error_category"], "format")
        good = sc(None, '{"a":1}')
        self.assertEqual(good["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
