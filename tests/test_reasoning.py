"""Tests for core.reasoning — hybrid symbolic+neural."""
import unittest

from core import reasoning as R


class TestSafeEval(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(R._safe_eval(__import__("ast").parse(
            "2+3*4", mode="eval")), 14)
        self.assertEqual(R._safe_eval(__import__("ast").parse(
            "(10-4)/2", mode="eval")), 3.0)
        self.assertEqual(R._safe_eval(__import__("ast").parse(
            "2^10".replace("^", "**"), mode="eval")), 1024)

    def test_rejects_unsafe(self):
        import ast
        for bad in ("__import__('os')", "open('x')", "x.attr",
                    "[1,2]", "lambda:1"):
            with self.assertRaises(R.ReasoningError, msg=bad):
                try:
                    R._safe_eval(ast.parse(bad, mode="eval"))
                except SyntaxError:
                    raise R.ReasoningError("parse")


class TestArithmeticSolver(unittest.TestCase):
    def test_solves(self):
        s = R.ArithmeticSolver()
        self.assertTrue(s.handles("2+2", {}))
        ans, _ = s.solve("2+2", {})
        self.assertEqual(ans, 4)

    def test_verify_recomputes(self):
        s = R.ArithmeticSolver()
        ans, _ = s.solve("5*5", {})
        self.assertTrue(s.verify(ans, "5*5", {}))
        self.assertFalse(s.verify(26, "5*5", {}))

    def test_non_arith_rejected(self):
        s = R.ArithmeticSolver()
        self.assertFalse(s.handles("hello world", {}))


class TestDateSolver(unittest.TestCase):
    def test_add_days(self):
        s = R.DateSolver()
        self.assertTrue(s.handles("2024-01-15 + 10 days", {}))
        ans, _ = s.solve("2024-01-15 + 10 days", {})
        self.assertEqual(ans, "2024-01-25")

    def test_between(self):
        s = R.DateSolver()
        ans, _ = s.solve("days between 2024-01-01 and 2024-02-01",
                         {})
        self.assertEqual(ans, 31)

    def test_month_rollover(self):
        s = R.DateSolver()
        ans, _ = s.solve("2024-01-31 + 1 month", {})
        self.assertEqual(ans, "2024-02-29")  # leap year clamp


class TestSortSolver(unittest.TestCase):
    def test_sorts_numbers(self):
        s = R.SortSolver()
        self.assertTrue(s.handles("sort 5, 2, 9, 1", {}))
        ans, _ = s.solve("sort 5, 2, 9, 1", {})
        self.assertEqual(ans, ["1", "2", "5", "9"])

    def test_rejects_no_list(self):
        s = R.SortSolver()
        self.assertFalse(s.handles("sort this out", {}))


class TestSchemaSolver(unittest.TestCase):
    def test_valid(self):
        s = R.SchemaSolver()
        ctx = {"data": {"a": 1}, "schema": {"a": int}}
        self.assertTrue(s.handles("validate", ctx))
        ans, _ = s.solve("validate", ctx)
        self.assertTrue(ans)

    def test_invalid(self):
        s = R.SchemaSolver()
        ctx = {"data": {"a": "x"}, "schema": {"a": int,
                                             "b": str}}
        ans, _ = s.solve("validate", ctx)
        self.assertIsInstance(ans, dict)
        self.assertFalse(ans["valid"])


class TestReasoner(unittest.TestCase):
    def test_symbolic_first(self):
        r = R.Reasoner()
        res = r.reason("2+2")
        self.assertEqual(res.answer, 4)
        self.assertEqual(res.method, "symbolic")
        self.assertTrue(res.provenance[0].verified)

    def test_symbolic_beats_llm_on_arith(self):
        r = R.Reasoner(llm_fn=lambda q, c: "banana")
        res = r.reason("2+2")
        # disagreement reported, symbolic answer returned
        self.assertEqual(res.answer, 4)
        self.assertTrue(res.discrepancies)

    def test_disagreement_policies(self):
        for pol, expect_method in (("symbolic_wins", "symbolic"),
                                   ("neural_wins", "neural")):
            r = R.Reasoner(llm_fn=lambda q, c: 99,
                           disagreement_policy=pol)
            res = r.reason("2+2")
            self.assertEqual(res.method, expect_method)
            self.assertTrue(res.discrepancies)

    def test_agreement_hybrid(self):
        r = R.Reasoner(dnn_fn=lambda q, c: 4)
        res = r.reason("2+2")
        self.assertEqual(res.method, "hybrid")
        self.assertEqual(res.answer, 4)
        self.assertFalse(res.discrepancies)

    def test_llm_only_when_no_solver(self):
        r = R.Reasoner(llm_fn=lambda q, c: "poem")
        res = r.reason("write me a poem")
        self.assertEqual(res.method, "neural")
        self.assertEqual(res.answer, "poem")
        self.assertIn("unverified", res.provenance[0].detail)

    def test_none_when_nothing_handles(self):
        r = R.Reasoner()
        res = r.reason("xyzzy frobnicate")
        self.assertEqual(res.method, "none")
        self.assertIsNone(res.answer)

    def test_failed_solver_recheck_blocks(self):
        class Bad(R.Solver):
            name = "bad"
            def handles(self, q, c): return True
            def solve(self, q, c): return 42, "x"
            def verify(self, a, q, c): return False
        r = R.Reasoner(solvers=[Bad()])
        res = r.reason("anything")
        self.assertTrue(any("recheck" in d
                            for d in res.discrepancies))

    def test_note_disclaims_nl_proof(self):
        res = R.Reasoner().reason("2+2")
        self.assertIn("NOT prove", res.note)

    def test_eval_cases_run(self):
        rep = R.evaluate()
        self.assertGreater(rep["n_scored"], 5)
        self.assertGreaterEqual(rep["accuracy"], 0.99)
        self.assertIn("contradiction", rep["by_kind"])

    def test_eval_contradiction_resolved_symbolic(self):
        rep = R.evaluate()
        contra = [r for r in rep["results"]
                  if r["id"] == "contra1"][0]
        self.assertEqual(contra["answer"], 4)
        self.assertTrue(contra["discrepancies"])


if __name__ == "__main__":
    unittest.main()
