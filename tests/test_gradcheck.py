"""Tests for brain/neural/gradcheck.py — gradient verification."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural.deep_neural_network import DeepNeuralNet
from brain.neural import gradcheck as gc


class TestNumericalGradient(unittest.TestCase):
    def test_simple_quadratic(self):
        # f(x) = x^2 → df/dx = 2x
        x = torch.tensor([3.0, -2.0])
        g = gc.numerical_gradient(lambda v: (v ** 2).sum(), x)
        expected = torch.tensor([6.0, -4.0])
        self.assertTrue(torch.allclose(g, expected, atol=1e-2))

    def test_linear_function(self):
        # f(x) = 3x+2y → grad = [3,2]
        x = torch.tensor([1.0, 5.0])
        g = gc.numerical_gradient(lambda v: 3 * v[0] + 2 * v[1], x)
        self.assertTrue(torch.allclose(g, torch.tensor([3.0, 2.0]),
                                       atol=1e-2))


class TestModelGrads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = DeepNeuralNet(10, 8, 3)
        self.x = torch.randn(4, 10)
        self.y = torch.randint(0, 3, (4,))

    def test_gradcheck_passes(self):
        r = gc.check_model_grads(self.model, self.x, self.y,
                                 torch.nn.CrossEntropyLoss(), tol=1e-1)
        self.assertTrue(r["ok"], f"issues: {r['issues']}, "
                        f"max_diff: {r['max_abs_diff']}")
        self.assertLess(r["max_abs_diff"], 0.5)   # FD is approximate

    def test_all_params_have_grads(self):
        self.model.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(self.model(self.x), self.y)
        loss.backward()
        missing = [n for n, p in self.model.named_parameters()
                   if p.grad is None]
        self.assertEqual(missing, [])

    def test_grad_shapes_match_params(self):
        self.model.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(self.model(self.x), self.y)
        loss.backward()
        for n, p in self.model.named_parameters():
            self.assertEqual(p.grad.shape, p.shape, n)

    def test_no_accidental_accumulation_in_eval_path(self):
        # neural_node.predict path: model.eval + no_grad — verify no
        # grads leak into params during inference
        self.model.eval()
        with torch.no_grad():
            _ = self.model(self.x)
        self.assertTrue(all(p.grad is None
                            for p in self.model.parameters()))


class TestAccumulation(unittest.TestCase):
    def test_pyTorch_accumulates_by_design(self):
        torch.manual_seed(0)
        m = DeepNeuralNet(10, 8, 3)
        x = torch.randn(4, 10)
        y = torch.randint(0, 3, (4,))
        r = gc.check_accumulation(m, x, y, torch.nn.CrossEntropyLoss())
        self.assertTrue(r["accumulates_without_zero"])
        self.assertTrue(r["zero_grad_resets"])
        self.assertTrue(r["ok"])


class TestSuite(unittest.TestCase):
    def test_run_suite_green(self):
        torch.manual_seed(0)
        m = DeepNeuralNet(10, 8, 3)
        r = gc.run_suite(m, input_size=10, hidden=8, classes=3)
        self.assertTrue(r["ok"], f"gradcheck: {r['gradcheck']}, "
                        f"accumulation: {r['accumulation']}, "
                        f"missing: {r['missing_grads']}")


if __name__ == "__main__":
    unittest.main()
