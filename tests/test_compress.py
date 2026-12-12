"""Tests for brain/neural/compress.py — quantization/compression lab."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural.deep_neural_network import DeepNeuralNet
from brain.neural import compress as cp
from brain.neural import engine


def _model():
    torch.manual_seed(0)
    m = DeepNeuralNet(10, 8, 3)
    m.eval()
    return m


def _data(n=120):
    x, y = engine.synthetic_dataset(n, 10, 3, seed=0)
    cfg = engine.TrainConfig(epochs=1, val_fraction=0.2,
                             test_fraction=0.2, seed=0)
    sp = engine.split_data(x, y, cfg, num_classes=3)
    xtr = np.concatenate([sp.x_train, sp.x_val]).astype(np.float32)
    ytr = np.concatenate([sp.y_train, sp.y_val]).astype(np.int64)
    return xtr, ytr, sp.x_test.astype(np.float32), \
        sp.y_test.astype(np.int64)


class TestMethods(unittest.TestCase):
    def setUp(self):
        self.model = _model()
        self.xtr, self.ytr, self.xte, self.yte = _data()

    def _acc(self, m):
        t = torch
        m.eval()
        def fn(xb):
            with t.no_grad():
                return m(t.from_numpy(xb)).numpy()
        return cp.accuracy(fn, self.xte, self.yte)

    def test_baseline_accuracy(self):
        acc = self._acc(self.model)
        self.assertGreater(acc, 0.0)
        self.assertLessEqual(acc, 1.0)

    def test_prune_produces_sparsity(self):
        r = cp.prune(self.model, sparsity=0.5)
        self.assertGreater(r["sparsity"], 0.4)
        self.assertIn("dense_bytes", r)
        # original untouched — compare weights before/after
        before = {n: p.detach().clone()
                  for n, p in self.model.named_parameters()}
        cp.prune(self.model, sparsity=0.5)
        for n, p in self.model.named_parameters():
            self.assertTrue(torch.equal(p, before[n]), n)

    def test_dynamic_int8_runs(self):
        r = cp.dynamic_int8(self.model)
        acc = self._acc(r["model"])
        self.assertTrue(np.isfinite(acc))

    def test_weight_int8_ratio_and_reconstruction(self):
        r = cp.weight_int8(self.model)
        self.assertGreater(r["compression_ratio"], 2.0)
        self.assertLess(r["size_int8_est"], r["size_fp32"])
        acc = self._acc(r["model"])
        self.assertTrue(0 <= acc <= 1)

    def test_svd_lowrank_fidelity(self):
        r = cp.svd_lowrank(self.model, rank_frac=0.5)
        self.assertGreater(r["mean_rel_frobenius_error"], 0)
        self.assertLess(r["mean_rel_frobenius_error"], 1.0)

    def test_unsupported_methods_honest(self):
        for m in ("static", "qat", "pruning_structured",
                  "weight_sharing"):
            r = cp.unsupported(m)
            self.assertFalse(r["ok"])
            self.assertIn("reason", r)
            self.assertIn("fallback", r)


class TestLab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = _model()
        self.xtr, self.ytr, self.xte, self.yte = _data()
        self.lab = cp.CompressionLab(self.tmp, "fake/ckpt.pth")

    def test_run_and_persist(self):
        rec = self.lab.run("weight_int8", self.model, self.xte, self.yte,
                           config={"note": "t"})
        self.assertEqual(rec["status"], "evaluated")
        self.assertIn("accuracy", rec["metrics"])
        self.assertTrue((Path(self.tmp) / "experiments.json").exists())

    def test_unsupported_recorded_not_evaluated(self):
        rec = self.lab.run("static", self.model, self.xte, self.yte)
        self.assertEqual(rec["status"], "unsupported")
        p = self.lab.promote(rec["id"], 1.0)
        self.assertFalse(p["promoted"])
        self.assertIn("status", p["reason"])

    def test_promote_within_threshold(self):
        def base_logits(xb):
            with torch.no_grad():
                return self.model(torch.from_numpy(xb)).numpy()
        base = cp.accuracy(base_logits, self.xte, self.yte)
        rec = self.lab.run("weight_int8", self.model, self.xte, self.yte)
        p = self.lab.promote(rec["id"], base)
        # int8 weight quant on random-init model may regress; either
        # outcome is valid — check the gate logic is consistent
        if p["promoted"]:
            self.assertLessEqual(base - rec["metrics"]["accuracy"],
                                 self.lab.max_regression)
        else:
            self.assertIn("regression", p["reason"] + p.get("reason", "")
                          or "status")

    def test_promote_rejects_big_regression(self):
        # svd with tiny rank → big regression → must not promote
        rec = self.lab.run("svd_lowrank", self.model, self.xte, self.yte,
                           config={"rank_frac": 0.05})
        p = self.lab.promote(rec["id"], 1.0)   # baseline=1.0 → reg>thr
        self.assertFalse(p["promoted"])

    def test_compare_sorted_by_accuracy(self):
        self.lab.run("weight_int8", self.model, self.xte, self.yte)
        self.lab.run("svd_lowrank", self.model, self.xte, self.yte,
                     config={"rank_frac": 0.5})
        rows = self.lab.compare()
        self.assertEqual(len(rows), 2)
        accs = [r["metrics"]["accuracy"] for r in rows]
        self.assertEqual(accs, sorted(accs, reverse=True))

    def test_original_checkpoint_untouched(self):
        before = [p.detach().clone() for p in self.model.parameters()]
        self.lab.run("prune", self.model, self.xte, self.yte,
                     config={"sparsity": 0.9})
        self.lab.run("weight_int8", self.model, self.xte, self.yte)
        for p, b in zip(self.model.parameters(), before):
            self.assertTrue(torch.equal(p, b))


if __name__ == "__main__":
    unittest.main()
