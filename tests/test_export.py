"""Tests for brain/neural/export.py — inference export & portability."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural.deep_neural_network import DeepNeuralNet
from brain.neural import export as ex


def _model():
    torch.manual_seed(0)
    m = DeepNeuralNet(10, 8, 3)
    m.eval()
    return m


def _samples(n=8, dim=10):
    rng = np.random.RandomState(0)
    return [rng.rand(dim).astype(np.float32) for _ in range(n)]


class TestPortableExport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = _model()
        self.tags = ["greeting", "music", "exit"]

    def test_export_creates_artifacts(self):
        m = ex.export_portable(self.model, self.tmp, tags=self.tags)
        self.assertTrue((Path(self.tmp) / "model.manifest.json").exists())
        self.assertTrue((Path(self.tmp) / "model_weights.npz").exists())
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(m["dims"]["num_classes"], 3)
        self.assertEqual(m["label_mapping"], self.tags)

    def test_manifest_schema(self):
        m = ex.export_portable(self.model, self.tmp)
        self.assertEqual(m["input"]["shape"][1], 10)
        self.assertEqual(m["output"]["shape"][1], 3)
        self.assertIn("bag_of_words", m["preprocessing"]["steps"])
        self.assertEqual(len(m["per_tensor_sha256"]),
                         len(self.model.state_dict()))

    def test_integrity_ok_and_detects_corruption(self):
        ex.export_portable(self.model, self.tmp)
        self.assertTrue(ex.verify_integrity(self.tmp)["ok"])
        # corrupt a weight
        zpath = Path(self.tmp) / "model_weights.npz"
        z = np.load(zpath)
        bad = {k: z[k] for k in z.files}
        bad["l1__weight"] = bad["l1__weight"] + 1.0
        np.savez(zpath, **bad)
        self.assertFalse(ex.verify_integrity(self.tmp)["ok"])

    def test_unsupported_schema_rejected(self):
        ex.export_portable(self.model, self.tmp)
        mp = Path(self.tmp) / "model.manifest.json"
        import json
        m = json.loads(mp.read_text())
        m["schema_version"] = 999
        mp.write_text(json.dumps(m))
        with self.assertRaises(ex.ExportError):
            ex.load_manifest(self.tmp)

    def test_export_rejects_non_mlp(self):
        class Weird(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(4, 2)
        with self.assertRaises(ex.ExportError):
            ex.export_portable(Weird(), self.tmp)


class TestPortableInference(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = _model()
        self.tags = ["greeting", "music", "exit"]
        ex.export_portable(self.model, self.tmp, tags=self.tags)
        self.inf = ex.PortableInference(self.tmp)
        self.samples = _samples()

    def test_equivalence_with_native(self):
        native = ex.native_predict_fn(self.model, None, self.tags)
        r = ex.verify_equivalence(
            native, lambda s: self.inf.forward(s),
            [s[None, :] for s in self.samples], atol=1e-4)
        self.assertTrue(r["ok"], f"max_diff={r['max_abs_diff']}")
        self.assertEqual(r["argmax_agreement"], 1.0)

    def test_predict_returns_tag(self):
        tag = self.inf.predict(self.samples[0])
        self.assertIn(tag, self.tags)

    def test_integrity_gate_on_load(self):
        zpath = Path(self.tmp) / "model_weights.npz"
        z = np.load(zpath)
        bad = {k: z[k] for k in z.files}
        bad["l1__weight"] = bad["l1__weight"] + 1
        np.savez(zpath, **bad)
        with self.assertRaises(ex.ExportError):
            ex.PortableInference(self.tmp)

    def test_compatibility_check(self):
        m = ex.load_manifest(self.tmp)
        c = ex.check_compatibility(m)
        self.assertTrue(c["compatible"])
        c2 = ex.check_compatibility(m, required_ops=["linear", "conv2d"])
        self.assertFalse(c2["compatible"])
        self.assertIn("conv2d", c2["missing_ops"])


class TestONNX(unittest.TestCase):
    def test_onnx_unavailable_is_honest(self):
        # onnx is not installed in this env — must report, not fake
        r = ex.export_onnx(_model(), "x.onnx")
        if r["ok"]:
            self.skipTest("onnx installed — export succeeded")
        self.assertEqual(r["reason"], "onnx_not_installed")
        self.assertIn("fallback", r)


class TestBenchAndPromote(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = _model()
        ex.export_portable(self.model, self.tmp)
        self.inf = ex.PortableInference(self.tmp)
        self.samples = [s[None, :] for s in _samples(20)]

    def test_bench_shape(self):
        r = ex.bench(lambda s: self.inf.forward(s), self.samples)
        self.assertIn("latency_ms", r)
        self.assertIn("throughput_qps", r)
        self.assertGreater(r["n_samples"], 0)

    def test_promote_gates_on_equivalence(self):
        native = lambda s: self.inf.forward(s)  # same fn → trivially ok
        v = ex.verify_equivalence(native, native, self.samples[:4])
        bn = ex.bench(lambda s: self.inf.forward(s), self.samples)
        be = ex.bench(lambda s: self.inf.forward(s), self.samples)
        p = ex.promote(v, bn, be)
        self.assertTrue(p["promote"])

    def test_promote_rejects_failed_equivalence(self):
        def bad(s):
            return self.inf.forward(s) + 100.0
        v = ex.verify_equivalence(
            lambda s: self.inf.forward(s), bad, self.samples[:4])
        p = ex.promote(v, {}, {})
        self.assertFalse(p["promote"])
        self.assertIn("equivalence", p["reasons"][0])


if __name__ == "__main__":
    unittest.main()
