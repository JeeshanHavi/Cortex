"""Tests for brain/neural/registry.py — model registry & lifecycle."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural.deep_neural_network import DeepNeuralNet
from brain.neural import registry as rg


def _ckpt(path, input_size=10, hidden=8, classes=3, version=1,
          corrupt=False):
    torch.manual_seed(0)
    m = DeepNeuralNet(input_size, hidden, classes)
    m.eval()
    state = m.state_dict()
    if corrupt:
        state = dict(state)
        state["l1.weight"] = torch.full_like(state["l1.weight"],
                                             float("nan"))
    payload = {"model_state": state, "version": version,
               "tags": ["a", "b", "c"][:classes]}
    torch.save(payload, str(path))
    return str(path)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_valid_checkpoint(self):
        p = _ckpt(Path(self.tmp) / "m.pth")
        info = rg.validate_checkpoint(p)
        self.assertTrue(info["ok"])
        self.assertEqual(info["input_size"], 10)
        self.assertEqual(info["num_classes"], 3)

    def test_corrupt_nan_rejected(self):
        p = _ckpt(Path(self.tmp) / "bad.pth", corrupt=True)
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(p)

    def test_missing_file(self):
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(Path(self.tmp) / "nope.pth")

    def test_wrong_extension(self):
        p = Path(self.tmp) / "m.txt"
        p.write_text("x")
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(str(p))

    def test_version_too_new_rejected(self):
        p = _ckpt(Path(self.tmp) / "v9.pth", version=99)
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(p)

    def test_dimension_mismatch_rejected(self):
        p = _ckpt(Path(self.tmp) / "m.pth")
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(p, expect={"input_size": 999})

    def test_malformed_payload_rejected(self):
        p = Path(self.tmp) / "junk.pth"
        torch.save([1, 2, 3], str(p))   # not a dict
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(str(p))

    def test_pickle_code_not_executed(self):
        # weights_only=True means even a hostile pickle can't run code —
        # a payload containing a non-tensor object type fails safe-load
        p = Path(self.tmp) / "evil.pth"
        torch.save({"model_state": {"x": object()}}, str(p))
        with self.assertRaises(rg.RegistryError):
            rg.validate_checkpoint(str(p))


class TestLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.reg = rg.ModelRegistry(self.tmp)
        self.ckpt = _ckpt(Path(self.tmp) / "m.pth")

    def _approved(self, version="1.0"):
        k = self.reg.migrate_checkpoint(self.ckpt, "intent", version)
        self.reg.transition(k, "validated",
                            metrics={"accuracy": 0.9})
        self.reg.approve(k)
        return k

    def test_register_and_get(self):
        k = self.reg.migrate_checkpoint(self.ckpt, "intent", "1.0")
        self.assertEqual(self.reg.get(k).state, "experimental")

    def test_duplicate_rejected(self):
        self.reg.migrate_checkpoint(self.ckpt, "intent", "1.0")
        with self.assertRaises(rg.RegistryError):
            self.reg.migrate_checkpoint(self.ckpt, "intent", "1.0")

    def test_validate_requires_metrics(self):
        k = self.reg.migrate_checkpoint(self.ckpt, "intent", "1.0")
        with self.assertRaises(rg.RegistryError):
            self.reg.transition(k, "validated")   # no metrics → reject
        self.reg.transition(k, "validated",
                            metrics={"accuracy": 0.8})
        self.assertEqual(self.reg.get(k).state, "validated")

    def test_illegal_transition_rejected(self):
        k = self.reg.migrate_checkpoint(self.ckpt, "intent", "1.0")
        with self.assertRaises(rg.RegistryError):
            self.reg.approve(k)   # experimental → approved illegal

    def test_active_requires_approved(self):
        k = self.reg.migrate_checkpoint(self.ckpt, "intent", "1.0")
        self.reg.transition(k, "validated", metrics={"accuracy": 0.8})
        with self.assertRaises(rg.RegistryError):
            self.reg.set_active(k)   # validated ≠ approved

    def test_promote_and_load(self):
        k = self._approved()
        self.reg.set_active(k)
        m = self.reg.load_active()
        self.assertIsInstance(m, DeepNeuralNet)
        out = m(torch.randn(2, 10))
        self.assertEqual(out.shape, (2, 3))

    def test_concurrent_loads_share_instance(self):
        k = self._approved()
        self.reg.set_active(k)
        models = []
        def worker():
            models.append(self.reg.load_active())
        ts = [threading.Thread(target=worker) for _ in range(8)]
        for t in ts: t.start()
        for t in ts: t.join()
        self.assertEqual(len({id(m) for m in models}), 1)

    def test_rollback_restores_previous(self):
        ck1 = _ckpt(Path(self.tmp) / "v1.pth")
        ck2 = _ckpt(Path(self.tmp) / "v2.pth")
        k1 = self.reg.migrate_checkpoint(ck1, "m", "1.0")
        self.reg.transition(k1, "validated", metrics={"a": 0.8})
        self.reg.approve(k1)
        self.reg.set_active(k1)
        k2 = self.reg.migrate_checkpoint(ck2, "m", "2.0")
        self.reg.transition(k2, "validated", metrics={"a": 0.9})
        self.reg.approve(k2)
        self.reg.set_active(k2)
        self.assertEqual(self.reg.active()["active"], k2)
        prev = self.reg.rollback()
        self.assertEqual(prev, k1)
        self.assertEqual(self.reg.active()["active"], k1)

    def test_interrupted_pointer_treated_as_no_active(self):
        # simulate torn write: corrupt active.json
        k = self._approved()
        self.reg.set_active(k)
        (Path(self.tmp) / "active.json").write_text("{broken")
        self.assertIsNone(self.reg.active())
        with self.assertRaises(rg.RegistryError):
            self.reg.load_active()

    def test_compare_reproducible(self):
        k = self.reg.migrate_checkpoint(self.ckpt, "m", "1.0")
        self.reg.transition(k, "validated",
                            metrics={"accuracy": 0.8, "loss": 0.4})
        rows = self.reg.compare([k])
        self.assertEqual(rows[0]["metrics"]["accuracy"], 0.8)
        self.assertIn("dataset_fingerprint", rows[0])

    def test_index_survives_reload(self):
        k = self.reg.migrate_checkpoint(self.ckpt, "m", "1.0")
        reg2 = rg.ModelRegistry(self.tmp)   # "restart"
        self.assertIsNotNone(reg2.get(k))


if __name__ == "__main__":
    unittest.main()
