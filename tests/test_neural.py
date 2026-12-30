"""Tests for brain/neural/ — DNN shapes, forward, gradients, serialization."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from brain.neural.deep_neural_network import DeepNeuralNet
from brain.neural import train as nt


class TestDeepNeuralNet(unittest.TestCase):
    def setUp(self):
        self.model = DeepNeuralNet(input_size=10, hidden_size=8,
                                   num_classes=3)
        self.model.eval()

    def test_forward_shape(self):
        x = torch.randn(4, 10)
        out = self.model(x)
        self.assertEqual(out.shape, (4, 3))

    def test_forward_logits_not_probabilities(self):
        x = torch.randn(2, 10)
        out = self.model(x)
        # raw logits: rows need NOT sum to 1 (probabilities would);
        # softmax is applied later by CrossEntropyLoss/argmax
        self.assertFalse(torch.allclose(
            out.sum(dim=1), torch.ones(2)))

    def test_dropout_active_in_train_mode(self):
        m = DeepNeuralNet(10, 8, 3)
        m.train()
        x = torch.randn(8, 10)
        self.assertFalse(torch.equal(m(x), m(x)))   # dropout randomness

    def test_eval_mode_deterministic(self):
        x = torch.randn(4, 10)
        self.assertTrue(torch.allclose(self.model(x), self.model(x)))

    def test_gradients_flow(self):
        m = DeepNeuralNet(10, 8, 3)
        m.train()
        x = torch.randn(4, 10)
        y = torch.randint(0, 3, (4,))
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_batchnorm_eval_uses_running_stats(self):
        m = DeepNeuralNet(10, 8, 3)
        m.eval()
        x = torch.randn(4, 10)
        # BN in eval → deterministic even with varying batch stats
        self.assertTrue(torch.allclose(m(x), m(x)))


class TestSerialization(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "model.pth"

    def tearDown(self):
        self.dir.cleanup()

    def _make_model(self):
        return DeepNeuralNet(10, 8, 3)

    def test_save_load_roundtrip(self):
        m = self._make_model()
        m.eval()
        x = torch.randn(2, 10)
        expected = m(x)
        nt.save_model(m, 10, 8, 3, ["a", "b"], ["t1", "t2", "t3"],
                      str(self.path))
        m2, i, h, o, words, tags = nt.load_model(str(self.path))
        m2.eval()
        self.assertEqual(i, 10)
        self.assertEqual(h, 8)
        self.assertEqual(o, 3)
        self.assertEqual(tags, ["t1", "t2", "t3"])
        self.assertTrue(torch.allclose(m2(x), expected, atol=1e-5))

    def test_checkpoint_has_version(self):
        m = self._make_model()
        nt.save_model(m, 10, 8, 3, [], ["a"], str(self.path))
        import torch as _t
        data = _t.load(self.path, weights_only=True)
        self.assertEqual(data["version"], nt.CHECKPOINT_VERSION)

    def test_old_unversioned_checkpoint_loads(self):
        # simulate pre-versioning checkpoint (no "version" key)
        m = self._make_model()
        data = {"model_state": m.state_dict(), "input_size": 10,
                "hidden_size": 8, "output_size": 3,
                "all_words": [], "tags": ["x"]}
        torch.save(data, self.path)
        m2, *_ = nt.load_model(str(self.path))   # should not raise
        self.assertIsNotNone(m2)

    def test_newer_version_rejected(self):
        data = {"version": 99, "model_state": self._make_model().state_dict(),
                "input_size": 10, "hidden_size": 8, "output_size": 3,
                "all_words": [], "tags": ["x"]}
        torch.save(data, self.path)
        with self.assertRaises(ValueError):
            nt.load_model(str(self.path))


class TestTrainingEdgeCases(unittest.TestCase):
    def test_empty_data_raises_clean_error(self):
        x = np.array([], dtype=np.float32).reshape(0, 10)
        y = np.array([], dtype=np.int64)
        with self.assertRaises(ValueError):
            nt.train_model(x, y, num_epochs=1, batch_size=2,
                           learning_rate=0.001, input_size=10,
                           hidden_size=8, output_size=3)

    def test_small_dataset_trains(self):
        rng = np.random.RandomState(0)
        x = rng.rand(20, 10).astype(np.float32)
        y = rng.randint(0, 3, 20)
        m = nt.train_model(x, y, num_epochs=2, batch_size=4,
                           learning_rate=0.01, input_size=10,
                           hidden_size=8, output_size=3)
        self.assertIsInstance(m, DeepNeuralNet)


if __name__ == "__main__":
    unittest.main()
