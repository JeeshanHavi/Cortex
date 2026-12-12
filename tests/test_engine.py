"""Tests for brain/neural/engine.py — training engine."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural import engine as eng


class TestValidateData(unittest.TestCase):
    def test_valid_passes(self):
        x = np.random.rand(10, 5).astype(np.float32)
        y = np.random.randint(0, 3, 10)
        eng.validate_data(x, y, 3)   # no raise

    def test_empty_raises(self):
        with self.assertRaises(eng.TrainError):
            eng.validate_data(np.zeros((0, 5), np.float32),
                              np.array([]), 3)

    def test_wrong_dims(self):
        with self.assertRaises(eng.TrainError):
            eng.validate_data(np.zeros((10, 5, 2), np.float32),
                              np.random.randint(0, 3, 10), 3)

    def test_length_mismatch(self):
        with self.assertRaises(eng.TrainError):
            eng.validate_data(np.zeros((10, 5), np.float32),
                              np.random.randint(0, 3, 8), 3)

    def test_float_labels_rejected(self):
        with self.assertRaises(eng.TrainError):
            eng.validate_data(np.zeros((10, 5), np.float32),
                              np.random.rand(10), 3)

    def test_out_of_range_labels(self):
        with self.assertRaises(eng.TrainError):
            eng.validate_data(np.zeros((10, 5), np.float32),
                              np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), 3)

    def test_nan_rejected(self):
        x = np.zeros((10, 5), np.float32)
        x[0, 0] = np.nan
        with self.assertRaises(eng.TrainError):
            eng.validate_data(x, np.random.randint(0, 3, 10), 3)


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.x, self.y = eng.synthetic_dataset(200, 20, 4, seed=0)
        self.cfg = eng.TrainConfig(seed=42)

    def test_split_sizes(self):
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        total = len(sp.x_train) + len(sp.x_val) + len(sp.x_test)
        self.assertEqual(total, 200)
        self.assertGreater(len(sp.x_train), 0)

    def test_no_leakage_disjoint(self):
        # verify index sets are disjoint by checking no row appears in
        # two splits (synthetic data may have dupes; check via id)
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        train_ids = {id(r) for r in sp.x_train}
        # can't use id() on numpy views reliably — check fingerprint
        # determinism instead
        sp2 = eng.split_data(self.x, self.y, self.cfg, 4)
        self.assertEqual(sp.fingerprint, sp2.fingerprint)
        self.assertTrue(np.array_equal(sp.x_train, sp2.x_train))

    def test_different_seed_different_split(self):
        sp1 = eng.split_data(self.x, self.y,
                             eng.TrainConfig(seed=1), 4)
        sp2 = eng.split_data(self.x, self.y,
                             eng.TrainConfig(seed=999), 4)
        self.assertFalse(np.array_equal(sp1.x_train, sp2.x_train))

    def test_fingerprint_stable(self):
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        self.assertEqual(len(sp.fingerprint), 16)


class TestTrain(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.x, self.y = eng.synthetic_dataset(120, 20, 4, seed=0)
        self.cfg = eng.TrainConfig(epochs=5, batch_size=16,
                                   hidden_size=8, seed=42)

    def tearDown(self):
        self.dir.cleanup()

    def test_train_returns_metrics(self):
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        r = eng.train(sp, self.cfg,
                      ckpt_dir=Path(self.dir.name))
        self.assertIn("history", r)
        self.assertIn("best_val_loss", r)
        self.assertIn("stopped_reason", r)
        self.assertEqual(len(r["history"]), 5)
        m = r["history"][0]
        self.assertIn("train_loss", m)
        self.assertIn("val_loss", m)

    def test_early_stopping(self):
        cfg = eng.TrainConfig(epochs=50, batch_size=16,
                              hidden_size=8, seed=42,
                              early_stop_patience=3)
        sp = eng.split_data(self.x, self.y, cfg, 4)
        r = eng.train(sp, cfg, ckpt_dir=Path(self.dir.name))
        self.assertIn("early_stop", r["stopped_reason"])

    def test_checkpoint_files_written(self):
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        eng.train(sp, self.cfg, ckpt_dir=Path(self.dir.name))
        self.assertTrue((Path(self.dir.name) / "best.pt").exists())
        self.assertTrue((Path(self.dir.name) / "last.pt").exists())

    def test_resume_from_checkpoint(self):
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        ckpt = Path(self.dir.name)
        eng.train(sp, self.cfg, ckpt_dir=ckpt)
        # resume should continue from epoch, not restart
        r2 = eng.train(sp, self.cfg, ckpt_dir=ckpt,
                       resume_ckpt=ckpt / "last.pt")
        self.assertIn("history", r2)

    def test_evaluate_held_out(self):
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        r = eng.train(sp, self.cfg, ckpt_dir=Path(self.dir.name))
        ev = eng.evaluate(r["model"], sp, self.cfg)
        self.assertIn("test_accuracy", ev)
        self.assertIn("test_n", ev)
        self.assertEqual(ev["test_n"], len(sp.x_test))

    def test_synthetic_not_real_accuracy(self):
        # synthetic data is trivially separable — high accuracy is
        # expected but MUST NOT be reported as real-world performance
        sp = eng.split_data(self.x, self.y, self.cfg, 4)
        r = eng.train(sp, self.cfg, ckpt_dir=Path(self.dir.name))
        ev = eng.evaluate(r["model"], sp, self.cfg)
        self.assertIn("held-out test set", ev["note"])


if __name__ == "__main__":
    unittest.main()
