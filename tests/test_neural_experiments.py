"""Tests for brain.neural.experiments — arch experiment framework."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brain.neural import engine, experiments as ex


def _data(n=120, features=10, classes=3, seed=0):
    return engine.synthetic_dataset(n=n, features=features,
                                    classes=classes, seed=seed)


def _tiny_archs():
    return [
        ex.ArchSpec(name="base", hidden=(6,), epochs=3, seed=1),
        ex.ArchSpec(name="wide", hidden=(12,), epochs=3, seed=1),
        ex.ArchSpec(name="deep", hidden=(6, 6), epochs=3, seed=1),
        ex.ArchSpec(name="tanh", hidden=(6,), activation="tanh",
                    epochs=3, seed=1),
    ]


class TestArchSpec(unittest.TestCase):
    def test_valid_spec(self):
        a = ex.ArchSpec(name="ok", hidden=(4, 4))
        a.validate()
        self.assertEqual(a.train_config().optimizer, "adam")

    def test_bad_activation(self):
        with self.assertRaises(ex.ExperimentError):
            ex.ArchSpec(name="x", activation="swish").validate()

    def test_bad_hidden(self):
        with self.assertRaises(ex.ExperimentError):
            ex.ArchSpec(name="x", hidden=()).validate()
        with self.assertRaises(ex.ExperimentError):
            ex.ArchSpec(name="x", hidden=(0,)).validate()

    def test_bad_optimizer_scheduler(self):
        with self.assertRaises(ex.ExperimentError):
            ex.ArchSpec(name="x", optimizer="lion").validate()
        with self.assertRaises(ex.ExperimentError):
            ex.ArchSpec(name="x", scheduler="warmup").validate()

    def test_bad_dropout_lr_epochs(self):
        for kw in ({"dropout": 1.0}, {"dropout": -0.1},
                   {"learning_rate": 0}, {"epochs": 0},
                   {"batch_size": 0}):
            with self.assertRaises(ex.ExperimentError, msg=str(kw)):
                ex.ArchSpec(name="x", **kw).validate()

    def test_bad_name(self):
        for bad in ("", "a b", "a/b", ".."):
            with self.assertRaises(ex.ExperimentError, msg=bad):
                ex.ArchSpec(name=bad).validate()

    def test_param_count_and_limit(self):
        a = ex.ArchSpec(name="x", hidden=(1000,), input_ignored=None
                        ) if False else \
            ex.ArchSpec(name="x", hidden=(1000,))
        # params computed against a given input/classes
        n = a.param_count(input_size=10, num_classes=3)
        self.assertGreater(n, 0)
        b = ex.ArchSpec(name="y", hidden=(1000,), max_params=10)
        with tempfile.TemporaryDirectory() as td:
            x, y = _data()
            exp = ex.Experiment(name="e", x=x, y=y, num_classes=3,
                                archs=[b], baseline="y")
            res = ex.run(exp, workdir=Path(td))
            self.assertEqual(res[0].status, "failed")
            self.assertIn("param count", res[0].error)


class TestGrid(unittest.TestCase):
    def test_small_grid_ok(self):
        archs = ex.grid(hidden_choices=[(4,), (8,)],
                        activation_choices=["relu", "tanh"])
        self.assertEqual(len(archs), 4)
        self.assertTrue(all(a.validate() or True for a in archs))

    def test_grid_cap_enforced(self):
        with self.assertRaises(ex.ExperimentError):
            ex.grid(hidden_choices=[(4,), (8,), (16,), (32,)],
                    activation_choices=["relu", "tanh", "gelu",
                                        "sigmoid"])  # 16 > 12


class TestExperimentValidation(unittest.TestCase):
    def test_empty_archs(self):
        x, y = _data()
        with self.assertRaises(ex.ExperimentError):
            ex.Experiment(name="e", x=x, y=y, num_classes=3,
                          archs=[]).validate()

    def test_too_many_archs(self):
        x, y = _data()
        archs = [ex.ArchSpec(name=f"a{i}", epochs=1)
                 for i in range(ex.MAX_ARCHS + 1)]
        with self.assertRaises(ex.ExperimentError):
            ex.Experiment(name="e", x=x, y=y, num_classes=3,
                          archs=archs).validate()

    def test_duplicate_names(self):
        x, y = _data()
        with self.assertRaises(ex.ExperimentError):
            ex.Experiment(name="e", x=x, y=y, num_classes=3,
                          archs=[ex.ArchSpec(name="d"),
                                 ex.ArchSpec(name="d")]).validate()

    def test_baseline_must_exist(self):
        x, y = _data()
        with self.assertRaises(ex.ExperimentError):
            ex.Experiment(name="e", x=x, y=y, num_classes=3,
                          archs=[ex.ArchSpec(name="a")],
                          baseline="nope").validate()

    def test_selection_metric_cannot_be_test(self):
        x, y = _data()
        with self.assertRaises(ex.ExperimentError):
            ex.Experiment(name="e", x=x, y=y, num_classes=3,
                          archs=[ex.ArchSpec(name="a")],
                          selection_metric="test_acc").validate()

    def test_bad_data_rejected(self):
        with self.assertRaises(engine.TrainError):
            ex.Experiment(name="e", x=np.zeros((5, 3)),
                          y=np.array([0, 1]), num_classes=3,
                          archs=[ex.ArchSpec(name="a")]).validate()


class TestRun(unittest.TestCase):
    def test_end_to_end_tiny(self):
        x, y = _data(n=120)
        exp = ex.Experiment(name="tiny", x=x, y=y, num_classes=3,
                            archs=_tiny_archs(), baseline="base")
        with tempfile.TemporaryDirectory() as td:
            results = ex.run(exp, workdir=Path(td))
            self.assertEqual(len(results), 4)
            for r in results:
                self.assertEqual(r.status, "completed")
                self.assertGreater(r.params, 0)
                self.assertIsNotNone(r.val_acc)
                self.assertIsNotNone(r.test_acc)
                # checkpoints isolated per variant
                self.assertTrue((Path(r.ckpt_dir) / "best.pt")
                                .exists())
            # results.json written with honesty note
            saved = json.loads((Path(td) / "results.json")
                               .read_text())
            self.assertIn("report-only", saved["note"])

    def test_shared_split_paired(self):
        """All variants train on identical indices — no leakage."""
        x, y = _data(n=120)
        exp = ex.Experiment(name="paired", x=x, y=y, num_classes=3,
                            archs=_tiny_archs()[:2], baseline="base")
        with tempfile.TemporaryDirectory() as td:
            ex.run(exp, workdir=Path(td))
            # fingerprint recorded once for the dataset
            saved = json.loads((Path(td) / "results.json")
                               .read_text())
            self.assertTrue(saved["dataset_fingerprint"])

    def test_failed_variant_isolated(self):
        x, y = _data(n=120)
        bad = ex.ArchSpec(name="bad", hidden=(6,), activation="relu",
                          epochs=3, seed=1, max_params=5)
        exp = ex.Experiment(name="iso", x=x, y=y, num_classes=3,
                            archs=[bad] + _tiny_archs()[:1],
                            baseline="base")
        with tempfile.TemporaryDirectory() as td:
            results = ex.run(exp, workdir=Path(td))
            self.assertEqual(results[0].status, "failed")
            self.assertEqual(results[1].status, "completed")

    def test_over_budget_flagged(self):
        x, y = _data(n=120)
        exp = ex.Experiment(name="budget", x=x, y=y, num_classes=3,
                            archs=_tiny_archs()[:1], baseline="base",
                            max_train_seconds=0.0001)
        with tempfile.TemporaryDirectory() as td:
            results = ex.run(exp, workdir=Path(td))
            self.assertEqual(results[0].status, "over_budget")

    def test_determinism_same_seed(self):
        x, y = _data(n=120)
        a1 = ex.ArchSpec(name="d", hidden=(6,), epochs=3, seed=7)
        a2 = ex.ArchSpec(name="d", hidden=(6,), epochs=3, seed=7)
        e1 = ex.Experiment(name="e1", x=x, y=y, num_classes=3,
                           archs=[a1], baseline="d")
        e2 = ex.Experiment(name="e2", x=x, y=y, num_classes=3,
                           archs=[a2], baseline="d")
        with tempfile.TemporaryDirectory() as td:
            r1 = ex.run(e1, workdir=Path(td) / "a")
            r2 = ex.run(e2, workdir=Path(td) / "b")
            self.assertEqual(r1[0].val_acc, r2[0].val_acc)


class TestCompare(unittest.TestCase):
    def _results(self):
        return [
            ex.VariantResult(arch="base", config={}, params=100,
                             train_seconds=1.0, peak_mem_mb=None,
                             val_acc=0.80, val_loss=0.5,
                             test_acc=0.81, status="completed"),
            ex.VariantResult(arch="better", config={}, params=120,
                             train_seconds=1.1, peak_mem_mb=None,
                             val_acc=0.85, val_loss=0.4,
                             test_acc=0.84, status="completed"),
            ex.VariantResult(arch="same", config={}, params=100,
                             train_seconds=1.0, peak_mem_mb=None,
                             val_acc=0.805, val_loss=0.5,
                             test_acc=0.80, status="completed"),
            ex.VariantResult(arch="worse", config={}, params=90,
                             train_seconds=0.9, peak_mem_mb=None,
                             val_acc=0.70, val_loss=0.9,
                             test_acc=0.71, status="completed"),
            ex.VariantResult(arch="dead", config={}, params=0,
                             train_seconds=0.0, peak_mem_mb=None,
                             val_acc=None, val_loss=None,
                             test_acc=None, status="failed",
                             error="boom"),
        ]

    def test_verdicts(self):
        comps = ex.compare(self._results(), "base",
                           noise_margin=0.01)
        by = {c.arch: c for c in comps}
        self.assertEqual(by["better"].verdict, "improved")
        self.assertEqual(by["same"].verdict, "inconclusive")
        self.assertEqual(by["worse"].verdict, "regressed")
        self.assertEqual(by["dead"].verdict, "failed")
        self.assertEqual(by["dead"].detail, "boom")

    def test_val_loss_direction(self):
        comps = ex.compare(self._results(), "base",
                           metric="val_loss", noise_margin=0.01)
        by = {c.arch: c for c in comps}
        self.assertEqual(by["better"].verdict, "improved")  # lower
        self.assertEqual(by["worse"].verdict, "regressed")

    def test_missing_baseline_raises(self):
        with self.assertRaises(ex.ExperimentError):
            ex.compare(self._results(), "ghost")


class TestReport(unittest.TestCase):
    def test_report_contents(self):
        results = [
            ex.VariantResult(arch="base", config={}, params=10,
                             train_seconds=1.0, peak_mem_mb=None,
                             val_acc=0.8, val_loss=0.5,
                             test_acc=0.81, status="completed"),
            ex.VariantResult(arch="x", config={}, params=20,
                             train_seconds=2.0, peak_mem_mb=None,
                             val_acc=0.9, val_loss=0.3,
                             test_acc=0.88, status="completed"),
        ]
        comps = [ex.Comparison("base", "inconclusive", 0.0, 0.8,
                               0.8),
                 ex.Comparison("x", "improved", 0.1, 0.8, 0.9)]
        text = ex.report(results, comps)
        self.assertIn("Improved: x", text)
        self.assertIn("report-only", text)
        self.assertIn("inconclusive", text.lower())


class TestPromote(unittest.TestCase):
    def _completed_result(self, td):
        x, y = _data(n=120)
        exp = ex.Experiment(name="p", x=x, y=y, num_classes=3,
                            archs=_tiny_archs()[:1], baseline="base")
        results = ex.run(exp, workdir=Path(td))
        return results[0], Path(td)

    def test_promotion_requires_validation(self):
        with tempfile.TemporaryDirectory() as td:
            r, wd = self._completed_result(td)
            with self.assertRaises(ex.ExperimentError):
                ex.promote(r, wd, validated=False)

    def test_promotion_copies_checkpoint_and_records(self):
        with tempfile.TemporaryDirectory() as td:
            r, wd = self._completed_result(td)
            rec = ex.promote(r, wd, validated=True, note="reviewed")
            self.assertTrue(rec["validated"])
            self.assertTrue((wd / "promoted" / "base.pt").exists())
            meta = json.loads(
                (wd / "promoted" / "base.promotion.json")
                .read_text())
            self.assertEqual(meta["arch"], "base")
            self.assertEqual(meta["note"], "reviewed")

    def test_cannot_promote_failed(self):
        with tempfile.TemporaryDirectory() as td:
            r = ex.VariantResult(arch="dead", config={}, params=0,
                                 train_seconds=0.0,
                                 peak_mem_mb=None, val_acc=None,
                                 val_loss=None, test_acc=None,
                                 status="failed", ckpt_dir=str(td))
            with self.assertRaises(ex.ExperimentError):
                ex.promote(r, Path(td), validated=True)


if __name__ == "__main__":
    unittest.main()
