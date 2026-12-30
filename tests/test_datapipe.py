"""Tests for brain/neural/datapipe.py — dataset pipeline."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.neural import datapipe as dp


def _records(n=60, classes=("a", "b", "c")):
    return [{"text": f"sample text number {i} for class "
                    f"{classes[i % len(classes)]}",
             "label": classes[i % len(classes)]}
            for i in range(n)]


class TestAdapters(unittest.TestCase):
    def test_records_adapter(self):
        recs = _records(5)
        out = list(dp.RecordsAdapter(recs).iter_records())
        self.assertEqual(len(out), 5)

    def test_jsonlines_streaming(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl",
                                         delete=False) as f:
            for i in range(100):
                f.write(json.dumps({"text": f"t{i}", "label": "x"}) + "\n")
            f.write("{bad json\n")
            path = f.name
        recs = list(dp.JSONLinesAdapter(path).iter_records())
        self.assertEqual(len(recs), 101)   # 100 good + 1 invalid marker
        self.assertTrue(recs[-1].get("_invalid"))
        Path(path).unlink()

    def test_intent_patterns_adapter(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump({"intents": [
                {"tag": "music", "patterns": ["play music", "song"]},
                {"tag": "exit", "patterns": ["bye"]}]}, f)
            path = f.name
        recs = list(dp.IntentPatternsAdapter(path).iter_records())
        self.assertEqual(len(recs), 3)
        self.assertEqual(recs[0], {"text": "play music", "label": "music"})
        Path(path).unlink()


class TestPreprocessor(unittest.TestCase):
    def test_transform(self):
        p = dp.Preprocessor()
        self.assertEqual(p.transform("Hello, World!"), ["hello", "world"])

    def test_spec_matches(self):
        a = dp.Preprocessor().spec()
        b = dp.Preprocessor(version=2).spec()
        self.assertTrue(dp.Preprocessor.spec_matches(a, a))
        self.assertFalse(dp.Preprocessor.spec_matches(a, b))


class TestValidation(unittest.TestCase):
    def test_clean_dedup_and_counts(self):
        recs = _records(10) + [
            {"text": "", "label": "a"},                  # empty text
            {"text": "no label"},                        # missing field → schema
            {"text": "t", "label": ""},                   # empty label
            {"text": "SAMPLE TEXT NUMBER 0 FOR CLASS A",  # dup (normalized)
             "label": "a"},
            {"text": "x", "label": "bad"},               # invalid label
        ]
        clean, rep = dp.validate_and_clean(
            recs, valid_labels={"a", "b", "c"})
        self.assertEqual(rep.empty_text, 1)
        self.assertEqual(rep.missing_label, 1)
        self.assertEqual(rep.invalid_schema, 2)   # no-label + bad-label
        self.assertEqual(rep.duplicates_removed, 1)
        self.assertGreaterEqual(rep.invalid_schema, 1)
        self.assertEqual(rep.valid, len(clean))

    def test_schema_missing_field(self):
        clean, rep = dp.validate_and_clean([{"foo": 1}, {"text": "t"}])
        self.assertEqual(rep.invalid_schema, 2)
        self.assertEqual(clean, [])


class TestSplitAndLeakage(unittest.TestCase):
    def test_deterministic_split(self):
        recs = _records(60)
        s1 = dp.split_records(recs, seed=42)
        s2 = dp.split_records(recs, seed=42)
        self.assertEqual([r["text"] for r in s1["train"]],
                         [r["text"] for r in s2["train"]])
        self.assertEqual(set(s1), {"train", "val", "test"})

    def test_different_seed_different_split(self):
        recs = _records(60)
        s1 = dp.split_records(recs, seed=1)
        s2 = dp.split_records(recs, seed=2)
        self.assertNotEqual([r["text"] for r in s1["train"]][:5],
                            [r["text"] for r in s2["train"]][:5])

    def test_empty_dataset_rejected(self):
        with self.assertRaises(dp.DataPipeError):
            dp.split_records([])

    def test_tiny_dataset_rejected(self):
        with self.assertRaises(dp.DataPipeError):
            dp.split_records(_records(3))

    def test_leakage_detected(self):
        recs = _records(60)
        splits = dp.split_records(recs, seed=0)
        # force a leak: copy a train record into test
        splits["test"].append(splits["train"][0])
        r = dp.leakage_check(splits)
        self.assertFalse(r["leakage_free"])
        self.assertIn("train↔test", r["cross_split_duplicates"])

    def test_no_leakage_clean(self):
        splits = dp.split_records(_records(60), seed=0)
        r = dp.leakage_check(splits)
        self.assertTrue(r["leakage_free"])


class TestQualityReport(unittest.TestCase):
    def test_report_fields(self):
        recs = _records(60)
        rep = dp.quality_report(recs)
        self.assertEqual(rep["n_records"], 60)
        self.assertEqual(rep["n_classes"], 3)
        self.assertAlmostEqual(sum(rep["class_balance"].values()), 1.0,
                               places=2)

    def test_report_with_splits_and_clean(self):
        recs = _records(60) + [{"text": "", "label": "a"}]
        clean, cr = dp.validate_and_clean(recs)
        splits = dp.split_records(clean, seed=0)
        rep = dp.quality_report(clean, splits, cr)
        self.assertEqual(rep["empty_text"], 1)
        self.assertIn("split_leakage", rep)
        self.assertIn("split_sizes", rep)


class TestDatasetStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = dp.DatasetStore(self.tmp)

    def test_build_and_version(self):
        dv = self.store.build(dp.RecordsAdapter(_records(60)),
                              "intents", "1.0", seed=0)
        self.assertEqual(dv.counts["train"] + dv.counts["val"] +
                         dv.counts["test"], 60)
        self.assertTrue(dv.fingerprint)
        self.assertIn("name", dv.preprocessor_spec)
        self.assertTrue((Path(self.tmp) / "intents@1.0.json").exists())

    def test_reproducible_fingerprint(self):
        dv1 = self.store.build(dp.RecordsAdapter(_records(60)),
                               "d", "1", seed=0)
        store2 = dp.DatasetStore(tempfile.mkdtemp())
        dv2 = store2.build(dp.RecordsAdapter(_records(60)),
                           "d", "1", seed=0)
        self.assertEqual(dv1.fingerprint, dv2.fingerprint)

    def test_persistence_across_reload(self):
        self.store.build(dp.RecordsAdapter(_records(60)), "d", "1")
        store2 = dp.DatasetStore(self.tmp)
        self.assertIsNotNone(store2.get("d", "1"))

    def test_delete_removes(self):
        self.store.build(dp.RecordsAdapter(_records(60)), "d", "1")
        self.assertTrue(self.store.delete("d", "1"))
        self.assertIsNone(self.store.get("d", "1"))
        self.assertFalse((Path(self.tmp) / "d@1.json").exists())

    def test_preprocessing_drift_detection(self):
        p1 = dp.Preprocessor()
        p2 = dp.Preprocessor(version=2)
        self.assertFalse(dp.Preprocessor.spec_matches(
            p1.spec(), p2.spec()))

    def test_tokens_added_by_preprocessor(self):
        dv = self.store.build(dp.RecordsAdapter(_records(30)), "d", "1")
        rec = dv.split("train")[0]
        self.assertIn("tokens", rec)
        self.assertIsInstance(rec["tokens"], list)


if __name__ == "__main__":
    unittest.main()
