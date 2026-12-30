"""Tests for compute/compat.py."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compute import compat


class TestCompat(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = compat._DB
        compat._DB = Path(self.dir.name) / "compat.json"

    def tearDown(self):
        compat._DB = self._old
        self.dir.cleanup()

    def test_upsert_climbs_states(self):
        rid = compat.record_id("windows", "x64", "cuda", "ollama", "gguf")
        compat.upsert(rid, "upstream_supported", "docs_only")
        compat.upsert(rid, "device_detectable", "physical", "RTX found")
        s = compat.status(rid)
        self.assertIn("upstream_supported", s["achieved"])
        self.assertIn("device_detectable", s["achieved"])

    def test_mocked_not_physical_for_inference(self):
        rid = compat.record_id("linux", "arm64", "metal", "ollama", "gguf")
        compat.upsert(rid, "inference_tested", "mocked", "unit test")
        s = compat.status(rid)
        # inference_tested achieved but NOT effective without physical
        self.assertNotEqual(s["effective_level"], "inference_tested")

    def test_physical_counts_for_inference(self):
        rid = compat.record_id("windows", "x64", "cuda", "ollama", "gguf")
        compat.upsert(rid, "inference_tested", "physical", "real run")
        s = compat.status(rid)
        self.assertEqual(s["effective_level"], "inference_tested")

    def test_invalid_state_rejected(self):
        with self.assertRaises(ValueError):
            compat.upsert("x", "bogus_state", "physical")

    def test_invalid_evidence_rejected(self):
        with self.assertRaises(ValueError):
            compat.upsert("x", "init_tested", "vibes")

    def test_mark_stale_on_runtime_change(self):
        rid = compat.record_id("windows", "x64", "cuda", "ollama:0.40", "gguf")
        compat.upsert(rid, "inference_tested", "physical")
        n = compat.mark_stale("ollama:0.40")
        self.assertEqual(n, 1)
        self.assertTrue(compat.status(rid)["stale"])
        # upsert clears stale
        compat.upsert(rid, "inference_tested", "physical", "revalidated")
        self.assertFalse(compat.status(rid)["stale"])

    def test_unknown_record_status(self):
        s = compat.status("nonexistent")
        self.assertEqual(s["achieved"], [])
        self.assertIn("untested", s["note"])

    def test_report_mentions_evidence_kind(self):
        rid = compat.record_id("windows", "x64", "vulkan", "ollama", "gguf")
        compat.upsert(rid, "device_detectable", "mocked")
        txt = compat.matrix_report()
        self.assertIn(rid, txt)
        self.assertIn("mocked/simulated only", txt)

    def test_contract_template(self):
        c = compat.add_backend_contract("directml", "onnxruntime",
                                        "compute/plugins/dml.py")
        self.assertIn("capabilities()", c["required_contract"][0])
        self.assertEqual(c["validation_steps"], compat.STATES)


if __name__ == "__main__":
    unittest.main()
