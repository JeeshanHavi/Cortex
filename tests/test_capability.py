"""Tests for core/capability.py — registry, planning, privacy, contracts."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import capability as cap


class TestRegistry(unittest.TestCase):
    def test_seed_populates_real_subsystems(self):
        cap._seed()
        names = {c.name for c in cap.all_caps()}
        for expected in ("math_solver", "conversation_llm",
                         "cloud_provider", "knowledge_search",
                         "image_search"):
            self.assertIn(expected, names)

    def test_typed_fields_present(self):
        cap._seed()
        for c in cap.all_caps():
            self.assertTrue(c.name and c.kind and c.inputs
                            and c.outputs and c.owner)
            self.assertIn(c.privacy, ("local", "cloud", "mixed"))
            self.assertIn(c.resource_cost, ("low", "medium", "high"))

    def test_by_kind_filter(self):
        cap._seed()
        self.assertTrue(cap.by_kind("deterministic"))
        self.assertTrue(cap.by_kind("llm_local"))
        self.assertTrue(cap.by_kind("llm_cloud"))

    def test_privileged_flag_default_false(self):
        cap._seed()
        # no seeded capability may authorize privileged ops
        self.assertFalse(any(c.privileged for c in cap.all_caps()))

    def test_register_custom(self):
        c = cap.Capability("x", "tool", ["a"], ["b"], owner="t")
        cap.register(c)
        self.assertIs(cap.get("x"), c)
        cap._REGISTRY.pop("x", None)


class TestPlan(unittest.TestCase):
    def test_math_routes_deterministic(self):
        r = cap.TaskRequest("what is 2+2?")
        p = cap.plan(r)
        self.assertEqual(p["route"], "math")
        self.assertEqual(p["capability"], "math_solver")
        self.assertEqual(p["capability_kind"], "deterministic")

    def test_llm_fallback_capability(self):
        r = cap.TaskRequest("write me a poem about the sea")
        p = cap.plan(r)
        self.assertEqual(p["route"], "llm")
        self.assertEqual(p["capability"], "conversation_llm")

    def test_trace_id_present(self):
        r = cap.TaskRequest("hi")
        p = cap.plan(r)
        self.assertTrue(p["trace_id"])
        self.assertEqual(len(p["trace_id"]), 12)

    def test_explain_produces_text(self):
        r = cap.TaskRequest("what is 5*5?")
        txt = cap.explain(r)
        self.assertIn("route=", txt)
        self.assertIn("math", txt)

    def test_privacy_offline_blocks_cloud(self):
        r = cap.TaskRequest("write a poem")
        with mock.patch("brain.privacy.offline", return_value=True):
            p = cap.plan(r)
        # conversation_llm is local — cloud_permitted flag reflects policy
        self.assertFalse(p["cloud_permitted"])


class TestNeuralCapabilities(unittest.TestCase):
    def test_dnn_and_nlp_registered(self):
        cap._seed()
        dnn = cap.get("neural_intent")
        nlp = cap.get("nlp_processor")
        self.assertIsNotNone(dnn)
        self.assertIsNotNone(nlp)
        self.assertEqual(dnn.kind, "dnn")
        self.assertEqual(nlp.kind, "nlp")
        self.assertEqual(dnn.privacy, "local")
        self.assertEqual(nlp.privacy, "local")
        # DNN must declare its limited trained scope in failure modes
        self.assertIn("low_confidence", dnn.failure_modes)

    def test_intent_probe_mocked(self):
        with mock.patch("brain.neural.neural_node.chatbot",
                        return_value="music"):
            r = cap.intent_probe("play some music")
        self.assertEqual(r["capability"], "neural_intent")
        self.assertEqual(r["intent_tag"], "music")
        self.assertIn("intents.json", r["trained_scope"])

    def test_intent_probe_unavailable_returns_none(self):
        with mock.patch("brain.neural.neural_node.chatbot",
                        side_effect=RuntimeError("no model")):
            self.assertIsNone(cap.intent_probe("anything"))

    def test_intent_probe_empty_tag_returns_none(self):
        with mock.patch("brain.neural.neural_node.chatbot",
                        return_value=""):
            self.assertIsNone(cap.intent_probe("anything"))

    def test_nlp_process_shape(self):
        r = cap.nlp_process("hello world")
        self.assertEqual(r["capability"], "nlp_processor")
        self.assertGreater(r["n_tokens"], 0)
        self.assertEqual(len(r["tokens"]), len(r["stems"]))

    def test_nlp_process_error_safe(self):
        with mock.patch("brain.neural.language_processor.tokenize",
                        side_effect=RuntimeError("x")):
            r = cap.nlp_process("hi")
        self.assertIn("error", r)
        self.assertEqual(r["n_tokens"], 0)

    def test_plan_does_not_use_dnn_by_default(self):
        # plan() preserves existing routing — DNN is opt-in via
        # intent_probe, never silently substituted for the LLM
        p = cap.plan(cap.TaskRequest("write a poem"))
        self.assertNotEqual(p["capability"], "neural_intent")


class TestContractReport(unittest.TestCase):
    def test_report_shape(self):
        rep = cap.contract_report()
        self.assertIn("total", rep)
        self.assertIn("by_kind", rep)
        self.assertIn("cloud_caps", rep)
        self.assertGreater(rep["total"], 5)


if __name__ == "__main__":
    unittest.main()
