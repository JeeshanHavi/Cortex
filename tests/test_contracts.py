"""Tests for core/contracts.py — typed records & boundary validation."""
import unittest

from core import contracts as ct


class TestErrors(unittest.TestCase):
    def test_contract_error_has_path(self):
        e = ct.ContractError("a.b", "int", "x")
        self.assertEqual(e.path, "a.b")
        self.assertIn("a.b", str(e))
        self.assertIn("int", str(e))

    def test_hierarchy(self):
        self.assertTrue(issubclass(ct.ContractError, ct.CortexError))
        self.assertTrue(issubclass(ct.SchemaVersionError,
                                   ct.ContractError))
        self.assertTrue(issubclass(ct.ValidationError, ct.CortexError))
        self.assertTrue(issubclass(ct.BackendError, ct.CortexError))


class TestTaskState(unittest.TestCase):
    def test_parse_valid(self):
        self.assertEqual(ct.TaskState.parse("running"),
                         ct.TaskState.RUNNING)

    def test_parse_invalid_raises(self):
        with self.assertRaises(ct.ContractError):
            ct.TaskState.parse("bogus")

    def test_all_states_distinct(self):
        self.assertEqual(len(set(ct.TaskState)), 6)


class TestTypedRecords(unittest.TestCase):
    def test_route_decision_no_confidence_field(self):
        # honesty: routing is deterministic — no fabricated confidence
        rd = ct.RouteDecision(route="math", reason="expr")
        self.assertFalse(hasattr(rd, "confidence"))
        self.assertEqual(rd.fallback, "llm")

    def test_route_decision_empty_route_rejected(self):
        with self.assertRaises(ct.ContractError):
            ct.RouteDecision(route="")

    def test_capability_defaults(self):
        c = ct.Capability(name="ollama", available=False,
                          detail="unreachable")
        self.assertFalse(c.supports_streaming)
        self.assertIsNone(c.max_context)

    def test_model_metadata_roundtrip(self):
        m = ct.ModelMetadata(name="llama", format="gguf",
                             size_bytes=100, sha256="abc")
        d = m.to_dict()
        self.assertEqual(d["name"], "llama")
        self.assertEqual(d["sha256"], "abc")

    def test_record_envelope(self):
        e = ct.RecordEnvelope("rule", 1, {"x": 1})
        d = e.to_dict()
        self.assertEqual(d["schema"], "rule")
        self.assertIn("created", d)


class TestSchemaVersions(unittest.TestCase):
    def test_known_schema_ok(self):
        ok, _ = ct.check_version("record", 1, {"a": 1})
        self.assertTrue(ok)

    def test_unknown_schema_rejected(self):
        with self.assertRaises(ct.SchemaVersionError):
            ct.check_version("nope", 1)

    def test_too_new_rejected(self):
        with self.assertRaises(ct.SchemaVersionError):
            ct.check_version("record", 99)

    def test_bad_version_rejected(self):
        with self.assertRaises(ct.SchemaVersionError):
            ct.check_version("record", 0)
        with self.assertRaises(ct.SchemaVersionError):
            ct.check_version("record", "1")

    def test_migration_applied(self):
        ct.MIGRATIONS[("test_schema", 1)] = lambda p: {**p, "v2": True}
        ct.SCHEMA_VERSIONS["test_schema"] = 2
        try:
            ok, data = ct.check_version("test_schema", 1,
                                        {"a": 1})
            self.assertTrue(ok)
            self.assertTrue(data["v2"])
        finally:
            del ct.MIGRATIONS[("test_schema", 1)]
            del ct.SCHEMA_VERSIONS["test_schema"]

    def test_unmigratable_returns_false(self):
        ct.SCHEMA_VERSIONS["test_schema2"] = 2
        try:
            ok, data = ct.check_version("test_schema2", 1, {"a": 1})
            self.assertFalse(ok)
            self.assertIsNone(data)
        finally:
            del ct.SCHEMA_VERSIONS["test_schema2"]

    def test_envelope_check_valid(self):
        env = {"schema": "record", "schema_version": 1,
               "payload": {"x": 1}, "created": 1.0}
        e = ct.envelope_check(env)
        self.assertEqual(e.schema, "record")
        self.assertEqual(e.payload["x"], 1)

    def test_envelope_check_bad(self):
        with self.assertRaises(ct.ContractError):
            ct.envelope_check({"schema": "record"})  # missing fields


class TestValidateMapping(unittest.TestCase):
    def test_valid(self):
        out = ct.validate_mapping({"a": 1, "b": "x"},
                                  {"a": int, "b": str})
        self.assertEqual(out["a"], 1)

    def test_missing_required(self):
        with self.assertRaises(ct.ContractError) as cm:
            ct.validate_mapping({}, {"a": int})
        self.assertEqual(cm.exception.path, "a")

    def test_wrong_type_path(self):
        with self.assertRaises(ct.ContractError) as cm2:
            ct.validate_mapping({"age": "x"}, {"age": int},
                                path="user")
        self.assertEqual(cm2.exception.path, "user.age")

    def test_optional_field(self):
        spec = ct.FieldSpecDict(type=int, optional=True)
        ct.validate_mapping({}, {"maybe": spec})
        ct.validate_mapping({"maybe": 3}, {"maybe": spec})
        with self.assertRaises(ct.ContractError):
            ct.validate_mapping({"maybe": "x"}, {"maybe": spec})

    def test_callable_spec(self):
        ct.validate_mapping({"v": 5}, {"v": lambda x: x > 0})
        with self.assertRaises(ct.ContractError):
            ct.validate_mapping({"v": -1}, {"v": lambda x: x > 0})

    def test_tuple_type_spec(self):
        ct.validate_mapping({"v": 1.5}, {"v": (int, float)})
        with self.assertRaises(ct.ContractError):
            ct.validate_mapping({"v": "s"}, {"v": (int, float)})

    def test_unknown_keys_allowed(self):
        # forward-compat: extra fields pass through
        out = ct.validate_mapping({"a": 1, "future": {"x": 1}},
                                  {"a": int})
        self.assertIn("future", out)

    def test_non_dict_rejected(self):
        with self.assertRaises(ct.ContractError):
            ct.validate_mapping([1, 2], {"a": int})


class TestBoundaryValidators(unittest.TestCase):
    def test_api_response(self):
        ct.validate_api_response({"object": "chat.completion"})
        with self.assertRaises(ct.ContractError):
            ct.validate_api_response({"object": 5})

    def test_plugin_message(self):
        ct.validate_plugin_message(
            {"plugin": "p", "hook": "on_load", "payload": {}})
        with self.assertRaises(ct.ContractError):
            ct.validate_plugin_message({"plugin": "p"})

    def test_model_output_json_string(self):
        out = ct.validate_model_output('{"answer": 42}',
                                       expect_keys=["answer"])
        self.assertEqual(out["answer"], 42)

    def test_model_output_bad_json(self):
        with self.assertRaises(ct.ContractError):
            ct.validate_model_output("not json at all")

    def test_model_output_missing_key(self):
        with self.assertRaises(ct.ContractError) as cm:
            ct.validate_model_output({"a": 1}, expect_keys=["b"])
        self.assertEqual(cm.exception.path, "model_output.b")

    def test_model_output_non_dict(self):
        with self.assertRaises(ct.ContractError):
            ct.validate_model_output([1, 2, 3])

    def test_config_any_object(self):
        ct.validate_config({"anything": object()})
        with self.assertRaises(ct.ContractError):
            ct.validate_config("not a dict")

    def test_worker_message_valid(self):
        ct.validate_worker_message({"id": "r1", "result": {"ok": 1}})
        ct.validate_worker_message({"id": "r1", "error": "boom"})

    def test_worker_message_rejects_bad_shapes(self):
        for bad in ([1, 2], {"result": 1}, {"id": "x"},
                    {"id": "x", "result": 1, "error": "e"},
                    "string", 42):
            with self.assertRaises(ct.ContractError, msg=str(bad)):
                ct.validate_worker_message(bad)

    def test_import_record_per_kind(self):
        ct.validate_import_record({"id": "1", "key": "k",
                                   "value": 1}, "memory")
        ct.validate_import_record({"id": "1", "name": "n",
                                   "api_version": 1},
                                  "plugin_manifests")
        with self.assertRaises(ct.ContractError):
            ct.validate_import_record({"id": "1"}, "memory")


class TestAnnotationsHonest(unittest.TestCase):
    """Contracts must not promise what code doesn't do."""

    def test_route_decision_is_frozen(self):
        rd = ct.RouteDecision(route="llm")
        with self.assertRaises(Exception):
            rd.route = "math"   # frozen dataclass

    def test_model_metadata_frozen(self):
        m = ct.ModelMetadata(name="x")
        with self.assertRaises(Exception):
            m.name = "y"


if __name__ == "__main__":
    unittest.main()
