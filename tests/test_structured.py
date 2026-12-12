"""Tests for brain/structured.py."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import structured as st


SCHEMA = {
    "type": "object",
    "required": ["name", "age"],
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 50},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "role": {"type": "string", "enum": ["user", "admin", "guest"]},
        "tags": {"type": "array", "items": {"type": "string"},
                 "maxItems": 5},
    },
    "additionalProperties": False,
}


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = st._REGISTRY
        st._REGISTRY = Path(self.dir.name) / "schemas.json"

    def tearDown(self):
        st._REGISTRY = self._old
        self.dir.cleanup()

    def test_register_and_get(self):
        st.register_schema("person", SCHEMA, version=1)
        s = st.get_schema("person")
        self.assertEqual(s["type"], "object")
        self.assertIn("name", s["required"])

    def test_versioned_schemas(self):
        st.register_schema("x", {"type": "object"}, version=1)
        st.register_schema("x", {"type": "object", "v": 2}, version=2)
        self.assertEqual(st.get_schema("x", 1), {"type": "object"})
        self.assertEqual(st.get_schema("x", 2)["v"], 2)
        self.assertEqual(st.get_schema("x")["v"], 2)   # highest default

    def test_unknown_schema_none(self):
        self.assertIsNone(st.get_schema("nonexistent"))


class TestValidate(unittest.TestCase):
    def test_valid_instance(self):
        errs = st.validate({"name": "Al", "age": 30, "role": "user"},
                           SCHEMA)
        self.assertEqual(errs, [])

    def test_missing_required(self):
        errs = st.validate({"name": "Al"}, SCHEMA)
        self.assertTrue(any("age" in e for e in errs))

    def test_type_mismatch(self):
        errs = st.validate({"name": "Al", "age": "thirty"}, SCHEMA)
        self.assertTrue(any("expected integer" in e for e in errs))

    def test_bool_not_integer(self):
        errs = st.validate({"name": "Al", "age": True}, SCHEMA)
        self.assertTrue(any("boolean" in e for e in errs))

    def test_range_violation(self):
        errs = st.validate({"name": "Al", "age": 200}, SCHEMA)
        self.assertTrue(any("maximum" in e for e in errs))

    def test_enum_violation(self):
        errs = st.validate({"name": "Al", "age": 5, "role": "superuser"},
                           SCHEMA)
        self.assertTrue(any("enum" in e for e in errs))

    def test_additional_properties_rejected(self):
        errs = st.validate({"name": "Al", "age": 5, "evil": "x"}, SCHEMA)
        self.assertTrue(any("unexpected" in e for e in errs))

    def test_nested_schema(self):
        sch = {"type": "object", "properties": {
            "user": {"type": "object", "required": ["id"],
                     "properties": {"id": {"type": "integer"}}}}}
        errs = st.validate({"user": {"id": "abc"}}, sch)
        self.assertTrue(any("integer" in e for e in errs))

    def test_max_items(self):
        errs = st.validate({"name": "A", "age": 1,
                            "tags": ["a"] * 10}, SCHEMA)
        self.assertTrue(any("maxItems" in e for e in errs))


class TestParse(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(st.parse_json('{"a": 1}'), {"a": 1})

    def test_markdown_fence(self):
        self.assertEqual(st.parse_json('```json\n{"a": 2}\n```'),
                         {"a": 2})

    def test_prose_wrapped(self):
        self.assertEqual(st.parse_json('Here is the result: {"a": 3} done'),
                         {"a": 3})

    def test_no_json_raises(self):
        with self.assertRaises(st.SchemaError):
            st.parse_json("no json here")

    def test_unbalanced_raises(self):
        with self.assertRaises(st.SchemaError):
            st.parse_json('{"a": ')

    def test_oversized_rejected(self):
        with self.assertRaises(st.SchemaError):
            st.parse_json('{"a": "' + "x" * (st.MAX_RESPONSE_BYTES + 100)
                          + '"}')


class TestExtract(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = st._REGISTRY
        st._REGISTRY = Path(self.dir.name) / "schemas.json"
        st.register_schema("person", SCHEMA)

    def tearDown(self):
        st._REGISTRY = self._old
        self.dir.cleanup()

    def test_clean_extract(self):
        r = st.extract('{"name":"Al","age":30}', "person")
        self.assertTrue(r["ok"])
        self.assertTrue(r["syntactic_ok"])
        self.assertTrue(r["semantic_ok"])
        self.assertEqual(r["value"]["name"], "Al")

    def test_schema_violation_no_reprompt(self):
        r = st.extract('{"name":"Al","age":999}', "person")
        self.assertFalse(r["ok"])
        self.assertFalse(r["syntactic_ok"])
        self.assertTrue(r["errors"])

    def test_bounded_reprompt_repairs(self):
        # first response bad, reprompt returns good
        calls = []
        def reprompt(err):
            calls.append(err)
            return '{"name":"Bo","age":25}'
        r = st.extract('{"name":"Al","age":999}', "person",
                       reprompt=reprompt)
        self.assertTrue(r["ok"])
        self.assertEqual(r["repairs"], 1)
        self.assertEqual(len(calls), 1)

    def test_reprompt_exhaustion(self):
        def reprompt(err):
            return '{"bad": true}'   # never valid
        r = st.extract('{"bad":1}', "person", reprompt=reprompt,
                       max_repairs=2)
        self.assertFalse(r["ok"])
        self.assertLessEqual(r["repairs"], 2)

    def test_semantic_layer_separate(self):
        # schema-valid but semantically wrong (age ok, name is "admin")
        def sem(v):
            return ["name is reserved"] if v.get("name") == "admin" \
                else []
        r = st.extract('{"name":"admin","age":30}', "person",
                       semantic_check=sem)
        self.assertTrue(r["syntactic_ok"])     # passed schema
        self.assertFalse(r["semantic_ok"])     # failed business rule
        self.assertFalse(r["ok"])

    def test_safe_tool_args_note(self):
        r = st.safe_tool_args('{"name":"Al","age":30}', "person")
        self.assertTrue(r["ok"])
        self.assertIn("authorize", r["note"])


class TestAdversarial(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._old = st._REGISTRY
        st._REGISTRY = Path(self.dir.name) / "schemas.json"
        st.register_schema("person", SCHEMA)

    def tearDown(self):
        st._REGISTRY = self._old
        self.dir.cleanup()

    def test_injection_string_is_just_data(self):
        # 'rm -rf /;' inside a JSON string is VALID data — schema can't
        # reject it; semantic_check is the caller's job. This is exactly
        # why syntactic ≠ semantic validity.
        payload = '{"name":"rm -rf /;","age":1}'
        r = st.extract(payload, "person")
        self.assertTrue(r["syntactic_ok"])   # parses + schema-valid
        self.assertTrue(r["ok"])             # engine accepts it —
        # caller MUST apply semantic_check/authorization before use

    def test_semantic_check_catches_injection(self):
        import re as _re
        def sem(v):
            return ["hostile content"] if _re.search(
                r"rm -rf|script|;", str(v.get("name", "")),
                _re.I) else []
        r = st.extract('{"name":"rm -rf /;","age":1}', "person",
                       semantic_check=sem)
        self.assertTrue(r["syntactic_ok"])
        self.assertFalse(r["semantic_ok"])
        self.assertFalse(r["ok"])

    def test_schema_valid_but_hostile_value(self):
        # valid JSON+schema, hostile content — semantic layer must catch
        r = st.extract('{"name":"<script>alert(1)</script>","age":1}',
                       "person")
        self.assertTrue(r["syntactic_ok"])   # schema doesn't care
        # caller's semantic_check would reject — engine exposes the split


if __name__ == "__main__":
    unittest.main()
