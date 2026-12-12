"""Property-based tests — deterministic, stdlib-only (no hypothesis).

Uses tests.helpers.forall: seeded RNG → reproducible counterexamples.
Targets: parsers, serializers, validators, schedulers, state machines —
pure functions where invariants are meaningful.
"""
import json
import random
import unittest

from tests import helpers


class TestNormalizeProperties(unittest.TestCase):
    """core.intents.normalize — parser invariants."""

    def test_always_returns_str(self):
        from core.intents import normalize
        fails = helpers.forall(
            helpers.gen_str(50), lambda s: isinstance(normalize(s), str))
        self.assertEqual(fails, [])

    def test_idempotent(self):
        from core.intents import normalize
        fails = helpers.forall(
            helpers.gen_str(60, "abc XYZ019 .,!?;:\n\t"),
            lambda s: normalize(normalize(s)) == normalize(s))
        self.assertEqual(fails, [])

    def test_output_has_no_edge_punct_or_double_space(self):
        from core.intents import normalize

        def ok(s):
            n = normalize(s)
            return not n.startswith((" ", ".", ",", "!", "?", ";", ":")) \
                and "  " not in n
        fails = helpers.forall(helpers.gen_str(60), ok)
        self.assertEqual(fails, [])

    def test_deterministic(self):
        from core.intents import normalize
        fails = helpers.forall(
            helpers.gen_str(40),
            lambda s: normalize(s) == normalize(s))
        self.assertEqual(fails, [])


class TestRedactProperties(unittest.TestCase):
    """core.securelog._redact — serializer/redaction invariants."""

    def test_idempotent(self):
        from core.securelog import _redact
        fails = helpers.forall(
            helpers.gen_str(80, "abc sk-1234567890 token=xyz password=p "),
            lambda s: _redact(_redact(s)) == _redact(s))
        self.assertEqual(fails, [])

    def test_never_raises_on_arbitrary_str(self):
        from core.securelog import _redact
        fails = helpers.forall(helpers.gen_str(200),
                               lambda s: _redact(s) is not None)
        self.assertEqual(fails, [])

    def test_secret_patterns_removed(self):
        from core.securelog import _redact

        def ok(s):
            out = _redact(s)
            return "sk-1234567890abcdef" not in out \
                and "token=supersecret" not in out
        fails = helpers.forall(
            helpers.gen_str(60, "pre sk-1234567890abcdef post "
                                 "token=supersecret end "), ok)
        self.assertEqual(fails, [])


class TestEntityIdProperties(unittest.TestCase):
    """brain.kg.entity_id — deterministic ID serializer."""

    def test_deterministic(self):
        from brain.kg import entity_id
        fails = helpers.forall(
            helpers.gen_str(15, "abcABC019 "),
            lambda n: entity_id("Person", n) == entity_id("Person", n))
        self.assertEqual(fails, [])

    def test_distinct_names_distinct_ids(self):
        from brain.kg import entity_id

        def ok(n):
            return entity_id("Person", n) != entity_id("Person", n + "x")
        fails = helpers.forall(helpers.gen_str(15, "abc"), ok)
        self.assertEqual(fails, [])

    def test_type_matters(self):
        from brain.kg import entity_id
        fails = helpers.forall(
            helpers.gen_str(10, "abc"),
            lambda n: entity_id("Person", n) !=
                      entity_id("Company", n))
        self.assertEqual(fails, [])


class TestEstTokensProperties(unittest.TestCase):
    """brain.compaction.est_tokens — monotone step function."""

    def test_always_at_least_one(self):
        from brain.compaction import est_tokens
        fails = helpers.forall(helpers.gen_str(80),
                               lambda s: est_tokens(s) >= 1)
        self.assertEqual(fails, [])

    def test_prefix_non_decreasing(self):
        from brain.compaction import est_tokens

        def ok(s):
            # any prefix must not estimate MORE tokens than full string
            for i in range(0, len(s), max(1, len(s) // 5)):
                if est_tokens(s[:i]) > est_tokens(s):
                    return False
            return True
        fails = helpers.forall(helpers.gen_str(60), ok)
        self.assertEqual(fails, [])


class TestJsonCacheProperties(unittest.TestCase):
    """core.jsoncache — JSON serializer roundtrip."""

    def test_json_roundtrip(self):
        import tempfile
        from pathlib import Path
        from core import jsoncache
        jsoncache._cache.clear()

        def ok(v):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "f.json"
                p.write_text(json.dumps(v), encoding="utf-8")
                return jsoncache.load_json(p) == v
        fails = helpers.forall(helpers.gen_json_value(), ok, n=60)
        jsoncache._cache.clear()
        self.assertEqual(fails, [])

    def test_corrupt_never_raises(self):
        import tempfile
        from pathlib import Path
        from core import jsoncache
        jsoncache._cache.clear()

        def ok(s):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "f.json"
                p.write_text(s, encoding="utf-8",
                             errors="replace")
                try:
                    jsoncache.load_json(p, default="D")
                    return True
                except Exception:
                    return False
        fails = helpers.forall(helpers.gen_str(30, "{}[]abc\"':,"),
                               ok, n=60)
        jsoncache._cache.clear()
        self.assertEqual(fails, [])


class TestRuleConditionProperties(unittest.TestCase):
    """core.rules condition eval — never raises, returns bool pair."""

    def test_check_never_raises(self):
        from core import rules as rl
        eng = rl.RuleEngine()

        def gen(r):
            payload = {}
            for i in range(r.randint(0, 4)):
                payload[f"k{i}"] = r.choice(
                    [r.randint(-10, 10), "s", True, None,
                     {"n": r.randint(0, 5)}])
            cond = rl.Condition(
                field=r.choice(["k0", "k1", "k2", "k3", "k9",
                                "k0.n", "missing"]),
                op=r.choice(sorted(rl.OPS)),
                value=r.choice([0, 1, "s", True, None]))
            return payload, cond

        def ok(pair):
            payload, cond = pair
            res = eng._check(cond, payload)
            return isinstance(res, tuple) and len(res) == 2 \
                and isinstance(res[0], bool)
        fails = helpers.forall(gen, ok, n=200)
        self.assertEqual(fails, [])


class TestPrefsValidationProperties(unittest.TestCase):
    """core.prefs — reserved/sensitive keys always rejected."""

    def test_reserved_key_always_rejected(self):
        import tempfile
        from pathlib import Path
        from core import prefs

        def gen(r):
            return r.choice(["api_key", "user_password", "auth_token",
                             "secret_sauce", "admin_role", "credential_x"])

        def ok(key):
            with tempfile.TemporaryDirectory() as d:
                pm = prefs.PreferenceStore(Path(d) / "p.json")
                try:
                    pm.set(key, "v", category="style")
                    return False
                except Exception:
                    return True
        fails = helpers.forall(gen, ok, n=50)
        self.assertEqual(fails, [])


class TestThreadsProperties(unittest.TestCase):
    """compute.cpusched — bounded suggestions, non-mutating env."""

    def test_suggest_within_bounds(self):
        from compute import cpusched

        def ok(kind):
            r = cpusched.recommended_threads(kind)
            if kind != "ollama":
                return r.get("suggest") is None
            return 1 <= r["suggest"] <= max(1, cpusched.logical_cpus())
        fails = helpers.forall(
            lambda r: r.choice(["ollama", "torch", "x", ""]), ok, n=30)
        self.assertEqual(fails, [])

    def test_apply_env_does_not_mutate(self):
        import os
        from compute import cpusched

        def ok(n):
            env = {"A": "1"}
            out = cpusched.apply_scoped_env(env, n)
            return env == {"A": "1"} and \
                out.get("OLLAMA_NUM_THREAD") == str(max(1, int(n)))
        fails = helpers.forall(helpers.gen_int(-5, 64), ok, n=60)
        self.assertEqual(fails, [])


class TestEventBusSchemaProperties(unittest.TestCase):
    """core.eventbus — schema validation rejects bad payloads."""

    def test_missing_required_rejected(self):
        from core.eventbus import EventBus, EventSchema, SchemaError
        bus = EventBus()
        bus.register_schema(EventSchema(
            name="t.evt", version=1, category="task",
            required_fields=["mandatory"]))

        def ok(v):
            try:
                bus.publish("t.evt", {"other": v})
                return False
            except SchemaError:
                return True
        fails = helpers.forall(helpers.gen_json_value(), ok, n=40)
        self.assertEqual(fails, [])


class TestDeterminism(unittest.TestCase):
    """Same seed → same counterexamples (reproducibility contract)."""

    def test_forall_reproducible(self):
        def gen(r):
            return r.randint(0, 100)

        f1 = helpers.forall(gen, lambda x: x < 50, n=100, seed=42)
        f2 = helpers.forall(gen, lambda x: x < 50, n=100, seed=42)
        self.assertEqual([v for v, _ in f1], [v for v, _ in f2])

    def test_forall_finds_real_failure(self):
        fails = helpers.forall(lambda r: r.randint(0, 100),
                               lambda x: x < 10, n=200, seed=1)
        self.assertTrue(fails)   # must actually find counterexamples


if __name__ == "__main__":
    unittest.main()
