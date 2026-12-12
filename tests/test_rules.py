"""Tests for core/rules.py — rule engine & automations."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from core import rules as rl


def mk_rule(**kw):
    args = dict(name="r1", trigger={"kind": "event", "event": "test.evt"},
                actions=[rl.Action("log", {"message": "hi"})])
    args.update(kw)
    eng = rl.RuleEngine()
    return eng.create(**args)


class TestValidation(unittest.TestCase):
    def test_bad_trigger_kind(self):
        eng = rl.RuleEngine()
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "bogus"},
                       [rl.Action("log")])

    def test_bad_action_kind(self):
        eng = rl.RuleEngine()
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "manual"},
                       [rl.Action("eval_python")])

    def test_bad_condition_op(self):
        eng = rl.RuleEngine()
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "manual"}, [rl.Action("log")],
                       conditions=[rl.Condition("a", op="exec")])

    def test_no_actions_rejected(self):
        eng = rl.RuleEngine()
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "manual"}, [])

    def test_too_many_conditions(self):
        eng = rl.RuleEngine()
        conds = [rl.Condition(f"f{i}") for i in range(9)]
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "manual"}, [rl.Action("log")],
                       conditions=conds)


class TestPrivileged(unittest.TestCase):
    def test_privileged_requires_confirmation(self):
        eng = rl.RuleEngine()
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "manual"},
                       [rl.Action("webhook", {"url": "http://x"})])

    def test_privileged_with_confirmation_ok(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "manual"},
                       [rl.Action("webhook", {"url": "http://x"})],
                       user_confirmed=True)
        self.assertTrue(r.privileged)

    def test_model_output_cannot_privileged(self):
        eng = rl.RuleEngine()
        with self.assertRaises(rl.RuleError):
            eng.create("x", {"kind": "manual"},
                       [rl.Action("write_file", {"path": "a",
                                                 "content": "b"})],
                       source="model_output", user_confirmed=True)

    def test_model_output_rule_disabled(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "manual"},
                       [rl.Action("log")], source="model_output")
        self.assertFalse(r.enabled)

    def test_model_output_enable_needs_confirm(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "manual"},
                       [rl.Action("log")], source="model_output")
        # log is non-privileged → enable ok without confirm
        eng.set_enabled(r.id, True)
        self.assertTrue(r.enabled)


class TestConditions(unittest.TestCase):
    def test_eq_match(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")],
                       conditions=[rl.Condition("level", "eq", "warn")])
        fired = eng.handle_event("e", {"level": "warn"})
        self.assertEqual(len(fired), 1)

    def test_condition_fail_no_fire(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")],
                       conditions=[rl.Condition("level", "eq", "warn")])
        fired = eng.handle_event("e", {"level": "info"})
        self.assertEqual(fired, [])
        self.assertEqual(r.fires, 0)

    def test_nested_field(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")],
                       conditions=[rl.Condition("a.b.c", "eq", 5)])
        fired = eng.handle_event("e", {"a": {"b": {"c": 5}}})
        self.assertEqual(len(fired), 1)

    def test_gt_numeric(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")],
                       conditions=[rl.Condition("cpu", "gt", 90)])
        self.assertEqual(len(eng.handle_event("e", {"cpu": 95})), 1)
        self.assertEqual(eng.handle_event("e", {"cpu": 50}), [])

    def test_exists_missing(self):
        eng = rl.RuleEngine()
        r1 = eng.create("a", {"kind": "event", "event": "e"},
                        [rl.Action("log")],
                        conditions=[rl.Condition("x", "exists")])
        r2 = eng.create("b", {"kind": "event", "event": "e"},
                        [rl.Action("log")],
                        conditions=[rl.Condition("x", "missing")])
        eng.handle_event("e", {"x": 1})
        self.assertEqual(r1.fires, 1)
        self.assertEqual(r2.fires, 0)
        eng.handle_event("e", {})
        self.assertEqual(r1.fires, 1)
        self.assertEqual(r2.fires, 1)


class TestFiring(unittest.TestCase):
    def test_event_fires_and_history(self):
        eng = rl.RuleEngine()
        notes = []
        eng.notifier = lambda n, m, p: notes.append((n, m))
        r = eng.create("alert", {"kind": "event", "event": "err"},
                       [rl.Action("notify", {"message": "boom"})])
        fired = eng.handle_event("err", {"x": 1})
        self.assertEqual(len(fired), 1)
        self.assertEqual(notes[0][1], "boom")
        self.assertEqual(r.fires, 1)
        self.assertTrue(eng.history_for(r.id))

    def test_wrong_event_no_fire(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "a"},
                       [rl.Action("log")])
        self.assertEqual(eng.handle_event("b", {}), [])
        self.assertEqual(r.fires, 0)

    def test_disabled_rule_no_fire(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")], enabled=False)
        self.assertEqual(eng.handle_event("e", {}), [])

    def test_cooldown(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")], cooldown_s=60)
        eng.handle_event("e", {})
        eng.handle_event("e", {})
        self.assertEqual(r.fires, 1)   # second within cooldown

    def test_max_fires(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")], max_fires=2,
                       cooldown_s=0)
        eng.handle_event("e", {})
        eng.handle_event("e", {})
        eng.handle_event("e", {})
        self.assertEqual(r.fires, 2)

    def test_global_rate_limit(self):
        eng = rl.RuleEngine()
        for i in range(rl.MAX_FIRES_PER_MIN):
            r = eng.create(f"r{i}", {"kind": "event", "event": "e"},
                           [rl.Action("log")], cooldown_s=0)
        eng.handle_event("e", {})
        total = sum(x.fires for x in eng.rules.values())
        self.assertLessEqual(total, rl.MAX_FIRES_PER_MIN)

    def test_recursion_guard(self):
        """Rule action that emits an event must not retrigger rules."""
        eng = rl.RuleEngine()
        calls = []

        def notifier(name, msg, payload):
            calls.append(name)
            # simulate action emitting an event mid-fire
            eng.handle_event("loop.evt", {})

        eng.notifier = notifier
        eng.create("loopy", {"kind": "event", "event": "loop.evt"},
                   [rl.Action("notify", {"message": "x"})])
        eng.create("starter", {"kind": "event", "event": "start"},
                   [rl.Action("notify", {"message": "go"})])
        eng.handle_event("start", {})
        # starter fires once; its notify emits loop.evt → _firing
        # guard blocks re-entry → loopy never fires
        self.assertEqual(calls.count("loopy"), 0)

    def test_manual_trigger(self):
        eng = rl.RuleEngine()
        r = eng.create("m", {"kind": "manual"}, [rl.Action("log")])
        res = eng.trigger_manual(r.id, {"x": 1})
        self.assertNotIn("skipped", res)
        self.assertEqual(r.fires, 1)
        self.assertEqual(eng.trigger_manual("nope", {}),
                         {"error": "unknown rule"})


class TestTriggers(unittest.TestCase):
    def test_interval(self):
        eng = rl.RuleEngine()
        r = eng.create("i", {"kind": "interval", "every_s": 10},
                       [rl.Action("log")], cooldown_s=0)
        now = time.time()
        eng.tick(now=now)                    # last_fired=0 → fires
        self.assertEqual(r.fires, 1)
        eng.tick(now=now + 5)                # within interval → skip
        self.assertEqual(r.fires, 1)
        eng.tick(now=now + 11)               # past interval → fires
        self.assertEqual(r.fires, 2)

    def test_resource_threshold(self):
        eng = rl.RuleEngine()
        r = eng.create("cpu", {"kind": "resource", "metric": "cpu_pct",
                               "cmp": "gt", "threshold": 90},
                       [rl.Action("log")], cooldown_s=0)
        eng.tick(metrics={"cpu_pct": 50})
        self.assertEqual(r.fires, 0)
        eng.tick(metrics={"cpu_pct": 95})
        self.assertEqual(r.fires, 1)

    def test_resource_missing_metric_skips(self):
        eng = rl.RuleEngine()
        r = eng.create("cpu", {"kind": "resource", "metric": "cpu_pct",
                               "cmp": "gt", "threshold": 90},
                       [rl.Action("log")])
        eng.tick(metrics={})
        self.assertEqual(r.fires, 0)


class TestPolicyGate(unittest.TestCase):
    def test_privileged_denied_without_policy(self):
        eng = rl.RuleEngine()   # policy=None → fail closed
        calls = []
        eng.webhook_sender = lambda u, p: calls.append(u)
        r = eng.create("w", {"kind": "manual"},
                       [rl.Action("webhook", {"url": "http://x"})],
                       user_confirmed=True)
        res = eng.trigger_manual(r.id)
        self.assertFalse(res["results"][0]["ok"])
        self.assertEqual(calls, [])          # sender never invoked

    def test_governor_blocks(self):
        eng = rl.RuleEngine(governor_ok=lambda: False)
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")])
        eng.handle_event("e", {})
        self.assertEqual(r.fires, 0)


class TestExplainDryRun(unittest.TestCase):
    def test_explain_shows_why(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("log")],
                       conditions=[rl.Condition("level", "eq", "warn"),
                                   rl.Condition("n", "gt", 3)])
        ex = eng.explain(r, {"level": "warn", "n": 2})
        self.assertFalse(ex["would_fire"])
        self.assertEqual(ex["conditions"][0]["passed"], True)
        self.assertEqual(ex["conditions"][1]["passed"], False)
        self.assertIn("->", ex["conditions"][1]["detail"])

    def test_dry_run_no_side_effects(self):
        eng = rl.RuleEngine()
        fired = []
        eng.notifier = lambda *a: fired.append(a)
        r = eng.create("x", {"kind": "event", "event": "e"},
                       [rl.Action("notify", {"message": "m"})])
        eng.dry_run(r, {})
        self.assertEqual(fired, [])
        self.assertEqual(r.fires, 0)
        self.assertEqual(eng.history, [])


class TestPersistence(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rules.json"
            eng = rl.RuleEngine(path=p)
            r = eng.create("x", {"kind": "event", "event": "e"},
                           [rl.Action("log", {"message": "m"})],
                           conditions=[rl.Condition("a", "eq", 1)])
            eng2 = rl.RuleEngine(path=p)
            self.assertIn(r.id, eng2.rules)
            self.assertEqual(eng2.rules[r.id].name, "x")
            self.assertEqual(len(eng2.rules[r.id].conditions), 1)

    def test_model_output_stays_disabled_after_reload(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rules.json"
            eng = rl.RuleEngine(path=p)
            r = eng.create("x", {"kind": "manual"}, [rl.Action("log")],
                           source="model_output")
            eng.set_enabled(r.id, True)   # non-privileged → ok
            eng2 = rl.RuleEngine(path=p)
            self.assertFalse(eng2.rules[r.id].enabled)

    def test_corrupt_file_resets(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rules.json"
            p.write_text("{not json", encoding="utf-8")
            eng = rl.RuleEngine(path=p)
            self.assertEqual(eng.rules, {})


class TestCommandsAction(unittest.TestCase):
    def test_command_action_via_registry(self):
        from core import command_palette as cp
        reg = cp.CommandRegistry()
        reg.register(cp.Command(
            id="noop", label="Noop",
            handler=lambda a, c: {"did": "nothing"}))
        eng = rl.RuleEngine(registry=reg)
        r = eng.create("x", {"kind": "manual"},
                       [rl.Action("command",
                                  {"command_id": "noop"})],
                       user_confirmed=True)
        res = eng.trigger_manual(r.id)
        # command is privileged → no policy → denied
        self.assertFalse(res["results"][0]["ok"])


class TestInspection(unittest.TestCase):
    def test_list_rules_shape(self):
        eng = rl.RuleEngine()
        eng.create("a", {"kind": "manual"}, [rl.Action("log")])
        eng.create("b", {"kind": "manual"},
                   [rl.Action("webhook", {"url": "u"})],
                   user_confirmed=True)
        lst = eng.list_rules()
        self.assertEqual(len(lst), 2)
        priv = {r["name"]: r["privileged"] for r in lst}
        self.assertFalse(priv["a"])
        self.assertTrue(priv["b"])

    def test_delete(self):
        eng = rl.RuleEngine()
        r = eng.create("x", {"kind": "manual"}, [rl.Action("log")])
        self.assertTrue(eng.delete(r.id))
        self.assertFalse(eng.delete(r.id))


if __name__ == "__main__":
    unittest.main()
