"""Tests for core/command_palette.py — command palette."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import command_palette as cm


def _reg(policy=None):
    return cm.CommandRegistry(policy=policy)


def _cmd(cid="c1", **kw):
    base = dict(id=cid, label=cid.title(), handler=lambda a, c: "done")
    base.update(kw)
    return cm.Command(**base)


class TestRegistration(unittest.TestCase):
    def test_register_and_get(self):
        r = _reg()
        r.register(_cmd("alpha"))
        self.assertIsNotNone(r.get("alpha"))

    def test_duplicate_id_rejected(self):
        r = _reg()
        r.register(_cmd("dup"))
        with self.assertRaises(cm.CommandError):
            r.register(_cmd("dup"))

    def test_duplicate_shortcut_rejected(self):
        r = _reg()
        r.register(_cmd("a", shortcut="ctrl+x"))
        with self.assertRaises(cm.CommandError):
            r.register(_cmd("b", shortcut="ctrl+x"))

    def test_by_shortcut(self):
        r = _reg()
        r.register(_cmd("a", shortcut="ctrl+k"))
        self.assertEqual(r.by_shortcut("ctrl+k").id, "a")
        self.assertIsNone(r.by_shortcut("ctrl+z"))

    def test_unregister_plugin_cleans(self):
        r = _reg()
        r.register(_cmd("p1", plugin="plugA", shortcut="ctrl+1"))
        r.register(_cmd("p2", plugin="plugA"))
        r.register(_cmd("core1"))
        n = r.unregister_plugin("plugA")
        self.assertEqual(n, 2)
        self.assertIsNone(r.get("p1"))
        self.assertIsNotNone(r.get("core1"))
        self.assertIsNone(r.by_shortcut("ctrl+1"))


class TestSearch(unittest.TestCase):
    def test_search_by_label(self):
        r = _reg()
        r.register(_cmd("save", label="Save File"))
        r.register(_cmd("open", label="Open File"))
        res = r.search("save")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "save")

    def test_availability_filters(self):
        r = _reg()
        r.register(_cmd("visible", availability=lambda c: True))
        r.register(_cmd("hidden", availability=lambda c: False))
        res = r.search("")
        ids = {c["id"] for c in res}
        self.assertIn("visible", ids)
        self.assertNotIn("hidden", ids)

    def test_destructive_flag_visible(self):
        r = _reg()
        r.register(_cmd("del", destructive=True))
        res = r.search("del")
        self.assertTrue(res[0]["destructive"])


class TestExecution(unittest.TestCase):
    def test_execute_success(self):
        r = _reg()
        r.register(_cmd("do", handler=lambda a, c: {"ran": True}))
        res = r.execute("do")
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"], {"ran": True})

    def test_unknown_command(self):
        r = _reg()
        res = r.execute("ghost")
        self.assertFalse(res["ok"])

    def test_missing_required_param(self):
        r = _reg()
        r.register(_cmd("need", params=[cm.Param("x", required=True)]))
        res = r.execute("need", {})
        self.assertFalse(res["ok"])
        self.assertIn("missing", res["error"])

    def test_param_type_validation(self):
        r = _reg()
        r.register(_cmd("num", params=[cm.Param("n", type="int")]))
        res = r.execute("num", {"n": "abc"})
        self.assertFalse(res["ok"])
        res2 = r.execute("num", {"n": "42"})
        self.assertTrue(res2["ok"])

    def test_choice_validation(self):
        r = _reg()
        r.register(_cmd("pick", params=[cm.Param(
            "m", type="choice", choices=["a", "b"])]))
        self.assertFalse(r.execute("pick", {"m": "z"})["ok"])
        self.assertTrue(r.execute("pick", {"m": "a"})["ok"])

    def test_destructive_needs_confirm(self):
        r = _reg()
        ran = []
        r.register(_cmd("wipe", destructive=True,
                        handler=lambda a, c: ran.append(1)))
        res = r.execute("wipe")
        self.assertFalse(res["ok"])
        self.assertTrue(res["needs_confirmation"])
        self.assertEqual(ran, [])   # didn't run
        res2 = r.execute("wipe", confirmed=True)
        self.assertTrue(res2["ok"])
        self.assertEqual(len(ran), 1)

    def test_context_change_blocks_stale(self):
        # command available at palette-open but not at execute
        state = {"allowed": True}
        r = _reg()
        r.set_context_provider(lambda: {"allowed": state["allowed"]})
        r.register(_cmd("ctx", availability=lambda c: c["allowed"]))
        # palette sees it
        self.assertEqual(len(r.search("")), 1)
        # context flips before execute
        state["allowed"] = False
        res = r.execute("ctx")
        self.assertFalse(res["ok"])
        self.assertIn("no longer available", res["error"])

    def test_permission_rechecked_at_execute(self):
        from core import policy as pol
        p = pol.PolicyEngine()
        r = _reg(policy=p)
        r.register(_cmd("priv", permission="file_delete",
                        handler=lambda a, c: "done"))
        # no grant → denied
        res = r.execute("priv",
                        principal=pol.Principal(id="u", kind="user"))
        self.assertFalse(res["ok"])
        self.assertIn("denied", res["error"])

    def test_handler_error_reported(self):
        r = _reg()
        def boom(a, c):
            raise RuntimeError("fail")
        r.register(_cmd("boom", handler=boom))
        res = r.execute("boom")
        self.assertFalse(res["ok"])
        self.assertIn("RuntimeError", res["error"])

    def test_recents_tracked_bounded(self):
        r = _reg()
        r.register(_cmd("hot"))
        for _ in range(cm.MAX_RECENTS + 5):
            r.execute("hot")
        self.assertLessEqual(len(r._recents), cm.MAX_RECENTS)


class TestPaletteView(unittest.TestCase):
    def test_view_shape(self):
        r = _reg()
        r.register(_cmd("a", label="Alpha"))
        r.register(_cmd("b", label="Beta", destructive=True))
        v = r.palette_view("alp")
        self.assertEqual(v["n_results"], 1)
        self.assertIn("authorization", v["note"])


if __name__ == "__main__":
    unittest.main()
