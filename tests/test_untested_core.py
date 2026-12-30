"""Unit tests for previously-untested core/brain modules:
core.router, core.jsoncache, brain.model_prefs, brain.user_profile,
brain.self_programmer (pure paths only — LLM calls mocked)."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock


class TestJsonCache(unittest.TestCase):
    def setUp(self):
        from core import jsoncache
        self.jc = jsoncache
        self.jc._cache.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "cfg.json"

    def tearDown(self):
        self.jc._cache.clear()
        self.tmp.cleanup()

    def test_roundtrip(self):
        self.path.write_text('{"a": 1}', encoding="utf-8")
        self.assertEqual(self.jc.load_json(self.path), {"a": 1})

    def test_missing_returns_default(self):
        self.assertEqual(
            self.jc.load_json(self.path, default={"x": 9}),
            {"x": 9})
        self.assertEqual(self.jc.load_json(self.path), {})

    def test_bad_json_returns_default(self):
        self.path.write_text("{oops", encoding="utf-8")
        self.assertEqual(self.jc.load_json(self.path, {"d": 1}),
                         {"d": 1})

    def test_mtime_invalidation(self):
        self.path.write_text('{"v": 1}', encoding="utf-8")
        self.assertEqual(self.jc.load_json(self.path)["v"], 1)
        # same mtime granularity issue: bump mtime explicitly
        time.sleep(0.01)
        self.path.write_text('{"v": 2}', encoding="utf-8")
        # force distinct mtime_ns even on coarse filesystems
        st = self.path.stat()
        import os
        os.utime(self.path, ns=(st.st_atime_ns,
                                st.st_mtime_ns + 1_000_000))
        self.assertEqual(self.jc.load_json(self.path)["v"], 2)


class TestRouter(unittest.TestCase):
    def test_classify_math(self):
        from core import router
        self.assertEqual(router.classify("what is 2+2?"), "math")

    def test_classify_empty_is_llm(self):
        from core import router
        self.assertEqual(router.classify(""), "llm")
        self.assertEqual(router.classify("   "), "llm")

    def test_classify_returns_known_route(self):
        from core import router
        for q in ("hello there", "tell me about the weather"):
            r = router.classify(q)
            self.assertIsInstance(r, str)

    def test_dispatch_greeting(self):
        from core import router
        r = router.dispatch("hello")
        self.assertIsInstance(r, (str, type(None)))

    def test_strip_prefix_idempotent(self):
        from core import router
        q = "please cortex what time is it"
        once = router._strip_prefix(q)
        self.assertEqual(router._strip_prefix(once), once)


class TestTopicRouting(unittest.TestCase):
    """Conversational noise must not become encyclopedia lookups."""

    def test_interjections_go_to_llm(self):
        from core import router
        for q in ("huh", "what?", "really?", "lol", "never mind",
                  "whatever", "idk"):
            self.assertEqual(router.classify(q), "llm", q)

    def test_anaphora_goes_to_llm(self):
        from core import router
        for q in ("new one", "another one", "that one", "the other one",
                  "more", "same one"):
            self.assertEqual(router.classify(q), "llm", q)

    def test_gibberish_goes_to_llm(self):
        from core import router
        for q in ("zdjytdckuflyuvljnvlyu", "xqzwvbnmasdfghjkl",
                  "bcdfghjklmnpqrstvwxz"):
            self.assertEqual(router.classify(q), "llm", q)

    def test_real_topics_still_route(self):
        from tools import wiki_answer
        for q, expected in (("pangolin", "pangolin"),
                            ("black hole", "black hole"),
                            ("cannizaro reaction", "cannizaro reaction"),
                            ("the roman empire", "roman empire")):
            self.assertEqual(wiki_answer.looks_like_topic(q), expected, q)

    def test_vowel_less_token_rejected(self):
        from tools import wiki_answer
        self.assertIsNone(wiki_answer.looks_like_topic("bcdfg"))


class TestModelPrefs(unittest.TestCase):
    def setUp(self):
        from brain import model_prefs as mp
        self.mp = mp
        self.tmp = tempfile.TemporaryDirectory()
        self._orig = mp.PREFS_PATH
        mp.PREFS_PATH = Path(self.tmp.name) / "model_prefs.json"

    def tearDown(self):
        self.mp.PREFS_PATH = self._orig
        self.tmp.cleanup()

    def test_save_and_for_model(self):
        self.mp.save_for_model("m1", {"temperature": 0.5,
                                      "num_ctx": 4096})
        prefs = self.mp.for_model("m1")
        self.assertEqual(prefs["temperature"], 0.5)
        self.assertEqual(prefs["num_ctx"], 4096)

    def test_unknown_model_empty(self):
        self.assertEqual(self.mp.for_model("nope"), {})

    def test_empty_prefs_clear(self):
        self.mp.save_for_model("m1", {"temperature": 0.5})
        self.mp.save_for_model("m1", {})
        self.assertEqual(self.mp.for_model("m1"), {})

    def test_bad_values_ignored(self):
        clean = self.mp.save_for_model(
            "m1", {"temperature": "notanumber", "num_ctx": "x"})
        self.assertEqual(clean, {})
        self.assertEqual(self.mp.for_model("m1"), {})

    def test_per_model_isolation(self):
        self.mp.save_for_model("a", {"temperature": 0.1})
        self.mp.save_for_model("b", {"temperature": 0.9})
        self.assertEqual(self.mp.for_model("a")["temperature"], 0.1)
        self.assertEqual(self.mp.for_model("b")["temperature"], 0.9)

    def test_corrupt_file_returns_empty(self):
        self.mp.PREFS_PATH.write_text("{bad", encoding="utf-8")
        self.assertEqual(self.mp.for_model("x"), {})


class TestUserProfile(unittest.TestCase):
    def setUp(self):
        from brain import user_profile as up
        self.up = up
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self._orig_p, self._orig_m = up.PROFILE_PATH, up.MEMORY_PATH
        up.PROFILE_PATH = d / "user_profile.json"
        up.MEMORY_PATH = d / "user_memory.txt"
        up._PROFILE_CACHE["data"] = None

    def tearDown(self):
        self.up.PROFILE_PATH = self._orig_p
        self.up.MEMORY_PATH = self._orig_m
        self.up._PROFILE_CACHE["data"] = None
        self.tmp.cleanup()

    def _profile(self, **kw):
        import copy
        p = copy.deepcopy(self.up.DEFAULT_PROFILE)
        p.update(kw)
        return p

    def test_defaults_when_missing(self):
        p = self.up.load_profile()
        self.assertEqual(p["name"], "")
        self.assertIn("preferences", p)

    def test_save_load_roundtrip(self):
        data = self._profile(name="Ada", city="NYC")
        self.up.save_profile(data)
        p = self.up.load_profile()
        self.assertEqual(p["name"], "Ada")
        self.assertEqual(p["city"], "NYC")

    def test_custom_command_match(self):
        data = self._profile(custom_commands=[
            {"phrase": "good morning cortex",
             "response": "Good morning!"}])
        self.up.save_profile(data)
        self.assertEqual(
            self.up.match_custom_command("good morning cortex please"),
            "Good morning!")
        self.assertIsNone(self.up.match_custom_command("unrelated"))

    def test_find_contact(self):
        data = self._profile(contacts=[
            {"name": "Bob", "email": "bob@x.com", "phone": "123"}])
        self.up.save_profile(data)
        found = self.up.find_contact("bob")
        self.assertIsNotNone(found)

    def test_profile_context_contains_name(self):
        data = self._profile(name="Ada", preferences={"voice": True})
        self.up.save_profile(data)
        ctx = self.up.profile_context()
        self.assertIn("Ada", ctx)

    def test_corrupt_profile_recovers(self):
        self.up.PROFILE_PATH.write_text("{corrupt", encoding="utf-8")
        p = self.up.load_profile()
        self.assertIsInstance(p, dict)


class TestSelfProgrammer(unittest.TestCase):
    def setUp(self):
        from brain import self_programmer as sp
        self.sp = sp
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self._paths = (sp.GENERATED_INTENTS_PATH,
                       sp.FUNCTION_INDEX_PATH, sp.GENERATED_DIR)
        sp.GENERATED_INTENTS_PATH = d / "gen.json"
        sp.FUNCTION_INDEX_PATH = d / "idx.json"
        sp.GENERATED_DIR = d / "gen"
        sp.GENERATED_DIR.mkdir(exist_ok=True)

    def tearDown(self):
        (self.sp.GENERATED_INTENTS_PATH,
         self.sp.FUNCTION_INDEX_PATH,
         self.sp.GENERATED_DIR) = self._paths
        self.tmp.cleanup()

    def test_extract_json_plain(self):
        self.assertEqual(self.sp._extract_json('{"a": 1}'), {"a": 1})

    def test_extract_json_fenced(self):
        self.assertEqual(
            self.sp._extract_json('```json\n{"a": 2}\n```'),
            {"a": 2})

    def test_extract_json_embedded(self):
        self.assertEqual(
            self.sp._extract_json('sure! {"x": [1,2]} done'),
            {"x": [1, 2]})

    def test_extract_json_none(self):
        self.assertIsNone(self.sp._extract_json("no json here"))
        self.assertIsNone(self.sp._extract_json(""))
        self.assertIsNone(self.sp._extract_json("{bad"))

    def test_register_and_match(self):
        self.sp.register_generated_function(
            "mytag", "tools.generated.x", "fn",
            ["do the thing"], "desc")
        tag, entry = self.sp._match_generated_intent(
            "please do the thing now")
        self.assertEqual(tag, "mytag")
        self.assertEqual(entry["function"], "fn")

    def test_match_case_insensitive_pattern(self):
        self.sp.register_generated_function(
            "t2", "m", "f", ["UPPER CASE"], "d")
        tag, _ = self.sp._match_generated_intent("say upper case")
        self.assertEqual(tag, "t2")

    def test_no_match_returns_none(self):
        tag, entry = self.sp._match_generated_intent("nothing")
        self.assertIsNone(tag)
        self.assertIsNone(entry)

    def test_generated_intents_persist(self):
        self.sp.register_generated_function(
            "persist", "m", "f", ["pat"], "d")
        data = json.loads(
            self.sp.GENERATED_INTENTS_PATH.read_text("utf-8"))
        self.assertIn("persist", data)


if __name__ == "__main__":
    unittest.main()
