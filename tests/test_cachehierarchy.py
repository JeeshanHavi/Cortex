"""Tests for core/cachehierarchy.py."""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import cachehierarchy as ch


class TestLayers(unittest.TestCase):
    def setUp(self):
        ch._layers.clear()

    def test_basic_get_set(self):
        l = ch.layer("t")
        l.set("k", {"v": 1})
        self.assertEqual(l.get("k"), {"v": 1})
        self.assertEqual(l.stats["hits"], 1)
        self.assertIsNone(l.get("missing"))
        self.assertEqual(l.stats["misses"], 1)

    def test_ttl_expiry(self):
        l = ch.layer("ttl", ttl=0.05)
        l.set("k", "v")
        self.assertEqual(l.get("k"), "v")
        time.sleep(0.06)
        self.assertIsNone(l.get("k"))
        self.assertEqual(l.stats["last_invalid_reason"], "ttl_expired")

    def test_lru_eviction(self):
        l = ch.layer("lru", max_entries=3)
        for i in range(5):
            l.set(f"k{i}", i)
        self.assertEqual(len(l._data), 3)
        self.assertEqual(l.stats["evictions"], 2)
        self.assertIsNone(l.get("k0"))  # oldest evicted
        self.assertEqual(l.get("k4"), 4)

    def test_invalidate_and_clear(self):
        l = ch.layer("inv")
        l.set("a", 1)
        l.set("b", 2)
        self.assertEqual(l.invalidate("test"), 2)
        self.assertEqual(l.stats["last_invalid_reason"], "test")
        l.set("c", 3)
        self.assertEqual(l.clear(), 1)

    def test_key_hash_deterministic(self):
        self.assertEqual(ch.key_hash("a", "b"), ch.key_hash("a", "b"))
        self.assertNotEqual(ch.key_hash("a", "b"), ch.key_hash("a", "c"))

    def test_prefix_key_sensitive_to_inputs(self):
        k1 = ch.prefix_key("p1", "c1", "m1", "s1")
        k2 = ch.prefix_key("p1", "c1", "m2", "s1")  # model changed
        self.assertNotEqual(k1, k2)

    def test_response_key_exact_only(self):
        k1 = ch.response_key("m", "s", "what is 2+2")
        k2 = ch.response_key("m", "s", "what is 2+3")
        self.assertNotEqual(k1, k2)  # similar ≠ same — no fuzzy hits

    def test_concurrent_access(self):
        l = ch.layer("conc", max_entries=1000)
        def worker(n):
            for i in range(50):
                l.set(f"{n}-{i}", i)
                l.get(f"{n}-{i}")
        ts = [threading.Thread(target=worker, args=(n,))
              for n in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(l.stats["hits"] + l.stats["misses"], 200)

    def test_memory_pressure_shrink(self):
        l = ch.layer("mem", max_entries=100)
        for i in range(20):
            l.set(f"k{i}", i)
        dropped = ch.memory_pressure_shrink(free_mb=500)
        self.assertEqual(dropped.get("mem"), 10)
        self.assertEqual(len(l._data), 10)
        # no pressure → nothing dropped
        for i in range(20, 40):
            l.set(f"k{i}", i)
        self.assertEqual(ch.memory_pressure_shrink(free_mb=2000), {})

    def test_stats_and_hit_rate(self):
        l = ch.layer("stats")
        l.set("a", 1)
        l.get("a")
        l.get("a")
        l.get("missing")
        self.assertEqual(ch.hit_rate("stats"), round(2 / 3, 3))
        snap = l.snapshot()
        self.assertIn("stats", snap)
        self.assertTrue(snap["stats"]["hits"] >= 2)


class TestPersistence(unittest.TestCase):
    def setUp(self):
        ch._layers.clear()
        self.dir = tempfile.TemporaryDirectory()
        self._old = ch._STORE_FILE
        ch._STORE_FILE = Path(self.dir.name) / "store.json"

    def tearDown(self):
        ch._STORE_FILE = self._old
        self.dir.cleanup()

    def test_persist_requires_optin_for_sensitive(self):
        l = ch.layer("sens", persist=True, sensitive=True)
        l.set("secret", "data")
        n = ch.save_persistent()
        self.assertEqual(n, 0)  # sensitive + no opt-in → not written

    def test_nonsensitive_persists_and_restores(self):
        l = ch.layer("plain", persist=True)
        l.set("k", "v")
        ch.save_persistent()
        ch._layers.clear()
        ch.layer("plain", persist=True)
        restored = ch.load_persistent()
        self.assertEqual(restored.get("plain"), 1)

    def test_corrupt_store_ignored(self):
        ch._STORE_FILE.write_text("{not json", encoding="utf-8")
        self.assertEqual(ch.load_persistent(), {})

    def test_checksum_mismatch_ignored(self):
        l = ch.layer("plain", persist=True)
        l.set("k", "v")
        ch.save_persistent()
        raw = json.loads(ch._STORE_FILE.read_text(encoding="utf-8"))
        raw["data"]["layers"]["plain"]["k"]["value"] = "tampered"
        ch._STORE_FILE.write_text(json.dumps(raw), encoding="utf-8")
        ch._layers.clear()
        ch.layer("plain", persist=True)
        self.assertEqual(ch.load_persistent(), {})


if __name__ == "__main__":
    unittest.main()
