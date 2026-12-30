"""Tests for core/eventbus.py — typed event bus."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import eventbus as eb


def _bus(async_=False, **kw):
    return eb.EventBus(async_delivery=async_, **kw)


def _schema(name="test.event", cat="diagnostic", **kw):
    return eb.EventSchema(name=name, category=cat, **kw)


class TestSchemas(unittest.TestCase):
    def test_unregistered_event_rejected(self):
        bus = _bus()
        with self.assertRaises(eb.SchemaError):
            bus.publish("nope.event", {})

    def test_required_fields_enforced(self):
        bus = _bus()
        bus.register_schema(_schema(required_fields=["id"]))
        with self.assertRaises(eb.SchemaError):
            bus.publish("test.event", {})
        bus.publish("test.event", {"id": 1})   # ok

    def test_bad_category_rejected(self):
        bus = _bus()
        with self.assertRaises(eb.SchemaError):
            bus.register_schema(eb.EventSchema(
                name="x", category="bogus"))

    def test_version_tracked(self):
        bus = _bus()
        bus.register_schema(_schema(version=3))
        ev = bus.publish("test.event", {})
        self.assertEqual(ev.version, 3)


class TestDelivery(unittest.TestCase):
    def test_sync_delivery(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        got = []
        bus.subscribe("test.event", lambda p: got.append(p))
        bus.publish("test.event", {"x": 1})
        self.assertEqual(got, [{"x": 1}])

    def test_async_delivery(self):
        bus = _bus(async_=True)
        bus.register_schema(_schema())
        got = []
        ev = threading.Event()
        bus.subscribe("test.event",
                      lambda p: (got.append(p), ev.set()))
        bus.publish("test.event", {"x": 2})
        ev.wait(2)
        self.assertEqual(got, [{"x": 2}])
        bus.stop()

    def test_subscriber_failure_isolated(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        got = []
        def bad(p):
            raise RuntimeError("sub crash")
        bus.subscribe("test.event", bad, subscriber_id="bad")
        bus.subscribe("test.event",
                      lambda p: got.append(p), subscriber_id="good")
        bus.publish("test.event", {})
        self.assertEqual(len(got), 1)   # good still got it
        self.assertEqual(bus.stats()["failures_by_subscriber"]
                         .get("bad"), 1)

    def test_duplicate_subscription_rejected(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        bus.subscribe("test.event", lambda p: None,
                      subscriber_id="dup")
        with self.assertRaises(eb.EventBusError):
            bus.subscribe("test.event", lambda p: None,
                          subscriber_id="dup")

    def test_unsubscribe(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        got = []
        bus.subscribe("test.event",
                      lambda p: got.append(p), subscriber_id="s1")
        bus.unsubscribe("test.event", "s1")
        bus.publish("test.event", {})
        self.assertEqual(got, [])


class TestSafety(unittest.TestCase):
    def test_recursion_guard(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        depth = [0]
        def recursive(p):
            depth[0] += 1
            if depth[0] < 100:
                bus.publish("test.event", {})
        bus.subscribe("test.event", recursive,
                      subscriber_id="r")
        bus.publish("test.event", {})
        # recursion bounded — inner publishes fail as isolated
        # delivery failures once depth limit hit
        self.assertLessEqual(depth[0], eb.MAX_RECURSION + 1)
        self.assertGreater(
            bus.stats()["failures_by_subscriber"].get("r", 0), 0)

    def test_sensitive_fields_redacted(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        got = []
        bus.subscribe("test.event", lambda p: got.append(p))
        bus.publish("test.event",
                    {"api_key": "sk-secret", "normal": "ok"})
        self.assertEqual(got[0]["api_key"], "***")
        self.assertEqual(got[0]["normal"], "ok")

    def test_durable_persisted_redacted(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "events.jsonl"
            bus = eb.EventBus(durable_path=path, async_delivery=False)
            bus.register_schema(_schema(cat="config"))
            bus.publish("test.event",
                        {"token": "abc123", "x": 1})
            content = path.read_text()
            self.assertIn("***", content)
            self.assertNotIn("abc123", content)

    def test_backpressure_drops_transient(self):
        bus = eb.EventBus(async_delivery=True, queue_max=2)
        bus.register_schema(_schema())   # diagnostic = transient
        # no subscribers, don't run worker → queue fills
        bus._running = False
        bus.publish("test.event", {})
        bus.publish("test.event", {})
        bus.publish("test.event", {})   # 3rd → dropped
        self.assertEqual(
            bus.stats()["backpressure_drops"], 1)


class TestInspector(unittest.TestCase):
    def test_stats_shape(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema(cat="model", durable=True))
        bus.subscribe("test.event", lambda p: None,
                      subscriber_id="s")
        bus.publish("test.event", {"a": 1})
        bus.publish("test.event", {"a": 2})
        s = bus.stats()
        for f in ("events_published", "total_deliveries",
                  "failures_by_subscriber", "latency_ms",
                  "queue_depth", "schemas", "subscribers"):
            self.assertIn(f, s)
        self.assertEqual(s["events_published"]["test.event"], 2)
        self.assertEqual(s["total_deliveries"], 2)

    def test_latency_tracked(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        bus.subscribe("test.event", lambda p: time.sleep(0.001))
        bus.publish("test.event", {})
        lat = bus.stats()["latency_ms"]
        self.assertGreater(lat["mean"], 0)

    def test_recent_failures(self):
        bus = _bus(async_=False)
        bus.register_schema(_schema())
        def bad(p):
            raise ValueError("nope")
        bus.subscribe("test.event", bad, subscriber_id="bad")
        bus.publish("test.event", {})
        fails = bus.recent_failures()
        self.assertEqual(len(fails), 1)
        self.assertEqual(fails[0]["subscriber"], "bad")
        self.assertIn("nope", fails[0]["error"])


class TestShutdown(unittest.TestCase):
    def test_async_stop_drains(self):
        bus = _bus(async_=True)
        bus.register_schema(_schema())
        got = []
        bus.subscribe("test.event", lambda p: (time.sleep(0.01),
                                               got.append(p)))
        for i in range(5):
            bus.publish("test.event", {"i": i})
        bus.stop(drain=True, timeout=2)
        self.assertEqual(len(got), 5)


if __name__ == "__main__":
    unittest.main()
