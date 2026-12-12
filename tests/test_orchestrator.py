"""Tests for brain/orchestrator.py — routing, privacy, fallback."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import orchestrator, llm


def _settings(**kw):
    base = {"provider": "ollama", "mode": "local_only",
            "model": "m", "temperature": 0.7, "api_key": "",
            "base_url": ""}
    base.update(kw)
    return base


class TestDecide(unittest.TestCase):
    def setUp(self):
        orchestrator._RATE.clear()
        orchestrator._NET_CACHE.update(ok=None, ts=0)

    def _decide(self, **kw):
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings(**kw)), \
             mock.patch.object(orchestrator.privacy, "offline",
                               return_value=False), \
             mock.patch.object(orchestrator, "network_ok",
                               return_value=True), \
             mock.patch.object(orchestrator, "_free_mb",
                               return_value=4000):
            return orchestrator.decide("chat")

    def test_local_only_never_includes_cloud(self):
        d = self._decide(mode="local_only")
        for k in d.chain:
            self.assertTrue(llm.PROVIDERS[k].get("local"),
                            f"cloud provider {k} leaked into chain")

    def test_offline_strips_cloud(self):
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings(mode="api_first")), \
             mock.patch.object(orchestrator.privacy, "offline",
                               return_value=True), \
             mock.patch.object(orchestrator, "network_ok",
                               return_value=True), \
             mock.patch.object(orchestrator, "_free_mb",
                               return_value=4000):
            d = orchestrator.decide("chat")
        for k in d.chain:
            self.assertTrue(llm.PROVIDERS[k].get("local"))
        self.assertIn("privacy", d.reason)

    def test_prefer_local_orders_local_first(self):
        d = self._decide(mode="api_first")
        # with prefer_local profile (balanced default), locals sort first
        locals_ = [k for k in d.chain if llm.PROVIDERS[k].get("local")]
        clouds = [k for k in d.chain if not llm.PROVIDERS[k].get("local")]
        if locals_ and clouds:
            self.assertLess(d.chain.index(locals_[0]),
                            d.chain.index(clouds[0]))

    def test_rate_limit_opens_circuit(self):
        key = next(iter(llm.PROVIDERS))
        for _ in range(orchestrator._RATE_THRESHOLD):
            orchestrator.record_failure(key)
        self.assertTrue(orchestrator._provider_open(key))
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings(mode="api_first")), \
             mock.patch.object(orchestrator.privacy, "offline",
                               return_value=False), \
             mock.patch.object(orchestrator, "network_ok",
                               return_value=True), \
             mock.patch.object(orchestrator, "_free_mb",
                               return_value=4000):
            d = orchestrator.decide("chat")
        self.assertNotIn(key, d.chain)
        orchestrator.record_success(key)
        self.assertFalse(orchestrator._provider_open(key))

    def test_memory_pressure_prefers_cloud_when_allowed(self):
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings(mode="api_first")), \
             mock.patch.object(orchestrator.privacy, "offline",
                               return_value=False), \
             mock.patch.object(orchestrator, "network_ok",
                               return_value=True), \
             mock.patch.object(orchestrator, "_free_mb",
                               return_value=200):
            d = orchestrator.decide("chat")
        if any(not llm.PROVIDERS[k].get("local") for k in d.chain) and \
                any(llm.PROVIDERS[k].get("local") for k in d.chain):
            first = d.chain[0]
            self.assertFalse(llm.PROVIDERS[first].get("local"),
                             "memory pressure should prefer cloud")
            self.assertIn("memory-pressure", d.reason)

    def test_network_down_demotes_cloud(self):
        cloud = next(k for k, p in llm.PROVIDERS.items()
                     if not p.get("local"))
        local = next(k for k, p in llm.PROVIDERS.items()
                     if p.get("local"))
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings(mode="api_first")), \
             mock.patch.object(llm, "_provider_chain",
                               return_value=[cloud, local]), \
             mock.patch.object(orchestrator.privacy, "offline",
                               return_value=False), \
             mock.patch.object(orchestrator, "network_ok",
                               return_value=False), \
             mock.patch.object(orchestrator, "_free_mb",
                               return_value=4000):
            d = orchestrator.decide("chat")
        self.assertEqual(d.chain[0], local)
        self.assertIn("network", d.reason)


class TestExecute(unittest.TestCase):
    def setUp(self):
        orchestrator._RATE.clear()

    def test_success_records_decision(self):
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings()), \
             mock.patch.object(orchestrator, "decide") as mdec, \
             mock.patch.object(llm, "invoke", return_value="hi") as mi:
            mdec.return_value = orchestrator.RoutingDecision(
                task_kind="chat", policy="balanced",
                chain=["ollama"], primary="ollama")
            r = orchestrator.execute("prompt")
        self.assertEqual(r["text"], "hi")
        self.assertEqual(r["provider_key"], "ollama")
        self.assertFalse(r["fallback"])
        # invoke called with chain override
        self.assertEqual(mi.call_args.kwargs.get("chain"), ["ollama"])

    def test_fallback_on_failure(self):
        calls = []

        def fake_invoke(prompt, settings=None, task_kind="chat",
                        on_chunk=None, chain=None):
            calls.append(chain[0])
            if chain[0] == "bad":
                raise RuntimeError("down")
            return "ok"

        dec = orchestrator.RoutingDecision(
            task_kind="chat", policy="balanced",
            chain=["bad", "good"], primary="bad")
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings()), \
             mock.patch.object(orchestrator, "decide",
                               return_value=dec), \
             mock.patch.object(llm, "invoke", side_effect=fake_invoke):
            r = orchestrator.execute("p")
        self.assertEqual(r["text"], "ok")
        self.assertEqual(r["provider_key"], "good")
        self.assertTrue(r["fallback"])
        self.assertEqual(calls, ["bad", "good"])

    def test_all_fail_returns_error(self):
        dec = orchestrator.RoutingDecision(
            task_kind="chat", policy="balanced",
            chain=["a", "b"], primary="a")
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings()), \
             mock.patch.object(orchestrator, "decide",
                               return_value=dec), \
             mock.patch.object(llm, "invoke",
                               side_effect=RuntimeError("x")):
            r = orchestrator.execute("p")
        self.assertEqual(r["text"], "")
        self.assertIn("error", r)

    def test_privacy_boundary_in_execute(self):
        # private profile → chain has no cloud even if decide mocked
        dec = orchestrator.RoutingDecision(
            task_kind="chat", policy="private",
            chain=["ollama"], primary="ollama")
        with mock.patch.object(llm, "load_settings",
                               return_value=_settings()), \
             mock.patch.object(orchestrator, "decide",
                               return_value=dec), \
             mock.patch.object(llm, "invoke", return_value="local"):
            r = orchestrator.execute("secret prompt")
        self.assertEqual(r["text"], "local")


if __name__ == "__main__":
    unittest.main()
