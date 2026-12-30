"""Tests for brain/provider_compat.py — provider contract suite."""
import json
import unittest
import urllib.error
import urllib.request
from io import BytesIO

from brain import provider_compat as pc


class TestSpecs(unittest.TestCase):
    def test_all_llm_providers_covered(self):
        from brain import llm
        for key in llm.PROVIDERS:
            self.assertIn(key, pc.specs(),
                          f"{key} missing from compat specs")

    def test_spec_required_fields(self):
        for k, s in pc.specs().items():
            self.assertTrue(s.key and s.base_url and s.api_style)
            self.assertIn(s.auth, ("bearer", "none", "query",
                                   "header"))

    def test_local_flags_correct(self):
        self.assertTrue(pc.specs()["ollama"].local)
        self.assertTrue(pc.specs()["lmstudio"].local)
        for k in ("openai", "groq", "gemini"):
            self.assertFalse(pc.specs()[k].local, k)

    def test_no_provider_assumes_identical_caps(self):
        """Capability declarations differ — spec point."""
        so = pc.specs()
        self.assertTrue(so["openai"].structured_output)
        self.assertFalse(so["groq"].structured_output)
        self.assertTrue(so["ollama"].model_discovery)
        self.assertFalse(so["deepseek"].model_discovery)


class TestCompatMatrix(unittest.TestCase):
    def test_matrix_covers_all(self):
        rep = pc.matrix_report()
        self.assertEqual(len(rep["providers"]), len(pc.specs()))
        self.assertIn("status_counts", rep)

    def test_status_is_honest_simulated(self):
        for k in pc.specs():
            st = pc.compat_status(k)["status"]
            self.assertIn(st, ("live", "simulated", "untested"))
            # nothing claims live without verification
            if st == "live":
                self.assertTrue(pc.compat_status(k).get("checked"))

    def test_unknown_provider(self):
        self.assertEqual(pc.compat_status("nope")["status"],
                         "unknown")


class TestErrorMapping(unittest.TestCase):
    def _http(self, code, body=b""):
        return urllib.error.HTTPError(
            "http://x", code, "err", {}, BytesIO(body))

    def test_401_maps_auth(self):
        e = pc.map_error(self._http(401, b'{"error":"bad key"}'))
        self.assertEqual(e.kind, "auth")

    def test_403_maps_auth(self):
        self.assertEqual(pc.map_error(self._http(403)).kind,
                         "auth")

    def test_429_maps_rate_limit(self):
        self.assertEqual(pc.map_error(self._http(429)).kind,
                         "rate_limit")

    def test_500_maps_server(self):
        self.assertEqual(pc.map_error(self._http(500)).kind,
                         "server")

    def test_404_unknown_model_when_body_says_so(self):
        e = pc.map_error(self._http(
            404, b'{"error":"model does not exist"}'))
        self.assertEqual(e.kind, "unknown_model")

    def test_timeout_maps_timeout(self):
        e = pc.map_error(TimeoutError("timed out"))
        self.assertEqual(e.kind, "timeout")

    def test_urlerror_maps_network(self):
        e = pc.map_error(urllib.error.URLError("refused"))
        self.assertEqual(e.kind, "network")

    def test_bad_json_maps_malformed(self):
        e = pc.map_error(json.JSONDecodeError("x", "{}", 0))
        self.assertEqual(e.kind, "malformed")

    def test_unknown_exception(self):
        e = pc.map_error(ValueError("weird"))
        self.assertEqual(e.kind, "unknown")

    def test_passthrough_provider_error(self):
        orig = pc.ProviderError("rate_limit")
        self.assertIs(pc.map_error(orig), orig)


class TestRedaction(unittest.TestCase):
    def test_safe_headers_strips_auth(self):
        h = {"Authorization": "Bearer sk-live-123",
             "Content-Type": "application/json",
             "X-Api-Key": "k"}
        out = pc.safe_headers(h)
        self.assertEqual(out["Authorization"], "***")
        self.assertEqual(out["X-Api-Key"], "***")
        self.assertEqual(out["Content-Type"],
                         "application/json")

    def test_redact_text(self):
        t = 'key sk-abc123def456ghi and Bearer tok-abcdef123456 '\
            'api_key=supersecretvalue'
        out = pc.redact_text(t)
        self.assertNotIn("sk-abc123def456ghi", out)
        self.assertNotIn("tok-abcdef123456", out)
        self.assertNotIn("supersecretvalue", out)


class TestRequestBuild(unittest.TestCase):
    def test_ollama_native_shape(self):
        r = pc.build_request("ollama", "hi",
                             {"model": "llama3.2"})
        self.assertTrue(r.url.endswith("/api/generate"))
        self.assertEqual(r.body["prompt"], "hi")
        self.assertIn("options", r.body)
        self.assertNotIn("messages", r.body)

    def test_openai_chat_shape(self):
        r = pc.build_request("openai", "hi",
                             {"model": "gpt-4o-mini"},
                             api_key="sk-test")
        self.assertTrue(r.url.endswith("/chat/completions"))
        self.assertEqual(r.body["messages"][0]["content"], "hi")
        self.assertEqual(r.headers["Authorization"],
                         "Bearer sk-test")
        # safe_headers strips it for logs
        self.assertEqual(r.safe_headers["Authorization"], "***")

    def test_stream_flag(self):
        r = pc.build_request("groq", "x", {"model": "m"},
                             stream=True)
        self.assertTrue(r.body["stream"])

    def test_structured_output_only_when_supported(self):
        r = pc.build_request("openai", "x", {"model": "m",
                                             "json_mode": True})
        self.assertIn("response_format", r.body)
        r2 = pc.build_request("groq", "x", {"model": "m",
                                            "json_mode": True})
        self.assertNotIn("response_format", r2.body)

    def test_unknown_provider_rejected(self):
        with self.assertRaises(pc.ProviderError):
            pc.build_request("not-a-provider", "x")

    def test_no_key_no_auth_header(self):
        r = pc.build_request("openai", "x", {"model": "m"},
                             api_key="")
        self.assertNotIn("Authorization", r.headers)


class TestConfigValidation(unittest.TestCase):
    def test_missing_key_flagged(self):
        probs = pc.validate_config("openai", {"model": "m"},
                                   has_key=False)
        self.assertTrue(any("API key" in p for p in probs))

    def test_missing_model_flagged(self):
        probs = pc.validate_config("openai", {}, has_key=True)
        self.assertTrue(any("model" in p for p in probs))

    def test_local_provider_remote_url_flagged(self):
        probs = pc.validate_config(
            "ollama", {"model": "m",
                       "base_url": "https://evil.example.com"})
        self.assertTrue(any("non-local" in p for p in probs))

    def test_cloud_provider_local_url_flagged(self):
        probs = pc.validate_config(
            "openai", {"model": "m",
                       "base_url": "http://localhost:9999"},
            has_key=True)
        self.assertTrue(any("local base_url" in p for p in probs))

    def test_valid_config_clean(self):
        probs = pc.validate_config(
            "ollama", {"model": "llama3.2"}, has_key=False)
        self.assertEqual(probs, [])

    def test_unknown_provider(self):
        probs = pc.validate_config("bogus", {})
        self.assertTrue(probs)


class TestMockTransport(unittest.TestCase):
    def test_records_requests_with_safe_headers(self):
        mt = pc.MockTransport()
        r = pc.build_request("openai", "hi", {"model": "m"},
                             api_key="sk-secret")
        mt(r)
        self.assertEqual(len(mt.requests), 1)
        self.assertEqual(mt.requests[0]["headers"]
                         ["Authorization"], "***")
        self.assertNotIn("sk-secret", json.dumps(mt.requests))

    def test_routed_response(self):
        mt = pc.MockTransport({
            "/chat/completions":
                {"choices": [{"message": {"content": "routed"}}]}})
        r = pc.build_request("openai", "x", {"model": "m"})
        resp = mt(r)
        self.assertEqual(resp["choices"][0]["message"]
                         ["content"], "routed")

    def test_routed_exception(self):
        mt = pc.MockTransport({
            "/chat/completions": urllib.error.URLError("down")})
        r = pc.build_request("openai", "x", {"model": "m"})
        with self.assertRaises(urllib.error.URLError):
            mt(r)

    def test_default_response_shape(self):
        mt = pc.MockTransport()
        r = pc.build_request("groq", "x", {"model": "m"})
        resp = mt(r)
        self.assertIn("choices", resp)


class TestFallbackPrivacy(unittest.TestCase):
    def test_local_only_excludes_cloud(self):
        chain = pc.fallback_chain("ollama",
                                  {"mode": "local_only"})
        self.assertTrue(all(pc.specs()[p].local for p in chain))
        self.assertEqual(pc.privacy_check(chain,
                                          {"mode": "local_only"}),
                         [])

    def test_local_only_cloud_primary_still_local(self):
        # if somehow primary is cloud under local_only → chain
        # contains only locals, privacy_check clean
        chain = pc.fallback_chain("openai",
                                  {"mode": "local_only"})
        probs = pc.privacy_check(chain, {"mode": "local_only"})
        self.assertEqual(probs, [])
        self.assertTrue(all(pc.specs()[p].local for p in chain))

    def test_api_first_includes_local_fallback(self):
        chain = pc.fallback_chain("openai",
                                  {"mode": "api_first"})
        self.assertEqual(chain[0], "openai")
        self.assertIn("ollama", chain)
        self.assertIn("lmstudio", chain)

    def test_api_only_no_fallback(self):
        chain = pc.fallback_chain("openai",
                                  {"mode": "api_only"})
        self.assertEqual(chain, ["openai"])


class TestCommonContractSuite(unittest.TestCase):
    """The SAME contract assertions run against EVERY provider —
    the point of the compat suite."""

    def test_every_provider_serializes(self):
        for key in pc.specs():
            r = pc.build_request(key, "test prompt",
                                 {"model": "m"})
            self.assertEqual(r.method, "POST")
            self.assertTrue(r.url.startswith("http"))
            self.assertIsInstance(r.body, dict)
            self.assertTrue(r.safe_headers)   # redaction applied

    def test_every_provider_error_mapping(self):
        for key in pc.specs():
            # same transport failure → same normalized kind
            e = pc.map_error(urllib.error.URLError("down"))
            self.assertEqual(e.kind, "network")

    def test_every_provider_config_gate(self):
        for key, s in pc.specs().items():
            probs = pc.validate_config(key, {"model": "m"},
                                       has_key=(s.auth == "none"))
            if s.auth != "none":
                self.assertTrue(any("API key" in p
                                    for p in probs), key)
            else:
                self.assertFalse(any("API key" in p
                                     for p in probs), key)


if __name__ == "__main__":
    unittest.main()
