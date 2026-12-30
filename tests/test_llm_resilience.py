"""Tests for LLM retry policy and OpenAI-compatible SSE streaming."""
import io
import json
import unittest
import urllib.error
from unittest import mock

from brain import llm


def _sse_lines(*payloads):
    out = []
    for p in payloads:
        out.append(b"data: " + json.dumps(p).encode() + b"\n\n")
    out.append(b"data: [DONE]\n\n")
    return out


class _FakeResp:
    """Minimal urlopen context manager yielding SSE lines."""

    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self._lines)


def _http_error(code, body=b'{"error":{"message":"no"}}'):
    return urllib.error.HTTPError(
        "http://x", code, "err", {}, io.BytesIO(body))


class TestOpenAIStream(unittest.TestCase):
    def test_accumulates_delta_content(self):
        lines = _sse_lines(
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "usage": {"total_tokens": 42}},
        )
        chunks = []
        with mock.patch("urllib.request.urlopen",
                        return_value=_FakeResp(lines)):
            text = llm._openai_stream(
                "http://x/chat/completions", {"model": "m"},
                on_chunk=chunks.append)
        self.assertEqual(text, "Hello")
        self.assertEqual(chunks, ["Hel", "lo"])
        self.assertEqual(llm._last_tokens, 42)
        self.assertIsNotNone(llm._last_ttft)

    def test_skills_malformed_and_keepalive(self):
        lines = [b": keep-alive\n",
                 b"data: {bad json\n",
                 b"data: " + json.dumps(
                     {"choices": [{"delta": {"content": "ok"}}]}
                 ).encode() + b"\n",
                 b"\n",
                 b"data: [DONE]\n"]
        with mock.patch("urllib.request.urlopen",
                        return_value=_FakeResp(lines)):
            self.assertEqual(
                llm._openai_stream("http://x", {}, ), "ok")

    def test_message_fallback_content(self):
        lines = _sse_lines(
            {"choices": [{"message": {"content": "whole"}}]})
        with mock.patch("urllib.request.urlopen",
                        return_value=_FakeResp(lines)):
            self.assertEqual(
                llm._openai_stream("http://x", {}), "whole")


class TestRetry(unittest.TestCase):
    def setUp(self):
        self._sleep = mock.patch.object(llm.time, "sleep").start()
        self.addCleanup(mock.patch.stopall)

    def test_transient_error_retries_then_succeeds(self):
        calls = []

        def flaky(key, prompt, settings, on_chunk=None):
            calls.append(1)
            if len(calls) == 1:
                raise urllib.error.URLError("conn reset")
            return "ok"

        with mock.patch.object(llm, "_invoke_provider", flaky):
            self.assertEqual(
                llm._invoke_with_retry("openai", "p", {}), "ok")
        self.assertEqual(len(calls), 2)
        self.assertTrue(self._sleep.called)

    def test_auth_error_never_retried(self):
        calls = []

        def denied(key, prompt, settings, on_chunk=None):
            calls.append(1)
            raise _http_error(401)

        with mock.patch.object(llm, "_invoke_provider", denied):
            with self.assertRaises(urllib.error.HTTPError):
                llm._invoke_with_retry("openai", "p", {})
        self.assertEqual(len(calls), 1)
        self.assertFalse(self._sleep.called)

    def test_rate_limit_is_retryable(self):
        calls = []

        def limited(key, prompt, settings, on_chunk=None):
            calls.append(1)
            if len(calls) < 3:
                raise _http_error(429)
            return "ok"

        with mock.patch.object(llm, "_invoke_provider", limited):
            self.assertEqual(
                llm._invoke_with_retry("groq", "p", {}), "ok")
        self.assertEqual(len(calls), 3)

    def test_no_retry_after_chunks_emitted(self):
        calls = []

        def partial(key, prompt, settings, on_chunk=None):
            calls.append(1)
            if on_chunk:
                on_chunk("partial ")
            raise urllib.error.URLError("dropped mid-stream")

        with mock.patch.object(llm, "_invoke_provider", partial):
            with self.assertRaises(urllib.error.URLError):
                llm._invoke_with_retry("ollama", "p", {},
                                       on_chunk=lambda c: None)
        self.assertEqual(len(calls), 1)

    def test_retries_exhausted_raises(self):
        calls = []

        def dead(key, prompt, settings, on_chunk=None):
            calls.append(1)
            raise urllib.error.URLError("down")

        with mock.patch.object(llm, "_invoke_provider", dead):
            with self.assertRaises(urllib.error.URLError):
                llm._invoke_with_retry("openai", "p", {})
        self.assertEqual(len(calls), llm.MAX_RETRIES + 1)

    def test_invoke_uses_retry_then_fails_over(self):
        """invoke() retries inside a provider, then moves down the chain."""
        s = {"mode": "api_only", "provider": "openai", "api_key": "k",
             "base_url": "", "model": "m", "temperature": 0.5}
        attempts = {"openai": 0, "lmstudio": 0}

        def fake(key, prompt, settings, on_chunk=None):
            attempts[key] += 1
            if key == "openai":
                if attempts[key] <= llm.MAX_RETRIES + 1:
                    raise urllib.error.URLError("down")
            return "cloud-ok" if key == "openai" else "local-ok"

        # api_only → only openai in chain; force chain manually instead
        prof = {"name": "test", "allow_cloud": True,
                "prefer_local": False, "max_concurrency": 2}
        with mock.patch.object(llm, "_invoke_provider", fake), \
                mock.patch.object(llm, "_provider_chain",
                                  return_value=["openai", "lmstudio"]), \
                mock.patch("brain.policies.profile_for",
                           return_value=prof):
            out = llm.invoke("hi", settings=s)
        # openai exhausts its retries (1 + MAX_RETRIES calls, all
        # failing), then the chain fails over to lmstudio.
        self.assertEqual(attempts["openai"], llm.MAX_RETRIES + 1)
        self.assertEqual(attempts["lmstudio"], 1)
        self.assertEqual(out, "local-ok")


if __name__ == "__main__":
    unittest.main()
