"""Provider-agnostic LLM access for Cortex.

Users can run Cortex on a local model (Ollama / LM Studio) or on any
OpenAI-compatible cloud API (OpenAI, OpenRouter, Groq, ...). A "mode"
setting controls failover behaviour:

    api_first   - try the configured provider; on failure fall back to local
    api_only    - only the configured provider, no fallback
    local_only  - only local providers (Ollama / LM Studio)

Settings persist in ``DataBase/llm_settings.json``:

    {
      "mode": "api_first" | "api_only" | "local_only",
      "provider": "<key into PROVIDERS>",
      "api_key": "...",
      "base_url": "...",        # optional override; defaults per provider
      "model": "...",           # optional override; defaults per provider
      "temperature": 0.5
    }
"""

import json
import random
import time
import urllib.error
import urllib.request

import paths

SETTINGS_PATH = paths.DATA_DIR / "llm_settings.json"

LOCAL_PROVIDERS = ("ollama", "lmstudio")

MODES = ("api_first", "api_only", "local_only")

# Transient failures worth retrying on the same provider before failing
# over. Auth/invalid-request/model errors are never retried — repeating
# them can't succeed and may look like abuse.
RETRYABLE_KINDS = ("timeout", "network", "server", "rate_limit")
MAX_RETRIES = 2               # extra attempts per provider
RETRY_BASE_DELAY = 0.5        # seconds; exponential backoff + jitter

PROVIDERS = {
    "ollama": {
        "label": "Ollama",
        "model": "llama3.2:3b",
        "base_url": "http://localhost:11434",
        "local": True,
    },
    "lmstudio": {
        "label": "LM Studio",
        "model": "local-model",
        "base_url": "http://localhost:1234/v1",
        "local": True,
    },
    "openai": {
        "label": "OpenAI",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
    },
    "openrouter": {
        "label": "OpenRouter",
        "model": "openai/gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
    },
    "groq": {
        "label": "Groq",
        "model": "llama-3.1-8b-instant",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "deepseek": {
        "label": "DeepSeek",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
    },
    "mistral": {
        "label": "Mistral AI",
        "model": "mistral-small-latest",
        "base_url": "https://api.mistral.ai/v1",
    },
    "xai": {
        "label": "xAI (Grok)",
        "model": "grok-3-mini",
        "base_url": "https://api.x.ai/v1",
    },
    "gemini": {
        "label": "Google Gemini",
        "model": "gemini-3.8-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
    "together": {
        "label": "Together AI",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "base_url": "https://api.together.xyz/v1",
    },
    "perplexity": {
        "label": "Perplexity",
        "model": "sonar",
        "base_url": "https://api.perplexity.ai",
    },
}

DEFAULTS = {
    "mode": "api_first",
    "provider": "ollama",
    "api_key": "",
    "base_url": "",
    "model": "",
    "temperature": 0.5,
}


def load_settings():
    """Return settings merged over defaults."""
    merged = dict(DEFAULTS)
    try:
        from core import jsoncache
        data = jsoncache.load_json(SETTINGS_PATH)
        if isinstance(data, dict):
            merged.update({k: v for k, v in data.items() if k in DEFAULTS})
    except (OSError, json.JSONDecodeError):
        pass
    # Migrate the old generic "openai_compatible" provider to OpenAI
    if merged["provider"] == "openai_compatible":
        merged["provider"] = "openai"
    if merged["provider"] not in PROVIDERS:
        merged["provider"] = "ollama"
    if merged["mode"] not in MODES:
        merged["mode"] = "api_first"
    try:
        merged["temperature"] = float(merged["temperature"])
    except (TypeError, ValueError):
        merged["temperature"] = DEFAULTS["temperature"]
    return merged


def save_settings(settings):
    """Persist a settings dict (missing keys fall back to defaults)."""
    data = {k: settings.get(k, DEFAULTS[k]) for k in DEFAULTS}
    if data["provider"] not in PROVIDERS:
        data["provider"] = "ollama"
    if data["mode"] not in MODES:
        data["mode"] = "api_first"
    data["temperature"] = float(data["temperature"])
    SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        from core import jsoncache
        jsoncache.invalidate(SETTINGS_PATH)
    except Exception:
        pass
    return data


def describe(settings=None):
    """Short human-readable description of the active backend."""
    s = settings or load_settings()
    provider = PROVIDERS[s["provider"]]
    model = s.get("model") or provider["model"]
    kind = "local" if provider.get("local") else "API"
    return f"{provider['label']} ({kind}) · {model}"


def _provider_chain(settings):
    """Ordered provider keys to try, based on the configured mode."""
    primary = settings["provider"]
    mode = settings["mode"]
    chain = []

    def add(key):
        if key in PROVIDERS and key not in chain:
            chain.append(key)

    if mode == "local_only":
        if PROVIDERS[primary].get("local"):
            add(primary)
        for key in LOCAL_PROVIDERS:
            add(key)
    elif mode == "api_only":
        add(primary)
    else:  # api_first: configured provider, then local fallbacks
        add(primary)
        for key in LOCAL_PROVIDERS:
            add(key)
    return chain


def _ollama_stream(base, payload, on_chunk=None):
    """POST to /api/generate with stream:true; accumulate NDJSON lines.

    Records ``_last_ttft`` (ms to first content token) and ``_last_tokens``
    (eval_count from the final done:true line). Returns full response text.
    Falls back to identical semantics as the non-streamed call.
    """
    global _last_tokens, _last_ttft
    _last_tokens = None
    _last_ttft = None
    url = f"{base.rstrip('/')}/api/generate"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    from core import datapath
    acc = datapath.StreamAccumulator()
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                chunk = obj.get("response") or ""
                if chunk:
                    acc.append(chunk)
                    if _last_ttft is None:
                        _last_ttft = (time.time() - t0) * 1000
                    if on_chunk is not None:
                        try:
                            on_chunk(chunk)
                        except Exception:
                            pass
                if obj.get("done"):
                    try:
                        _last_tokens = int(obj.get("eval_count") or 0) \
                            or None
                    except (TypeError, ValueError):
                        pass
                    break
    except urllib.error.HTTPError as e:
        # surface Ollama's error body instead of a bare HTTP error
        detail = ""
        try:
            detail = e.read().decode("utf-8")[:300]
        except Exception:
            pass
        # OOM → actionable advice instead of a bare HTTP error
        try:
            from brain import kvmanager
            if kvmanager.is_oom_error(detail):
                raise RuntimeError(
                    "Ollama out of memory — "
                    + kvmanager.oom_advice(
                        payload.get("model", "?"),
                        (payload.get("options") or {}).get("num_ctx"))
                ) from e
        except RuntimeError:
            raise
        except Exception:
            pass
        raise RuntimeError(f"Ollama HTTP {e.code}: {detail or e.reason}")
    return acc.text().strip()


def _openai_stream(url, payload, headers=None, timeout=120,
                   on_chunk=None):
    """POST an OpenAI-compatible chat request with ``stream: true``.

    Parses Server-Sent Events ``data:`` lines; each carries a JSON
    chunk with ``choices[0].delta.content``. Accumulates text,
    reports TTFT and provider-reported usage when present.
    """
    global _last_tokens, _last_ttft
    _last_tokens = None
    _last_ttft = None
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    from core import datapath
    acc = datapath.StreamAccumulator()
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                delta = ch.get("delta") or ch.get("message") or {}
                piece = delta.get("content") or ""
                if piece:
                    acc.append(piece)
                    if _last_ttft is None:
                        _last_ttft = (time.time() - t0) * 1000
                    if on_chunk is not None:
                        try:
                            on_chunk(piece)
                        except Exception:
                            pass
            usage = obj.get("usage")
            if usage:
                try:
                    _last_tokens = int(usage.get("total_tokens")
                                       or usage.get("completion_tokens")
                                       or 0) or None
                except (TypeError, ValueError):
                    pass
    return acc.text().strip()


def _invoke_provider(key, prompt, settings, on_chunk=None):
    """Run ``prompt`` against one provider; return reply text."""
    provider = PROVIDERS[key]
    model = (settings.get("model") or "").strip() or provider["model"]
    temperature = settings["temperature"]
    # Per-model overrides (DataBase/model_prefs.json) win over globals —
    # only knobs the runtime actually supports are applied below.
    try:
        from brain import model_prefs
        _mp = model_prefs.for_model(model)
        if _mp.get("temperature") is not None:
            temperature = _mp["temperature"]
    except Exception:
        _mp = {}
    base = (settings.get("base_url") or "").strip() or provider["base_url"]
    # A saved base_url belongs to whichever provider was active when it was
    # entered — never let a cloud URL leak into a local provider (or vice
    # versa) after the user switches providers.
    if provider.get("local") and "localhost" not in base and "127.0.0.1" not in base:
        base = provider["base_url"]
    elif not provider.get("local") and ("localhost" in base or "127.0.0.1" in base) \
            and base != provider["base_url"]:
        base = provider["base_url"]

    if key == "ollama":
        options = {"temperature": temperature}
        try:
            if _mp.get("num_ctx"):
                options["num_ctx"] = _mp["num_ctx"]
        except Exception:
            pass
        # Context budget: clamp num_ctx to model max / memory cap via
        # kvmanager — explicit, recorded, never silent.
        try:
            from brain import kvmanager
            budget = kvmanager.effective_ctx(
                model, options.get("num_ctx"),
                prompt_tokens=kvmanager.estimate_prompt_tokens(prompt))
            if budget.get("num_ctx"):
                options["num_ctx"] = budget["num_ctx"]
            if budget.get("warnings"):
                try:
                    from core import events
                    events.warning("kv", "ctx_clamped",
                                   "; ".join(budget["warnings"])[:300])
                except Exception:
                    pass
        except Exception:
            pass
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,   # NDJSON stream → real TTFT + eval_count
            "options": options,
        }
        try:
            from brain import kvmanager as _kvm
            ka = _kvm.load().get("keep_alive")
            if ka:
                payload["keep_alive"] = ka
        except Exception:
            pass
        return _ollama_stream(base, payload, on_chunk=on_chunk)

    # OpenAI-compatible chat completions (also covers LM Studio)
    base = base.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {}
    if settings.get("api_key"):
        headers["Authorization"] = f"Bearer {settings['api_key']}"
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return _openai_stream(url, payload, headers=headers,
                          timeout=120, on_chunk=on_chunk)


def invoke(prompt, settings=None, task_kind="chat", on_chunk=None,
           chain=None):
    """Send ``prompt`` through the provider chain; return the reply text.

    ``chain`` (optional) overrides the computed provider order — used by
    ``brain.orchestrator`` to route by policy/resources. Raises the last
    provider's error if every candidate fails.
    """
    s = settings or load_settings()
    chain = list(chain) if chain else _provider_chain(s)
    try:
        from brain import privacy
        if privacy.offline():
            chain = [k for k in chain if PROVIDERS[k].get("local")]
    except Exception:
        pass
    # Resolve the active quality profile — it can only *narrow* the chain
    # (e.g. private profile removes cloud providers), never expand it.
    profile = {}
    try:
        from brain import policies
        profile = policies.profile_for(task_kind or "chat")
        if profile.get("allow_cloud") is False:
            chain = [k for k in chain if PROVIDERS[k].get("local")]
        if profile.get("prefer_local"):
            chain = sorted(chain, key=lambda k: 0 if PROVIDERS[k].get(
                "local") else 1)
    except Exception:
        pass
    # Governor: bound concurrent inferences per the profile.
    try:
        from core import governor
        conc = int(profile.get("max_concurrency") or 2)
        governor.configure(concurrency=conc)
    except Exception:
        pass
    errors = []
    t_start = time.time()
    last_exc = None
    for key in chain:
        prov = PROVIDERS[key]
        try:
            with _governor_slot(profile):
                t0 = time.time()
                resp = _invoke_with_retry(key, prompt, s, on_chunk)
            dt = (time.time() - t0) * 1000
            _record_exec(key, prov, s, profile, dt, True)
            return resp
        except Exception as e:
            last_exc = e
            errors.append(f"{prov['label']}: {e}")
            try:
                from core import events
                events.error("llm", f"provider_failed:{key}", str(e)[:300])
            except Exception:
                pass
            _record_exec(key, prov, s, profile, None, False, str(e)[:200])
    try:
        from core import events
        events.error("llm", "all_providers_failed", " | ".join(errors)[:400])
    except Exception:
        pass
    raise RuntimeError("All LLM providers failed — " + " | ".join(errors))


def test_connection(settings=None):
    """Ping the provider chain with a tiny prompt; return (ok, message)."""
    s = settings or load_settings()
    chain = _provider_chain(s)
    errors = []
    for key in chain:
        try:
            reply = _invoke_with_retry(key, "Reply with exactly: OK", s)
            return True, f"{PROVIDERS[key]['label']} replied: {reply[:60] or '(empty)'}"
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = json.loads(e.read().decode("utf-8"))
                detail = detail.get("error", {}).get("message") or str(detail)
            except Exception:
                pass
            errors.append(f"{PROVIDERS[key]['label']}: HTTP {e.code} {e.reason}"
                          + (f" ({detail})" if detail else ""))
        except Exception as e:
            errors.append(f"{PROVIDERS[key]['label']}: {e}")
    return False, " | ".join(errors)


def _invoke_with_retry(key, prompt, settings, on_chunk=None):
    """Call ``_invoke_provider`` with bounded retries on transient errors.

    Retries only when the failure is classified retryable (timeout,
    network, server, rate limit) AND no response chunk has been
    delivered yet — replaying a partially streamed response would
    duplicate text for the caller. Auth, malformed-request, and
    unknown-model errors fail immediately.
    """
    from brain import provider_compat
    emitted = {"chunk": False}

    def guarded(chunk):
        emitted["chunk"] = True
        if on_chunk is not None:
            on_chunk(chunk)

    attempt = 0
    while True:
        try:
            return _invoke_provider(key, prompt, settings,
                                    on_chunk=guarded)
        except Exception as e:
            kind = provider_compat.map_error(e).kind
            if (kind not in RETRYABLE_KINDS or emitted["chunk"]
                    or attempt >= MAX_RETRIES):
                raise
            attempt += 1
            delay = min(RETRY_BASE_DELAY * (2 ** (attempt - 1)), 8.0)
            delay *= 0.5 + random.random()          # jitter
            try:
                from core import events
                events.warning(
                    "llm", f"retry:{key}",
                    f"{kind} attempt {attempt}/{MAX_RETRIES} "
                    f"in {delay:.2f}s — {str(e)[:160]}")
            except Exception:
                pass
            time.sleep(delay)


def _governor_slot(profile):
    """Context manager: acquire a governor lane slot for inference."""
    try:
        from contextlib import contextmanager
        from core import governor

        @contextmanager
        def _slot():
            conc = int(profile.get("max_concurrency") or 2)
            governor.set_concurrency("llm", conc)
            with governor.acquire("llm", mem_mb=0, timeout=120) as ok:
                yield ok
        return _slot()
    except Exception:
        from contextlib import contextmanager

        @contextmanager
        def _noop():
            yield True
        return _noop()


_last_tokens = None    # eval_count from the most recent Ollama call
_last_ttft = None      # ms to first streamed token (Ollama only)


def _record_exec(key, prov, s, profile, latency_ms, ok, error=""):
    """Append a structured execution record; never raises."""
    try:
        from brain import execution
        global _last_tokens, _last_ttft
        execution.record(
            task_kind="chat",
            provider=prov.get("label", key),
            model=s.get("model", "") or prov.get("model", ""),
            policy=profile.get("name", ""),
            reason="provider_chain",
            latency_ms=latency_ms,
            first_token_ms=_last_ttft,
            tokens=_last_tokens,
            ok=ok, error=error)
        _last_tokens = None
        _last_ttft = None
    except Exception:
        pass
