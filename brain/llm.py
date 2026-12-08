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
import urllib.error
import urllib.request

import paths

SETTINGS_PATH = paths.DATA_DIR / "llm_settings.json"

LOCAL_PROVIDERS = ("ollama", "lmstudio")

MODES = ("api_first", "api_only", "local_only")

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
        "model": "gemini-2.0-flash",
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
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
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


def _post_json(url, payload, headers=None, timeout=300):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _invoke_provider(key, prompt, settings):
    """Run ``prompt`` against one provider; return reply text."""
    provider = PROVIDERS[key]
    model = (settings.get("model") or "").strip() or provider["model"]
    temperature = settings["temperature"]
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
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        data = _post_json(f"{base.rstrip('/')}/api/generate", payload)
        return (data.get("response") or "").strip()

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
    }
    data = _post_json(url, payload, headers=headers, timeout=120)
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected API response: {data}") from e


def invoke(prompt, settings=None):
    """Send ``prompt`` through the provider chain; return the reply text.

    Raises the last provider's error if every candidate fails.
    """
    s = settings or load_settings()
    errors = []
    for key in _provider_chain(s):
        try:
            return _invoke_provider(key, prompt, s)
        except Exception as e:
            errors.append(f"{PROVIDERS[key]['label']}: {e}")
    raise RuntimeError("All LLM providers failed — " + " | ".join(errors))


def test_connection(settings=None):
    """Ping the provider chain with a tiny prompt; return (ok, message)."""
    s = settings or load_settings()
    chain = _provider_chain(s)
    errors = []
    for key in chain:
        try:
            reply = _invoke_provider(key, "Reply with exactly: OK", s)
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
