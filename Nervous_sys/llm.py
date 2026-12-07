"""Provider-agnostic LLM access for Cortex.

Lets users swap the local Ollama model for any OpenAI-compatible API
(OpenAI, OpenRouter, Groq, Together, a local LM Studio server, ...)
without touching the rest of the codebase.

Settings persist in ``DataBase/llm_settings.json``:

    {
      "provider": "ollama" | "openai_compatible",
      "api_key": "...",
      "base_url": "...",        # optional override; sensible defaults per provider
      "model": "...",           # optional override; sensible defaults per provider
      "temperature": 0.5
    }
"""

import json
import urllib.error
import urllib.request

import paths

SETTINGS_PATH = paths.DATA_DIR / "llm_settings.json"

PROVIDERS = {
    "ollama": {
        "label": "Ollama (local)",
        "model": "phi3",
        "base_url": "http://localhost:11434",
    },
    "lmstudio": {
        "label": "LM Studio (local)",
        "model": "local-model",
        "base_url": "http://localhost:1234/v1",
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
    try:
        merged["temperature"] = float(merged["temperature"])
    except (TypeError, ValueError):
        merged["temperature"] = DEFAULTS["temperature"]
    return merged


def save_settings(settings):
    """Persist a settings dict (missing keys fall back to defaults)."""
    data = {k: settings.get(k, DEFAULTS[k]) for k in DEFAULTS}
    data["temperature"] = float(data["temperature"])
    SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def describe(settings=None):
    """Short human-readable description of the active backend."""
    s = settings or load_settings()
    provider = PROVIDERS[s["provider"]]
    model = s.get("model") or provider["model"]
    return f"{provider['label']} · {model}"


def _post_json(url, payload, headers=None, timeout=300):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def invoke(prompt, settings=None):
    """Send ``prompt`` to the configured LLM and return the reply text."""
    s = settings or load_settings()
    provider = PROVIDERS[s["provider"]]
    model = (s.get("model") or "").strip() or provider["model"]
    temperature = s["temperature"]

    if s["provider"] == "ollama":
        base = (s.get("base_url") or "").strip() or provider["base_url"]
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        data = _post_json(f"{base.rstrip('/')}/api/generate", payload)
        return (data.get("response") or "").strip()

    # OpenAI-compatible chat completions
    base = (s.get("base_url") or "").strip() or provider["base_url"]
    base = base.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {}
    if s.get("api_key"):
        headers["Authorization"] = f"Bearer {s['api_key']}"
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


def test_connection(settings=None):
    """Send a tiny prompt; return (ok, message)."""
    s = settings or load_settings()
    try:
        reply = invoke("Reply with exactly: OK", settings=s)
        return True, f"Connected — model replied: {reply[:60] or '(empty)'}"
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8"))
            detail = detail.get("error", {}).get("message") or str(detail)
        except Exception:
            pass
        return False, f"HTTP {e.code} {e.reason}" + (f": {detail}" if detail else "")
    except Exception as e:
        return False, str(e)
