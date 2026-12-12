"""brain/provider_compat.py — API contracts & provider compatibility.

A compatibility layer for every provider in ``brain.llm.PROVIDERS``
plus the local adapters.

A few things to keep straight:

- ``CompatMatrix`` tracks a verification tier per provider:
  ``live`` (checked against the real API), ``simulated``
  (mock-server tested), or ``untested``. Most providers are
  simulated today, and the matrix says so rather than implying
  coverage we don't have.
- The request builders mirror brain/llm.py — they're the
  reference serialization the compat tests check against, not a
  second implementation that could drift (llm.py stays the
  runtime path).
- Secrets stay out of logs: ``safe_headers``/``redact`` strip
  Authorization and api-key fields before anything is recorded.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# ------------------------------------------------------- provider specs

@dataclass(frozen=True)
class ProviderSpec:
    """Capability declaration — providers are NOT interchangeable."""
    key: str
    label: str
    base_url: str
    local: bool = False
    api_style: str = "openai"        # openai|ollama
    auth: str = "bearer"             # bearer|none|query|header
    auth_env: str = ""               # env var holding the key
    streaming: bool = True
    structured_output: bool = False  # json_schema/response_format
    model_discovery: bool = False    # has /models endpoint
    max_timeout_s: int = 300
    api_version: str = "v1"
    adapter_version: str = "1.0"


def specs() -> Dict[str, ProviderSpec]:
    """Mirror of brain.llm.PROVIDERS with compat metadata."""
    return {
        "ollama": ProviderSpec(
            "ollama", "Ollama", "http://localhost:11434",
            local=True, api_style="ollama", auth="none",
            streaming=True, model_discovery=True,
            api_version="generate-v1"),
        "lmstudio": ProviderSpec(
            "lmstudio", "LM Studio", "http://localhost:1234/v1",
            local=True, api_style="openai", auth="none",
            streaming=True, model_discovery=True),
        "openai": ProviderSpec(
            "openai", "OpenAI", "https://api.openai.com/v1",
            auth="bearer", auth_env="OPENAI_API_KEY",
            structured_output=True, model_discovery=True),
        "openrouter": ProviderSpec(
            "openrouter", "OpenRouter",
            "https://openrouter.ai/api/v1",
            auth="bearer", auth_env="OPENROUTER_API_KEY",
            model_discovery=True),
        "groq": ProviderSpec(
            "groq", "Groq", "https://api.groq.com/openai/v1",
            auth="bearer", auth_env="GROQ_API_KEY",
            model_discovery=True),
        "deepseek": ProviderSpec(
            "deepseek", "DeepSeek", "https://api.deepseek.com/v1",
            auth="bearer", auth_env="DEEPSEEK_API_KEY"),
        "mistral": ProviderSpec(
            "mistral", "Mistral", "https://api.mistral.ai/v1",
            auth="bearer", auth_env="MISTRAL_API_KEY",
            model_discovery=True),
        "xai": ProviderSpec(
            "xai", "xAI", "https://api.x.ai/v1",
            auth="bearer", auth_env="XAI_API_KEY",
            model_discovery=True),
        "gemini": ProviderSpec(
            "gemini", "Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            auth="bearer", auth_env="GEMINI_API_KEY",
            api_version="openai-compat-v1beta"),
        "together": ProviderSpec(
            "together", "Together",
            "https://api.together.xyz/v1",
            auth="bearer", auth_env="TOGETHER_API_KEY",
            model_discovery=True),
        "perplexity": ProviderSpec(
            "perplexity", "Perplexity", "https://api.perplexity.ai",
            auth="bearer", auth_env="PERPLEXITY_API_KEY",
            api_version="sonar-v1"),
    }


# ------------------------------------------------------- compat matrix

# provider -> {"status": live|simulated|untested, "notes": str,
#              "api_version": str, "adapter_version": str,
#              "checked": iso-date-or-empty}
COMPAT_MATRIX: Dict[str, Dict[str, str]] = {
    k: {"status": "simulated",
        "notes": "mock-server contract tests only — no live call "
                 "verified",
        "api_version": "",
        "adapter_version": "1.0",
        "checked": ""}
    for k in specs()
}
COMPAT_MATRIX["ollama"]["status"] = "simulated"
COMPAT_MATRIX["ollama"]["notes"] = (
    "localhost probe exists in devkit/support; contract shape "
    "tested via mocks")


def compat_status(provider: str) -> Dict[str, str]:
    """Honest per-provider compatibility record."""
    s = specs().get(provider)
    if s is None:
        return {"provider": provider, "status": "unknown"}
    rec = dict(COMPAT_MATRIX.get(provider, {}))
    rec.update({"provider": provider, "label": s.label,
                "api_style": s.api_style,
                "spec_api_version": s.api_version,
                "spec_adapter_version": s.adapter_version})
    return rec


def matrix_report() -> Dict[str, Any]:
    rows = [compat_status(k) for k in specs()]
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"providers": rows, "status_counts": counts,
            "note": "simulated = mock-tested only; live = verified "
                    "against real API"}


# ------------------------------------------------------ error mapping

class ProviderError(Exception):
    def __init__(self, kind: str, detail: str = "",
                 status: Optional[int] = None):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.status = status


def map_error(exc: Exception) -> ProviderError:
    """Normalize transport/HTTP errors → ProviderError kinds.
    Kinds: auth|rate_limit|timeout|server|network|malformed|unknown."""
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        try:
            body = exc.read()[:400].decode("utf-8", "replace")
        except Exception:
            body = ""
        low = body.lower()
        if code == 401 or code == 403:
            kind = "auth"
        elif code == 429:
            kind = "rate_limit"
        elif code in (500, 502, 503, 504):
            kind = "server"
        elif code in (400, 404) and ("model" in low and
                              ("not found" in low or
                               "does not exist" in low or
                               "unknown" in low)):
            kind = "unknown_model"
        else:
            kind = "http"
        return ProviderError(kind, f"HTTP {code}: {body[:200]}",
                             status=code)
    if isinstance(exc, (TimeoutError,)) or \
            "timed out" in str(exc).lower():
        return ProviderError("timeout", str(exc)[:200])
    if isinstance(exc, urllib.error.URLError):
        return ProviderError("network", str(exc.reason)[:200])
    if isinstance(exc, json.JSONDecodeError):
        return ProviderError("malformed", str(exc)[:200])
    return ProviderError("unknown", f"{type(exc).__name__}: "
                          f"{str(exc)[:150]}")


# --------------------------------------------------------- redaction

SENSITIVE_HEADERS = {"authorization", "x-api-key", "api-key",
                     "x-goog-api-key", "cookie", "proxy-authorization"}


def safe_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Headers safe for logs/diagnostics — secrets → ***."""
    return {k: ("***" if k.lower() in SENSITIVE_HEADERS
                else v) for k, v in headers.items()}


def redact_text(text: str) -> str:
    """Scrub common key shapes from arbitrary text."""
    import re
    text = re.sub(r"sk-[A-Za-z0-9_\-]{10,}", "sk-***", text)
    text = re.sub(r"Bearer\s+[A-Za-z0-9_\-.]{10,}",
                  "Bearer ***", text)
    text = re.sub(r"(api[_-]?key|token|secret)[\"']?\s*[:=]\s*"
                  r"[\"']?[A-Za-z0-9_\-.]{8,}",
                  r"\1=***", text, flags=re.I)
    return text


# ------------------------------------------------------- request build

@dataclass
class BuiltRequest:
    """Serialized request — what would go on the wire."""
    provider: str
    url: str
    method: str
    headers: Dict[str, str]
    body: Dict[str, Any]
    safe_headers: Dict[str, str] = field(default_factory=dict)


def build_request(provider: str, prompt: str,
                  settings: Optional[Dict] = None,
                  stream: bool = False,
                  api_key: str = "",
                  extra: Optional[Dict] = None
                  ) -> BuiltRequest:
    """Serialize a chat request per provider contract.

    - ollama → POST {base}/api/generate (native format)
    - openai-style → POST {base}/chat/completions
    - auth per spec.auth; key NEVER placed in URL query unless
      spec.auth == "query"
    """
    spec = specs().get(provider)
    if spec is None:
        raise ProviderError("unknown_provider", provider)
    settings = settings or {}
    headers = {"Content-Type": "application/json"}
    if spec.auth == "bearer" and api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif spec.auth == "header" and api_key:
        headers["X-Api-Key"] = api_key
    elif spec.auth == "query" and api_key:
        pass   # caller appends ?key= — kept out of headers

    model = settings.get("model") or ""
    temperature = settings.get("temperature", 0.7)

    if spec.api_style == "ollama":
        url = f"{spec.base_url.rstrip('/')}/api/generate"
        body = {"model": model, "prompt": prompt,
                "stream": stream,
                "options": {"temperature": temperature}}
    else:
        url = f"{spec.base_url.rstrip('/')}/chat/completions"
        body = {"model": model, "messages": [
                    {"role": "user", "content": prompt}],
                "temperature": temperature,
                "stream": stream}
        if spec.structured_output and settings.get("json_mode"):
            body["response_format"] = {"type": "json_object"}
    if extra:
        body.update(extra)
    return BuiltRequest(
        provider=provider, url=url, method="POST",
        headers=headers, body=body,
        safe_headers=safe_headers(headers))


def validate_config(provider: str,
                    settings: Dict[str, Any],
                    has_key: bool = False) -> List[str]:
    """Pre-flight config validation → list of problems (empty=ok).
    Never sends a request with known-bad config."""
    problems = []
    spec = specs().get(provider)
    if spec is None:
        return [f"unknown provider '{provider}'"]
    if spec.auth != "none" and not has_key:
        problems.append(f"missing API key for {spec.label} "
                        f"(env {spec.auth_env or 'provider settings'})")
    if not settings.get("model"):
        problems.append("no model selected")
    if provider not in specs():
        problems.append(f"provider '{provider}' not in compat "
                        f"registry")
    # local provider pointing at remote URL or vice versa — same
    # guard llm.py applies
    base = (settings.get("base_url") or spec.base_url)
    is_local_url = "localhost" in base or "127.0.0.1" in base
    if spec.local and not is_local_url:
        problems.append(f"local provider {spec.label} has "
                        f"non-local base_url '{base}'")
    if not spec.local and is_local_url and base != spec.base_url:
        problems.append(f"cloud provider {spec.label} has "
                        f"local base_url '{base}'")
    return problems


# ------------------------------------------------- mock transport (CI)

class MockTransport:
    """Deterministic test double for HTTP — no sockets.

    ``routes`` maps (method, url-substring) → response dict or
    exception. Records every request for assertions.
    """

    def __init__(self, routes: Optional[Dict[str, Any]] = None):
        self.routes = routes or {}
        self.requests: List[Dict[str, Any]] = []

    def add(self, match: str, response: Any):
        self.routes[match] = response
        return self

    def __call__(self, req: BuiltRequest) -> Any:
        self.requests.append({
            "provider": req.provider, "url": req.url,
            "method": req.method,
            "headers": safe_headers(req.headers),
            "body_keys": sorted(req.body.keys())})
        for match, resp in self.routes.items():
            if match in req.url:
                if isinstance(resp, Exception):
                    raise resp
                return resp
        # default: minimal valid openai-style response
        return {"choices": [{"message": {"content": "mock-ok"},
                             "finish_reason": "stop"}],
                "usage": {"total_tokens": 1}}


def default_routes() -> Dict[str, Any]:
    """Canned healthy responses per api_style for compat tests."""
    return {}


# ------------------------------------------------- fallback & privacy

def fallback_chain(primary: str,
                   settings: Dict[str, Any]
                   ) -> List[str]:
    """Provider fallback order respecting privacy mode.

    local_only → ONLY local providers, cloud NEVER appears.
    api_only   → configured provider only.
    api_first  → configured, then local fallbacks.
    """
    mode = settings.get("mode", "api_first")
    local = [k for k, s in specs().items() if s.local]
    cloud = [k for k, s in specs().items() if not s.local]
    if mode == "local_only":
        return [primary] if primary in local else local[:1] or []
    if mode == "api_only":
        return [primary]
    chain = [primary]
    for k in local:
        if k != primary:
            chain.append(k)
    return chain


def privacy_check(chain: List[str],
                  settings: Dict[str, Any]) -> List[str]:
    """Verify no cloud provider appears under local_only — the
    privacy boundary the spec demands."""
    mode = settings.get("mode", "api_first")
    if mode != "local_only":
        return []
    return [p for p in chain
            if not specs().get(p, ProviderSpec(p, p, "")).local]
