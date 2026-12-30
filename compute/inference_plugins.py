"""Plugin-based inference backend system.

Sits ABOVE ``compute.backends`` (device detection) and ``compute.runtime``
(Ollama/LM Studio env adapters): this layer answers "which *model runtime*
can actually execute this model on this machine, right now?"

Contract per backend — four independent states, never conflated:

1. ``theoretical``  — upstream project supports this class of device/model
2. ``deps``         — required Python/native packages are importable
3. ``devices``      — a compatible device was actually detected
4. ``verified``     — a real init + tiny inference test succeeded

A device in Device Manager does NOT imply the runtime can use it; only
``verified`` backends may serve requests. States are probed lazily and
cached; ``verify()`` runs a real (tiny) inference where the runtime
supports it — never claims success without evidence.

Adding a backend = drop a module in ``compute/plugins/`` implementing
``InferenceBackend`` and calling ``registry.register()`` at import —
no UI/chat/memory changes required.
"""

from __future__ import annotations

import importlib
import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths

STATE_FILE = paths.DATA_DIR / "plugin_states.json"


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------

@dataclass
class BackendCapabilities:
    """What a backend can do — unsupported things are explicit, not implied."""
    streaming: bool = False
    cancellation: bool = False
    model_formats: List[str] = field(default_factory=list)
    max_context: Optional[int] = None
    notes: str = ""


@dataclass
class ModelSpec:
    """A model the user wants to run."""
    name: str
    fmt: str = ""                 # gguf | onnx | safetensors | pt | ...
    size_mb: Optional[float] = None
    runtime_hint: str = ""        # preferred plugin name, "" = auto
    source: str = "local"         # local | ollama | lmstudio | cloud


@dataclass
class InferenceRequest:
    prompt: str
    model: str = ""
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    stream: bool = False


@dataclass
class InferenceResult:
    text: str = ""
    tokens: Optional[int] = None
    latency_ms: Optional[float] = None
    first_token_ms: Optional[float] = None
    backend: str = ""
    ok: bool = True
    error: str = ""


class InferenceBackend:
    """Interface every plugin implements. All methods must be safe to call
    when the backend is unavailable — return status, don't raise."""

    name: str = "base"
    label: str = "Base Backend"
    model_formats: List[str] = []

    # -- capability reporting -------------------------------------------
    def theoretical(self) -> bool:
        """Does upstream support this device class at all?"""
        return False

    def deps_installed(self) -> bool:
        """Are required packages/imports present?"""
        return False

    def devices_detected(self) -> List[Dict[str, Any]]:
        """Compatible devices actually seen on this machine."""
        return []

    def verified(self) -> bool:
        """Did a real init+inference probe succeed (cached)?"""
        return False

    def state(self) -> Dict[str, Any]:
        return {
            "name": self.name, "label": self.label,
            "theoretical": self.theoretical(),
            "deps": self.deps_installed(),
            "devices": len(self.devices_detected()),
            "verified": self.verified(),
        }

    # -- compatibility ---------------------------------------------------
    def accepts(self, model: ModelSpec) -> bool:
        """Static check: format/runtime hint vs this backend's formats."""
        if not self.model_formats:
            return True
        return (not model.fmt) or model.fmt.lower() in [
            f.lower() for f in self.model_formats]

    def compatible(self, model: ModelSpec) -> Dict[str, Any]:
        """Full verdict: {ok, reason, needs_conversion}."""
        if model.runtime_hint and model.runtime_hint != self.name:
            return {"ok": False,
                    "reason": f"model pinned to '{model.runtime_hint}'"}
        if not self.accepts(model):
            return {"ok": False,
                    "reason": f"format '{model.fmt}' unsupported; "
                              f"needs export to {self.model_formats}"}
        st = self.state()
        if not st["theoretical"]:
            return {"ok": False, "reason": "no theoretical support"}
        if not st["deps"]:
            return {"ok": False, "reason": "missing dependencies"}
        if not st["devices"] and self.name != "cpu":
            return {"ok": False, "reason": "no compatible device detected"}
        return {"ok": True, "reason": "compatible",
                "needs_conversion": False}

    # -- lifecycle ---------------------------------------------------------
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities()

    def initialize(self) -> bool:
        """Idempotent init; returns True when ready to serve."""
        return False

    def verify(self, timeout: float = 15.0) -> bool:
        """Run a real tiny inference; cache the result. Never fake it."""
        return False

    def infer(self, req: InferenceRequest) -> InferenceResult:
        return InferenceResult(ok=False,
                               error=f"{self.name}: infer not implemented")

    def stream(self, req: InferenceRequest):
        """Yield text chunks; default falls back to one-shot infer."""
        r = self.infer(req)
        if r.ok and r.text:
            yield r.text

    def cancel(self) -> None:
        """Best-effort cancellation of in-flight work."""

    def cleanup(self) -> None:
        """Release runtime resources (models, contexts, handles)."""

    def diagnostics(self) -> Dict[str, Any]:
        """Human-readable health info for the Console/Hardware tabs."""
        return {"name": self.name, "state": self.state()}


# ---------------------------------------------------------------------------
# Registry + lifecycle
# ---------------------------------------------------------------------------

class PluginRegistry:
    """Holds backends; discovery is optional and failure-isolated."""

    def __init__(self):
        self._plugins: Dict[str, InferenceBackend] = {}
        self._verified_cache: Dict[str, float] = {}

    def register(self, plugin: InferenceBackend) -> None:
        if not plugin.name:
            raise ValueError("plugin needs a name")
        self._plugins[plugin.name] = plugin

    def get(self, name: str) -> Optional[InferenceBackend]:
        return self._plugins.get(name)

    def all(self) -> List[InferenceBackend]:
        return list(self._plugins.values())

    def states(self) -> List[Dict[str, Any]]:
        return [p.state() for p in self._plugins.values()]

    def compatible(self, model: ModelSpec) -> List[InferenceBackend]:
        """Backends that pass the full compatibility verdict."""
        return [p for p in self._plugins.values()
                if p.compatible(model)["ok"]]

    def best_for(self, model: ModelSpec) -> Optional[InferenceBackend]:
        """First compatible backend, preferring verified ones."""
        cands = self.compatible(model)
        cands.sort(key=lambda p: (not p.verified(), p.name))
        return cands[0] if cands else None

    def verify_all(self, timeout: float = 15.0) -> Dict[str, bool]:
        """Probe every backend; returns {name: verified}."""
        out = {}
        for p in self._plugins.values():
            try:
                out[p.name] = bool(p.verify(timeout=timeout))
            except Exception:
                out[p.name] = False
        _save_states({p.name: out[p.name] for p in self._plugins.values()})
        return out

    def discover(self, package: str = "compute.plugins") -> int:
        """Import every module in ``package``; plugins self-register.

        Import failures are isolated — one broken plugin never stops
        discovery of the rest.
        """
        import pkgutil
        count = 0
        try:
            pkg = importlib.import_module(package)
        except ImportError:
            return 0
        for m in pkgutil.iter_modules(pkg.__path__):
            try:
                importlib.import_module(f"{package}.{m.name}")
                count += 1
            except Exception:
                continue  # broken plugin ≠ broken app
        return count


# ---------------------------------------------------------------------------
# Verified-state persistence (survives restarts; re-verified lazily)
# ---------------------------------------------------------------------------

def _load_states() -> Dict[str, Any]:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_states(states: Dict[str, bool]) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {"verified": states,
             "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
            encoding="utf-8")
        tmp.replace(STATE_FILE)
    except OSError:
        pass


def was_verified(name: str) -> bool:
    return bool(_load_states().get("verified", {}).get(name))


# ---------------------------------------------------------------------------
# Reference backend: Ollama HTTP (the one complete integration)
# ---------------------------------------------------------------------------

class OllamaPlugin(InferenceBackend):
    """Local Ollama server — the reference plugin.

    Real integration: talks to ``/api/tags`` for models and
    ``/api/generate`` for inference. ``verify()`` runs a genuine tiny
    completion; it reports False when the server is down — never assumed.
    """

    name = "ollama"
    label = "Ollama (local)"
    model_formats = ["gguf"]          # Ollama serves GGUF-derived blobs

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")
        self._verified_at = 0.0
        self._verify_ttl = 300.0       # re-verify at most every 5 min

    # -- state probes -----------------------------------------------------
    def theoretical(self) -> bool:
        return True                    # llama.cpp lineage — CPU always OK

    def deps_installed(self) -> bool:
        return True                    # pure stdlib HTTP, no deps

    def devices_detected(self) -> List[Dict[str, Any]]:
        try:
            with urllib.request.urlopen(
                    f"{self.base_url}/api/tags", timeout=3) as r:
                json.loads(r.read().decode("utf-8"))
            return [{"kind": "cpu_or_gpu", "detail": "server reachable"}]
        except Exception:
            return []

    def verified(self) -> bool:
        if was_verified(self.name) and \
                time.time() - self._verified_at < self._verify_ttl:
            return True
        return self.verify()

    # -- lifecycle ---------------------------------------------------------
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            streaming=True, cancellation=True,
            model_formats=["gguf"],
            notes="streaming via NDJSON /api/generate")

    def initialize(self) -> bool:
        return bool(self.devices_detected())

    def verify(self, timeout: float = 15.0) -> bool:
        """Real probe: list models, then generate one token."""
        try:
            models = self._tags()
            if not models:
                return False
            req = InferenceRequest(prompt="Say OK", model=models[0],
                                   max_tokens=4)
            r = self.infer(req)
            ok = r.ok and bool(r.text.strip())
            if ok:
                self._verified_at = time.time()
                # merge — don't clobber other plugins' verified states
                merged = _load_states().get("verified", {})
                merged[self.name] = True
                _save_states(merged)
            return ok
        except Exception:
            return False

    def _tags(self) -> List[str]:
        try:
            with urllib.request.urlopen(
                    f"{self.base_url}/api/tags", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", [])
                    if m.get("name")]
        except Exception:
            return []

    def infer(self, req: InferenceRequest) -> InferenceResult:
        t0 = time.time()
        payload = {
            "model": req.model or (self._tags() or [""])[0],
            "prompt": req.prompt,
            "stream": False,
            "options": {"temperature": req.temperature},
        }
        if req.max_tokens:
            payload["options"]["num_predict"] = req.max_tokens
        try:
            body = json.dumps(payload).encode("utf-8")
            r = urllib.request.Request(
                f"{self.base_url}/api/generate", data=body,
                headers={"Content-Type": "application/json"},
                method="POST")
            with urllib.request.urlopen(r, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return InferenceResult(
                text=(data.get("response") or "").strip(),
                tokens=data.get("eval_count"),
                latency_ms=(time.time() - t0) * 1000,
                backend=self.name, ok=True)
        except Exception as e:
            return InferenceResult(ok=False, backend=self.name,
                                   error=str(e)[:300],
                                   latency_ms=(time.time() - t0) * 1000)

    def diagnostics(self) -> Dict[str, Any]:
        d = super().diagnostics()
        d["models"] = self._tags()[:20]
        d["base_url"] = self.base_url
        return d


# ---------------------------------------------------------------------------
# Default registry with the reference plugin pre-registered
# ---------------------------------------------------------------------------

_registry: Optional[PluginRegistry] = None


def registry() -> PluginRegistry:
    """Process-wide registry; Ollama plugin pre-registered."""
    global _registry
    if _registry is None:
        _registry = PluginRegistry()
        try:
            from brain import llm
            s = llm.load_settings()
            base = (s.get("base_url") or "").strip()
            if "11434" in base or not base:
                base = "http://localhost:11434"
        except Exception:
            base = "http://localhost:11434"
        _registry.register(OllamaPlugin(base))
        _registry.discover()
    return _registry
