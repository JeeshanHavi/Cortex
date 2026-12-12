"""compute/optadapters.py — runtime-native optimization adapter framework.

Each runtime adapter exposes TYPED capability descriptors for the
optimizations it genuinely supports — never a universal pretense.
Operations declare prerequisites, scope, persistence, failure handling,
resource cost, and behavior-effect. Unavailable ops return structured
reasons, not exceptions. Ollama is the one real adapter here.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"


@dataclass
class Capability:
    """Typed descriptor for one optimization a runtime may support."""
    name: str
    runtime: str
    available: bool
    reason: str = ""
    prerequisites: List[str] = field(default_factory=list)
    config_scope: str = "per_request"   # per_request|session|server_start
    persists: bool = False               # artifact survives restart?
    failure_mode: str = "fallback"       # fallback|error|ignore
    resource_cost: str = "low"           # low|medium|high
    affects_behavior: bool = False       # could change model output?
    apply: Optional[Callable] = None     # fn(**cfg)->result
    measure: Optional[Callable] = None   # fn(result)->metrics

    def describe(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in
                ("name", "runtime", "available", "reason",
                 "prerequisites", "config_scope", "persists",
                 "failure_mode", "resource_cost", "affects_behavior")}


class RuntimeAdapter:
    """Base contract — subclasses implement capabilities()."""
    runtime = "abstract"

    def capabilities(self) -> List[Capability]:
        raise NotImplementedError

    def docs(self) -> List[Dict[str, Any]]:
        return [c.describe() for c in self.capabilities()]


class OllamaAdapter(RuntimeAdapter):
    """Real adapter for the installed runtime (Ollama 0.40.x).

    Supported optimizations — all native API params, no CLI parsing:
      num_ctx clamp      — per-request, via options.num_ctx (kvmanager)
      keep_alive         — session scope, controls model retention
      num_predict/seed   — per-request generation constraints
      stream             — already used for TTFT/tokens
    NOT supported (structured unavailable, not faked):
      graph compile, KV-cache config, tensor offload, batching API,
      prompt-cache control, runtime profiling hooks.
    """
    runtime = "ollama"

    def _reachable(self) -> bool:
        try:
            from brain import model_manager
            return bool(model_manager.local_models())
        except Exception:
            return False

    def capabilities(self) -> List[Capability]:
        up = self._reachable()
        caps = []

        def cap(name, ok, reason="", **kw):
            caps.append(Capability(name=name, runtime=self.runtime,
                                   available=ok and up, reason=reason,
                                   **kw))

        cap("num_ctx_clamp",
            True,
            prerequisites=["kvmanager.model_limits"],
            config_scope="per_request", persists=False,
            resource_cost="low", affects_behavior=True,
            reason="reduces context → less KV memory; CAN affect "
                   "long-context answers")
        cap("keep_alive",
            True,
            config_scope="session", persists=False,
            resource_cost="low", affects_behavior=False,
            reason="controls model unload timing — no output change")
        cap("num_predict_cap",
            True,
            config_scope="per_request", affects_behavior=True,
            reason="limits output length — user-visible change")
        cap("graph_compile", False,
            reason="Ollama has no graph-compilation API")
        cap("kv_cache_config", False,
            reason="KV cache internals are runtime-private")
        cap("tensor_offload", False,
            reason="offload decided by ollama at load; no per-request API")
        cap("client_batching", False,
            reason="parallelism is server-side OLLAMA_NUM_PARALLEL only")
        cap("prompt_cache_control", False,
            reason="prefix reuse is runtime-internal; not exposed")
        cap("runtime_profiling", False,
            reason="no profiling hooks; TTFT/tokens via stream metadata only")
        return caps

    # ---- apply helpers (native params only) ----
    def apply_num_ctx(self, options: Dict[str, Any],
                      requested: Optional[int]) -> Dict[str, Any]:
        """Clamp via kvmanager — returns updated options + warnings."""
        try:
            from brain import kvmanager
            b = kvmanager.effective_ctx(
                options.get("_model", ""), requested)
            if b.get("num_ctx"):
                options["num_ctx"] = b["num_ctx"]
            return {"options": options, "warnings": b.get("warnings", [])}
        except Exception as e:
            return {"options": options,
                    "warnings": [f"kvmanager unavailable: {e}"]}

    def apply_keep_alive(self, payload: Dict[str, Any],
                         value: Optional[str]) -> Dict[str, Any]:
        if value:
            payload["keep_alive"] = value
        return payload


_ADAPTERS: Dict[str, RuntimeAdapter] = {}


def register(adapter: RuntimeAdapter) -> None:
    _ADAPTERS[adapter.runtime] = adapter


def get(runtime: str) -> Optional[RuntimeAdapter]:
    return _ADAPTERS.get(runtime)


def discover() -> Dict[str, RuntimeAdapter]:
    if not _ADAPTERS:
        register(OllamaAdapter())
    return dict(_ADAPTERS)


def capabilities(runtime: str = "ollama") -> List[Dict[str, Any]]:
    ad = get(runtime) or discover().get(runtime)
    if not ad:
        return []
    return ad.docs()


def find(name: str, runtime: str = "ollama") -> Optional[Dict[str, Any]]:
    for c in capabilities(runtime):
        if c["name"] == name:
            return c
    return None


def docs_markdown() -> str:
    """Settings/availability doc generated FROM the registry — no
    hard-coded backend lists to drift out of sync."""
    lines = ["# Runtime optimization capabilities", ""]
    for rt, ad in discover().items():
        lines.append(f"## {rt}")
        for c in ad.docs():
            flag = "✅" if c["available"] else "❌"
            lines.append(f"- {flag} **{c['name']}** — {c['reason']}")
            lines.append(f"  - scope: {c['config_scope']} | "
                         f"persist: {c['persists']} | "
                         f"cost: {c['resource_cost']} | "
                         f"affects behavior: {c['affects_behavior']}")
        lines.append("")
    return "\n".join(lines)


def export_docs(path: Optional[Path] = None) -> Path:
    p = path or (_BASE / "opt_capabilities.md")
    p.write_text(docs_markdown(), "utf-8")
    return p
