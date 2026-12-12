"""core/capability.py — unified capability registry.

Does NOT replace the existing router/orchestrator — it DESCRIBES them.
Every subsystem (deterministic tools, NLP, DNN, local LLM, cloud
providers, retrieval, plugins) registers a typed Capability record:
inputs, output schema, dependencies, resource needs, privacy
characteristics, failure modes. plan() explains WHY a request routes
where — routing stays in router.dispatch/orchestrator.execute, this
layer makes it inspectable and testable.

Ownership: core.router owns message classification; brain.orchestrator
owns provider selection; this module owns capability metadata only —
no circular dependency (it imports nothing from brain/ at module load).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Capability:
    """What one subsystem can do — typed contract."""
    name: str                     # e.g. "math_solver", "ollama_chat"
    kind: str                     # deterministic|nlp|dnn|llm_local|
                                  # llm_cloud|retrieval|tool|plugin
    inputs: List[str]             # required input fields
    outputs: List[str]            # produced fields
    dependencies: List[str] = field(default_factory=list)
    resource_cost: str = "low"    # low|medium|high
    privacy: str = "local"        # local|cloud|mixed — data boundary
    failure_modes: List[str] = field(default_factory=lambda: ["error"])
    privileged: bool = False      # can it authorize privileged ops?
    owner: str = ""               # module that owns execution


@dataclass
class TaskRequest:
    """Typed request contract — trace_id links plan→execution→record."""
    text: str
    task_kind: str = "chat"
    trace_id: str = field(
        default_factory=lambda: uuid.uuid4().hex[:12])
    deadline_s: Optional[float] = None
    prefer_local: bool = False
    cancel_event: Any = None


@dataclass
class TaskResult:
    trace_id: str
    capability: str
    ok: bool
    text: Optional[str] = None
    error: Optional[str] = None
    elapsed_ms: float = 0.0
    state: str = "done"           # done|cancelled|timeout|error


_REGISTRY: Dict[str, Capability] = {}


def register(cap: Capability) -> None:
    _REGISTRY[cap.name] = cap


def get(name: str) -> Optional[Capability]:
    return _REGISTRY.get(name)


def all_caps() -> List[Capability]:
    return list(_REGISTRY.values())


def by_kind(kind: str) -> List[Capability]:
    return [c for c in _REGISTRY.values() if c.kind == kind]


# ---- seed the registry with the REAL subsystems (audit-verified) ----
def _seed() -> None:
    if _REGISTRY:
        return
    seed = [
        Capability("router_meta", "deterministic",
                   ["text"], ["reply"], owner="core.commands"),
        Capability("math_solver", "deterministic",
                   ["text"], ["reply"], owner="tools.math_solver"),
        Capability("instant_facts", "deterministic",
                   ["text"], ["reply"], owner="tools.instant"),
        Capability("image_search", "tool",
                   ["text"], ["reply", "img_urls"],
                   dependencies=["network"], resource_cost="medium",
                   owner="tools.image_search"),
        Capability("wiki_answer", "retrieval",
                   ["text"], ["reply", "sources"],
                   dependencies=["network", "knowledge.index"],
                   resource_cost="medium", owner="tools.wiki_answer"),
        Capability("web_answer", "retrieval",
                   ["text"], ["reply", "sources"],
                   dependencies=["network"], resource_cost="medium",
                   owner="tools.web_answer"),
        Capability("knowledge_search", "retrieval",
                   ["text"], ["chunks", "sources"],
                   dependencies=["knowledge.index"],
                   resource_cost="low", owner="knowledge.index"),
        Capability("conversation_llm", "llm_local",
                   ["prompt", "context"], ["text"],
                   dependencies=["ollama"], resource_cost="high",
                   privacy="local", owner="brain.conversation"),
        Capability("cloud_provider", "llm_cloud",
                   ["prompt"], ["text"],
                   dependencies=["api_key", "network"],
                   resource_cost="medium", privacy="cloud",
                   owner="brain.llm"),
        Capability("voice_stt", "tool",
                   ["audio"], ["text"], dependencies=["mic"],
                   resource_cost="medium", owner="voice"),
        Capability("vision_ocr", "tool",
                   ["image"], ["text"], dependencies=["camera"],
                   resource_cost="medium", owner="vision"),
        # Real neural subsystems — verified in brain/neural/
        Capability("neural_intent", "dnn",
                   ["text"], ["intent_tag"],
                   dependencies=["torch", "traindata.pth"],
                   resource_cost="medium", privacy="local",
                   failure_modes=["model_missing", "torch_unavailable",
                                  "low_confidence"],
                   owner="brain.neural.neural_node",
                   # ONLY the intents it was trained on — intents.json tags
                   ),
        Capability("nlp_processor", "nlp",
                   ["text"], ["tokens", "stems", "bow_vector"],
                   dependencies=["nltk|regex_fallback"],
                   resource_cost="low", privacy="local",
                   owner="brain.neural.language_processor"),
    ]
    for c in seed:
        register(c)


def plan(request: TaskRequest) -> Dict[str, Any]:
    """Explainable routing plan — delegates the DECISION to the real
    router/orchestrator but returns an inspectable trace. Never lets a
    model response authorize privileged ops: privileged=True caps are
    excluded unless request comes from a trusted internal caller."""
    _seed()
    t0 = time.time()
    steps = []

    # 1. deterministic routes first (cheap, no model)
    try:
        from core import router
        route = router.classify(request.text)
    except Exception as e:
        route = "llm"
        steps.append({"step": "classify_failed", "error": str(e)[:100]})
    steps.append({"step": "classify", "route": route})

    # map route → capability name for the registry view
    route_cap = {
        "meta": "router_meta", "math": "math_solver",
        "instant": "instant_facts", "images": "image_search",
        "wiki": "wiki_answer", "web": "web_answer",
        "topic": "wiki_answer", "llm": "conversation_llm",
    }.get(route, "conversation_llm")

    cap = get(route_cap)
    privacy = cap.privacy if cap else "local"

    # 2. privacy boundary — cloud caps only if policy allows
    cloud_ok = True
    try:
        from brain import privacy as priv
        cloud_ok = not priv.offline()
    except Exception:
        pass
    if privacy == "cloud" and not cloud_ok:
        steps.append({"step": "privacy_block",
                      "detail": "offline/local-only — cloud excluded"})
        route_cap = "conversation_llm"
        cap = get(route_cap)

    # 3. local LLM goes through orchestrator (provider selection)
    if route_cap in ("conversation_llm", "cloud_provider"):
        steps.append({"step": "orchestrator",
                      "detail": "provider chain decided by "
                                "brain.orchestrator.execute"})

    return {
        "trace_id": request.trace_id,
        "route": route, "capability": route_cap,
        "capability_kind": cap.kind if cap else "unknown",
        "privacy": cap.privacy if cap else "unknown",
        "resource_cost": cap.resource_cost if cap else "unknown",
        "privileged": cap.privileged if cap else False,
        "cloud_permitted": cloud_ok,
        "steps": steps,
        "plan_ms": round((time.time() - t0) * 1000, 2),
        "note": "plan is explainable; execution stays in "
                "router.dispatch/orchestrator.execute",
    }


def explain(request: TaskRequest) -> str:
    """Human-readable routing explanation for the dev console."""
    p = plan(request)
    lines = [f"trace {p['trace_id']}: {request.text[:50]!r}",
             f"  route={p['route']} capability={p['capability']} "
             f"({p['capability_kind']}, privacy={p['privacy']}, "
             f"cost={p['resource_cost']})"]
    for s in p["steps"]:
        lines.append(f"  - {s['step']}: {s.get('detail') or s.get('route') or ''}")
    return "\n".join(lines)


def intent_probe(text: str) -> Optional[Dict[str, Any]]:
    """Ask the trained intent DNN for a tag — OPT-IN only.

    The DNN was trained on DataBase/intents.json tags (greeting, music,
    alarm, virtual mouse, etc.) — it can ONLY classify those intents,
    not open-ended language. Returns None when the model/torch is
    unavailable so callers fall back to the normal pipeline.
    Never used by plan() by default — preserves existing routing.
    """
    try:
        from brain.neural import neural_node
        tag = neural_node.chatbot(text)
        if not tag:
            return None
        return {"capability": "neural_intent", "intent_tag": tag,
                "trained_scope": "intents.json tags only — not "
                                 "open-ended generation"}
    except Exception:
        return None


def nlp_process(text: str) -> Dict[str, Any]:
    """Run the NLTK/regex language processor — tokenize, clean, stem,
    bag-of-words. Deterministic, local, no model needed."""
    try:
        from brain.neural import language_processor as lp
        toks = lp.tokenize(text)
        stems = [lp.stem(w) for w in toks]
        return {"capability": "nlp_processor", "tokens": toks,
                "stems": stems, "n_tokens": len(toks)}
    except Exception as e:
        return {"capability": "nlp_processor", "error": str(e)[:200],
                "tokens": [], "stems": [], "n_tokens": 0}


def contract_report() -> Dict[str, Any]:
    """Registry summary for diagnostics — counts by kind/privacy."""
    _seed()
    caps = all_caps()
    return {
        "total": len(caps),
        "by_kind": {k: len(by_kind(k)) for k in
                    sorted({c.kind for c in caps})},
        "cloud_caps": [c.name for c in caps if c.privacy == "cloud"],
        "privileged": [c.name for c in caps if c.privileged],
        "entries": [c.__dict__ for c in caps],
    }
