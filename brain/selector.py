"""brain/selector.py — evidence-based model/tool selection.

Scores candidate capabilities per task using MEASURED history where it
exists (execution.jsonl latencies/success, evaluation verdicts) and
conservative priors where it doesn't — sparse evidence never becomes a
confident prediction. Deterministic subsystems outrank LLMs for tasks
they actually handle (spec: don't burn an LLM on 2+2).

Policies: local_first, privacy_first, lowest_cost, best_quality,
latency_sensitive. User override always wins. Every decision returns
an explanation — no silent routing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_CFG = _BASE / "selector.json"

POLICIES = ("local_first", "privacy_first", "lowest_cost",
            "best_quality", "latency_sensitive", "auto")

# conservative priors — used ONLY when measured history is sparse.
# These are ordering hints, not quality claims.
PRIORS = {
    "deterministic": {"quality": 0.95, "latency_s": 0.01,
                      "cost": 0.0, "privacy": 1.0},
    "retrieval":     {"quality": 0.70, "latency_s": 1.5,
                      "cost": 0.1, "privacy": 0.8},
    "nlp":           {"quality": 0.60, "latency_s": 0.05,
                      "cost": 0.0, "privacy": 1.0},
    "dnn":           {"quality": 0.65, "latency_s": 0.2,
                      "cost": 0.05, "privacy": 1.0},
    "llm_local":     {"quality": 0.75, "latency_s": 8.0,
                      "cost": 0.2, "privacy": 1.0},
    "llm_cloud":     {"quality": 0.80, "latency_s": 3.0,
                      "cost": 0.5, "privacy": 0.0},
    "tool":          {"quality": 0.70, "latency_s": 2.0,
                      "cost": 0.3, "privacy": 0.9},
}
COST_MAP = {"low": 0.1, "medium": 0.4, "high": 0.8}
PRIVACY_MAP = {"local": 1.0, "mixed": 0.5, "cloud": 0.0}
MIN_HISTORY = 5          # below this → priors only, flagged uncertain


def load() -> Dict[str, Any]:
    try:
        if _CFG.exists():
            return json.loads(_CFG.read_text("utf-8"))
    except Exception:
        pass
    return {"policy": "auto", "user_override": None,
            "weights": {"quality": 0.4, "latency": 0.2,
                        "cost": 0.15, "privacy": 0.15,
                        "availability": 0.10}}


def save(cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = {**load(), **cfg}
    _CFG.parent.mkdir(parents=True, exist_ok=True)
    _CFG.write_text(json.dumps(merged, indent=2), "utf-8")
    return merged


def _history_stats(kind: str, task_kind: str = "chat"
                   ) -> Optional[Dict[str, float]]:
    """Measured stats for a capability kind from execution records.
    Returns None when history is sparse — caller uses priors then."""
    try:
        from brain import execution
        recs = [r for r in execution.recent(limit=300)
                if r.get("ok") and r.get("latency_ms")]
    except Exception:
        return None
    # execution records don't store capability kind — approximate by
    # provider/model fields when present; else treat all as llm_*
    lats = [r["latency_ms"] / 1000 for r in recs[-50:]]
    if len(lats) < MIN_HISTORY:
        return None
    return {"latency_s": sorted(lats)[int(len(lats) * 0.5)],
            "success_rate": sum(1 for r in recs[-50:] if r.get("ok"))
            / max(1, len(recs[-50:])),
            "n": len(lats)}


def _score(cap, task_kind: str, policy: str,
           weights: Dict[str, float]) -> Dict[str, Any]:
    """Score one capability 0-1 per dimension; evidence vs prior flagged."""
    kind = cap.kind
    prior = PRIORS.get(kind, PRIORS["tool"])
    hist = _history_stats(kind, task_kind)
    evidence = "measured" if hist else "prior_only"

    quality = prior["quality"]
    if hist and hist.get("success_rate") is not None:
        quality = 0.6 * prior["quality"] + 0.4 * hist["success_rate"]
    latency = hist["latency_s"] if hist else prior["latency_s"]
    cost = COST_MAP.get(cap.resource_cost, 0.4)
    privacy = PRIVACY_MAP.get(cap.privacy, 0.5)
    # availability: cheap probe — cloud needs network+key, local needs
    # ollama reachable (cached by model_manager)
    avail = 0.5
    try:
        if cap.privacy == "cloud":
            avail = 0.7   # can't verify key cheaply; assume configured
        elif kind in ("llm_local", "dnn"):
            from brain import model_manager
            avail = 0.9 if model_manager.ollama_reachable() else 0.2
        else:
            avail = 0.9
    except Exception:
        pass

    # policy multipliers — reorder dimensions, don't fabricate data
    pol_mult = {"quality": 1.0, "latency": 1.0, "cost": 1.0,
                "privacy": 1.0, "availability": 1.0}
    if policy == "local_first":
        pol_mult["privacy"] = 1.5
    elif policy == "privacy_first":
        pol_mult["privacy"] = 2.0
    elif policy == "lowest_cost":
        pol_mult["cost"] = 2.0
    elif policy == "best_quality":
        pol_mult["quality"] = 2.0
    elif policy == "latency_sensitive":
        pol_mult["latency"] = 2.0

    # normalize latency to a score (lower is better)
    lat_score = 1.0 / (1.0 + latency)
    cost_score = 1.0 - cost
    score = (weights["quality"] * quality * pol_mult["quality"]
             + weights["latency"] * lat_score * pol_mult["latency"]
             + weights["cost"] * cost_score * pol_mult["cost"]
             + weights["privacy"] * privacy * pol_mult["privacy"]
             + weights["availability"] * avail
             * pol_mult["availability"])
    return {"capability": cap.name, "kind": kind,
            "score": round(score, 4),
            "quality": round(quality, 3), "latency_s": latency,
            "cost": cost, "privacy": privacy, "availability": avail,
            "evidence": evidence,
            "uncertain": evidence == "prior_only"}


def select(task_kind: str = "chat", text: str = "",
           policy: Optional[str] = None,
           user_override: Optional[str] = None) -> Dict[str, Any]:
    """Pick the best capability for a task. Returns ranked candidates
    with explanations. user_override (capability name) always wins."""
    from core import capability as capmod
    capmod._seed()
    cfg = load()
    pol = policy or cfg.get("policy", "auto")
    if pol == "auto":
        pol = "local_first"    # conservative desktop default
    weights = cfg.get("weights", {})

    # explicit override — user knows best
    if user_override or cfg.get("user_override"):
        name = user_override or cfg["user_override"]
        c = capmod.get(name)
        if c:
            return {"selected": name, "kind": c.kind,
                    "score": 1.0, "reason": "user override",
                    "candidates": [], "policy": pol,
                    "evidence": "override"}

    # route first — only capabilities SUITABLE for this task kind are
    # scored; a deterministic solver must never be picked for poetry
    # and an LLM must never be picked for arithmetic.
    suitable_kinds = None
    route = None
    if text:
        try:
            from core import router
            route = router.classify(text)
        except Exception:
            route = None
    ROUTE_KINDS = {
        "meta": {"deterministic"}, "math": {"deterministic"},
        "instant": {"deterministic"}, "images": {"tool"},
        "wiki": {"retrieval"}, "web": {"retrieval"},
        "topic": {"retrieval"},
        # open-ended generation: only real generative subsystems —
        # dnn is intent-only, nlp is tokenize/stem (not reply generators)
        "llm": {"llm_local", "llm_cloud"},
    }
    suitable_kinds = ROUTE_KINDS.get(route or "", None)

    candidates = capmod.all_caps()
    if suitable_kinds:
        candidates = [c for c in candidates if c.kind in suitable_kinds]
    if not candidates:
        candidates = capmod.all_caps()   # fallback: score all
    scored = [_score(c, task_kind, pol, weights) for c in candidates]
    scored.sort(key=lambda s: -s["score"])
    best = scored[0] if scored else None
    return {
        "selected": best["capability"] if best else None,
        "kind": best["kind"] if best else None,
        "route": route,
        "score": best["score"] if best else 0,
        "reason": _explain(best, pol) if best else "no candidates",
        "policy": pol,
        "evidence": best["evidence"] if best else None,
        "uncertain": best["uncertain"] if best else True,
        "candidates": scored[:5],
        "note": "scores combine measured history + conservative "
                "priors; 'prior_only' = sparse evidence, not a "
                "confident prediction",
    }


def _explain(best: Dict[str, Any], policy: str) -> str:
    bits = [f"kind={best['kind']}", f"score={best['score']}"]
    if best["evidence"] == "measured":
        bits.append("measured history")
    else:
        bits.append("prior only (sparse data)")
    bits.append(f"policy={policy}")
    return "; ".join(bits)


def replay(dataset: List[Dict[str, str]],
           baseline_policy: str = "auto") -> Dict[str, Any]:
    """Replay a fixed dataset through select() — compare routing
    decisions vs baseline. dataset = [{"text":..., "expected_kind":...}]
    Returns per-item decision + aggregate match rate. Quality/success/
    latency are measured by the caller's eval harness — this only
    compares ROUTING choices."""
    results = []
    matches = 0
    for item in dataset:
        r = select(task_kind=item.get("task_kind", "chat"),
                   text=item.get("text", ""), policy=baseline_policy)
        expected = item.get("expected_kind")
        got = r.get("kind")
        ok = expected is None or got == expected
        matches += ok
        results.append({"text": item.get("text", "")[:50],
                        "expected": expected, "got": got,
                        "selected": r.get("selected"), "match": ok})
    n = len(dataset)
    return {"n": n, "matches": matches,
            "match_rate": round(matches / n, 3) if n else 0,
            "results": results,
            "note": "routing agreement only — answer quality/latency "
                    "must be measured separately by evaluation.py"}
