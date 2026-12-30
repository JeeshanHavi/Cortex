"""brain/speculative.py — speculative-decoding capability probe.

HONEST AUDIT: Ollama 0.40.x exposes NO speculative-decoding or draft-model
API. Speculative decoding is a llama.cpp-server feature (--model-draft /
--draft-max). This module therefore does NOT implement a custom engine —
it reports capability, estimates draft-model cost, and gates any future
runtime-native path behind resource + privacy + measured-benefit checks.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


def capability(provider: str = "ollama") -> Dict[str, Any]:
    """What the installed runtime actually supports — no assumptions."""
    table = {
        "ollama": {"speculative": False, "draft_model": False,
                   "multi_token": False,
                   "note": "no draft-model API in Ollama 0.40.x; "
                           "speculation is llama.cpp-server only"},
        "llama_cpp_server": {"speculative": True, "draft_model": True,
                             "multi_token": True,
                             "note": "requires --model-draft + "
                                     "--draft-max at server start"},
        "openai_compat": {"speculative": False, "draft_model": False,
                          "multi_token": False,
                          "note": "depends on remote; no client control"},
    }
    return dict(table.get(provider, {"speculative": False,
                                     "draft_model": False,
                                     "multi_token": False,
                                     "note": "unknown runtime"}))


def estimate_draft_cost(draft_model: str,
                        target_params_b: float) -> Dict[str, Any]:
    """Extra RAM estimate for a draft model — draft is typically 0.5-2B.
    Returns estimate + recommendation; never loads anything itself."""
    # heuristic: ~0.5GB per 1B params at Q4 — LABELED ESTIMATE
    est_gb = round(max(0.3, target_params_b * 0.15), 2)
    return {"draft_model": draft_model, "est_extra_ram_gb": est_gb,
            "label": "ESTIMATE — draft must be << target; verify with "
                     "model_manager.local_models() sizes",
            "requires": ["compatible tokenizer family",
                         "runtime draft-model support",
                         f"~{est_gb}GB free RAM headroom"]}


def eligible(provider: str, free_mb: float,
             privacy_allow_local: bool = True) -> Dict[str, Any]:
    """Gate: capability + resources + policy. Never auto-activates."""
    cap = capability(provider)
    reasons = []
    if not cap["speculative"]:
        reasons.append(cap["note"])
    if not privacy_allow_local:
        reasons.append("privacy policy disallows extra local model load")
    if free_mb < 2500:
        reasons.append(f"only {free_mb:.0f}MB free — draft model needs "
                       "headroom; refusing silent load")
    return {"eligible": not reasons, "reasons": reasons,
            "capability": cap,
            "auto_disabled": True,
            "note": "opt-in only; ordinary generation remains baseline"}


def verify_benefit(eval_fn, baseline_fn, prompts: list,
                     min_speedup: float = 1.15) -> Dict[str, Any]:
    """A/B gate: speculative accepted ONLY if measured speedup AND no
    quality regression on the fixed prompt set. Caller supplies both
    runners; this enforces the acceptance rule."""
    speedups, quality_ok = [], True
    for p in prompts:
        b = baseline_fn(p)
        s = eval_fn(p)
        if b.get("tok_s") and s.get("tok_s"):
            speedups.append(s["tok_s"] / b["tok_s"])
        # quality: caller's eval_fn must return comparable outputs;
        # identical-output check is the conservative default
        if s.get("text") is not None and b.get("text") is not None \
                and s["text"] != b["text"]:
            quality_ok = False
    avg = sum(speedups) / len(speedups) if speedups else 0.0
    return {"avg_speedup": round(avg, 3), "quality_identical": quality_ok,
            "accepted": avg >= min_speedup and quality_ok,
            "note": "speed alone is insufficient — quality must match"}
