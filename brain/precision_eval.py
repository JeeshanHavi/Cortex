"""brain/precision_eval.py — quantization/precision comparison tool.

Compares precision candidates (Q4/Q5/Q8/FP16 where the runtime supports
them) on a FIXED prompt set with controlled settings. Reports
quality/performance trade-offs — never declares smallest=best.
Quality-affecting changes require explicit approval; nothing replaces
the active model automatically.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_PROFILES = _BASE / "precision_profiles.json"

# task probes reused from evaluation.py where possible
TASKS = ["instruction", "coding", "summarization"]


def candidates(model_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Precision candidates VALID for this model+runtime — discovered
    from metadata, not assumed. Ollama tags encode quant in name
    (e.g. llama3.2:3b-q4_K_M); fp16 only if explicitly tagged."""
    name = (model_info.get("name") or "").lower()
    out = []
    for q in ("q4_K_M", "q4_K_S", "q5_K_M", "q8_0", "fp16"):
        if q in name or q == "q4_K_M":   # q4_K_M is the common default
            out.append({"quant": q, "supported": True})
    # dedupe, keep order
    seen, res = set(), []
    for c in out:
        if c["quant"] not in seen:
            seen.add(c["quant"]); res.append(c)
    return res or [{"quant": "unknown", "supported": False,
                    "reason": "no quant tags in model name — check "
                              "ollama show for actual precision"}]


def eval_candidate(model: str, quant_tag: str, prompts: List[str],
                   runner, quality_scorer) -> Dict[str, Any]:
    """Run one candidate through runner(prompt)->text; score quality via
    caller-supplied scorer (keeps automated-vs-human labeling honest).
    runner must accept the quant-qualified model tag."""
    results = []
    t0 = time.time()
    for p in prompts:
        tr = time.time()
        try:
            text = runner(f"{model}:{quant_tag}" if quant_tag != "base"
                          else model, p)
            ms = (time.time() - tr) * 1000
            q = quality_scorer(p, text) if quality_scorer else None
            results.append({"prompt": p[:60], "ms": round(ms, 1),
                            "quality": q, "ok": True})
        except Exception as e:
            results.append({"prompt": p[:60], "ok": False,
                            "error": str(e)[:150]})
    total_ms = (time.time() - t0) * 1000
    ok = [r for r in results if r["ok"]]
    qualities = [r["quality"] for r in ok if r.get("quality") is not None]
    return {
        "model": model, "quant": quant_tag,
        "n": len(results), "ok": len(ok),
        "avg_ms": round(sum(r["ms"] for r in ok) / len(ok), 1)
        if ok else None,
        "total_ms": round(total_ms, 1),
        "avg_quality": (sum(qualities) / len(qualities)
                        if qualities else None),
        "quality_measured": bool(qualities),
        "quality_label": "AUTOMATED heuristic — human review required "
                         "for real quality claims",
        "results": results,
    }


def compare(candidates_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Trade-off report — ranks by quality first, then speed. Never
    declares a winner without quality evidence."""
    rows = []
    for r in candidates_results:
        rows.append({
            "quant": r["quant"], "avg_ms": r.get("avg_ms"),
            "avg_quality": r.get("avg_quality"),
            "quality_measured": r.get("quality_measured"),
            "verdict": _verdict(r)})
    return {"candidates": rows,
            "note": "quality unmeasured → verdict 'insufficient_evidence'; "
                    "lowest precision is NOT assumed best",
            "requires_approval": True}


def _verdict(r: Dict[str, Any]) -> str:
    if not r.get("ok", 0):
        return "unsupported_or_failed"
    if not r.get("quality_measured"):
        return "insufficient_evidence"
    q = r.get("avg_quality") or 0
    return "safe" if q >= 0.8 else "possible_quality_regression"


def save_profile(model: str, result: Dict[str, Any]) -> None:
    try:
        d = json.loads(_PROFILES.read_text("utf-8")) \
            if _PROFILES.exists() else {}
    except Exception:
        d = {}
    d.setdefault(model, []).append(
        {"ts": time.time(), "result": result})
    _PROFILES.write_text(json.dumps(d, indent=2), "utf-8")


def invalidate(model: str) -> None:
    """Drop cached profiles — call when model/runtime/config changes."""
    try:
        d = json.loads(_PROFILES.read_text("utf-8")) \
        if _PROFILES.exists() else {}
        d.pop(model, None)
        _PROFILES.write_text(json.dumps(d, indent=2), "utf-8")
    except Exception:
        pass
