"""Runtime-aware context & KV-cache budget manager.

Honest scope: Ollama owns the real KV cache inside its server process —
Python cannot allocate, evict, or reuse attention state directly.
This module manages what IS controllable from our side:

- Model context limits discovered from ``/api/show`` metadata
  (``model_info`` architecture fields) — best-effort, labeled.
- KV-cache memory *estimates* from attention config — always labeled
  ESTIMATE; never presented as measured.
- Per-request context budgets: effective ``num_ctx`` = min(user pref,
  model max, memory-derived cap) — clamped explicitly, never silently
  (the chosen value is recorded and surfaced).
- Memory-aware admission via governor free-RAM.
- ``keep_alive`` session lifetimes (a real Ollama /api/generate param).
- OOM detection → actionable error + event, never a crash.
- Cache-key safety: every cached artifact keys on
  (model, num_ctx, backend, runtime) — incompatible reuse impossible.
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Dict, Optional, Tuple

import paths

SETTINGS_FILE = paths.DATA_DIR / "kv_settings.json"

DEFAULTS: Dict[str, Any] = {
    "auto_clamp_ctx": True,        # clamp num_ctx to model/memory limits
    "memory_ctx_cap_mb": 0,        # 0 = auto (fraction of free RAM)
    "keep_alive": "",              # "" = runtime default (Ollama: 5m)
    "admission_policy": "clamp",   # clamp | warn | refuse
}

# architecture fields Ollama /api/show may expose (varies by model)
_ARCH_KEYS = {
    "layers": ("block_count", "n_layer", "num_hidden_layers",
               "layers"),
    "heads": ("attention.head_count", "num_attention_heads",
              "n_head", "heads"),
    "kv_heads": ("attention.head_count_kv", "num_key_value_heads",
                 "n_head_kv", "kv_heads"),
    "head_dim": ("attention.key_length", "head_dim", "d_head"),
    "max_ctx": ("context_length", "max_position_embeddings",
                "n_ctx", "max_ctx"),
}

_META_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_META_TTL = 600.0


def load() -> Dict[str, Any]:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        out = dict(DEFAULTS)
        out.update({k: v for k, v in data.items() if k in DEFAULTS})
        return out
    except Exception:
        return dict(DEFAULTS)


def save(settings: Dict[str, Any]) -> Dict[str, Any]:
    data = {k: settings.get(k, DEFAULTS[k]) for k in DEFAULTS}
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_FILE)
    return data


# ---------------------------------------------------------------------------
# Model metadata (cached; best-effort)
# ---------------------------------------------------------------------------

def _model_info(model: str) -> Dict[str, Any]:
    """Fetch /api/show model_info; cached 10min. {} on any failure."""
    import time
    now = time.time()
    ent = _META_CACHE.get(model)
    if ent and now - ent[0] < _META_TTL:
        return ent[1]
    info: Dict[str, Any] = {}
    try:
        body = json.dumps({"name": model}).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/show", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
        info = data.get("model_info") or {}
        # also capture raw parameters block (n_ctx etc.)
        params = data.get("parameters") or ""
        info["_parameters"] = params
    except Exception:
        pass
    _META_CACHE[model] = (now, info)
    return info


def _arch_int(info: Dict[str, Any], keys) -> Optional[int]:
    for k in keys:
        v = info.get(k)
        if v is None:
            # Ollama nests as "llama.attention.head_count" etc.
            for mk, mv in info.items():
                if mk.endswith("." + k) or mk == k:
                    v = mv
                    break
        try:
            if v is not None:
                return int(float(v))
        except (TypeError, ValueError):
            continue
    return None


def model_limits(model: str) -> Dict[str, Any]:
    """Discover context limit + attention dims. Missing → None, not guess."""
    info = _model_info(model)
    params = info.get("_parameters", "")
    out = {
        "max_ctx": _arch_int(info, _ARCH_KEYS["max_ctx"]),
        "layers": _arch_int(info, _ARCH_KEYS["layers"]),
        "heads": _arch_int(info, _ARCH_KEYS["heads"]),
        "kv_heads": _arch_int(info, _ARCH_KEYS["kv_heads"]),
        "head_dim": _arch_int(info, _ARCH_KEYS["head_dim"]),
        "params_ctx": None,
        "source": "api_show" if info else "unavailable",
    }
    # parameters text may carry num_ctx explicitly
    m = re.search(r"num_ctx\s+(\d+)", params or "")
    if m:
        out["params_ctx"] = int(m.group(1))
    if out["max_ctx"] is None and out["params_ctx"]:
        out["max_ctx"] = out["params_ctx"]
    return out


# ---------------------------------------------------------------------------
# KV-cache memory ESTIMATE — always labeled, never measured
# ---------------------------------------------------------------------------

def estimate_kv_bytes(model: str, seq_len: int,
                      num_seqs: int = 1,
                      dtype_bytes: int = 2) -> Optional[int]:
    """ESTIMATE of KV-cache size: 2(K+V) × layers × kv_heads × head_dim
    × seq_len × dtype × sequences.

    Returns None when architecture metadata is unavailable — callers must
    surface 'unknown', never present an estimate as measurement.
    """
    lim = model_limits(model)
    layers = lim.get("layers")
    kv_heads = lim.get("kv_heads") or lim.get("heads")
    head_dim = lim.get("head_dim")
    if not all([layers, kv_heads, head_dim, seq_len > 0]):
        return None
    return int(2 * layers * kv_heads * head_dim * seq_len
               * dtype_bytes * max(1, num_seqs))


def estimate_kv_mb(model: str, seq_len: int,
                   num_seqs: int = 1) -> Optional[float]:
    b = estimate_kv_bytes(model, seq_len, num_seqs)
    return round(b / 1e6, 1) if b is not None else None


def estimate_prompt_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Labeled ESTIMATE."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Context budget — per-request admission
# ---------------------------------------------------------------------------

def _free_mb() -> Optional[int]:
    try:
        from core import governor
        return governor.status().get("free_mb")
    except Exception:
        return None


def effective_ctx(model: str, requested: Optional[int] = None,
                  prompt_tokens: int = 0) -> Dict[str, Any]:
    """Compute the context budget for one request.

    Returns {num_ctx, clamped_from, reason, estimate_kv_mb,
             warnings[]} — the chosen value is ALWAYS explicit.
    """
    cfg = load()
    lim = model_limits(model)
    model_max = lim.get("max_ctx")
    want = int(requested or 0)
    warnings: list = []
    reason = "user_default"

    # candidate ceiling: model max if known, else requested, else 4096
    ceiling = model_max or want or 4096
    # memory-derived cap: KV estimate must fit in ~25% of free RAM
    free = _free_mb()
    mem_cap = None
    if free is not None:
        # rough: allow KV up to 25% of free RAM (weights already loaded
        # or will stream; this bounds the *cache*, not the model)
        mem_cap = int(free * 0.25 * 1e6)
    if want <= 0:
        want = ceiling

    chosen = min(want, ceiling)
    clamped_from = None
    if chosen < want:
        clamped_from = want
        reason = "model_max" if model_max and want > model_max \
            else "memory_cap"
        warnings.append(
            f"num_ctx {want} → {chosen} ({reason})")

    kv_est = estimate_kv_mb(model, chosen + prompt_tokens)
    if kv_est is not None and mem_cap:
        # if estimated KV alone exceeds the cap, shrink further once
        while kv_est and kv_est * 1e6 > mem_cap and chosen > 512:
            chosen = int(chosen * 0.75)
            kv_est = estimate_kv_mb(model, chosen + prompt_tokens)
            clamped_from = want
            reason = "memory_cap"
            warnings.append(
                f"num_ctx reduced to {chosen} — est. KV "
                f"{kv_est}MB vs {int(mem_cap/1e6)}MB budget")

    admission = cfg.get("admission_policy", "clamp")
    if admission == "refuse" and clamped_from and \
            model_max and want > model_max:
        return {"num_ctx": None, "refused": True,
                "reason": f"requested {want} exceeds model max "
                          f"{model_max}", "warnings": warnings,
                "estimate_kv_mb": kv_est}

    return {
        "num_ctx": chosen,
        "clamped_from": clamped_from,
        "reason": reason,
        "estimate_kv_mb": kv_est,
        "estimate_label": "ESTIMATE (architecture-derived, not measured)",
        "model_max_ctx": model_max,
        "free_mb": free,
        "warnings": warnings,
        "keep_alive": cfg.get("keep_alive") or None,
    }


def context_key(model: str, num_ctx: int, backend: str,
                runtime: str) -> str:
    """Safe cache key — model+ctx+backend+runtime all included so a
    config switch can NEVER reuse incompatible state."""
    return f"{model}|ctx={num_ctx}|{backend}|{runtime}"


# ---------------------------------------------------------------------------
# OOM handling
# ---------------------------------------------------------------------------

_OOM_PATTERNS = ("out of memory", "oom", "cuda out of memory",
                 "rocm out of memory", "vram", "memory allocation")


def is_oom_error(text: str) -> bool:
    t = (text or "").lower()
    return any(p in t for p in _OOM_PATTERNS)


def oom_advice(model: str, num_ctx: Optional[int]) -> str:
    """Actionable guidance — never silent quality loss."""
    bits = [f"Model '{model}' hit a memory limit."]
    if num_ctx:
        bits.append(f"Current num_ctx={num_ctx}; try lowering it "
                    f"(per-model prefs) or freeing RAM.")
    bits.append("Estimate KV headroom via brain.kvmanager."
                "estimate_kv_mb() before retrying.")
    return " ".join(bits)
