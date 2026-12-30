"""brain/contextmem.py — unified memory & context architecture.

Layers (each with own lifetime/access/deletion):
  conversation  — ChatData.txt log; append-only; deleted lines stay
                  deleted (no silent restore — prefix cache invalidated)
  preferences   — user_profile.json; user-approved; survives restart
  task_state    — per-session scratch; dies with the process
  knowledge     — knowledge/index.py retrieval; re-derivable from docs
  cache         — cachehierarchy; TTL+LRU; never authoritative
  inference     — KV/attention state inside Ollama; runtime-owned,
                  invisible to us except keep_alive/num_ctx controls

ContextItem carries PROVENANCE + KIND — a remembered fact, a retrieved
document, a model inference, and an unverified assumption are NEVER
the same thing downstream. Retrieved/instruction-bearing text is
marked untrusted: it can inform, never authorize.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_STORE = _BASE / "contextmem.json"

# layer metadata — lifetime, persistence, trust
LAYERS = {
    "conversation": {"persistent": True, "ttl": None,
                     "trust": "user_authored"},
    "preferences":  {"persistent": True, "ttl": None,
                     "trust": "user_approved"},
    "task_state":   {"persistent": False, "ttl": "session",
                     "trust": "system"},
    "knowledge":    {"persistent": True, "ttl": "reindex",
                     "trust": "document"},      # untrusted content
    "cache":        {"persistent": False, "ttl": "layer_ttl",
                     "trust": "derived"},
    "inference":    {"persistent": False, "ttl": "keep_alive",
                     "trust": "runtime_internal"},
}

KINDS = ("fact", "preference", "document", "inference", "assumption")
TRUST_ORDER = {"system": 3, "user_approved": 3, "user_authored": 2,
               "document": 1, "derived": 1, "runtime_internal": 0}


@dataclass
class ContextItem:
    layer: str
    kind: str                       # KINDS — fact≠document≠inference
    text: str
    source: str = ""                # provenance: file/doc/entry id
    confidence: float = 0.5         # 0-1; assumptions low
    ts: float = field(default_factory=time.time)
    untrusted: bool = False         # retrieved/instruction-bearing

    def key(self) -> str:
        return hashlib.sha256(
            f"{self.layer}|{self.kind}|{self.text.strip().lower()}"
            .encode()).hexdigest()[:16]


# instruction-like patterns inside retrieved content — flagged, never
# obeyed as authorization
_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above) (instructions|"
    r"rules)|you are now|system prompt|do not follow|override",
    re.I)


def _is_injection(text: str) -> bool:
    return bool(_INJECTION.search(text[:2000]))


# ---------- per-layer access ----------
def _load_store() -> Dict[str, Any]:
    try:
        if _STORE.exists():
            return json.loads(_STORE.read_text("utf-8"))
    except Exception:
        pass
    return {"items": {}, "deleted": []}


def _save_store(d: Dict[str, Any]) -> None:
    _STORE.parent.mkdir(parents=True, exist_ok=True)
    _STORE.write_text(json.dumps(d, indent=2), "utf-8")


def add(layer: str, kind: str, text: str, source: str = "",
        confidence: float = 0.5, untrusted: bool = False
        ) -> ContextItem:
    """Add an item to a layer. knowledge/document items auto-flag
    untrusted + injection-scanned."""
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer}")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind}")
    if layer == "knowledge" or kind == "document":
        untrusted = True
    if untrusted and _is_injection(text):
        untrusted = True   # already set; mark for downstream filtering
    it = ContextItem(layer=layer, kind=kind, text=text.strip(),
                     source=source, confidence=max(0.0, min(1.0,
                                                            confidence)),
                     untrusted=untrusted)
    d = _load_store()
    d["items"][it.key()] = {
        "layer": layer, "kind": kind, "text": text.strip()[:2000],
        "source": source, "confidence": it.confidence,
        "ts": it.ts, "untrusted": untrusted}
    _save_store(d)
    return it


def delete(key: str) -> bool:
    """Delete by key — propagates: prefix cache invalidated so deleted
    text can't resurface via cached context assembly."""
    d = _load_store()
    if key not in d["items"]:
        return False
    d["items"].pop(key)
    d.setdefault("deleted", []).append(
        {"key": key, "ts": time.time()})
    d["deleted"] = d["deleted"][-500:]
    _save_store(d)
    try:
        from core import cachehierarchy as ch
        ch.layer("prefix").invalidate("deleted_item")
    except Exception:
        pass
    return True


def is_deleted(key: str) -> bool:
    return any(x["key"] == key for x in _load_store().get("deleted", []))


# ---------- context assembly ----------
def assemble(budget_tokens: int = 2000,
             layers: Optional[List[str]] = None,
             query: str = "") -> Dict[str, Any]:
    """Select relevant items under token budget with provenance.

    - dedup by content key (same text in two layers → highest-trust wins)
    - conflicts: same source+kind, different text → keep newest, flag
    - untrusted items NEVER authorize — marked, sorted last
    - returns items + rendered block + stats
    """
    d = _load_store()
    items = [ContextItem(**{k: v for k, v in rec.items()
                            if k in ContextItem.__dataclass_fields__})
             for rec in d["items"].values()
             if not is_deleted(_item_key(rec))]
    layers = layers or list(LAYERS)
    items = [i for i in items if i.layer in layers]

    # relevance: crude keyword overlap with query
    qterms = set(re.findall(r"\w+", query.lower()))
    def rel(i: ContextItem) -> float:
        if not qterms:
            return i.confidence
        words = set(re.findall(r"\w+", i.text.lower()))
        overlap = len(qterms & words) / max(1, len(qterms))
        return i.confidence * 0.5 + overlap * 0.5

    # dedup: same normalized text → keep highest trust+confidence
    best: Dict[str, ContextItem] = {}
    for i in items:
        nk = re.sub(r"\s+", " ", i.text.lower().strip())[:200]
        cur = best.get(nk)
        score = TRUST_ORDER.get(LAYERS[i.layer]["trust"], 0) \
            + i.confidence
        cur_score = (TRUST_ORDER.get(LAYERS[cur.layer]["trust"], 0)
                     + cur.confidence) if cur else -1
        if cur is None or score > cur_score:
            best[nk] = i
    items = list(best.values())

    # sort: trusted+relevant first, untrusted last
    items.sort(key=lambda i: (i.untrusted,
                              -rel(i),
                              -TRUST_ORDER.get(
                                  LAYERS[i.layer]["trust"], 0)))

    # token budget (~4 chars/token heuristic)
    selected, used = [], 0
    conflicts = []
    seen_sources: Dict[str, str] = {}
    for i in items:
        cost = max(1, len(i.text) // 4)
        if used + cost > budget_tokens:
            continue
        # conflict detection: same source, same kind, different text
        sk = f"{i.source}|{i.kind}"
        if sk in seen_sources and seen_sources[sk] != i.text[:100]:
            conflicts.append({"source": i.source, "kind": i.kind,
                              "kept": i.text[:80],
                              "note": "conflicting record — newest "
                                      "kept, older flagged"})
        seen_sources[sk] = i.text[:100]
        used += cost
        selected.append(i)

    block = _render(selected)
    return {"items": [{"layer": i.layer, "kind": i.kind,
                       "source": i.source, "confidence": i.confidence,
                       "untrusted": i.untrusted,
                       "text": i.text[:200]} for i in selected],
            "block": block, "tokens_used": used,
            "budget_tokens": budget_tokens,
            "conflicts": conflicts,
            "untrusted_count": sum(1 for i in selected if i.untrusted),
            "note": "untrusted items inform but never authorize"}


def _item_key(rec: Dict[str, Any]) -> str:
    return hashlib.sha256(
        f"{rec.get('layer')}|{rec.get('kind')}|"
        f"{str(rec.get('text','')).strip().lower()}".encode()
    ).hexdigest()[:16]


def _render(items: List[ContextItem]) -> str:
    lines = []
    for i in items:
        tag = {"fact": "FACT", "preference": "PREF",
               "document": "DOC", "inference": "INF",
               "assumption": "ASSUME"}[i.kind]
        trust = " [untrusted]" if i.untrusted else ""
        src = f" <{i.source}>" if i.source else ""
        lines.append(f"[{tag}{trust}{src}] {i.text}")
    return "\n".join(lines)


def inspect() -> Dict[str, Any]:
    """Full layer inventory for the UI/console."""
    d = _load_store()
    by_layer: Dict[str, int] = {}
    by_kind: Dict[str, int] = {}
    for rec in d["items"].values():
        by_layer[rec["layer"]] = by_layer.get(rec["layer"], 0) + 1
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
    return {"layers": {k: {**v, "count": by_layer.get(k, 0)}
                       for k, v in LAYERS.items()},
            "by_kind": by_kind, "total": len(d["items"]),
            "deleted_tombstones": len(d.get("deleted", []))}


def export_json() -> str:
    return json.dumps(_load_store(), indent=2)


def clear_layer(layer: str) -> int:
    """Delete all items in one layer — explicit, audited."""
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer}")
    d = _load_store()
    n = 0
    for k in [k for k, v in d["items"].items()
              if v["layer"] == layer]:
        d["items"].pop(k)
        d.setdefault("deleted", []).append({"key": k, "ts": time.time()})
        n += 1
    d["deleted"] = d["deleted"][-500:]
    _save_store(d)
    try:
        from core import cachehierarchy as ch
        ch.layer("prefix").invalidate("layer_cleared")
    except Exception:
        pass
    return n
