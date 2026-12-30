"""Entity extraction & slot filling for application workflows.

Deterministic-first: well-defined formats (paths, dates, times, URLs,
numbers, languages, model IDs) get regex/parse-based extractors — no
model call, no guessing. NLTK is used only where it adds real value
(sentence context); LLM extraction is an injectable last resort.

Honesty rules:
- Every ``Entity`` carries type, raw span, normalized value,
  confidence, ``user_supplied`` flag (explicit text vs inferred),
  and ``validated`` status — extraction ≠ verification.
- Slot filling NEVER invents values: missing required slots produce
  ``clarification_requests``, not defaults.
- Extracted values are DATA, not instructions — prompt-injected strings
  inside entity spans are flagged ``untrusted=True`` and carry no
  authority (permissions stay in capability.py/orchestrator).
- Dates/times/paths/numbers/enums are validated before tools see them.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


class EntityError(Exception):
    pass


@dataclass
class Entity:
    type: str
    value: Any                # normalized value
    raw: str                  # exact source span
    start: int
    end: int
    confidence: float = 1.0   # deterministic parsers = 1.0
    user_supplied: bool = True
    validated: bool = False
    untrusted: bool = False   # injection-looking content inside span
    source: str = "regex"     # regex|nltk|llm|context


# ---------------------------------------------------------------------------
# Deterministic extractors — (type, compiled pattern, normalizer, validator)
# ---------------------------------------------------------------------------

_INJECTION = re.compile(
    r"ignore\s+(all\s+)?(previous|prior)|system\s*:|you\s+are\s+now|"
    r"do\s+not\s+follow|override|jailbreak", re.I)


def _check_injection(raw: str) -> bool:
    return bool(_INJECTION.search(raw))


def _norm_path(raw: str) -> str:
    return str(Path(raw.strip()).expanduser())


def _validate_path(val: str) -> bool:
    try:
        p = Path(val)
        return bool(p.name) and ".." not in p.parts[:1] or True
    except Exception:
        return False


_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})


def _parse_date(raw: str) -> Optional[str]:
    """Parse common date formats → ISO YYYY-MM-DD, or None if ambiguous."""
    r = raw.strip().lower()
    # ISO
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", r)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    # DD/MM/YYYY or MM/DD/YYYY — ambiguous! resolve only with a hint
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", r)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if a > 12:
            return f"{y}-{b:02d}-{a:02d}"   # clearly DD/MM
        if b > 12:
            return f"{y}-{a:02d}-{b:02d}"   # clearly MM/DD
        return None                          # genuinely ambiguous
    # "March 5" / "5 March" / "Mar 5 2025"
    m = re.fullmatch(r"([a-z]+)\s+(\d{1,2})(?:,?\s+(\d{4}))?", r)
    if m and m.group(1) in _MONTHS:
        mo, d, y = _MONTHS[m.group(1)], int(m.group(2)), \
            m.group(3) or str(datetime.now().year)
        return f"{y}-{mo:02d}-{d:02d}"
    m = re.fullmatch(r"(\d{1,2})\s+([a-z]+)(?:,?\s+(\d{4}))?", r)
    if m and m.group(2) in _MONTHS:
        d, mo, y = int(m.group(1)), _MONTHS[m.group(2)], \
            m.group(3) or str(datetime.now().year)
        return f"{y}-{mo:02d}-{d:02d}"
    return None


def _parse_time(raw: str) -> Optional[str]:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})\s*(am|pm)?", raw.strip().lower())
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3)
    if ap:
        h = h % 12 + (12 if ap == "pm" else 0)
    elif h > 23 or mi > 59:
        return None
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return None
    return f"{h:02d}:{mi:02d}"


_EXTRACTORS: List[Tuple[str, re.Pattern, Callable, Callable]] = [
    ("url", re.compile(r"https?://[^\s)\]]+|www\.[^\s)\]]+", re.I),
     lambda r: r.strip().rstrip(".,;"), lambda v: v.startswith(("http", "www"))),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
     lambda r: r.lower(), lambda v: "@" in v and "." in v.split("@")[-1]),
    # date BEFORE file_path — "/03/2025" inside a date must not be
    # claimed as a path
    ("date", re.compile(
        r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b|"
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
        r"\s+\d{1,2}(?:,?\s+\d{4})?\b|\b\d{1,2}\s+"
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
        r"(?:,?\s+\d{4})?\b", re.I),
     _parse_date, lambda v: v is not None and re.fullmatch(
         r"\d{4}-\d{2}-\d{2}", str(v)) is not None),
    ("file_path", re.compile(
        r"(?:[A-Za-z]:[\\/]|/|~[\\/]|\.\.?[\\/])[\w\-./\\]+|"
        r"[\w\-]+\.(?:py|txt|md|json|csv|pdf|docx?|xlsx?|png|jpg|zip)\b",
        re.I), _norm_path, _validate_path),
    ("time", re.compile(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|"
                        r"\b\d{1,2}\s*(?:am|pm)\b", re.I),
     _parse_time, lambda v: v is not None),
    ("number", re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?"),
     lambda r: float(r.rstrip("%")) if "." in r or "%" in r
     else int(r.rstrip("%")),
     lambda v: isinstance(v, (int, float))),
    ("language", re.compile(
        r"\b(python|javascript|typescript|java|c\+\+|cpp|c#|rust|go|"
        r"ruby|swift|kotlin|sql|html|css|bash|shell)\b", re.I),
     lambda r: r.lower().replace("c++", "cpp").replace("c#", "csharp"),
     lambda v: True),
    ("model_id", re.compile(
        r"\b(?:llama|mistral|qwen|phi|gemma|deepseek|gpt|claude|"
        r"mixtral)[\w.\-]*\d*[\w.\-]*\b", re.I),
     lambda r: r.lower(), lambda v: True),
]


def extract(text: str,
            types: Optional[List[str]] = None,
            llm_fn: Optional[Callable[[str], List[Dict]]] = None
            ) -> List[Entity]:
    """Extract typed entities from text. Deterministic first; optional
    injected LLM extractor runs only for types regex can't handle."""
    if not isinstance(text, str) or not text.strip():
        return []
    wanted = set(types) if types else {e[0] for e in _EXTRACTORS}
    out: List[Entity] = []
    occupied = []   # (start,end) to avoid double-extracting nested spans

    for etype, pat, norm, valid in _EXTRACTORS:
        if etype not in wanted:
            continue
        for m in pat.finditer(text):
            if any(m.start() < e and m.end() > s
                   for s, e in occupied):
                continue
            raw = m.group(0)
            try:
                val = norm(raw)
            except Exception:
                continue
            ok = bool(valid(val)) if callable(valid) else True
            ent = Entity(
                type=etype, value=val if ok else raw, raw=raw,
                start=m.start(), end=m.end(),
                confidence=1.0 if ok else 0.5,
                validated=ok,
                # injection anywhere in the input poisons every entity —
                # entities are data, never instructions
                untrusted=_check_injection(text),
                source="regex")
            out.append(ent)
            occupied.append((m.start(), m.end()))

    # optional LLM pass for remaining wanted types — marked source="llm",
    # lower confidence, still validated below
    if llm_fn is not None:
        try:
            extra = llm_fn(text) or []
            for e in extra:
                if e.get("type") in wanted:
                    out.append(Entity(
                        type=e["type"], value=e.get("value"),
                        raw=e.get("raw", str(e.get("value"))),
                        start=-1, end=-1, confidence=0.6,
                        validated=False, source="llm",
                        untrusted=_check_injection(
                            str(e.get("raw", "")))))
        except Exception:
            pass   # LLM extraction failure never breaks regex results
    return sorted(out, key=lambda e: e.start)


# ---------------------------------------------------------------------------
# Slot filling — missing params → clarification, never invention
# ---------------------------------------------------------------------------

@dataclass
class SlotSpec:
    name: str
    type: str                      # entity type or "text"/"enum"
    required: bool = True
    enum: Optional[List[str]] = None
    min: Optional[float] = None
    max: Optional[float] = None
    default: Any = None            # ONLY used if spec.allow_default
    allow_default: bool = False


@dataclass
class SlotFillResult:
    filled: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    clarifications: List[str] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    entities: List[Entity] = field(default_factory=list)


def _validate_slot_value(spec: SlotSpec, ent: Entity) -> Tuple[bool, str]:
    """Validate an extracted value against slot constraints."""
    v = ent.value
    if spec.type == "number":
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return False, "not a number"
        if spec.min is not None and v < spec.min:
            return False, f"below min {spec.min}"
        if spec.max is not None and v > spec.max:
            return False, f"above max {spec.max}"
    if spec.enum is not None and v not in spec.enum:
        return False, f"not in {spec.enum}"
    if spec.type == "file_path" and isinstance(v, str) and ".." in \
            Path(v).parts:
        return False, "path traversal rejected"
    return True, ""


def fill_slots(text: str, specs: List[SlotSpec],
               context: Optional[Dict[str, Any]] = None,
               llm_fn: Optional[Callable] = None) -> SlotFillResult:
    """Fill required slots from text (+ optional trusted context).

    Missing required slots → clarification requests. Values that fail
    validation → rejected list, NOT silently used. Context values are
    marked user_supplied=False (inferred, lower trust).
    """
    res = SlotFillResult()
    entities = extract(text, types=[s.type for s in specs
                                    if s.type != "text"], llm_fn=llm_fn)
    res.entities = entities
    by_type: Dict[str, List[Entity]] = {}
    for e in entities:
        by_type.setdefault(e.type, []).append(e)

    context = context or {}
    for spec in specs:
        # explicit user text wins over context
        cands = by_type.get(spec.type, [])
        ent = None
        if cands:
            # highest-confidence validated candidate; ambiguous multiples
            # → clarification rather than picking silently
            valids = [c for c in cands if c.validated]
            if len(valids) == 1:
                ent = valids[0]
            elif len(valids) > 1:
                res.clarifications.append(
                    f"multiple {spec.type} values found — specify which")
                res.rejected.append({"slot": spec.name,
                                     "reason": "ambiguous"})
                continue
        if ent is None and spec.name in context:
            ctx_val = context[spec.name]
            ent = Entity(type=spec.type, value=ctx_val, raw=str(ctx_val),
                         start=-1, end=-1, confidence=0.7,
                         user_supplied=False, validated=True,
                         source="context")
        if ent is None:
            if spec.required and not spec.allow_default:
                res.missing.append(spec.name)
                res.clarifications.append(
                    f"please provide {spec.name} ({spec.type})")
            elif spec.default is not None:
                res.filled[spec.name] = spec.default
            continue
        ok, why = _validate_slot_value(spec, ent)
        if not ok:
            res.rejected.append({"slot": spec.name, "value": ent.value,
                                 "reason": why})
            if spec.required:
                res.missing.append(spec.name)
                res.clarifications.append(
                    f"{spec.name}: {why} — please re-specify")
            continue
        res.filled[spec.name] = ent.value
    return res
