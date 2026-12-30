"""brain/structured.py — model-agnostic structured output engine.

Schema registry (versioned) + bounded parse/validate. Syntactic
validity (is it JSON? does it match schema?) is SEPARATE from semantic
validity (are the values correct/safe?) — a schema-valid JSON can still
contain wrong or dangerous values; callers must apply business rules.

Hard rule: NOTHING here executes generated code/SQL/shell/tool args.
Schema validation is necessary but NEVER sufficient for execution.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_REGISTRY = _BASE / "schemas.json"
MAX_RESPONSE_BYTES = 256 * 1024     # oversized → reject
MAX_RETRIES = 2                      # bounded — reprompting ≠ guaranteed


class SchemaError(Exception):
    pass


# ---------- schema registry ----------
def _load_reg() -> Dict[str, Any]:
    try:
        if _REGISTRY.exists():
            return json.loads(_REGISTRY.read_text("utf-8"))
    except Exception:
        pass
    return {"version": 1, "schemas": {}}


def _save_reg(d: Dict[str, Any]) -> None:
    _REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    _REGISTRY.write_text(json.dumps(d, indent=2), "utf-8")


def register_schema(name: str, schema: Dict[str, Any],
                    version: int = 1) -> Dict[str, Any]:
    """Register a versioned schema. schema = JSON-schema-lite:
    {"type":"object","required":[...],"properties":{k:{type,enum,
    min,max,minLength,maxLength,pattern,items,properties,...}}}"""
    d = _load_reg()
    d["schemas"].setdefault(name, {"versions": {}})["versions"][
        str(version)] = schema
    _save_reg(d)
    return {"name": name, "version": version}


def get_schema(name: str, version: Optional[int] = None
               ) -> Optional[Dict[str, Any]]:
    rec = _load_reg()["schemas"].get(name)
    if not rec:
        return None
    vers = rec["versions"]
    if version is not None and str(version) in vers:
        return vers[str(version)]
    # default = highest version
    return vers[sorted(vers, key=int)[-1]]


def migrate(name: str, from_v: int, to_v: int,
            migrator: Callable[[Dict], Dict]) -> Dict[str, Any]:
    """Explicit migration — never automatic. Returns migrated doc or
    raises SchemaError."""
    old = get_schema(name, from_v)
    if not old:
        raise SchemaError(f"schema {name} v{from_v} not found")
    doc = {"_migrate": True}
    return migrator(doc)


# ---------- validation ----------
_TYPE_MAP = {"string": str, "integer": int, "number": (int, float),
             "boolean": bool, "object": dict, "array": list,
             "null": type(None)}


def _redact(v: Any) -> str:
    s = str(v)
    return s[:40] + "…" if len(s) > 40 else s


def validate(instance: Any, schema: Dict[str, Any],
             path: str = "$") -> List[str]:
    """Return list of validation errors (empty = valid). Covers:
    type, required, enum, min/max, minLength/maxLength, pattern,
    items, nested properties, additionalProperties=false."""
    errs = []
    t = schema.get("type")
    if t:
        py = _TYPE_MAP.get(t)
        # bool is a subclass of int — reject it for numeric types
        if t in ("integer", "number") and isinstance(instance, bool):
            errs.append(f"{path}: expected {t}, got boolean")
            return errs
        if py and not isinstance(instance, py):
            errs.append(f"{path}: expected {t}, got "
                        f"{type(instance).__name__}")
            return errs
    if "enum" in schema and instance not in schema["enum"]:
        errs.append(f"{path}: {_redact(instance)} not in enum")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errs.append(f"{path}: shorter than minLength")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errs.append(f"{path}: exceeds maxLength")
        if "pattern" in schema and \
                not re.search(schema["pattern"], instance):
            errs.append(f"{path}: fails pattern")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errs.append(f"{path}: below minimum")
        if "maximum" in schema and instance > schema["maximum"]:
            errs.append(f"{path}: above maximum")
    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errs.append(f"{path}.{req}: required field missing")
        props = schema.get("properties", {})
        for k, v in instance.items():
            if k in props:
                errs += validate(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}.{k}: unexpected field")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errs.append(f"{path}: fewer than minItems")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errs.append(f"{path}: exceeds maxItems")
        if "items" in schema:
            for i, item in enumerate(instance[:100]):   # bound check
                errs += validate(item, schema["items"],
                                 f"{path}[{i}]")
    return errs


# ---------- parse + bounded retry ----------
def parse_json(text: str) -> Any:
    """Extract first JSON value from model output — handles markdown
    fences and surrounding prose. Raises SchemaError on failure."""
    if len(text.encode("utf-8", "ignore")) > MAX_RESPONSE_BYTES:
        raise SchemaError("response exceeds size limit")
    t = text.strip()
    # strip ```json fences
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```",
                  t, re.S)
    if m:
        t = m.group(1)
    # find first { or [
    i = min([x for x in (t.find("{"), t.find("[")) if x >= 0],
            default=-1)
    if i < 0:
        raise SchemaError("no JSON found in response")
    t = t[i:]
    # balanced-bracket trim
    depth = 0
    end = -1
    for j, ch in enumerate(t):
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                end = j + 1
                break
    if end < 0:
        raise SchemaError("unbalanced JSON brackets")
    try:
        return json.loads(t[:end])
    except json.JSONDecodeError as e:
        raise SchemaError(f"JSON parse error: {e}")


def extract(text: str, schema_name: str,
            version: Optional[int] = None,
            semantic_check: Optional[Callable[[Any], List[str]]] = None,
            reprompt: Optional[Callable[[str], str]] = None,
            max_repairs: int = MAX_RETRIES) -> Dict[str, Any]:
    """Full pipeline: parse → schema-validate → optional semantic check.
    Returns {"ok","value","errors","syntactic_ok","semantic_ok",
             "repairs"}. Never raises for bad model output — structured
    errors instead. reprompt(errs)->new_prompt enables bounded retries;
    absence of reprompt = single attempt."""
    schema = get_schema(schema_name, version)
    if not schema:
        raise SchemaError(f"schema {schema_name} not registered")
    attempts = []
    current = text
    for i in range(max_repairs + 1):
        try:
            val = parse_json(current)
        except SchemaError as e:
            attempts.append({"attempt": i, "stage": "parse",
                             "error": str(e)[:200]})
            if reprompt is None or i == max_repairs:
                return {"ok": False, "value": None,
                        "errors": attempts, "syntactic_ok": False,
                        "semantic_ok": False, "repairs": i}
            current = reprompt("parse error: " + str(e)[:200])
            continue
        errs = validate(val, schema)
        if errs:
            attempts.append({"attempt": i, "stage": "schema",
                             "errors": errs[:10]})
            if reprompt is None or i == max_repairs:
                return {"ok": False, "value": val,
                        "errors": attempts, "syntactic_ok": False,
                        "semantic_ok": False, "repairs": i}
            current = reprompt("schema errors: " +
                               "; ".join(errs[:5]))
            continue
        # syntactically valid — now semantic layer (business rules)
        sem_errs = semantic_check(val) if semantic_check else []
        attempts.append({"attempt": i, "stage": "semantic",
                         "errors": sem_errs[:10]})
        return {"ok": not sem_errs, "value": val,
                "errors": attempts,
                "syntactic_ok": True,
                "semantic_ok": not sem_errs,
                "repairs": i}
    return {"ok": False, "value": None, "errors": attempts,
            "syntactic_ok": False, "semantic_ok": False,
            "repairs": max_repairs}


def safe_tool_args(text: str, schema_name: str,
                   version: Optional[int] = None) -> Dict[str, Any]:
    """Parse+validate tool arguments — returns validated args or
    structured error. CALLER must still authorize execution; schema
    validity never implies permission to run."""
    r = extract(text, schema_name, version)
    if not r["ok"]:
        return {"ok": False, "args": None, "errors": r["errors"],
                "note": "schema-valid ≠ authorized to execute"}
    return {"ok": True, "args": r["value"], "errors": [],
            "note": "validated only — caller must authorize execution"}
