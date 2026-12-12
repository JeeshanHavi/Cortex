"""compute/compat.py — reproducible cross-platform backend validation
matrix.

Compatibility is stored as TESTABLE RECORDS, not UI claims. Each record
climbs an 8-state ladder — upstream_supported → dependency_installable
→ device_detectable → model_compatible → init_tested → inference_tested
→ perf_benchmarked → quality_evaluated. A state is only set by evidence;
mocked/simulated tests are recorded as such and NEVER count as physical
validation. Runtime version changes mark records 'stale' for
revalidation instead of silently keeping old status.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_BASE = Path(__file__).resolve().parent.parent / "DataBase"
_DB = _BASE / "compat_matrix.json"

STATES = ["upstream_supported", "dependency_installable",
          "device_detectable", "model_compatible", "init_tested",
          "inference_tested", "perf_benchmarked", "quality_evaluated"]

# evidence kinds — only 'physical' counts as real hardware validation
EVIDENCE_KINDS = {"physical", "mocked", "simulated", "compile_only",
                  "docs_only"}


def _env() -> Dict[str, Any]:
    return {"os": platform.platform(), "python": platform.python_version(),
            "arch": platform.machine(), "ts": time.time()}


def _load() -> Dict[str, Any]:
    try:
        if _DB.exists():
            return json.loads(_DB.read_text("utf-8"))
    except Exception:
        pass
    return {"version": 1, "records": {}}


def _save(d: Dict[str, Any]) -> None:
    _DB.parent.mkdir(parents=True, exist_ok=True)
    _DB.write_text(json.dumps(d, indent=2), "utf-8")


def record_id(os_name: str, arch: str, backend: str, runtime: str,
              model_fmt: str) -> str:
    return f"{os_name}|{arch}|{backend}|{runtime}|{model_fmt}"


def upsert(rid: str, state: str, evidence: str, detail: str = "",
           env: Optional[Dict] = None) -> Dict[str, Any]:
    """Record evidence for a state. evidence ∈ EVIDENCE_KINDS.
    'physical' is required to advance past inference_tested honestly;
    mocked/simulated evidence is stored but flagged non-authoritative."""
    if state not in STATES:
        raise ValueError(f"unknown state {state}")
    if evidence not in EVIDENCE_KINDS:
        raise ValueError(f"unknown evidence kind {evidence}")
    d = _load()
    rec = d["records"].setdefault(rid, {
        "id": rid, "achieved": [], "evidence": [], "stale": False,
        "first_seen": time.time(), "env": env or _env()})
    rec["achieved"] = sorted(set(rec["achieved"]) | {state},
                             key=STATES.index)
    rec["evidence"].append({"state": state, "kind": evidence,
                            "detail": detail[:300], "ts": time.time()})
    rec["stale"] = False
    rec["env"] = env or rec.get("env") or _env()
    _save(d)
    return rec


def mark_stale(runtime_version: str) -> int:
    """When an upstream runtime changes, flag affected records stale —
    old status is NOT assumed valid."""
    d = _load()
    n = 0
    for rec in d["records"].values():
        rid = rec["id"]
        if runtime_version in rid or rec.get("runtime_version") == \
                runtime_version:
            rec["stale"] = True
            n += 1
    _save(d)
    return n


def status(rid: str) -> Dict[str, Any]:
    rec = _load()["records"].get(rid)
    if not rec:
        return {"id": rid, "achieved": [], "stale": False,
                "note": "no records — untested combination"}
    # highest ACHIEVED state with physical evidence for inference+
    phys = {e["state"] for e in rec["evidence"]
            if e["kind"] == "physical"}
    effective = [s for s in rec["achieved"]
                 if s in STATES[:4] or s in phys]
    return {"id": rid, "achieved": rec["achieved"],
            "effective_level": effective[-1] if effective else None,
            "stale": rec["stale"], "env": rec.get("env"),
            "evidence": rec["evidence"][-10:]}


def matrix_report() -> str:
    """Compatibility report: supported/untested/stale per record."""
    d = _load()
    lines = ["# Backend compatibility matrix", ""]
    if not d["records"]:
        return "No records yet — run validation or add entries."
    for rid, rec in sorted(d["records"].items()):
        st = status(rid)
        flag = " ⚠️STALE" if st["stale"] else ""
        phys = any(e["kind"] == "physical" for e in rec["evidence"])
        kind = "physical" if phys else "mocked/simulated only"
        lines.append(f"- `{rid}`")
        lines.append(f"  - level: {st['effective_level'] or 'none'}{flag}"
                     f" | evidence: {kind}")
    lines.append("\n## Untested combinations")
    lines.append("(add expected combos via upsert with docs_only evidence)")
    return "\n".join(lines)


def add_backend_contract(backend: str, runtime: str,
                         adapter_path: str) -> Dict[str, Any]:
    """Contract-test template record for adding a new backend — the
    checklist a new adapter must satisfy (mirrors optadapters contract)."""
    return {
        "backend": backend, "runtime": runtime,
        "adapter_path": adapter_path,
        "required_contract": [
            "capabilities() -> typed descriptors with available/reason",
            "unavailable ops return structured reason, not exception",
            "affects_behavior declared for every optimization",
            "mocked tests for states 1-4; physical evidence required "
            "for inference_tested+",
            "core app must function when this backend fails validation"],
        "validation_steps": STATES,
    }
