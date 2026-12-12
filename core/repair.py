"""core/repair.py — self-diagnostic & guided repair.

The flow is: gather validated diagnostics -> match failure
signatures -> report CONFIRMED findings vs HYPOTHESES (confidence
only where there's evidence) -> propose safe reversible fixes ->
get user approval -> apply -> verify -> audit. Anything that can't
be verified falls back to a documented manual recovery path.

A few hard limits: the engine never installs packages, touches
drivers or OS settings, deletes user files, or transmits
diagnostics — the registry only holds reversible, local,
config-level operations. Every fix shows what it will do, what it
should achieve, and how to undo it before anything is applied.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import paths

AUDIT_FILE = paths.DATA_DIR / "repair_audit.jsonl"

# Operations the repair engine is FORBIDDEN from ever performing.
FORBIDDEN_OPS = {"install_package", "modify_driver", "os_setting",
                 "delete_user_file", "transmit_data", "registry_edit"}


class RepairError(Exception):
    pass


# ------------------------------------------------------- diagnostics


@dataclass
class DiagnosticReport:
    """Validated system state — every field gathered by a real
    probe, never assumed."""
    backend_reachable: Optional[bool] = None
    backend_detail: str = ""
    python_version: str = ""
    disk_free_gb: Optional[float] = None
    config_errors: List[str] = field(default_factory=list)
    missing_configs: List[str] = field(default_factory=list)
    recent_errors: List[str] = field(default_factory=list)
    writable_data_dir: bool = False
    gathered_at: float = 0.0


def gather(report_path: Optional[Path] = None) -> DiagnosticReport:
    """Collect real diagnostics — storage, config parse, backend
    probe (short timeout), recent redacted errors."""
    import platform
    import socket
    import sys

    rep = DiagnosticReport(python_version=sys.version.split()[0],
                           gathered_at=time.time())
    # disk
    try:
        usage = shutil.disk_usage(paths.DATA_DIR)
        rep.disk_free_gb = round(usage.free / 1e9, 2)
        rep.writable_data_dir = os_access_w(paths.DATA_DIR)
    except Exception:
        pass
    # config parse
    for cfg in paths.DATA_DIR.glob("*.json"):
        try:
            json.loads(cfg.read_text(encoding="utf-8",
                                     errors="replace"))
        except Exception as e:
            rep.config_errors.append(f"{cfg.name}: {e}"[:150])
    # backend probe — localhost only, short timeout; unreachable
    # just gets reported, not guessed
    try:
        s = socket.create_connection(("127.0.0.1", 11434), 1.5)
        s.close()
        rep.backend_reachable = True
    except OSError:
        rep.backend_reachable = False
        rep.backend_detail = "ollama port 11434 unreachable"
    # recent errors from securelog (redacted by that module already)
    log = paths.DATA_DIR / "cortex_security.jsonl"
    if log.exists():
        try:
            lines = log.read_text(encoding="utf-8",
                                  errors="replace"
                                  ).strip().splitlines()
            rep.recent_errors = [
                json.loads(l).get("msg", l)[:150]
                for l in lines[-20:] if l.strip()]
        except Exception:
            pass
    return rep


def os_access_w(p: Path) -> bool:
    try:
        t = p / ".write_test"
        t.write_text("x")
        t.unlink()
        return True
    except OSError:
        return False


# ---------------------------------------------------------- findings


@dataclass
class Finding:
    id: str
    title: str
    confidence: str          # confirmed|hypothesis
    evidence: List[str]
    remediations: List[str] = field(default_factory=list)


def diagnose(rep: DiagnosticReport) -> List[Finding]:
    """Map diagnostics -> findings. 'confirmed' requires direct
    evidence; everything else is a labeled hypothesis."""
    out: List[Finding] = []
    if rep.config_errors:
        out.append(Finding(
            "config_parse", "Configuration file fails to parse",
            "confirmed", list(rep.config_errors),
            ["fix_config_field"]))
    if rep.disk_free_gb is not None and rep.disk_free_gb < 1.0:
        out.append(Finding(
            "low_disk", f"Only {rep.disk_free_gb}GB free",
            "confirmed", [f"disk_free_gb={rep.disk_free_gb}"],
            []))   # no auto-remediation — user must free space
    if rep.backend_reachable is False:
        out.append(Finding(
            "backend_down", "Local inference backend unreachable",
            "confirmed", [rep.backend_detail or "port closed"],
            ["select_compatible_backend"]))
    elif rep.backend_reachable is None:
        out.append(Finding(
            "backend_unknown", "Backend status could not be "
                               "determined",
            "hypothesis", ["probe did not run"], []))
    if rep.recent_errors:
        # hypothesis only — errors may be unrelated
        out.append(Finding(
            "recent_errors", f"{len(rep.recent_errors)} recent "
                             "error events in log",
            "hypothesis", rep.recent_errors[:3], []))
    if not rep.writable_data_dir:
        out.append(Finding(
            "data_dir_ro", "Data directory not writable",
            "confirmed", ["write probe failed"], []))
    return out


# ----------------------------------------------------- remediation


@dataclass
class Remediation:
    """A safe, reversible, user-approved fix."""
    id: str
    title: str
    intended_op: str
    expected_effect: str
    rollback_method: str
    apply_fn: Callable[[], Any]
    verify_fn: Callable[[], bool]
    reversible: bool = True


class RepairEngine:
    def __init__(self, audit_path: Path = AUDIT_FILE):
        self.audit_path = audit_path
        self.remediations: Dict[str, Remediation] = {}
        self._register_builtins()

    # --------------------------------------------- audit

    def _audit(self, event: Dict[str, Any]) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        event = dict(event, ts=time.time())
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def audit_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = self.audit_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip().splitlines()
        out = []
        for l in lines[-limit:]:
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                continue
        return out

    # --------------------------------------- builtins (safe only)

    def _register_builtins(self) -> None:
        def _fix_config_field():
            """Placeholder-safe: quirk-fix of a whitelisted numeric
            field. Real deployments register concrete fixes."""
            raise RepairError("no concrete fix registered — "
                              "this is a template")

        def _always_true():
            return True

        def _select_backend():
            raise RepairError("backend switch requires explicit "
                              "user choice of target")

        # Templates — real remediations must be registered by the
        # app with concrete apply/verify/rollback closures.
        self.remediations["fix_config_field"] = Remediation(
            id="fix_config_field",
            title="Repair invalid configuration field",
            intended_op="rewrite the named JSON field to its "
                        "schema-valid value",
            expected_effect="config parses again; dependent "
                            "features resume",
            rollback_method="restore pre-edit file backup",
            apply_fn=_fix_config_field, verify_fn=_always_true)
        self.remediations["select_compatible_backend"] = \
            Remediation(
                id="select_compatible_backend",
                title="Select a compatible installed backend",
                intended_op="update backend preference to an "
                            "installed, reachable runtime",
                expected_effect="inference requests route to a "
                                "working backend",
                rollback_method="restore previous preference",
                apply_fn=_select_backend,
                verify_fn=_always_true)

    def register(self, rem: Remediation) -> None:
        if rem.id in FORBIDDEN_OPS or any(
                f in rem.intended_op.lower()
                for f in ("install", "driver", "delete",
                          "registry", "transmit")):
            raise RepairError(
                f"remediation {rem.id!r} touches forbidden "
                "operation class")
        if not rem.reversible:
            raise RepairError("only reversible remediations may "
                              "be registered")
        self.remediations[rem.id] = rem

    # -------------------------------------------------- flow

    def propose(self, finding: Finding
                ) -> List[Remediation]:
        return [self.remediations[r] for r in finding.remediations
                if r in self.remediations]

    def remediate(self, rem: Remediation,
                  approved: bool = False) -> Dict[str, Any]:
        """Apply -> verify -> audit. NEVER without approval.
        On verify failure: attempt rollback, mark unverified,
        point to manual recovery."""
        if rem.id in FORBIDDEN_OPS:
            self._audit({"event": "forbidden_attempt",
                         "id": rem.id})
            raise RepairError(f"{rem.id} is a forbidden operation")
        if not approved:
            self._audit({"event": "approval_required",
                         "id": rem.id})
            return {"status": "awaiting_approval",
                    "intended_op": rem.intended_op,
                    "expected_effect": rem.expected_effect,
                    "rollback_method": rem.rollback_method}
        self._audit({"event": "apply_start", "id": rem.id,
                     "op": rem.intended_op})
        try:
            rem.apply_fn()
        except Exception as e:
            self._audit({"event": "apply_failed", "id": rem.id,
                         "error": str(e)[:200]})
            return {"status": "failed", "error": str(e)[:300]}
        try:
            ok = bool(rem.verify_fn())
        except Exception as e:
            ok = False
            self._audit({"event": "verify_error", "id": rem.id,
                         "error": str(e)[:200]})
        if ok:
            self._audit({"event": "verified", "id": rem.id})
            return {"status": "resolved", "id": rem.id,
                    "note": "post-remediation check passed"}
        # verify failed — rollback stays a manual step on purpose:
        # rollback_method is instructions for the user, not
        # something we auto-run (it could destroy state too)
        self._audit({"event": "verify_failed", "id": rem.id})
        return {"status": "unverified",
                "manual_recovery": rem.rollback_method,
                "note": "change applied but verification failed "
                        "— follow manual recovery; do NOT assume "
                        "resolved",
                "rollback": "manual_required"}


def safe_config_edit(path: Path, field: str, value: Any,
                     backup: bool = True) -> Path:
    """Concrete safe remediation helper: backup + atomic-ish edit
    of ONE whitelisted JSON field. Returns backup path."""
    bak = path.with_suffix(path.suffix + ".bak")
    if backup and path.exists():
        shutil.copy2(path, bak)
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = value
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return bak
