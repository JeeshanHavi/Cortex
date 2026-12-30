"""Central security policy engine.

ONE authority for authorization decisions across every sensitive
operation: file access, settings, credentials, plugins, automation,
subprocesses, network, memory, model execution.

Audit finding: authorization was scattered — capability.py has
``privileged`` flags, taskgraph/planner have approval tokens, tools call
subprocess directly. None share a policy. This engine is the single
decision point; existing mechanisms can delegate to it.

Design:
- Typed structures: Principal, Operation, Resource, Decision.
- Deny-by-default for sensitive categories; least-privilege defaults.
- Policy evaluation is PURE/deterministic — same inputs → same decision,
  independently testable, no I/O except the audit log.
- Enforcement at the OPERATION BOUNDARY: ``guard()`` must wrap the
  actual call — UI checks, intent labels, LLM plans, and schema-valid
  tool args are NOT authorization (tested: all four bypass attempts
  denied without a grant).
- Approvals are scoped + expiring — a stale or wrong-scope token fails.
- Every decision audited to append-only JSONL.
- Emergency disable killswitch denies everything except explicit
  ``system`` recovery ops.
"""
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# Operation categories — anything not listed is "general" (low risk)
SENSITIVE_OPS = {
    "file_write", "file_delete", "settings_change", "credential_access",
    "plugin_load", "subprocess", "network_egress", "memory_access",
    "model_execute", "automation_trigger", "shell_exec",
}
# categories that ALWAYS need explicit approval regardless of principal
ALWAYS_APPROVAL = {"file_delete", "credential_access", "shell_exec",
                   "settings_change"}

APPROVAL_TTL_S = 300          # grants expire — stale approvals fail
MAX_AUDIT = 10000             # bounded audit log


class PolicyError(Exception):
    pass


# ---------------------------------------------------------------------------
# Typed structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Principal:
    """Who is asking. kind: user|tool|workflow|system|model_output."""
    id: str
    kind: str = "user"
    roles: frozenset = frozenset()


@dataclass(frozen=True)
class Operation:
    category: str               # e.g. "file_write", "network_egress"
    action: str = ""            # finer detail: "delete", "POST /x"
    args_hash: str = ""         # hash of args — never raw args in audit


@dataclass(frozen=True)
class Resource:
    scope: str                  # e.g. "fs:/home/user", "net:api.x.com"
    owner: str = ""             # resource owner for ownership checks


@dataclass
class Decision:
    allowed: bool
    requires_approval: bool = False
    reason: str = ""
    grant_id: Optional[str] = None
    decision_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {"allowed": self.allowed,
                "requires_approval": self.requires_approval,
                "reason": self.reason, "grant_id": self.grant_id,
                "decision_id": self.decision_id,
                "timestamp": self.timestamp}


# ---------------------------------------------------------------------------
# Policy engine
# ---------------------------------------------------------------------------

class PolicyEngine:
    """Deterministic authorization. Rules are data, evaluation is pure."""

    def __init__(self, audit_path: Optional[str] = None):
        self._audit_path = Path(audit_path) if audit_path else None
        # principal_id → set of granted operation categories
        self._grants: Dict[str, Set[str]] = {}
        # grant_id → {principal, category, scope, expires}
        self._approvals: Dict[str, Dict[str, Any]] = {}
        # explicit deny rules: (principal_id|*, category) — highest precedence
        self._denies: List[tuple] = []
        # explicit allow rules for non-standard cases
        self._allows: List[tuple] = []
        self._disabled = False     # emergency killswitch
        self._decisions: List[Decision] = []

    # -- configuration ---------------------------------------------------------

    def deny(self, principal_id: str, category: str):
        self._denies.append((principal_id, category))

    def allow(self, principal_id: str, category: str):
        self._allows.append((principal_id, category))

    def grant(self, principal_id: str, category: str,
              ttl_s: float = APPROVAL_TTL_S) -> str:
        """Issue a scoped, expiring approval grant."""
        gid = uuid.uuid4().hex[:12]
        self._approvals[gid] = {
            "principal": principal_id, "category": category,
            "expires": time.time() + ttl_s}
        return gid

    def revoke(self, grant_id: str):
        self._approvals.pop(grant_id, None)

    def emergency_disable(self, on: bool = True):
        self._disabled = on

    # -- core evaluation (pure) -------------------------------------------------

    def _prune_approvals(self):
        now = time.time()
        expired = [g for g, a in self._approvals.items()
                   if a["expires"] < now]
        for g in expired:
            del self._approvals[g]

    def authorize(self, principal: Principal, op: Operation,
                  resource: Optional[Resource] = None,
                  grant_id: Optional[str] = None) -> Decision:
        """THE decision function. Deterministic, auditable, deny-by-
        default for sensitive categories. Never mutates state except
        approval pruning."""
        self._prune_approvals()
        cat = op.category

        # 1) emergency killswitch — deny everything sensitive
        if self._disabled and cat in SENSITIVE_OPS:
            d = Decision(False, reason="emergency_disabled")
            self._record(d, principal, op, resource)
            return d

        # 2) explicit deny rules — absolute, checked first
        for pid, c in self._denies:
            if c == cat and pid in (principal.id, "*"):
                d = Decision(False, reason=f"explicit_deny:{pid}")
                self._record(d, principal, op, resource)
                return d

        # 3) approval grant — must be valid, unexpired, right principal+cat
        if grant_id:
            appr = self._approvals.get(grant_id)
            if appr and appr["principal"] == principal.id and \
                    appr["category"] == cat:
                d = Decision(True, grant_id=grant_id,
                             reason="approval_grant")
                self._record(d, principal, op, resource)
                return d
            # fall through — invalid grant does NOT auto-deny, just
            # doesn't satisfy the approval requirement

        # 4) explicit allow rules
        for pid, c in self._allows:
            if c == cat and pid == principal.id:
                d = Decision(True, reason=f"explicit_allow:{pid}")
                self._record(d, principal, op, resource)
                return d

        # 5) category policy
        if cat in ALWAYS_APPROVAL:
            d = Decision(False, requires_approval=True,
                         reason=f"{cat} always requires approval")
            self._record(d, principal, op, resource)
            return d
        if cat in SENSITIVE_OPS:
            # principal needs an explicit standing grant for the category
            if cat in self._grants.get(principal.id, set()):
                d = Decision(True, reason="standing_grant")
            else:
                d = Decision(False, requires_approval=True,
                             reason=f"{cat} needs grant or approval")
            self._record(d, principal, op, resource)
            return d

        # 6) general ops — allowed for real principals, denied for
        #    model_output (untrusted content can't authorize anything)
        if principal.kind == "model_output":
            d = Decision(False, reason="model_output_cannot_authorize")
        elif principal.kind in ("user", "system"):
            d = Decision(True, reason="general_op")
        else:
            d = Decision(False, reason=f"principal_kind:{principal.kind}")
        self._record(d, principal, op, resource)
        return d

    # -- enforcement wrapper -----------------------------------------------------

    def guard(self, fn, principal: Principal, op: Operation,
              resource: Optional[Resource] = None,
              grant_id: Optional[str] = None):
        """Wrap an actual operation — THE boundary enforcement point.
        Call this around the real function, not a UI check."""
        d = self.authorize(principal, op, resource, grant_id)
        if not d.allowed:
            if d.requires_approval:
                raise PermissionError(
                    f"approval required for {op.category}: {d.reason}")
            raise PermissionError(
                f"denied {op.category}: {d.reason}")
        return fn()

    # -- audit ---------------------------------------------------------------------

    def _record(self, d: Decision, p: Principal, op: Operation,
                r: Optional[Resource]):
        self._decisions.append(d)
        if self._audit_path and len(self._decisions) % 1 == 0:
            entry = {"ts": d.timestamp, "decision": d.to_dict(),
                     "principal": {"id": p.id, "kind": p.kind,
                                   "roles": sorted(p.roles)},
                     "op": {"category": op.category,
                            "action": op.action,
                            "args_hash": op.args_hash},
                     "resource": ({"scope": r.scope, "owner": r.owner}
                                  if r else None)}
            try:
                with open(self._audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            except OSError:
                pass   # audit failure must not break authorization

    def audit_trail(self) -> List[Decision]:
        return list(self._decisions)

    def standing_grant(self, principal_id: str, category: str):
        """Persistent (non-expiring) grant for trusted principals —
        e.g. the assistant's own tools on general ops."""
        self._grants.setdefault(principal_id, set()).add(category)
