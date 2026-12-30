"""Memory conflict resolution & provenance.

Reconciles stored memories: duplicates, contradictions, outdated,
uncertain. Entries carry kind (user_statement > model_summary >
inferred > extracted), source, timestamps, confidence basis,
retention, owner.

Hard rules:
- Verified user statements are NEVER auto-overwritten by newer
  generated summaries — conflict → clarification, not silent replace.
- Precedence is explicit and deterministic, not recency-based.
- Deletion/correction propagates to registered dependents (indexes,
  caches) via hooks.
- ``review()`` explains WHY a memory exists and which sources support it.
"""
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

KINDS = ("user_statement", "model_summary", "inferred",
         "extracted")
# higher value = higher precedence — explicit ordering, not recency
PRECEDENCE = {k: len(KINDS) - i for i, k in enumerate(KINDS)}
DEFAULT_TTL_DAYS = 365


class MemoryError(Exception):
    pass


@dataclass
class MemoryEntry:
    key: str
    value: Any
    kind: str                          # user_statement|model_summary|
                                       # inferred|extracted
    source: str                        # "user", "model", doc id...
    owner: str = "user"
    confidence: float = 1.0            # basis documented in review()
    confidence_basis: str = "explicit"
    created: float = field(
        default_factory=lambda: time.time())
    last_verified: Optional[float] = None
    ttl_days: int = DEFAULT_TTL_DAYS
    status: str = "active"             # active|conflicted|expired|
                                       # deleted|superseded
    superseded_by: Optional[str] = None
    dependents: List[str] = field(default_factory=list)
    notes: str = ""

    @property
    def age_days(self) -> float:
        return (time.time() - self.created) / 86400

    @property
    def verified_age_days(self) -> Optional[float]:
        if self.last_verified is None:
            return None
        return (time.time() - self.last_verified) / 86400

    def is_expired(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        return (now - self.created) > self.ttl_days * 86400

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "MemoryEntry":
        return MemoryEntry(**{k: v for k, v in d.items()
                              if k in MemoryEntry.__dataclass_fields__})


class MemoryReconciler:
    """Store + reconcile + lifecycle for memory entries."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.entries: Dict[str, List[MemoryEntry]] = {}
        self._disputes: Dict[str, List[MemoryEntry]] = {}
        self._change_hooks: List[Callable[[str, str], None]] = []
        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self):
        if self.path and self.path.exists():
            for line in self.path.read_text("utf-8").splitlines():
                try:
                    e = MemoryEntry.from_dict(json.loads(line))
                    self.entries.setdefault(e.key, []).append(e)
                except Exception:
                    continue
        for k in self.entries:
            self._reconcile_key(k)

    def _save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for ents in self.entries.values():
                for e in ents:
                    if e.status != "deleted":
                        f.write(json.dumps(e.to_dict()) + "\n")

    # -- hooks -----------------------------------------------------------------

    def on_change(self, fn: Callable[[str, str], None]):
        """fn(key, action) — propagate corrections/deletes to indexes."""
        self._change_hooks.append(fn)

    def _notify(self, key: str, action: str):
        for fn in self._change_hooks:
            try:
                fn(key, action)
            except Exception:
                pass

    # -- write paths --------------------------------------------------------------

    def add(self, entry: MemoryEntry) -> MemoryEntry:
        if entry.kind not in KINDS:
            raise MemoryError(f"bad kind {entry.kind}")
        self.entries.setdefault(entry.key, []).append(entry)
        self._reconcile_key(entry.key)
        self._save()
        return entry

    def put(self, key: str, value: Any, kind: str = "user_statement",
            source: str = "user", **kw) -> MemoryEntry:
        return self.add(MemoryEntry(key=key, value=value, kind=kind,
                                    source=source, **kw))

    # -- reconciliation ------------------------------------------------------------

    def _active(self, key: str) -> List[MemoryEntry]:
        return [e for e in self.entries.get(key, [])
                if e.status in ("active", "conflicted")]

    def _reconcile_key(self, key: str):
        """Classify each entry vs the current best."""
        ents = self._active(key)
        if len(ents) <= 1:
            return
        # sort by precedence desc, then verified, then recency
        def rank(e: MemoryEntry):
            return (PRECEDENCE.get(e.kind, -1),
                    1 if e.last_verified else 0,
                    e.created)
        best = max(ents, key=rank)
        disputes = []
        for e in ents:
            if e is best:
                continue
            if e.value == best.value:
                e.status = "superseded"      # duplicate
                e.superseded_by = best.created
            elif PRECEDENCE.get(e.kind, -1) == \
                    PRECEDENCE.get(best.kind, -1):
                # same-precedence contradiction → BOTH conflict,
                # neither silently wins
                e.status = "conflicted"
                best.status = "conflicted"
                disputes.extend([e, best])
            elif PRECEDENCE.get(e.kind, -1) < PRECEDENCE.get(
                    best.kind, -1):
                # lower-precedence contradicting higher → superseded,
                # but the contradiction is still recorded for review
                e.status = "superseded"
                e.superseded_by = best.created
                disputes.extend([e, best])
        # verified user statements are never silently lost
        for e in ents:
            if e.kind == "user_statement" and e.last_verified \
                    and e.status == "superseded" \
                    and best.kind != "user_statement":
                e.status = "conflicted"
                best.status = "conflicted"
                disputes.extend([e, best])
        if disputes:
            self._disputes[key] = disputes

    def conflicts(self) -> List[Dict[str, Any]]:
        """All keys needing human clarification."""
        out = []
        for key, ents in self.entries.items():
            involved = {id(e) for e in ents
                        if e.status == "conflicted"}
            involved |= {id(e) for e in self._disputes.get(key, [])}
            shown = [e for e in ents if id(e) in involved]
            if shown:
                out.append({
                    "key": key,
                    "entries": [{"value": e.value, "kind": e.kind,
                                 "source": e.source,
                                 "confidence": e.confidence,
                                 "created": e.created}
                                for e in shown],
                    "needs_clarification": True})
        return out

    def get(self, key: str) -> Optional[MemoryEntry]:
        """Current best active entry, or None."""
        ents = [e for e in self._active(key)
                if e.status == "active"]
        if not ents:
            return None
        def rank(e):
            return (PRECEDENCE.get(e.kind, -1),
                    1 if e.last_verified else 0, e.created)
        return max(ents, key=rank)

    # -- lifecycle ------------------------------------------------------------------

    def correct(self, key: str, new_value: Any,
                corrected_by: str = "user") -> MemoryEntry:
        """User correction — supersedes all prior entries."""
        for e in self.entries.get(key, []):
            if e.status in ("active", "conflicted"):
                e.status = "superseded"
        e = MemoryEntry(key=key, value=new_value,
                        kind="user_statement", source=corrected_by,
                        last_verified=time.time(),
                        confidence_basis="user_correction")
        self.entries.setdefault(key, []).append(e)
        self._notify(key, "corrected")
        self._save()
        return e

    def expire(self, key: str) -> int:
        n = 0
        for e in self.entries.get(key, []):
            if e.status in ("active", "conflicted"):
                e.status = "expired"
                n += 1
        if n:
            self._notify(key, "expired")
            self._save()
        return n

    def delete(self, key: str) -> int:
        """Delete all entries for key; propagates to dependents."""
        n = 0
        for e in self.entries.get(key, []):
            if e.status != "deleted":
                e.status = "deleted"
                n += 1
        if n:
            self._notify(key, "deleted")
            self._save()
        return n

    def revalidate(self, key: str) -> int:
        """Mark entries verified-now (extends trust)."""
        n = 0
        for e in self.entries.get(key, []):
            if e.status == "active":
                e.last_verified = time.time()
                n += 1
        if n:
            self._notify(key, "revalidated")
            self._save()
        return n

    def sweep_expired(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        n = 0
        for key, ents in self.entries.items():
            for e in ents:
                if e.status == "active" and e.is_expired(now):
                    e.status = "expired"
                    n += 1
                    self._notify(key, "expired")
        if n:
            self._save()
        return n

    # -- review ---------------------------------------------------------------------

    def review(self, key: str) -> Dict[str, Any]:
        """Why does this memory exist? Sources, confidence, conflicts."""
        ents = self.entries.get(key, [])
        active = [e for e in ents if e.status in ("active",
                                                  "conflicted")]
        best = self.get(key)
        return {
            "key": key,
            "current": best.to_dict() if best else None,
            "history": [{"value": e.value, "kind": e.kind,
                         "source": e.source,
                         "confidence": e.confidence,
                         "confidence_basis": e.confidence_basis,
                         "status": e.status,
                         "created": e.created,
                         "last_verified": e.last_verified,
                         "age_days": round(e.age_days, 1),
                         "verified_age_days":
                             round(e.verified_age_days, 1)
                             if e.verified_age_days is not None
                             else None}
                        for e in ents],
            "n_active": len(active),
            "has_conflict": any(e.status == "conflicted"
                                for e in ents),
            "precedence_rule":
                "user_statement > model_summary > inferred > "
                "extracted; verified beats unverified at same kind",
        }
