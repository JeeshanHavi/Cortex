"""Personalization & preference controls.

Optional layer — stored prefs improve behavior but NEVER override
security policy, current instructions, or fresher explicit choices.

Rules:
- ``explicit`` prefs (user-set) vs ``inferred`` (auto-detected) are
  separate kinds; inferred storage REQUIRES consent=True.
- Reserved/security keys rejected — a stored pref can't grant
  permissions or disable policy.
- Sensitive personal attributes refused by default.
- Preferences expire (TTL) and can be revalidated.
- Users can inspect/edit/disable/export/delete everything.
- Corrupted storage → quarantined, never crashes, never silently
  fabricates prefs.
"""
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# non-sensitive preference domains only
ALLOWED_CATEGORIES = {
    "style", "language", "depth", "format", "execution",
    "theme", "verbosity", "units", "timezone_display",
}
# keys that would touch security/policy — always rejected
RESERVED_KEYS = re.compile(
    r"(?i)(permission|policy|admin|auth|token|secret|key|"
    r"password|credential|sandbox|approval|role|grant)")
# sensitive personal attributes — not stored unless explicitly allowed
SENSITIVE_KEYS = re.compile(
    r"(?i)(health|medical|religion|political|sexual| ethnicity|"
    r"ethnic|age|birthday|location|address|phone|ssn|financial|"
    r"income|relationship)")
DEFAULT_TTL_DAYS = 180


class PrefError(Exception):
    pass


@dataclass
class Preference:
    key: str
    value: Any
    category: str
    kind: str = "explicit"            # explicit|inferred
    consent: bool = True              # inferred requires True to store
    created: float = field(
        default_factory=lambda: time.time())
    last_used: Optional[float] = None
    expires_days: int = DEFAULT_TTL_DAYS
    enabled: bool = True
    source: str = "user"

    def is_expired(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        return (now - self.created) > self.expires_days * 86400

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Preference":
        return Preference(**{k: v for k, v in d.items()
                             if k in Preference.__dataclass_fields__})


class PreferenceStore:
    """JSON-backed preference store with consent + guardrails."""

    def __init__(self, path: Optional[Path] = None,
                 personalization_enabled: bool = True):
        self.path = Path(path) if path else None
        self.enabled = personalization_enabled
        self.prefs: Dict[str, Preference] = {}
        self._corrupt_quarantine: Optional[str] = None
        self._load()

    # -- validation ---------------------------------------------------------------

    def _validate(self, key: str, category: str,
                  kind: str, consent: bool,
                  allow_sensitive: bool = False) -> None:
        if not key or not isinstance(key, str):
            raise PrefError("invalid key")
        if category not in ALLOWED_CATEGORIES:
            raise PrefError(f"category '{category}' not allowed — "
                            f"non-sensitive domains only")
        if RESERVED_KEYS.search(key):
            raise PrefError(f"key '{key}' touches security/policy — "
                            f"preferences cannot override it")
        if SENSITIVE_KEYS.search(key) and not allow_sensitive:
            raise PrefError(f"key '{key}' is a sensitive personal "
                            f"attribute — requires explicit allowance")
        if kind == "inferred" and not consent:
            raise PrefError("inferred preferences require consent")
        if kind not in ("explicit", "inferred"):
            raise PrefError(f"bad kind {kind}")

    # -- write paths ------------------------------------------------------------------

    def set(self, key: str, value: Any, category: str,
            kind: str = "explicit", consent: bool = True,
            source: str = "user",
            allow_sensitive: bool = False,
            expires_days: int = DEFAULT_TTL_DAYS) -> Preference:
        self._validate(key, category, kind, consent,
                       allow_sensitive)
        # explicit always replaces inferred on conflict
        existing = self.prefs.get(key)
        if existing and existing.kind == "explicit" \
                and kind == "inferred":
            return existing          # inferred can't override explicit
        p = Preference(key=key, value=value, category=category,
                       kind=kind, consent=consent, source=source,
                       expires_days=expires_days)
        self.prefs[key] = p
        self._save()
        return p

    def set_inferred(self, key: str, value: Any, category: str,
                     consent: bool, **kw) -> Preference:
        return self.set(key, value, category, kind="inferred",
                        consent=consent, **kw)

    # -- read paths ---------------------------------------------------------------------

    def get(self, key: str) -> Optional[Any]:
        """Effective value — respects enabled flag, expiry, and
        explicit-over-inferred precedence."""
        if not self.enabled:
            return None
        p = self.prefs.get(key)
        if not p or not p.enabled or p.is_expired():
            return None
        p.last_used = time.time()
        return p.value

    def get_all(self) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        return {k: p.to_dict() for k, p in self.prefs.items()
                if p.enabled and not p.is_expired()}

    # -- user controls -------------------------------------------------------------------

    def edit(self, key: str, value: Any) -> Preference:
        """User edit — always becomes explicit, refreshes expiry."""
        p = self.prefs.get(key)
        if not p:
            raise PrefError(f"no preference '{key}'")
        p.value = value
        p.kind = "explicit"
        p.created = time.time()   # revalidation = fresh clock
        p.enabled = True
        self._save()
        return p

    def disable(self, key: str) -> bool:
        p = self.prefs.get(key)
        if p:
            p.enabled = False
            self._save()
            return True
        return False

    def enable(self, key: str) -> bool:
        p = self.prefs.get(key)
        if p:
            p.enabled = True
            self._save()
            return True
        return False

    def delete(self, key: str) -> bool:
        if key in self.prefs:
            del self.prefs[key]
            self._save()
            return True
        return False

    def export(self) -> Dict[str, Any]:
        return {"prefs": self.get_all(),
                "personalization_enabled": self.enabled,
                "exported": time.time()}

    def import_data(self, data: Dict[str, Any]):
        """Import exported prefs — re-validates everything."""
        for k, v in data.get("prefs", {}).items():
            if isinstance(v, dict) and "value" in v:
                self.set(k, v["value"], v.get("category", "style"),
                         kind=v.get("kind", "explicit"),
                         consent=v.get("consent", True))

    # -- lifecycle -------------------------------------------------------------------------

    def set_personalization(self, enabled: bool):
        self.enabled = enabled
        self._save_state()

    def sweep_expired(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        n = 0
        for p in self.prefs.values():
            if p.enabled and p.is_expired(now):
                p.enabled = False
                n += 1
        if n:
            self._save()
        return n

    def revalidate(self, key: str) -> bool:
        """Extend expiry — user confirms pref still applies."""
        p = self.prefs.get(key)
        if p:
            p.created = time.time()
            p.enabled = True
            self._save()
            return True
        return False

    # -- persistence ---------------------------------------------------------------------------

    def _load(self):
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text("utf-8"))
            if isinstance(data, dict) and "prefs" in data:
                raw = data["prefs"]
            else:
                raw = data
            for k, v in raw.items():
                try:
                    self.prefs[k] = Preference.from_dict(v)
                except Exception:
                    continue
        except Exception as e:
            # corrupt storage → quarantine, don't crash, don't fabricate
            self._corrupt_quarantine = str(self.path)
            try:
                self.path.rename(str(self.path) + ".corrupt")
            except OSError:
                pass
            self.prefs = {}

    def _save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"prefs": {k: p.to_dict() for k, p in
                             self.prefs.items()},
                   "personalization_enabled": self.enabled}
        self.path.write_text(json.dumps(payload, indent=2),
                             encoding="utf-8")

    def _save_state(self):
        self._save()

    @property
    def corrupt_quarantine(self) -> Optional[str]:
        return self._corrupt_quarantine
