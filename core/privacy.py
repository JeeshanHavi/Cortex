"""Centralized data privacy, retention & deletion engine.

Registry of every data category the app stores — conversations,
memory, documents, vectors, caches, logs, model artifacts, workflow
history, secrets — each with declared location, owner, retention,
deletion-propagation policy, backup policy, and cloud-transfer rule.

Honesty rules:
- ``erasure_report()`` NEVER claims complete erasure — backups,
  filesystem snapshots, and external providers may retain copies;
  report lists ``residual_copies`` explicitly.
- Deleting a document propagates to registered derived stores
  (vector indexes, caches) via purge hooks — stale indexes tested.
- ``local_only`` mode blocks cloud transfer at the guard boundary —
  enforced for retries/fallbacks/embeddings/diagnostics by callers
  checking ``cloud_allowed()``.
- Training-data use is OFF by default; ``authorize_training()``
  requires explicit per-category opt-in.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class DataCategory:
    """Lifecycle declaration for one data class."""
    name: str
    storage: str                      # path/glob description
    owner: str = "user"               # user|system|shared
    retention_days: Optional[int] = None   # None = until deleted
    on_delete: str = "purge"          # purge|retain|anonymize
    propagates_to: List[str] = field(default_factory=list)
    backup_policy: str = "included"   # included|excluded|encrypted
    cloud_allowed: bool = True
    contains_pii: bool = True
    training_allowed: bool = False    # explicit opt-in required


# The canonical inventory — mirrors real stores in the codebase.
DEFAULT_INVENTORY = [
    DataCategory("conversations", "DataBase/conversations.json",
                 retention_days=90, propagates_to=["embeddings",
                                                    "caches"],
                 contains_pii=True),
    DataCategory("memory_entries", "DataBase/memory*.json",
                 retention_days=365, propagates_to=["embeddings"],
                 contains_pii=True),
    DataCategory("documents", "user documents / uploads",
                 retention_days=None, propagates_to=["embeddings",
                                                      "indexes",
                                                      "caches"],
                 contains_pii=True),
    DataCategory("embeddings", "VectorStore / vector indexes",
                 retention_days=None, on_delete="purge",
                 propagates_to=[], contains_pii=False,
                 backup_policy="excluded"),
    DataCategory("caches", "app caches / kv store",
                 retention_days=30, on_delete="purge",
                 backup_policy="excluded", contains_pii=False),
    DataCategory("logs", "logs/*.jsonl",
                 retention_days=90, on_delete="purge",
                 backup_policy="excluded", contains_pii=True),
    DataCategory("model_artifacts", "DataBase/*.pth, brain/neural",
                 retention_days=None, on_delete="retain",
                 backup_policy="included", contains_pii=False),
    DataCategory("workflow_history", "task/workflow run logs",
                 retention_days=180, propagates_to=["caches"],
                 contains_pii=True),
    DataCategory("secrets", "OS credential store / vault",
                 retention_days=None, on_delete="purge",
                 backup_policy="excluded", cloud_allowed=False,
                 contains_pii=True),
    DataCategory("diagnostics", "export bundles / crash dumps",
                 retention_days=30, on_delete="purge",
                 backup_policy="excluded", contains_pii=True),
]


class PrivacyEngine:
    """Lifecycle enforcement across registered stores."""

    def __init__(self, inventory: Optional[List[DataCategory]] = None,
                 state_path: Optional[Path] = None):
        self.categories = {c.name: c for c in
                           (inventory or DEFAULT_INVENTORY)}
        self._purge_hooks: Dict[str, Callable[[str], int]] = {}
        self._local_only = False
        self._training_auth: Dict[str, Dict[str, Any]] = {}
        self.state_path = Path(state_path) if state_path else None
        self._load_state()

    # -- store registration ---------------------------------------------------

    def register_purge(self, category: str,
                       fn: Callable[[str], int]):
        """fn(owner_scope) -> count purged. Wired to real stores."""
        self._purge_hooks[category] = fn

    # -- local-only / cloud policy ----------------------------------------------

    def set_local_only(self, enabled: bool):
        self._local_only = enabled
        self._save_state()

    @property
    def local_only(self) -> bool:
        return self._local_only

    def cloud_allowed(self, category: str) -> bool:
        """May this category's data leave the machine?"""
        cat = self.categories.get(category)
        if cat is None:
            return False                     # unknown → deny
        if self._local_only and cat.contains_pii:
            return False
        return cat.cloud_allowed

    def assert_cloud_ok(self, category: str, operation: str = "transfer"):
        """Guard for cloud paths — call before ANY egress incl.
        retries/fallbacks/embeddings/diagnostics."""
        if not self.cloud_allowed(category):
            raise PermissionError(
                f"{operation} of '{category}' blocked: "
                f"local_only={self._local_only} "
                f"cloud_allowed={self.categories.get(category) and self.categories[category].cloud_allowed}")

    # -- training authorization --------------------------------------------------

    def authorize_training(self, category: str, *, approved_by: str,
                           purpose: str, expires_days: int = 30
                           ) -> Dict[str, Any]:
        """Explicit per-category opt-in for training use."""
        if category not in self.categories:
            raise KeyError(category)
        auth = {"approved_by": approved_by, "purpose": purpose,
                "granted": time.time(),
                "expires": time.time() + expires_days * 86400}
        self._training_auth[category] = auth
        self._save_state()
        return auth

    def training_allowed(self, category: str) -> bool:
        auth = self._training_auth.get(category)
        if not auth:
            return False
        if time.time() > auth["expires"]:
            del self._training_auth[category]
            return False
        return True

    # -- deletion -----------------------------------------------------------------

    def delete(self, category: str, scope: str = "all") -> Dict[str, Any]:
        """Delete a category (+ propagate to derived stores).

        Returns honest report incl. residual-copy disclosure.
        """
        cat = self.categories.get(category)
        if cat is None:
            raise KeyError(category)
        purged = {}
        # purge self + propagate
        targets = [category] + cat.propagates_to
        for t in targets:
            hook = self._purge_hooks.get(t)
            if hook:
                try:
                    purged[t] = hook(scope)
                except Exception as e:
                    purged[t] = f"error: {e}"
        report = {
            "category": category,
            "scope": scope,
            "primary_action": cat.on_delete,
            "propagated": cat.propagates_to,
            "purged": purged,
            "residual_copies": self._residuals(cat),
            "complete_erasure_claimed": False,
        }
        return report

    def delete_all_user_data(self) -> List[Dict[str, Any]]:
        return [self.delete(c) for c in self.categories
                if self.categories[c].owner == "user"]

    def _residuals(self, cat: DataCategory) -> List[str]:
        residuals = []
        if cat.backup_policy == "included":
            residuals.append("backup archives may retain copies")
        residuals.append("filesystem snapshots may retain copies")
        if cat.cloud_allowed:
            residuals.append("external providers may retain copies")
        return residuals

    # -- retention ----------------------------------------------------------------

    def retention_sweep(self, now: Optional[float] = None
                        ) -> List[Dict[str, Any]]:
        """Delete categories past retention_days (if hook registered)."""
        now = now or time.time()
        swept = []
        for name, cat in self.categories.items():
            if cat.retention_days is None or cat.on_delete != "purge":
                continue
            if name not in self._purge_hooks:
                continue
            # hook receives cutoff ts; real stores filter by age
            try:
                n = self._purge_hooks[name](now - cat.retention_days
                                            * 86400)
                swept.append({"category": name, "purged": n})
            except Exception as e:
                swept.append({"category": name, "error": str(e)})
        return swept

    # -- inventory / export ---------------------------------------------------------

    def inventory_report(self) -> List[Dict[str, Any]]:
        return [{"name": c.name, "storage": c.storage,
                 "owner": c.owner,
                 "retention_days": c.retention_days,
                 "on_delete": c.on_delete,
                 "backup_policy": c.backup_policy,
                 "cloud_allowed": c.cloud_allowed,
                 "contains_pii": c.contains_pii,
                 "training_allowed": self.training_allowed(c.name),
                 "has_purge_hook": c.name in self._purge_hooks}
                for c in self.categories.values()]

    def export_user_data(self, gather: Dict[str, Callable]
                         ) -> Dict[str, Any]:
        """gather: {category: fn -> data}. User-initiated export."""
        out = {}
        for name in self.categories:
            if self.categories[name].owner != "user":
                continue
            fn = gather.get(name)
            out[name] = fn() if fn else {"note": "no gatherer"}
        return {"exported": time.time(), "categories": out,
                "note": "user-requested export; contains user data"}

    # -- state persistence -------------------------------------------------------------

    def _load_state(self):
        if self.state_path and self.state_path.exists():
            try:
                d = json.loads(self.state_path.read_text("utf-8"))
                self._local_only = d.get("local_only", False)
                self._training_auth = d.get("training_auth", {})
            except Exception:
                pass

    def _save_state(self):
        if self.state_path:
            try:
                self.state_path.parent.mkdir(parents=True,
                                             exist_ok=True)
                self.state_path.write_text(json.dumps({
                    "local_only": self._local_only,
                    "training_auth": self._training_auth}, indent=2),
                    encoding="utf-8")
            except OSError:
                pass
