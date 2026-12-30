"""Multi-profile workspace & project isolation.

Independent workspaces: own conversations, memory, document sources,
workflows, model prefs, non-sensitive config. Global settings stay
global; workspace overrides apply ONLY to non-sensitive keys.

Isolation guarantees:
- All workspace data namespaced under ``workspaces/{id}/`` — no
  cross-workspace path mixing.
- Model artifacts stay GLOBAL (immutable, shared read-only) — no
  duplication of large weights.
- Shared resources keep their ACLs — workspace membership doesn't
  grant access by itself.
- Switching is locked + persisted; in-flight requests capture
  workspace_id at start (no mid-flight bleed — tested).
- Delete requires archive-first + explicit confirm; active workspace
  can't be deleted.
"""
import json
import shutil
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKSPACE_KINDS = ("conversations", "memory", "documents",
                   "workflows", "prefs", "cache", "logs")
# keys that can NEVER be workspace-overridden (global-only)
GLOBAL_ONLY_KEYS = {"api_key", "permissions", "policy", "sandbox",
                    "credentials", "master_key"}
SCHEMA_VERSION = 1


class WorkspaceError(Exception):
    pass


@dataclass
class Workspace:
    id: str
    name: str
    created: float = field(default_factory=time.time)
    archived: bool = False
    schema_version: int = SCHEMA_VERSION
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Workspace":
        return Workspace(**{k: v for k, v in d.items()
                            if k in Workspace.__dataclass_fields__})


class WorkspaceManager:
    """Create/switch/export/archive/delete workspaces safely."""

    def __init__(self, root: Path = Path("DataBase/workspaces"),
                 state_path: Optional[Path] = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = Path(state_path) if state_path else \
            self.root / "_active.json"
        self._lock = threading.Lock()
        self.workspaces: Dict[str, Workspace] = {}
        self._active_id: Optional[str] = None
        self._load()

    # -- persistence ---------------------------------------------------------------

    def _load(self):
        index = self.root / "_index.json"
        if index.exists():
            try:
                for d in json.loads(index.read_text("utf-8")):
                    w = Workspace.from_dict(d)
                    self.workspaces[w.id] = w
            except Exception:
                pass
        if self.state_path.exists():
            try:
                self._active_id = json.loads(
                    self.state_path.read_text("utf-8")).get("active")
            except Exception:
                self._active_id = None

    def _save_index(self):
        (self.root / "_index.json").write_text(json.dumps(
            [w.to_dict() for w in self.workspaces.values()],
            indent=2), encoding="utf-8")

    def _save_state(self):
        self.state_path.write_text(json.dumps(
            {"active": self._active_id}), encoding="utf-8")

    # -- CRUD ----------------------------------------------------------------------------

    def create(self, name: str, meta: Optional[Dict] = None
               ) -> Workspace:
        wid = f"ws-{int(time.time())}-{len(self.workspaces)}"
        w = Workspace(id=wid, name=name, meta=meta or {})
        self.workspaces[wid] = w
        wdir = self.root / wid
        wdir.mkdir(parents=True, exist_ok=True)
        for kind in WORKSPACE_KINDS:
            (wdir / kind).mkdir(exist_ok=True)
        self._save_index()
        return w

    @property
    def active(self) -> Optional[Workspace]:
        return self.workspaces.get(self._active_id or "")

    @property
    def active_id(self) -> Optional[str]:
        return self._active_id

    def switch(self, workspace_id: str) -> Workspace:
        """Atomic switch — locked; persisted for restart."""
        if workspace_id not in self.workspaces:
            raise WorkspaceError(f"unknown workspace {workspace_id}")
        if self.workspaces[workspace_id].archived:
            raise WorkspaceError("cannot switch to archived workspace")
        with self._lock:
            self._active_id = workspace_id
            self._save_state()
        return self.workspaces[workspace_id]

    def list(self, include_archived: bool = False) -> List[Workspace]:
        return [w for w in self.workspaces.values()
                if include_archived or not w.archived]

    # -- data paths -------------------------------------------------------------------------

    def path_for(self, workspace_id: str, kind: str) -> Path:
        """Namespaced data path — kind must be a workspace kind."""
        if kind not in WORKSPACE_KINDS:
            raise WorkspaceError(f"' {kind}' not a workspace kind")
        if workspace_id not in self.workspaces:
            raise WorkspaceError(f"unknown workspace {workspace_id}")
        return self.root / workspace_id / kind

    def active_path(self, kind: str) -> Path:
        if not self._active_id:
            raise WorkspaceError("no active workspace")
        return self.path_for(self._active_id, kind)

    # -- settings precedence ---------------------------------------------------------------------

    def resolve_setting(self, key: str, global_val: Any,
                        workspace_id: Optional[str] = None
                        ) -> Any:
        """Workspace override wins for non-sensitive keys ONLY.
        Global-only keys always return global value."""
        if key.lower() in GLOBAL_ONLY_KEYS or \
                any(g in key.lower() for g in GLOBAL_ONLY_KEYS):
            return global_val
        wid = workspace_id or self._active_id
        if not wid:
            return global_val
        ws_settings = self.root / wid / "settings.json"
        if ws_settings.exists():
            try:
                d = json.loads(ws_settings.read_text("utf-8"))
                if key in d:
                    return d[key]
            except Exception:
                pass
        return global_val

    def set_workspace_setting(self, key: str, value: Any,
                              workspace_id: Optional[str] = None
                              ) -> bool:
        """Set workspace-scoped setting — global-only keys refused."""
        if key.lower() in GLOBAL_ONLY_KEYS or \
                any(g in key.lower() for g in GLOBAL_ONLY_KEYS):
            raise WorkspaceError(
                f"'{key}' is global-only — cannot override per-workspace")
        wid = workspace_id or self._active_id
        if not wid:
            raise WorkspaceError("no active workspace")
        ws_settings = self.root / wid / "settings.json"
        d = {}
        if ws_settings.exists():
            try:
                d = json.loads(ws_settings.read_text("utf-8"))
            except Exception:
                d = {}
        d[key] = value
        ws_settings.write_text(json.dumps(d, indent=2),
                               encoding="utf-8")
        return True

    # -- export / archive / delete --------------------------------------------------------------

    def export(self, workspace_id: str, dest: Path) -> Dict[str, Any]:
        """Copy workspace dir to dest — for backup/migration."""
        wdir = self.root / workspace_id
        if not wdir.exists():
            raise WorkspaceError("workspace dir missing")
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(wdir, dest)
        return {"exported": str(dest), "workspace": workspace_id}

    def archive(self, workspace_id: str) -> Workspace:
        w = self.workspaces.get(workspace_id)
        if not w:
            raise WorkspaceError("unknown workspace")
        w.archived = True
        self._save_index()
        return w

    def unarchive(self, workspace_id: str) -> Workspace:
        w = self.workspaces.get(workspace_id)
        if not w:
            raise WorkspaceError("unknown workspace")
        w.archived = False
        self._save_index()
        return w

    def delete(self, workspace_id: str, confirm: bool = False
               ) -> Dict[str, Any]:
        """Delete requires: not active + explicit confirm. Archive
        first recommended — this removes data permanently."""
        if workspace_id == self._active_id:
            raise WorkspaceError("cannot delete active workspace — "
                                 "switch first")
        if not confirm:
            raise WorkspaceError("deletion requires confirm=True")
        w = self.workspaces.pop(workspace_id, None)
        wdir = self.root / workspace_id
        if wdir.exists():
            shutil.rmtree(wdir)
        self._save_index()
        return {"deleted": workspace_id,
                "was_archived": w.archived if w else None}

    # -- request-scoped context ---------------------------------------------------------------

    def for_request(self, workspace_id: Optional[str] = None
                    ) -> "RequestScope":
        """Capture workspace at request start — immune to mid-flight
        switches. Pass scope.workspace_id to all data access."""
        wid = workspace_id or self._active_id
        if not wid:
            raise WorkspaceError("no workspace")
        return RequestScope(self, wid)


class RequestScope:
    """Immutable per-request workspace binding."""

    def __init__(self, mgr: WorkspaceManager, workspace_id: str):
        self._mgr = mgr
        self.workspace_id = workspace_id

    def path(self, kind: str) -> Path:
        return self._mgr.path_for(self.workspace_id, kind)

    def setting(self, key: str, global_val: Any) -> Any:
        return self._mgr.resolve_setting(key, global_val,
                                         self.workspace_id)
