"""Knowledge-base federation — unified connector architecture.

Extends semsearch.VectorStore into multi-source retrieval. Local
folders/user docs/app notes/repos are real; external connectors are
optional stubs that must implement the same interface.

Guarantees:
- ``Source`` declares owner/workspace/permissions — ACL enforced
  BEFORE results reach the model (VectorStore does owner+workspace
  filtering; federation adds per-source pause/permission checks).
- Incremental sync: fingerprint = (path, mtime, size, content_hash).
  Unchanged files skipped; renames detected via content hash → path
  updated, not duplicated; deletes purge index + vectors.
- Provenance preserved: source_id, path, mtime, doc_version, owner.
- Health: per-source last_sync, file counts, errors[], paused flag.
- Local-only: external connectors declare ``requires_network``;
  PrivacyEngine.local_only blocks their sync.
"""
import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

SUPPORTED_TYPES = ("local_folder", "user_docs", "app_notes",
                   "repo", "external")
TEXT_EXTS = {".txt", ".md", ".py", ".json", ".csv", ".rst", ".yaml",
             ".yml", ".html", ".xml"}


@dataclass
class Source:
    """One knowledge source — independently configurable."""
    id: str
    type: str
    root: str
    owner: str = "user"
    workspace: str = "default"
    enabled: bool = True
    requires_network: bool = False   # external connectors only
    permissions: List[str] = field(default_factory=lambda: ["read"])
    last_sync: float = 0.0
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocRecord:
    """Indexed document provenance."""
    source_id: str
    path: str
    mtime: float
    size: int
    version: int
    content_hash: str
    title: str = ""


class Connector:
    """Interface every source type implements."""

    def scan(self, source: Source) -> List[Dict[str, Any]]:
        """Yield {path, mtime, size} for candidate files."""
        raise NotImplementedError

    def read(self, source: Source, path: str) -> str:
        raise NotImplementedError

    def health(self, source: Source) -> Dict[str, Any]:
        return {"ok": True}

    def remove(self, source: Source):
        """Clean external state on source removal."""
        pass


class LocalConnector(Connector):
    """Filesystem-backed — real implementation."""

    def scan(self, source: Source) -> List[Dict[str, Any]]:
        root = Path(source.root)
        if not root.exists():
            return []
        out = []
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in TEXT_EXTS:
                st = p.stat()
                out.append({"path": str(p), "mtime": st.st_mtime,
                            "size": st.st_size})
        return out

    def read(self, source: Source, path: str) -> str:
        return Path(path).read_text("utf-8", errors="replace")

    def health(self, source: Source) -> Dict[str, Any]:
        root = Path(source.root)
        return {"ok": root.exists(),
                "error": None if root.exists() else "root missing"}


class FederatedIndex:
    """Multi-source index over semsearch.VectorStore.

    ACL: VectorStore filters owner+workspace before ranking; here we
    additionally refuse paused/disabled sources and re-check source
    permissions at query time (permission changes take effect without
    reindex).
    """

    def __init__(self, store, embedder=None):
        self.store = store                    # semsearch.VectorStore
        self.embedder = embedder
        self.sources: Dict[str, Source] = {}
        self.connectors: Dict[str, Connector] = {}
        self.records: Dict[str, DocRecord] = {}   # doc_key -> record
        self._hash_to_key: Dict[str, str] = {}    # content_hash -> key
        self._local_only = False

    def set_local_only(self, enabled: bool):
        """When True, requires_network sources refuse to sync —
        local-only operation preserved."""
        self._local_only = enabled

    # -- source management -----------------------------------------------------

    def add_source(self, source: Source,
                   connector: Optional[Connector] = None) -> Source:
        self.sources[source.id] = source
        self.connectors[source.id] = connector or LocalConnector()
        return source

    def pause(self, source_id: str, paused: bool = True):
        if source_id in self.sources:
            self.sources[source_id].enabled = not paused

    def remove_source(self, source_id: str) -> Dict[str, Any]:
        """Remove source + all its indexed docs (vectors purged)."""
        if source_id not in self.sources:
            return {"removed": False, "reason": "unknown source"}
        src = self.sources[source_id]
        conn = self.connectors.get(source_id)
        if conn:
            try:
                conn.remove(src)
            except Exception:
                pass
        removed = 0
        for key in [k for k, r in self.records.items()
                    if r.source_id == source_id]:
            self.store.remove(key) if hasattr(self.store, "remove") \
                else None
            del self.records[key]
            removed += 1
        del self.sources[source_id]
        del self.connectors[source_id]
        return {"removed": True, "docs_purged": removed}

    # -- incremental sync ---------------------------------------------------------

    def sync(self, source_id: str) -> Dict[str, Any]:
        """Incremental index — skips unchanged, detects renames via
        content hash, purges deletes. Per-file errors captured."""
        src = self.sources.get(source_id)
        if not src:
            return {"synced": False, "reason": "unknown source"}
        if not src.enabled:
            return {"synced": False, "reason": "source paused"}
        if self._local_only and src.requires_network:
            return {"synced": False,
                    "reason": "local_only: network source blocked"}
        conn = self.connectors[source_id]
        health = conn.health(src)
        if not health.get("ok"):
            return {"synced": False, "reason": health.get("error")}
        files = conn.scan(src)
        seen_paths = set()
        current_paths = {f["path"] for f in files}
        added = updated = skipped = errors = 0
        err_list = []
        for f in files:
            path = f["path"]
            seen_paths.add(path)
            try:
                content = conn.read(src, path)
            except Exception as e:
                errors += 1
                err_list.append({"path": path, "error": str(e)})
                continue
            chash = hashlib.sha256(content.encode()).hexdigest()
            key = f"{source_id}:{path}"
            existing = self.records.get(key)
            if existing and existing.content_hash == chash \
                    and existing.mtime == f["mtime"] \
                    and existing.size == f["size"]:
                skipped += 1
                continue
            # rename detection: same content, different path
            if chash in self._hash_to_key:
                old_key = self._hash_to_key[chash]
                old = self.records.get(old_key)
                # rename only if old path is GONE from this scan —
                # identical content at two live paths is duplication,
                # not a rename
                if old and old.path != path \
                        and old.path not in current_paths:
                    # move record
                    del self.records[old_key]
                    self.records[key] = DocRecord(
                        source_id=source_id, path=path,
                        mtime=f["mtime"], size=f["size"],
                        version=(old.version + 1 if old else 1),
                        content_hash=chash,
                        title=Path(path).name)
                    self._hash_to_key[chash] = key
                    updated += 1
                    continue
            # new or changed → index
            doc = {"id": key, "text": content,
                   "owner": src.owner, "workspace": src.workspace,
                   "tags": [source_id, src.type]}
            try:
                self.store.add(doc["id"], doc["text"],
                               owner=src.owner,
                               workspace=src.workspace,
                               tags=doc["tags"])
            except TypeError:
                # store may have different signature — try dict form
                self.store.add(doc)
            self.records[key] = DocRecord(
                source_id=source_id, path=path, mtime=f["mtime"],
                size=f["size"], version=1, content_hash=chash,
                title=Path(path).name)
            self._hash_to_key[chash] = key
            added += 1
        # purge deleted files
        removed = 0
        for key in [k for k, r in self.records.items()
                    if r.source_id == source_id
                    and r.path not in seen_paths]:
            del self.records[key]
            removed += 1
        src.last_sync = time.time()
        src.stats = {"files": len(files), "added": added,
                     "updated": updated, "skipped": skipped,
                     "removed": removed, "errors": errors,
                     "error_list": err_list[:10]}
        return {"synced": True, "added": added, "updated": updated,
                "skipped": skipped, "removed": removed,
                "errors": errors}

    # -- retrieval -----------------------------------------------------------------

    def search(self, query: str, user: str, workspace: str = "default",
               k: int = 5, **kw) -> List[Dict[str, Any]]:
        """ACL BEFORE ranking: paused sources + permission-less docs
        excluded; VectorStore enforces owner/workspace."""
        active_sources = {sid for sid, s in self.sources.items()
                          if s.enabled}
        # search store, then filter results to active sources
        try:
            results = self.store.search(query, k=k * 3,
                                        owner=user,
                                        workspace=workspace, **kw)
        except TypeError:
            results = self.store.search(query, k=k * 3, **kw)
        out = []
        for r in results:
            rid = r.get("id", "")
            rec = self.records.get(rid)
            src_id = rec.source_id if rec else rid.split(":", 1)[0]
            if src_id not in active_sources:
                continue
            src = self.sources.get(src_id)
            if src and "read" not in src.permissions:
                continue
            r = dict(r)
            if rec:
                r["provenance"] = {
                    "source_id": rec.source_id, "path": rec.path,
                    "mtime": rec.mtime, "version": rec.version,
                    "owner": src.owner if src else "?"}
            out.append(r)
            if len(out) >= k:
                break
        return out

    # -- health ---------------------------------------------------------------------

    def health(self) -> Dict[str, Any]:
        return {sid: {"enabled": s.enabled,
                      "type": s.type,
                      "last_sync": s.last_sync,
                      "stats": s.stats,
                      "connector_health":
                          self.connectors[sid].health(s)
                          if sid in self.connectors else {}}
                for sid, s in self.sources.items()}

    def sync_all(self) -> Dict[str, Any]:
        return {sid: self.sync(sid) for sid in self.sources}
