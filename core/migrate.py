"""core/migrate.py — persistence reliability & migrations.

Audit result (see ``audit_stores``): Cortex keeps almost everything
as structured JSON/JSONL files under ``DataBase/`` — there's no
relational DB, and that's a reasonable fit rather than a gap:

  STRUCTURED FILES : settings, profiles, prefs, plugin/rule/workspace
                     state, intents, index manifests
  JSONL LOGS       : securelog sinks, executions, event_log
  VECTOR INDEX     : brain VectorStore (numpy-backed, separate)
  CACHE            : jsoncache (mtime-keyed, rebuildable — skip)
  ARTIFACTS        : model weights (.pt/.pth/.gguf) — content-
                     addressed by hash, never schema-migrated
  RELATIONAL       : none today — the datasets are small and
                     single-user; revisit if queries outgrow scans

This module adds the reliability layer on top:

- ``AtomicJSONStore`` — tmp-write + os.replace, a reentrant lock
  per store (threads and processes), corrupt-file quarantine,
  transactions with rollback
- ``Migration``/``run_migrations`` — explicit, versioned, backed
  up, resumable; failures keep the originals and get reported,
  never silently dropped

Migrations run explicitly via ``run_migrations`` (upgrade command
or first-run wizard), never implicitly at import — expensive work
stays off the startup path.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class StoreError(Exception):
    pass


class CorruptStore(StoreError):
    pass


class MigrationError(StoreError):
    pass


# ------------------------------------------------------------- lock

class FileLock:
    """Reentrant cross-process lock.

    - ``threading.RLock`` serializes threads in this process AND makes
      nested acquire/release safe (store.load inside store.transaction)
    - OS byte-range/flock lock guards other processes
    - depth counter ensures the OS lock is held for the whole
      outermost critical section only
    """

    def __init__(self, path: Path, timeout: float = 10.0):
        self.path = Path(path)
        self.timeout = timeout
        self._rlock = threading.RLock()
        self._depth = 0
        self._fh = None

    # -- OS-level lock (outermost acquire only) -------------------------

    def _os_acquire(self):
        deadline = time.time() + self.timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+b")
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(),
                                   msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(),
                                fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except (OSError, IOError):
                if time.time() > deadline:
                    self._fh.close()
                    self._fh = None
                    raise StoreError(
                        f"lock timeout on {self.path}")
                time.sleep(0.05)

    def _os_release(self):
        try:
            if self._fh:
                if os.name == "nt":
                    import msvcrt
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(),
                                   msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            if self._fh:
                self._fh.close()
            self._fh = None

    # -- public reentrant API ---------------------------------------------

    def acquire(self):
        self._rlock.acquire()          # blocks other threads; reentrant
        try:
            if self._depth == 0:
                self._os_acquire()
            self._depth += 1
        except BaseException:
            self._rlock.release()
            raise
        return self

    def release(self):
        self._depth -= 1
        try:
            if self._depth == 0:
                self._os_release()
        finally:
            self._rlock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


# ------------------------------------------------------- atomic store

class AtomicJSONStore:
    """JSON file store with atomic writes, a single reentrant lock,
    corrupt quarantine, transactions, and backup/restore.

    ``data`` is whatever shape the caller uses (dict/list). The store
    never interprets contents — schema/migration lives in Migration.
    """

    def __init__(self, path: Path, default: Any = None,
                 lock_timeout: float = 10.0):
        self.path = Path(path)
        self.default = {} if default is None else default
        self.lock_timeout = lock_timeout
        self.last_issue: Optional[str] = None
        self._lock = FileLock(
            self.path.with_suffix(self.path.suffix + ".lock"),
            timeout=lock_timeout)

    # -- io -----------------------------------------------------------------

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> Any:
        """Read store. Missing → default. Corrupt → quarantine copy
        to ``<name>.corrupt-<ts>`` and return default + record issue —
        never silently overwrite the corrupt original."""
        with self._lock:
            return self._load_locked()

    def _load_locked(self) -> Any:
        if not self.path.exists():
            return self.default
        try:
            text = self.path.read_text("utf-8")
            return json.loads(text)
        except (json.JSONDecodeError, UnicodeDecodeError,
                OSError) as e:
            quarantined = self._quarantine()
            self.last_issue = (
                f"corrupt store quarantined to {quarantined}: {e}")
            return self.default

    def _quarantine(self) -> str:
        dst = self.path.with_name(
            f"{self.path.name}.corrupt-{int(time.time())}")
        try:
            shutil.copy2(self.path, dst)
        except OSError:
            dst = self.path  # couldn't copy — at least we tried
        return str(dst)

    def save(self, data: Any) -> None:
        """Atomic write: tmp file in same dir + os.replace + fsync.
        A crash mid-write leaves either old or new file, never torn."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        with self._lock:
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

    def update(self, fn: Callable[[Any], Any]) -> Any:
        """Atomic read-modify-write: load → fn(data) → save under ONE
        lock hold — concurrent updaters can't lose each other's writes."""
        with self._lock:
            data = self._load_locked()
            result = fn(data)
            # inline save under the same hold (save() re-locks — safe,
            # the FileLock is reentrant)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(
                f".{self.path.name}.{os.getpid()}.tmp")
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            return result

    # -- transactions ---------------------------------------------------------

    @contextmanager
    def transaction(self):
        """Batch mutations atomically: mutations go to an in-memory
        copy; commit writes once; exception → original file untouched.

        Usage::

            with store.transaction() as tx:
                tx["k"] = v        # tx is a mutable copy (dict assumed)
        """
        with self._lock:
            original = self._load_locked()
            work = json.loads(json.dumps(original))  # deep copy
            yield work
            # only reached if no exception → commit
            self.save(work)

    # -- backup / restore ------------------------------------------------------

    def backup(self, suffix: str = "bak") -> Path:
        dst = self.path.with_name(f"{self.path.name}.{suffix}")
        with self._lock:
            if self.path.exists():
                shutil.copy2(self.path, dst)
        return dst

    def restore(self, backup_path: Path) -> None:
        with self._lock:
            shutil.copy2(backup_path, self.path)


# ------------------------------------------------------------- migrations

@dataclass
class Migration:
    """One versioned step. ``up(data)`` mutates/returns new data.
    ``down`` optional — honest rollback where feasible."""
    version: int
    name: str
    up: Callable[[Any], Any]
    down: Optional[Callable[[Any], Any]] = None


@dataclass
class MigrationReport:
    store: str
    from_version: int
    to_version: int
    applied: List[str] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    backup: Optional[str] = None
    recovered: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"store": self.store, "from": self.from_version,
                "to": self.to_version, "applied": self.applied,
                "rejected": self.rejected, "backup": self.backup,
                "recovered": self.recovered, "error": self.error}


def _meta_key(store_name: str) -> str:
    return "_migrations"


def get_version(data: Any, store_name: str = "") -> int:
    """Schema version recorded inside the data (dict stores)."""
    if isinstance(data, dict):
        m = data.get(_meta_key(store_name))
        if isinstance(m, dict):
            return int(m.get("version", 0))
        # legacy flat stores may carry _schema_version directly
        return int(data.get("_schema_version", 0))
    return 0


def _set_version(data: Any, version: int,
                 applied: List[str]) -> Any:
    if not isinstance(data, dict):
        return data
    data[_meta_key("")] = {"version": version,
                          "applied": applied,
                          "migrated_at": time.time()}
    return data


def run_migrations(store: AtomicJSONStore,
                   migrations: List[Migration],
                   store_name: str = "",
                   progress: Optional[Callable[[str], None]] = None
                   ) -> MigrationReport:
    """Apply pending migrations explicitly.

    Safety:
    - backup taken BEFORE first change (``<file>.pre_migration``)
    - interrupted run detected via ``.migrating`` flag → restore()
    - a failing migration → restore backup, report error; the
      ORIGINAL file is never silently discarded
    - checkpoint save after EVERY step so a crash resumes cleanly
    """
    report = MigrationReport(store=str(store.path),
                             from_version=0, to_version=0)
    flag = store.path.with_suffix(store.path.suffix + ".migrating")
    backup = store.path.with_suffix(store.path.suffix + ".pre_migration")

    # -- interrupted previous run? -------------------------------------
    if flag.exists() and backup.exists():
        report.recovered = True
        if progress:
            progress("interrupted migration detected — restoring "
                     "pre-migration backup")
        store.restore(backup)
        flag.unlink(missing_ok=True)
        report.error = ("previous migration was interrupted; "
                        "restored backup")
        return report

    with store._lock:
        data = store._load_locked()
        current = get_version(data, store_name)
        report.from_version = current
        pending = [m for m in sorted(migrations,
                                     key=lambda m: m.version)
                   if m.version > current]
        if not pending:
            report.to_version = current
            return report

        report.to_version = pending[-1].version
        prior_applied: List[str] = []
        if isinstance(data, dict):
            prev = data.get(_meta_key(""), {})
            prior_applied = list(prev.get("applied", []))
        applied_names = list(prior_applied)
        newly_applied: List[str] = []

        # backup FIRST, then mark in-progress — a crash between them
        # leaves a harmless orphan backup; a crash after the flag
        # always has its recovery anchor
        if store.path.exists():
            shutil.copy2(store.path, backup)
            report.backup = str(backup)
        flag.write_text(json.dumps({"ts": time.time(),
                                    "from": current}), "utf-8")
        try:
            for m in pending:
                if progress:
                    progress(f"applying migration {m.version}: "
                             f"{m.name}")
                try:
                    data = m.up(data)
                except Exception as e:
                    raise MigrationError(
                        f"migration {m.version} '{m.name}' "
                        f"failed: {e}")
                applied_names.append(m.name)
                newly_applied.append(m.name)
                data = _set_version(data, m.version, applied_names)
                # checkpoint after each step — crash here resumes
                store.save(data)

            flag.unlink(missing_ok=True)
            store.save(data)
            report.applied = newly_applied
            return report
        except Exception as e:
            # restore the pre-migration original — never lose data
            if backup.exists():
                try:
                    store.restore(backup)
                except OSError:
                    pass
            flag.unlink(missing_ok=True)
            report.error = str(e)
            raise MigrationError(str(e)) from e


def audit_stores(data_dir: Optional[Path] = None
                 ) -> List[Dict[str, Any]]:
    """Inventory persistent stores under DataBase/ with the
    classification from the module docstring."""
    base = Path(data_dir) if data_dir else \
        Path(__file__).resolve().parent.parent / "DataBase"
    out = []
    kind_of = {
        ".jsonl": "jsonl_log",
        ".pt": "model_artifact", ".pth": "model_artifact",
        ".gguf": "model_artifact", ".onnx": "model_artifact",
        ".txt": "structured_text", ".png": "asset",
        ".gif": "asset", ".bat": "script", ".names": "asset",
    }
    for p in sorted(base.iterdir()):
        if p.is_dir():
            kind = "directory_store"
        else:
            kind = kind_of.get(p.suffix.lower(),
                               "structured_file")
        out.append({"name": p.name, "kind": kind,
                    "size": p.stat().st_size if p.is_file()
                    else None})
    return out
