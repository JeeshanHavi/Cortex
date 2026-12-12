"""Import/export & portability system.

Versioned, validated transfer of settings, conversation archives,
workflow defs, plugin manifests, model metadata, and approved memory.

Guarantees:
- Explicit schemas: FORMAT_VERSION + per-kind record validators.
- ``import_package`` defaults to DRY-RUN — preview conflicts/missing
  refs before anything touches disk.
- Imported data is UNTRUSTED: no code execution, plugins never
  auto-enable, secrets excluded unless explicit secure-ref export.
- Checksum = integrity only, NOT authenticity (documented).
- Rollback: pre-import snapshot restored on failure.
- Size caps reject oversized archives.
"""
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

FORMAT_VERSION = 1
MAX_PACKAGE_BYTES = 50 * 1024 * 1024      # 50MB
KINDS = ("settings", "conversations", "workflows", "plugins",
         "model_metadata", "memory")
SECRET_KEY_RE = __import__("re").compile(
    r"(?i)(api[_-]?key|token|secret|password|credential|private[_-]?key)")


class PortabilityError(Exception):
    pass


class SchemaError(PortabilityError):
    pass


@dataclass
class ImportResult:
    dry_run: bool
    kind: str
    total_records: int
    imported: int = 0
    skipped_duplicates: int = 0
    missing_refs: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    migrated: bool = False
    rolled_back: bool = False
    checksum_ok: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def _scrub_secrets(obj: Any) -> Any:
    """Remove secret-looking keys recursively."""
    if isinstance(obj, dict):
        return {k: ("***EXCLUDED***" if SECRET_KEY_RE.search(k)
                    else _scrub_secrets(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_secrets(i) for i in obj]
    return obj


def export_package(kind: str, records: List[Dict[str, Any]],
                   include_secrets: bool = False,
                   extra_meta: Optional[Dict] = None) -> Dict[str, Any]:
    """Build a versioned export package. Secrets scrubbed unless
    explicit include_secrets=True (secure-ref path is separate)."""
    if kind not in KINDS:
        raise PortabilityError(f"unknown kind '{kind}'")
    data = _scrub_secrets(records) if not include_secrets \
        else records
    pkg = {
        "format": "cortex-portability",
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "created": time.time(),
        "record_count": len(data),
        "records": data,
        "meta": extra_meta or {},
    }
    pkg["checksum"] = hashlib.sha256(
        json.dumps(data, sort_keys=True, default=str)
        .encode()).hexdigest()
    return pkg


def export_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    return export_package("settings", [settings])


def export_conversations(conv_list: List[Dict]) -> Dict[str, Any]:
    return export_package("conversations", conv_list)


def export_workflows(workflows: List[Dict]) -> Dict[str, Any]:
    return export_package("workflows", workflows)


def export_plugin_manifests(manifests: List[Dict]) -> Dict[str, Any]:
    """Plugin MANIFESTS only — never plugin code. Imported plugins
    are data until separately verified+installed via updater."""
    return export_package("plugins", manifests)


def export_model_metadata(models: List[Dict]) -> Dict[str, Any]:
    """Metadata only — weights are NOT portable via this system."""
    return export_package("model_metadata", models)


def export_memory(entries: List[Dict]) -> Dict[str, Any]:
    """Only user-approved memory records should be passed in."""
    return export_package("memory", entries)


# -- per-kind validators -------------------------------------------------------

def _v_settings(rec: Dict) -> List[str]:
    errs = []
    if not isinstance(rec, dict):
        return ["not an object"]
    if "settings" not in rec and len(rec) < 1:
        errs.append("empty settings record")
    return errs


def _v_conversations(rec: Dict) -> List[str]:
    errs = []
    for f in ("id",):
        if f not in rec:
            errs.append(f"missing '{f}'")
    return errs


def _v_workflows(rec: Dict) -> List[str]:
    errs = []
    if "name" not in rec:
        errs.append("missing 'name'")
    if "nodes" not in rec and "steps" not in rec:
        errs.append("missing 'nodes'/'steps'")
    return errs


def _v_plugins(rec: Dict) -> List[str]:
    errs = []
    for f in ("name", "version", "api_version", "publisher"):
        if f not in rec:
            errs.append(f"missing '{f}'")
    # manifest must NOT contain executable payloads
    for bad in ("code", "payload", "plugin_py", "__main__"):
        if bad in rec:
            errs.append(f"contains executable field '{bad}' — "
                        f"plugins import as data only")
    return errs


def _v_model_metadata(rec: Dict) -> List[str]:
    errs = []
    for f in ("name",):
        if f not in rec:
            errs.append(f"missing '{f}'")
    if "weights" in rec or "state_dict" in rec:
        errs.append("weights not portable via metadata export")
    return errs


def _v_memory(rec: Dict) -> List[str]:
    errs = []
    for f in ("key", "value"):
        if f not in rec:
            errs.append(f"missing '{f}'")
    return errs


VALIDATORS = {"settings": _v_settings, "conversations": _v_conversations,
              "workflows": _v_workflows, "plugins": _v_plugins,
              "model_metadata": _v_model_metadata,
              "memory": _v_memory}

# migration hooks: {kind: fn(old_version, records) -> records}
MIGRATIONS: Dict[str, Dict[int, Callable]] = {}


def import_package(pkg: Any, kind: Optional[str] = None,
                   dry_run: bool = True,
                   existing_keys: Optional[set] = None,
                   apply_fn: Optional[Callable] = None,
                   backup_dir: Optional[Path] = None
                   ) -> ImportResult:
    """Validate + optionally apply an export package.

    dry_run=True (default) → preview only, nothing written.
    apply_fn(records) -> applied_count — caller supplies the real
    writer; this module never guesses storage layout.
    """
    if isinstance(pkg, (str, Path)):
        raw = Path(pkg).read_bytes()
        if len(raw) > MAX_PACKAGE_BYTES:
            raise PortabilityError("package exceeds size limit")
        pkg = json.loads(raw)
    elif isinstance(pkg, dict):
        pass
    else:
        raise PortabilityError("package must be dict or path")
    if not isinstance(pkg, dict):
        raise SchemaError("package is not an object")
    if pkg.get("format") != "cortex-portability":
        raise SchemaError("not a cortex-portability package")
    fver = pkg.get("format_version")
    if fver != FORMAT_VERSION:
        # migration path
        mig = MIGRATIONS.get(pkg.get("kind", ""), {}).get(fver)
        if mig:
            try:
                pkg["records"] = mig(fver, pkg.get("records", []))
                pkg["format_version"] = FORMAT_VERSION
            except Exception as e:
                raise SchemaError(f"migration failed: {e}")
        else:
            raise SchemaError(
                f"unsupported format_version {fver} — no migration")
    k = kind or pkg.get("kind")
    if k not in KINDS:
        raise SchemaError(f"unknown kind '{k}'")
    records = pkg.get("records", [])
    if not isinstance(records, list):
        raise SchemaError("records not a list")
    # checksum = integrity, NOT authenticity
    expected = pkg.get("checksum")
    actual = hashlib.sha256(json.dumps(
        records, sort_keys=True, default=str).encode()).hexdigest()
    checksum_ok = (expected == actual) if expected else None
    res = ImportResult(dry_run=dry_run, kind=k,
                       total_records=len(records),
                       checksum_ok=checksum_ok)
    # validate each record
    validator = VALIDATORS[k]
    valid = []
    for i, rec in enumerate(records):
        errs = validator(rec if isinstance(rec, dict) else {})
        if errs:
            res.errors.append(f"record {i}: {'; '.join(errs)}")
        else:
            valid.append(rec)
    # dedup vs existing
    existing_keys = existing_keys or set()
    to_import = []
    for rec in valid:
        key = rec.get("id") or rec.get("key") or \
            rec.get("name") or json.dumps(rec, sort_keys=True)[:80]
        if key in existing_keys:
            res.skipped_duplicates += 1
            res.conflicts.append(f"duplicate: {key}")
        else:
            to_import.append(rec)
    # missing refs — records referencing ids not in package
    ref_fields = ("parent_id", "depends_on", "source_id",
                  "conversation_id")
    pkg_ids = {r.get("id") for r in valid if r.get("id")}
    for rec in to_import:
        for f in ref_fields:
            ref = rec.get(f)
            if ref and ref not in pkg_ids and \
                    ref not in existing_keys:
                res.missing_refs.append(
                    f"{rec.get('id', '?')}.{f} -> {ref}")
    res.imported = len(to_import) if not dry_run else 0
    if dry_run:
        res.imported = 0
        return res
    if apply_fn is None:
        res.errors.append("no apply_fn — cannot write")
        return res
    # apply with rollback — snapshot target to a SIBLING backup dir
    backup = None
    if backup_dir:
        target = Path(backup_dir)
        backup = target.parent / f".{target.name}.pre_import"
        try:
            if target.exists():
                if backup.exists():
                    shutil.rmtree(backup)
                shutil.copytree(target, backup)
        except Exception as e:
            res.errors.append(f"backup failed: {e}")
            backup = None
    try:
        applied = apply_fn(to_import)
        res.imported = applied if isinstance(applied, int) else \
            len(to_import)
    except Exception as e:
        res.errors.append(f"apply failed: {e}")
        if backup and backup.exists():
            try:
                if Path(backup_dir).exists():
                    shutil.rmtree(backup_dir)
                shutil.copytree(backup, backup_dir)
                shutil.rmtree(backup)
                res.rolled_back = True
            except Exception as e2:
                res.errors.append(f"rollback failed: {e2}")
    return res
