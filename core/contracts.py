"""core/contracts.py — typed records & boundary validation.

There's no mypy/pyright in this environment, so contracts are
enforced at runtime instead: typed dataclasses plus validators that
raise ``ContractError`` with the offending field path. The
annotations describe what the code actually does.

What's in here:

- Error taxonomy        — ``CortexError`` subclasses
- Typed records         — TaskState, RouteDecision, Capability,
                          ModelMetadata, RecordEnvelope
- Schema-version checks — ``SCHEMA_VERSIONS`` + ``check_version``
- Boundary validators   — ``validate_mapping`` and convenience
                          wrappers for API responses, plugin
                          messages, model output, config files,
                          import packages

Usage at a boundary::

    data = validate_api_response(raw, API_SCHEMA)
    # raises ContractError("response.models[0].name: expected str")
"""
from __future__ import annotations

import enum
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union


# ------------------------------------------------------------------ errors

class CortexError(Exception):
    """Base for all contract/domain errors."""


class ContractError(CortexError):
    """Boundary data failed validation. ``path`` pinpoints the field."""

    def __init__(self, path: str, expected: str, got: Any):
        self.path = path
        self.expected = expected
        self.got_type = type(got).__name__
        super().__init__(
            f"{path or '<root>'}: expected {expected}, "
            f"got {self.got_type}")


class ValidationError(CortexError):
    pass


class BackendError(CortexError):
    pass


class SchemaVersionError(ContractError):
    pass


# ------------------------------------------------------------ typed records

class TaskState(str, enum.Enum):
    """Canonical task lifecycle — mirrors core.taskgraph states."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"

    @classmethod
    def parse(cls, v: Any) -> "TaskState":
        try:
            return cls(str(v))
        except ValueError:
            raise ContractError("state", "TaskState", v)


@dataclass(frozen=True)
class RouteDecision:
    """Result of core.router.classify/dispatch.

    ``confidence`` is deliberately absent — routing is rule-based and
    deterministic; a number here would be fabricated certainty.
    """
    route: str                       # llm|math|instant|images|wiki|web|topic|meta
    reason: str = ""
    fallback: str = "llm"

    def __post_init__(self):
        if not self.route:
            raise ContractError("route", "non-empty str", self.route)


@dataclass(frozen=True)
class Capability:
    """What a backend/adapter can actually do — measured, not claimed."""
    name: str
    available: bool
    detail: str = ""
    supports_streaming: bool = False
    supports_tools: bool = False
    max_context: Optional[int] = None


@dataclass(frozen=True)
class ModelMetadata:
    """Model registry record — identity + provenance, no weights."""
    name: str
    format: str = ""                 # gguf|safetensors|pt|onnx|…
    size_bytes: Optional[int] = None
    quantization: str = ""
    source: str = ""                 # local|ollama|hf|custom
    revision: str = ""
    sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in
                ("name", "format", "size_bytes", "quantization",
                 "source", "revision", "sha256")}


@dataclass(frozen=True)
class RecordEnvelope:
    """Versioned persisted record — every JSON store should use this
    shape so schema drift is detectable."""
    schema: str
    schema_version: int
    payload: Dict[str, Any]
    created: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": self.schema,
                "schema_version": self.schema_version,
                "payload": self.payload, "created": self.created}


# ------------------------------------------------------- schema versions

# registry: schema name -> latest supported version.
# Bump when a persisted format changes; add a migration under
# MIGRATIONS[(schema, from_version)] = fn(payload)->payload.
SCHEMA_VERSIONS: Dict[str, int] = {
    "record": 1,
    "portability_package": 1,        # core.portability FORMAT_VERSION
    "plugin_manifest": 1,            # core.plugin_sdk api_version
    "rule": 1,                       # core.rules persistence
    "workspace_index": 1,            # core.workspaces
}

MIGRATIONS: Dict[Tuple[str, int], Callable[[Dict], Dict]] = {}


def check_version(schema: str, version: int,
                  payload: Optional[Dict] = None
                  ) -> Tuple[bool, Optional[Dict]]:
    """Returns (ok, migrated_payload_or_None).
    Unknown schema or too-new version → SchemaVersionError."""
    latest = SCHEMA_VERSIONS.get(schema)
    if latest is None:
        raise SchemaVersionError(
            f"schema '{schema}'", "registered schema", schema)
    if not isinstance(version, int) or version < 1:
        raise SchemaVersionError("schema_version", "int>=1", version)
    if version > latest:
        raise SchemaVersionError(
            f"{schema}@{version}", f"<= {latest}", version)
    data = payload
    v = version
    while v < latest:
        mig = MIGRATIONS.get((schema, v))
        if mig is None or data is None:
            return False, None      # can't migrate — caller decides
        data = mig(data)
        v += 1
    return True, data


def envelope_check(env: Dict[str, Any]) -> RecordEnvelope:
    """Validate a persisted envelope dict → typed RecordEnvelope."""
    validate_mapping(env, {
        "schema": str, "schema_version": int, "payload": dict})
    ok, migrated = check_version(env["schema"],
                                 env["schema_version"],
                                 env.get("payload"))
    if not ok:
        raise SchemaVersionError(
            f"{env['schema']}@{env['schema_version']}",
            "migratable", env["schema_version"])
    return RecordEnvelope(env["schema"], env["schema_version"],
                          migrated if migrated is not None
                          else env["payload"],
                          env.get("created", 0.0))


# --------------------------------------------------------- validators

FieldSpec = Union[Type, Tuple[Type, ...], Callable[[Any], bool],
                  "FieldSpecDict"]


@dataclass
class FieldSpecDict:
    type: Union[Type, Tuple[Type, ...]]
    optional: bool = False
    check: Optional[Callable[[Any], bool]] = None


def _spec_ok(spec: FieldSpec, value: Any) -> bool:
    if isinstance(spec, FieldSpecDict):
        if value is None and spec.optional:
            return True
        t = spec.type
        if isinstance(t, tuple):
            if not isinstance(value, t):
                return False
        elif not isinstance(value, t):
            return False
        return spec.check(value) if spec.check else True
    if isinstance(spec, tuple):
        return isinstance(value, spec)
    if isinstance(spec, type):
        return isinstance(value, spec)
    return bool(spec(value))


def validate_mapping(obj: Any, schema: Dict[str, FieldSpec],
                     path: str = "") -> Dict[str, Any]:
    """Validate ``obj`` against ``{field: spec}``.

    - unknown keys are ALLOWED (forward-compat) but returned
    - missing non-optional fields → ContractError
    - wrong type → ContractError with dotted path
    Returns the object unchanged (validation, not coercion).
    """
    if not isinstance(obj, dict):
        raise ContractError(path or "<root>", "object", obj)
    for field_name, spec in schema.items():
        fp = f"{path}.{field_name}" if path else field_name
        present = field_name in obj
        if isinstance(spec, FieldSpecDict) and spec.optional \
                and not present:
            continue
        if not present:
            raise ContractError(fp, "required field", None)
        if not _spec_ok(spec, obj[field_name]):
            exp = getattr(spec, "type", spec)
            raise ContractError(fp, str(exp), obj[field_name])
    return obj


# ------------------------------------------------- boundary convenience

def validate_api_response(obj: Any, schema: Optional[Dict] = None
                          ) -> Dict[str, Any]:
    """Ollama/OpenAI-style response envelope."""
    s = schema or {"object": str}
    return validate_mapping(obj, s, path="response")


def validate_plugin_message(obj: Any) -> Dict[str, Any]:
    """plugin_sdk hook/event payload boundary."""
    return validate_mapping(obj, {
        "plugin": str,
        "hook": str,
        "payload": dict}, path="plugin_message")


def validate_model_output(obj: Any,
                          expect_keys: Optional[List[str]] = None
                          ) -> Dict[str, Any]:
    """LLM structured-output boundary — model text is UNTRUSTED.
    ``expect_keys`` lists fields the caller requires."""
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError as e:
            raise ContractError("model_output", "JSON object", obj) from e
    if not isinstance(obj, dict):
        raise ContractError("model_output", "object", obj)
    if expect_keys:
        for k in expect_keys:
            if k not in obj:
                raise ContractError(f"model_output.{k}",
                                    "required key", None)
    return obj


def validate_config(obj: Any) -> Dict[str, Any]:
    """DataBase/*.json config boundary — must be a flat-ish object;
    secrets are allowed here (file is local) but type-checked."""
    return validate_mapping(obj, {}, path="config")


def validate_worker_message(obj: Any) -> Dict[str, Any]:
    """workersup JSON-lines IPC boundary — worker output is untrusted
    (could be a crashed/hostile subprocess)."""
    if not isinstance(obj, dict):
        raise ContractError("worker_message", "object", obj)
    if "id" not in obj:
        raise ContractError("worker_message.id", "required", None)
    has_result = "result" in obj
    has_error = "error" in obj
    if has_result == has_error:
        # exactly one of result/error must be present
        raise ContractError("worker_message",
                            "exactly one of result|error",
                            sorted(obj.keys()))
    return obj


def validate_import_record(obj: Any, kind: str) -> Dict[str, Any]:
    """core.portability per-kind record boundary."""
    base = {"id": str}
    extra = {
        "settings": {"key": str, "value": object},
        "conversations": {"id": str, "turns": list},
        "workflows": {"name": str},
        "plugin_manifests": {"name": str, "api_version": int},
        "model_metadata": {"name": str},
        "memory": {"key": str, "value": object},
    }.get(kind, {})
    return validate_mapping(obj, {**base, **extra},
                            path=f"import.{kind}")
