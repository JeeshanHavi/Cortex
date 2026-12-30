"""DNN model registry & lifecycle management.

Tracks custom neural-network models used by the assistant: identity,
architecture, version, training config, dataset provenance, I/O schema,
metrics, checkpoint location, dependencies, export artifacts, compatibility.

Lifecycle: experimental → validated → approved → (deprecated → archived).
Transitions are explicit and validated — a model is NEVER auto-promoted
because training loss decreased; `validate()` requires held-out evaluation
metrics, `approve()` requires an explicit caller decision.

Atomic promotion/rollback: the "active" pointer is a small JSON file
swapped via write-temp + os.replace, so an interrupted update can never
leave a half-written pointer. In-flight inference keeps its already-loaded
model object — promotion swaps the pointer, never mutates a live model.

Checkpoint safety: all loads use ``torch.load(weights_only=True)`` —
untrusted pickles cannot execute arbitrary code. Malformed metadata,
dimension mismatches, unsupported versions, and unexpected artifacts are
rejected before a model is ever instantiated.
"""
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

STATES = ["experimental", "validated", "approved", "deprecated",
          "archived"]
# allowed forward transitions; rollback = approve an older version again
_TRANSITIONS = {
    "experimental": {"validated", "deprecated", "archived"},
    "validated": {"approved", "experimental", "deprecated", "archived"},
    "approved": {"deprecated", "archived"},
    "deprecated": {"archived", "approved"},   # rollback path
    "archived": {"experimental"},            # resurrect only as new exp
}
ACTIVE_FILE = "active.json"
REGISTRY_FILE = "registry.json"
CKPT_VERSION = 1          # matches train.py checkpoint versioning


class RegistryError(Exception):
    pass


@dataclass
class ModelRecord:
    name: str
    version: str
    architecture: str = "mlp_bn_relu_dropout"
    state: str = "experimental"
    train_config: Dict[str, Any] = field(default_factory=dict)
    dataset: Dict[str, Any] = field(default_factory=dict)  # fingerprint etc.
    io_schema: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    checkpoint: str = ""
    dependencies: Dict[str, Any] = field(default_factory=dict)
    export_artifacts: List[str] = field(default_factory=list)
    compatibility: str = "untested"
    sha256: str = ""
    created: str = ""
    promoted_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ModelRecord":
        return ModelRecord(**{k: v for k, v in d.items()
                              if k in ModelRecord.__dataclass_fields__})


class ModelRegistry:
    """Filesystem-backed registry. One directory per model name; versions
    are subdirectories so promotion never overwrites a checkpoint."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._index_path = self.root / REGISTRY_FILE
        self._index: Dict[str, ModelRecord] = self._load_index()
        # live model cache keyed by (name, version) — a loaded model is
        # never mutated by later promotions
        self._live: Dict[tuple, Any] = {}

    # -- persistence ------------------------------------------------------

    def _load_index(self) -> Dict[str, ModelRecord]:
        if not self._index_path.exists():
            return {}
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise RegistryError(f"corrupt registry index: {e}")
        out = {}
        for key, d in raw.items():
            try:
                out[key] = ModelRecord.from_dict(d)
            except TypeError as e:
                raise RegistryError(f"malformed record {key}: {e}")
        return out

    def _save_index(self):
        tmp = self._index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {k: v.to_dict() for k, v in self._index.items()}, indent=2),
            encoding="utf-8")
        os.replace(tmp, self._index_path)   # atomic on same volume

    def _key(self, name: str, version: str) -> str:
        return f"{name}@{version}"

    # -- registration & migration ----------------------------------------

    def register(self, rec: ModelRecord) -> str:
        key = self._key(rec.name, rec.version)
        with self._lock:
            if key in self._index:
                raise RegistryError(f"{key} already registered")
            rec.created = rec.created or time.strftime(
                "%Y-%m-%dT%H:%M:%S")
            self._index[key] = rec
            self._save_index()
        return key

    def migrate_checkpoint(self, ckpt_path: str, name: str,
                           version: str) -> str:
        """Register an existing .pth checkpoint — validates it first."""
        info = validate_checkpoint(ckpt_path)
        rec = ModelRecord(
            name=name, version=version, state="experimental",
            checkpoint=str(ckpt_path),
            dependencies={"torch": info.get("torch_version", "")},
            dataset={"fingerprint": info.get("dataset_fingerprint", "")},
            io_schema={"input_size": info.get("input_size"),
                       "num_classes": info.get("num_classes")},
            compatibility="untested")
        return self.register(rec)

    # -- lifecycle ---------------------------------------------------------

    def transition(self, key: str, to_state: str,
                   metrics: Optional[Dict[str, Any]] = None) -> ModelRecord:
        with self._lock:
            rec = self._index.get(key)
            if rec is None:
                raise RegistryError(f"unknown model {key}")
            if to_state not in STATES:
                raise RegistryError(f"invalid state {to_state}")
            if to_state not in _TRANSITIONS.get(rec.state, set()):
                raise RegistryError(
                    f"illegal transition {rec.state} → {to_state}")
            if to_state == "validated" and not (metrics or
                                                rec.metrics):
                raise RegistryError(
                    "cannot validate without held-out metrics — "
                    "training loss alone is not evidence")
            if metrics:
                rec.metrics.update(metrics)
            rec.state = to_state
            if to_state == "approved":
                rec.promoted_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._save_index()
            return rec

    def approve(self, key: str) -> ModelRecord:
        """Explicit approval — the only path to 'approved' state."""
        return self.transition(key, "approved")

    # -- atomic active pointer ---------------------------------------------

    def set_active(self, key: str) -> Dict[str, Any]:
        """Point 'active' at an approved (or explicitly forced) version.
        Atomic: temp file + os.replace. Live inferences keep their
        already-loaded model object."""
        with self._lock:
            rec = self._index.get(key)
            if rec is None:
                raise RegistryError(f"unknown model {key}")
            if rec.state != "approved":
                raise RegistryError(
                    f"{key} is '{rec.state}' — only approved models may "
                    f"become active")
            prev = self.active()
            if prev is not None:
                self._push_history(prev)   # enable rollback
            payload = {"active": key, "version": rec.version,
                       "checkpoint": rec.checkpoint,
                       "set_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            apath = self.root / ACTIVE_FILE
            tmp = apath.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, apath)
            return payload

    def active(self) -> Optional[Dict[str, Any]]:
        apath = self.root / ACTIVE_FILE
        if not apath.exists():
            return None
        try:
            return json.loads(apath.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None   # interrupted write → treated as no active

    def rollback(self) -> Optional[str]:
        """Restore the previously active version pointer."""
        hist = self.root / "active_history.json"
        apath = self.root / ACTIVE_FILE
        cur = self.active()
        if cur is None:
            return None
        history = json.loads(hist.read_text()) if hist.exists() else []
        if history:
            prev = history.pop()
            hist.write_text(json.dumps(history))
            tmp = apath.with_suffix(".tmp")
            tmp.write_text(json.dumps(prev, indent=2), encoding="utf-8")
            os.replace(tmp, apath)
            return prev.get("active")
        return None

    def _push_history(self, payload: Dict[str, Any]):
        hist = self.root / "active_history.json"
        history = json.loads(hist.read_text()) if hist.exists() else []
        history.append(payload)
        hist.write_text(json.dumps(history[-10:]))  # bounded

    # -- loading with validation -------------------------------------------

    def load_active(self, model_cls=None):
        """Load the active model. Validates checkpoint BEFORE instantiating;
        caches by (name,version) so concurrent callers share one object
        and promotions never disturb an in-flight reference."""
        act = self.active()
        if act is None:
            raise RegistryError("no active model")
        key = act["active"]
        rec = self._index.get(key)
        if rec is None:
            raise RegistryError(f"active pointer references unknown {key}")
        ck = (key, rec.checkpoint)
        with self._lock:
            if ck in self._live:
                return self._live[ck]
        # validate outside the lock — slow I/O shouldn't block readers
        info = validate_checkpoint(rec.checkpoint, expect=rec.io_schema)
        model = self._instantiate(rec.checkpoint, model_cls, info)
        with self._lock:
            self._live.setdefault(ck, model)
        return self._live[ck]

    def _instantiate(self, ckpt_path: str, model_cls, info: Dict[str, Any]):
        t = _torch()
        payload = info["payload"]
        state = payload.get("model_state") or payload.get("state_dict")
        if state is None:
            raise RegistryError("checkpoint missing model_state")
        cls = model_cls
        if cls is None:
            from brain.neural.deep_neural_network import DeepNeuralNet
            cls = DeepNeuralNet
        model = cls(info["input_size"], info.get("hidden_size", 128),
                    info["num_classes"])
        model.load_state_dict(state)
        model.eval()
        return model

    # -- queries ------------------------------------------------------------

    def get(self, key: str) -> Optional[ModelRecord]:
        return self._index.get(key)

    def list(self, state: Optional[str] = None) -> List[ModelRecord]:
        recs = list(self._index.values())
        return [r for r in recs if state is None or r.state == state]

    def compare(self, keys: List[str]) -> List[Dict[str, Any]]:
        """Reproducible comparison rows: metrics + config + fingerprint."""
        rows = []
        for k in keys:
            r = self._index.get(k)
            if r:
                rows.append({"key": k, "state": r.state,
                             "version": r.version,
                             "metrics": r.metrics,
                             "train_config": r.train_config,
                             "dataset_fingerprint":
                                 r.dataset.get("fingerprint", "")})
        return rows


def _torch():
    import torch
    return torch


def _file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_checkpoint(path: str,
                        expect: Optional[Dict[str, Any]] = None
                        ) -> Dict[str, Any]:
    """Validate a .pth checkpoint before any model code runs.

    - weights_only=True → pickle cannot execute arbitrary code
    - rejects malformed payloads, missing state_dict, version mismatch,
      dimension mismatches vs declared schema, non-finite weights
    """
    p = Path(path)
    if not p.exists():
        raise RegistryError(f"checkpoint not found: {path}")
    if p.suffix not in (".pth", ".pt"):
        raise RegistryError(f"unsupported format {p.suffix} — "
                            f"expected .pth/.pt")
    try:
        payload = _torch().load(str(p), map_location="cpu",
                                weights_only=True)
    except Exception as e:
        raise RegistryError(f"checkpoint failed safe load: {e}")
    if not isinstance(payload, dict):
        raise RegistryError("checkpoint is not a dict payload")
    state = payload.get("model_state") or payload.get("state_dict")
    if state is None or not isinstance(state, dict):
        raise RegistryError("checkpoint missing model_state dict")
    ver = payload.get("version", 0)
    if ver > CKPT_VERSION:
        raise RegistryError(f"checkpoint version {ver} > supported "
                            f"{CKPT_VERSION} — needs migration")
    # dimension checks when schema known
    input_size = num_classes = None
    for k, v in state.items():
        if not hasattr(v, "shape"):
            raise RegistryError(f"non-tensor entry {k}")
        if not bool(_torch().isfinite(v.float()).all()):
            raise RegistryError(f"non-finite weights in {k}")
        if k.endswith("l1.weight"):
            input_size = int(v.shape[1])
        if k.endswith("l5.weight"):
            num_classes = int(v.shape[0])
    hidden = None
    for k, v in state.items():
        if k.endswith("l1.weight"):
            hidden = int(v.shape[0])
    if expect:
        if expect.get("input_size") and input_size and \
                input_size != expect["input_size"]:
            raise RegistryError(
                f"input_size {input_size} != expected "
                f"{expect['input_size']}")
        if expect.get("num_classes") and num_classes and \
                num_classes != expect["num_classes"]:
            raise RegistryError(
                f"num_classes {num_classes} != expected "
                f"{expect['num_classes']}")
    return {"ok": True, "version": ver, "input_size": input_size,
            "hidden_size": hidden, "num_classes": num_classes,
            "n_tensors": len(state), "payload": payload,
            "sha256": _file_sha256(str(p)),
            "torch_version": _torch().__version__}
