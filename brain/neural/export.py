"""DNN inference export & runtime portability.

Separates the training representation (PyTorch checkpoint) from inference
representations:

- ``export_portable`` — weights-only artifact (``.npz`` + manifest) runnable
  by a pure-NumPy adapter with no torch dependency. This is the portable
  baseline that works on any machine with numpy.
- ``export_onnx`` — optional ONNX export; honestly reports
  ``onnx_not_installed`` when the package is absent rather than faking it.
- ``verify_equivalence`` — compares native vs exported outputs on
  representative inputs within defined tolerances. Task-level accuracy is
  explicitly separate from numerical agreement.
- ``bench`` — load time, latency, throughput, peak memory.
- ``promote`` — gate: an exported artifact only becomes production-eligible
  after verification passes. The native torch path is always preserved as
  fallback.
"""
import hashlib
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

SCHEMA_VERSION = 1
MANIFEST_NAME = "model.manifest.json"
WEIGHTS_NAME = "model_weights.npz"

# Ops the portable NumPy adapter implements — mirrors DeepNeuralNet's
# eval-mode forward pass. Dropout is a no-op at inference.
_PORTABLE_OPS = ["linear", "batchnorm", "relu"]


class ExportError(Exception):
    pass


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _state_to_arrays(model) -> Dict[str, np.ndarray]:
    """Flatten state_dict into portable numpy arrays."""
    arrays = {}
    for name, t in model.state_dict().items():
        arrays[name.replace(".", "__")] = t.detach().cpu().numpy()
    return arrays


def _arrays_to_state(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k.replace("__", "."): v for k, v in arrays.items()}


# ---------------------------------------------------------------------------
# Portable export (weights + manifest — no torch needed at inference)
# ---------------------------------------------------------------------------

def export_portable(model, out_dir: str,
                    tags: Optional[List[str]] = None,
                    preprocessing: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    """Export model weights + metadata to a portable artifact directory.

    Returns manifest dict. Raises ExportError on invalid model.
    """
    arrays = _state_to_arrays(model)
    if not arrays:
        raise ExportError("model has no parameters")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # input/output schema from module structure
    first_linear = next((k for k in arrays if k.endswith("l1__weight")), None)
    if first_linear is None:
        raise ExportError("unrecognized architecture: no l1 weight")
    input_size = int(arrays[first_linear].shape[1])
    hidden = int(arrays[first_linear].shape[0])
    out_w = arrays.get("l5__weight")
    if out_w is None:
        raise ExportError("unrecognized architecture: no l5 weight")
    num_classes = int(out_w.shape[0])

    weights_path = out / WEIGHTS_NAME
    np.savez(weights_path, **arrays)   # deterministic given same arrays

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "format": "cortex-portable-npz",
        "architecture": "mlp_bn_relu_dropout",
        "ops": _PORTABLE_OPS,
        "input": {"name": "bag_of_words", "shape": [None, input_size],
                  "dtype": "float32"},
        "output": {"name": "logits", "shape": [None, num_classes],
                   "dtype": "float32"},
        "dims": {"input_size": input_size, "hidden_size": hidden,
                 "num_classes": num_classes},
        "preprocessing": preprocessing or {
            "steps": ["tokenize", "stem", "remove_punctuation",
                      "bag_of_words"],
            "note": "uses brain.neural.language_processor functions",
        },
        "label_mapping": tags or [],
        "weights_file": WEIGHTS_NAME,
        "weights_sha256": _sha256_array(
            np.concatenate([v.ravel() for v in arrays.values()])),
        "per_tensor_sha256": {k: _sha256_array(v) for k, v in arrays.items()},
        "framework": {"trained_with": "pytorch",
                      "inference_requires": "numpy"},
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2),
                                     encoding="utf-8")
    return manifest


def load_manifest(artifact_dir: str) -> Dict[str, Any]:
    m = json.loads((Path(artifact_dir) / MANIFEST_NAME).read_text(
        encoding="utf-8"))
    if m.get("schema_version") != SCHEMA_VERSION:
        raise ExportError(f"unsupported schema_version "
                          f"{m.get('schema_version')}")
    return m


def verify_integrity(artifact_dir: str) -> Dict[str, Any]:
    """Re-hash weights and compare to manifest — detects corruption."""
    manifest = load_manifest(artifact_dir)
    z = np.load(Path(artifact_dir) / WEIGHTS_NAME)
    arrays = {k: z[k] for k in z.files}
    flat = np.concatenate([v.ravel() for v in arrays.values()])
    actual = _sha256_array(flat)
    ok = actual == manifest["weights_sha256"]
    return {"ok": ok, "expected": manifest["weights_sha256"],
            "actual": actual, "n_tensors": len(arrays)}


def check_compatibility(manifest: Dict[str, Any],
                        required_ops: Optional[List[str]] = None
                        ) -> Dict[str, Any]:
    """Check whether an inference target supports this artifact."""
    missing = [op for op in (required_ops or manifest["ops"])
               if op not in _PORTABLE_OPS]
    return {
        "compatible": not missing,
        "supported_ops": _PORTABLE_OPS,
        "missing_ops": missing,
        "diagnostics": ("all ops supported by numpy adapter" if not missing
                        else f"unsupported ops: {missing}"),
    }


# ---------------------------------------------------------------------------
# Inference adapters
# ---------------------------------------------------------------------------

class PortableInference:
    """Pure-NumPy inference — no torch required. Preserves native fallback
    semantics: eval-mode BatchNorm (running stats), dropout skipped."""

    def __init__(self, artifact_dir: str):
        self.dir = Path(artifact_dir)
        self.manifest = load_manifest(self.dir)
        integ = verify_integrity(self.dir)
        if not integ["ok"]:
            raise ExportError("artifact integrity check failed")
        z = np.load(self.dir / WEIGHTS_NAME)
        self.w = _arrays_to_state({k: z[k] for k in z.files})
        self.tags = self.manifest.get("label_mapping", [])
        # PyTorch BatchNorm default eps; not a state_dict buffer so it is
        # not exported — 1e-5 matches nn.BatchNorm1d default.
        self._bn_eps = 1e-5

    def _bn(self, name: str, x: np.ndarray) -> np.ndarray:
        # PyTorch eval-mode BN: (x - running_mean)/sqrt(var+eps)*w + b
        mean = self.w[f"{name}.running_mean"]
        var = self.w[f"{name}.running_var"]
        w = self.w[f"{name}.weight"]
        b = self.w[f"{name}.bias"]
        return (x - mean) / np.sqrt(var + self._bn_eps) * w + b

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (batch, input_size) float32 → logits (batch, classes)."""
        x = x.astype(np.float32)
        for i in (1, 2, 3, 4):
            x = x @ self.w[f"l{i}.weight"].T + self.w[f"l{i}.bias"]
            x = self._bn(f"bn{i}", x) if f"bn{i}.weight" in self.w else x
            x = np.maximum(x, 0)          # ReLU; dropout = no-op in eval
        return x @ self.w["l5.weight"].T + self.w["l5.bias"]

    def predict(self, bag: np.ndarray) -> str:
        """bag: 1-D BoW vector → intent tag."""
        logits = self.forward(bag.reshape(1, -1))
        idx = int(np.argmax(logits[0]))
        return self.tags[idx] if idx < len(self.tags) else str(idx)


def native_predict_fn(model, all_words, tags):
    """Adapter wrapping the existing neural_node.predict path."""
    def _fn(bag: np.ndarray) -> np.ndarray:
        import torch
        t = torch.from_numpy(bag.reshape(1, -1).astype(np.float32))
        model.eval()
        with torch.no_grad():
            return model(t).numpy()
    return _fn


# ---------------------------------------------------------------------------
# ONNX export — optional, honest about availability
# ---------------------------------------------------------------------------

def export_onnx(model, out_path: str,
                sample_input: Optional[np.ndarray] = None
                ) -> Dict[str, Any]:
    """Export to ONNX if the package is installed. Otherwise returns a
    structured unavailable result — never fakes success."""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as e:
        return {"ok": False, "format": "onnx",
                "reason": "onnx_not_installed",
                "diagnostics": f"{e.name} not installed — install "
                               f"'onnx' + 'onnxruntime' to enable ONNX "
                               f"export. Portable NPZ export is unaffected.",
                "fallback": "portable-npz"}
    if sample_input is None:
        # infer input size from first Linear weight
        w = next(p for n, p in model.named_parameters()
                 if n.endswith("l1.weight"))
        sample_input = np.zeros((1, w.shape[1]), dtype=np.float32)
    try:
        import torch
        model.eval()
        dummy = torch.from_numpy(sample_input)
        torch.onnx.export(model, dummy, out_path,
                          input_names=["bag_of_words"],
                          output_names=["logits"], opset_version=17)
        return {"ok": True, "format": "onnx", "path": out_path,
                "diagnostics": "exported; verify with verify_equivalence"}
    except Exception as e:
        return {"ok": False, "format": "onnx", "reason": "export_failed",
                "diagnostics": str(e), "fallback": "portable-npz"}


# ---------------------------------------------------------------------------
# Equivalence verification & benchmarking
# ---------------------------------------------------------------------------

def verify_equivalence(native_fn: Callable[[np.ndarray], np.ndarray],
                       exported_fn: Callable[[np.ndarray], np.ndarray],
                       samples: List[np.ndarray],
                       atol: float = 1e-4, rtol: float = 1e-3
                       ) -> Dict[str, Any]:
    """Compare native vs exported outputs on representative inputs.

    Reports numerical agreement (max abs diff, allclose rate) AND argmax
    agreement (prediction-level). Task-level accuracy is separate — this
    only proves the exported artifact computes the same function.
    """
    if not samples:
        raise ExportError("no samples provided")
    max_diff = 0.0
    allclose_n = 0
    argmax_agree = 0
    per_sample = []
    for s in samples:
        a = np.asarray(native_fn(s), dtype=np.float64)
        b = np.asarray(exported_fn(s), dtype=np.float64)
        if a.shape != b.shape:
            return {"ok": False, "reason": "shape_mismatch",
                    "native_shape": list(a.shape),
                    "exported_shape": list(b.shape)}
        diff = float(np.abs(a - b).max())
        close = bool(np.allclose(a, b, atol=atol, rtol=rtol))
        agree = bool(np.argmax(a) == np.argmax(b))
        max_diff = max(max_diff, diff)
        allclose_n += close
        argmax_agree += agree
        per_sample.append({"max_abs_diff": diff, "allclose": close,
                           "argmax_agree": agree})
    n = len(samples)
    return {
        "ok": max_diff <= max(atol, rtol) and argmax_agree == n,
        "max_abs_diff": max_diff,
        "allclose_rate": allclose_n / n,
        "argmax_agreement": argmax_agree / n,
        "tolerance": {"atol": atol, "rtol": rtol},
        "per_sample": per_sample,
        "note": "numerical agreement only — run task-level eval "
                "(brain/evaluation.py) separately for accuracy",
    }


def bench(predict_fn: Callable[[np.ndarray], Any],
          samples: List[np.ndarray],
          load_fn: Optional[Callable[[], Any]] = None,
          warmup: int = 3) -> Dict[str, Any]:
    """Benchmark: load time, latency p50/p95, throughput, peak memory."""
    load_ms = None
    if load_fn is not None:
        tracemalloc.start()
        t0 = time.perf_counter()
        obj = load_fn()
        load_ms = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        obj = None
        peak = 0

    fn = predict_fn if obj is None else (
        lambda s: predict_fn(obj, s) if callable(predict_fn) else None)
    for s in samples[:warmup]:
        fn(s)
    lat = []
    tracemalloc.start()
    t0 = time.perf_counter()
    for s in samples:
        t1 = time.perf_counter()
        fn(s)
        lat.append((time.perf_counter() - t1) * 1000)
    total_ms = (time.perf_counter() - t0) * 1000
    _, peak2 = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lat.sort()
    n = len(lat)
    return {
        "load_ms": load_ms,
        "latency_ms": {"p50": lat[n // 2] if n else 0,
                       "p95": lat[int(n * 0.95)] if n else 0,
                       "min": lat[0] if n else 0,
                       "max": lat[-1] if n else 0},
        "throughput_qps": (n / (total_ms / 1000)) if total_ms else 0,
        "peak_memory_mb": max(peak, peak2) / 1e6,
        "n_samples": n,
    }


# ---------------------------------------------------------------------------
# Promotion gate — exported artifact only replaces native after verification
# ---------------------------------------------------------------------------

def promote(verification: Dict[str, Any],
            bench_native: Dict[str, Any],
            bench_exported: Dict[str, Any],
            max_slowdown: float = 2.0) -> Dict[str, Any]:
    """Decide whether an exported artifact may become the inference path.

    Requires: equivalence ok AND exported not >max_slowdown× slower than
    native. Otherwise keep native (always the reliable fallback).
    """
    reasons = []
    if not verification.get("ok"):
        reasons.append("equivalence check failed")
    pn = bench_native.get("latency_ms", {}).get("p50", 0)
    pe = bench_exported.get("latency_ms", {}).get("p50", 0)
    if pn and pe and pe > pn * max_slowdown:
        reasons.append(f"exported {pe/pn:.1f}× slower than native")
    return {
        "promote": not reasons,
        "reasons": reasons or ["equivalence verified, performance acceptable"],
        "fallback": "native torch inference always preserved",
    }
