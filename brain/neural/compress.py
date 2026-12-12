"""DNN quantization & model-compression laboratory.

Experimental compression for the custom MLP (DeepNeuralNet). All methods
operate on deep copies — the original checkpoint is never modified.

Supported methods (validated for this architecture on CPU torch):

- ``prune``        — unstructured magnitude pruning of Linear weights.
                     Real sparsity → smaller storage if sparse format used.
- ``dynamic_int8`` — torch.ao.quantization.quantize_dynamic (Linear→int8).
                     NOTE: torch.ao.quantization is deprecated upstream in
                     favor of torchao pt2e; works today, migration documented.
- ``weight_int8``  — per-output-channel symmetric int8 weight-only
                     quantization. No calibration data needed (weights only,
                     activations stay fp32). Portable — pairs with
                     brain/neural/export.py artifact format.
- ``svd_lowrank``  — truncated SVD per Linear weight; stores factors.
                     Fidelity = relative Frobenius error.

Explicitly unsupported (honest diagnostics, not fake results):
- ``static`` / ``qat`` — activation quantization requires calibration data
  distribution matching inference inputs and graph fusion (BN+ReLU
  folding); not implemented for this module. Reported as unsupported
  with the reason, per spec's "do not assume all methods apply".

Every experiment records its full config for reproducibility, evaluates on
a held-out split, and can only be promoted to production if accuracy
regression stays within threshold and outputs are finite.
"""
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

MAX_ACCURACY_REGRESSION = 0.02   # absolute accuracy drop allowed
MIN_EVAL_SAMPLES = 20


class CompressError(Exception):
    pass


def _torch():
    import torch
    return torch


def _params_f32_bytes(model) -> int:
    t = _torch()
    return sum(p.numel() * 4 for p in model.parameters())


def _linear_weights(model) -> List[Tuple[str, Any]]:
    t = _torch()
    return [(n, p) for n, p in model.named_parameters()
            if isinstance(p, t.nn.Parameter) and p.ndim == 2
            and n.startswith(("l",))]


def accuracy(logits_fn: Callable[[np.ndarray], np.ndarray],
             x: np.ndarray, y: np.ndarray) -> float:
    """Top-1 accuracy of a logits-producing callable on eval data."""
    if len(x) < MIN_EVAL_SAMPLES:
        raise CompressError(f"need >= {MIN_EVAL_SAMPLES} eval samples")
    correct = 0
    for i in range(0, len(x), 64):
        xb = x[i:i + 64].astype(np.float32)
        logits = np.asarray(logits_fn(xb))
        if not np.isfinite(logits).all():
            raise CompressError("non-finite logits during eval")
        correct += int((logits.argmax(1) == y[i:i + 64]).sum())
    return correct / len(x)


def latency_p50(model, x: np.ndarray, n: int = 50) -> float:
    """Median single-sample forward latency in ms (eval mode, no_grad)."""
    t = _torch()
    model.eval()
    xb = x[:n].astype(np.float32)
    with t.no_grad():
        for i in range(min(5, len(xb))):
            model(t.from_numpy(xb[i:i + 1]))
        ts = []
        for i in range(len(xb)):
            t0 = time.perf_counter()
            model(t.from_numpy(xb[i:i + 1]))
            ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2] if ts else 0.0


# ---------------------------------------------------------------------------
# Compression methods — each returns (artifact_model_or_weights, meta)
# ---------------------------------------------------------------------------

def prune(model, sparsity: float = 0.5) -> Dict[str, Any]:
    """Unstructured magnitude pruning on Linear weights.

    Returns pruned deepcopy + sparsity stats. Storage saving assumes a
    sparse format; dense size unchanged — reported honestly.
    """
    if not 0 < sparsity < 1:
        raise CompressError("sparsity must be in (0,1)")
    t = _torch()
    m = copy.deepcopy(model)
    total = zeroed = 0
    with t.no_grad():
        for name, p in _linear_weights(m):
            w = p.data.abs().flatten()
            k = int(w.numel() * sparsity)
            if k <= 0:
                continue
            thresh = w.kthvalue(w.numel() - k + 1).values
            mask = p.data.abs() >= thresh
            p.data *= mask.float()
            total += p.numel()
            zeroed += int((~mask).sum())
    return {"model": m, "sparsity": zeroed / max(total, 1),
            "nonzero_frac": 1 - zeroed / max(total, 1),
            "dense_bytes": _params_f32_bytes(m),
            "note": "dense storage unchanged; savings require sparse "
                    "serialization (not yet implemented)"}


def dynamic_int8(model) -> Dict[str, Any]:
    """torch dynamic quantization — Linear weights → int8 at runtime."""
    t = _torch()
    m = copy.deepcopy(model)
    try:
        q = t.ao.quantization.quantize_dynamic(
            m, {t.nn.Linear}, dtype=t.qint8)
    except Exception as e:
        raise CompressError(f"dynamic quantization failed: {e}")
    return {"model": q, "method": "dynamic_int8",
            "note": "torch.ao.quantization deprecated upstream; "
                    "migration path is torchao pt2e"}


def weight_int8(model) -> Dict[str, Any]:
    """Per-output-channel symmetric int8 weight-only quantization.

    Quantizes each 2-D Linear weight to int8 + fp32 scale per output
    channel; dequantized reconstruction is returned for evaluation.
    Biases and BN params stay fp32. Size ≈ 4× smaller for weights.
    """
    t = _torch()
    m = copy.deepcopy(model)
    scales = {}
    qweights = {}
    with t.no_grad():
        for name, p in _linear_weights(m):
            w = p.data.float()
            # per-output-channel (dim 0) symmetric quant
            amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = amax / 127.0
            q = (w / scale).round().clamp(-128, 127)
            scales[name] = scale
            # integral values kept as float for the record; the int8
            # storage estimate counts 1 byte/weight below
            qweights[name] = q
            # store dequantized weights for the reconstructed model
            p.data = (q * scale).to(p.dtype)
    fp32 = _params_f32_bytes(model)
    int8_bytes = sum(q.numel() for q in qweights.values()) + \
        sum(s.numel() * 4 for s in scales.values())
    return {"model": m, "scales": scales, "qweights": qweights,
            "size_fp32": fp32, "size_int8_est": int8_bytes,
            "compression_ratio": fp32 / max(int8_bytes, 1),
            "note": "weights-only; activations remain fp32; no "
                    "calibration data required"}


def svd_lowrank(model, rank_frac: float = 0.5) -> Dict[str, Any]:
    """Truncated SVD per Linear weight → low-rank factors.

    Reconstructs weights from top-k singular components; reports
    relative Frobenius error as fidelity metric.
    """
    t = _torch()
    m = copy.deepcopy(model)
    errors = []
    total_orig = total_recon = 0.0
    with t.no_grad():
        for name, p in _linear_weights(m):
            w = p.data.float()
            U, S, Vh = t.linalg.svd(w, full_matrices=False)
            k = max(1, int(S.numel() * rank_frac))
            recon = (U[:, :k] * S[:k]) @ Vh[:k, :]
            errors.append(float((w - recon).norm() / w.norm().clamp(min=1e-8)))
            p.data = recon.to(p.dtype)
            total_orig += float(w.norm())
            total_recon += float(recon.norm())
    return {"model": m, "rank_frac": rank_frac,
            "mean_rel_frobenius_error": float(np.mean(errors)),
            "norm_ratio": total_recon / max(total_orig, 1e-8),
            "note": "storage = U,S,Vh factors; dense recompute until "
                    "a low-rank runtime exists"}


def unsupported(method: str) -> Dict[str, Any]:
    """Honest diagnostic for methods not valid for this architecture."""
    reasons = {
        "static": "activation quantization needs calibration data "
                  "matching inference BoW distribution + BN/ReLU graph "
                  "fusion; not implemented for DeepNeuralNet",
        "qat": "quantization-aware training requires a fused "
               "fake-quant training loop; not implemented",
        "pruning_structured": "structured (channel) pruning changes "
                              "tensor shapes → breaks manifest schema; "
                              "unstructured magnitude pruning only",
        "weight_sharing": "no embedding table in this MLP — nothing to "
                          "share",
    }
    return {"ok": False, "method": method,
            "reason": reasons.get(method, "not supported for this "
                                  "architecture/runtime"),
            "fallback": "try prune / dynamic_int8 / weight_int8 / "
                        "svd_lowrank"}


# ---------------------------------------------------------------------------
# Experiment tracking & promotion gate
# ---------------------------------------------------------------------------

class CompressionLab:
    """Runs compression experiments, persists results, gates promotion.

    The original checkpoint path is recorded and never written to —
    every candidate is a deepcopy evaluated independently.
    """

    def __init__(self, store_dir: str, original_ckpt: str,
                 max_regression: float = MAX_ACCURACY_REGRESSION):
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "experiments.json"
        self.original_ckpt = original_ckpt
        self.max_regression = max_regression
        self._experiments: Dict[str, Dict[str, Any]] = (
            json.loads(self.index_path.read_text())
            if self.index_path.exists() else {})

    def _save(self):
        self.index_path.write_text(json.dumps(self._experiments, indent=2))

    def run(self, method: str, model, x_eval: np.ndarray,
            y_eval: np.ndarray, config: Optional[Dict[str, Any]] = None
            ) -> Dict[str, Any]:
        """Execute one compression experiment end-to-end."""
        if method in ("static", "qat", "pruning_structured",
                      "weight_sharing"):
            return self._record({"method": method, "status": "unsupported",
                                 **unsupported(method)})

        t0 = time.perf_counter()
        if method == "prune":
            sparsity = (config or {}).get("sparsity", 0.5)
            res = prune(model, sparsity)
            cand = res["model"]
            meta = {"sparsity": res["sparsity"],
                    "dense_bytes": res["dense_bytes"]}
        elif method == "dynamic_int8":
            res = dynamic_int8(model)
            cand = res["model"]
            meta = {"note": res["note"]}
        elif method == "weight_int8":
            res = weight_int8(model)
            cand = res["model"]
            meta = {"compression_ratio": res["compression_ratio"],
                    "size_fp32": res["size_fp32"],
                    "size_int8_est": res["size_int8_est"]}
        elif method == "svd_lowrank":
            rf = (config or {}).get("rank_frac", 0.5)
            res = svd_lowrank(model, rf)
            cand = res["model"]
            meta = {"rank_frac": rf,
                    "mean_rel_frobenius_error":
                        res["mean_rel_frobenius_error"]}
        else:
            raise CompressError(f"unknown method: {method}")

        t = _torch()
        cand.eval()
        def logits_fn(xb):
            with t.no_grad():
                return cand(t.from_numpy(xb)).numpy()

        acc = accuracy(logits_fn, x_eval, y_eval)
        lat = latency_p50(cand, x_eval)
        elapsed = time.perf_counter() - t0

        exp_id = hashlib.sha256(
            f"{method}|{json.dumps(config or {}, sort_keys=True)}|"
            f"{elapsed}".encode()).hexdigest()[:12]
        rec = {
            "id": exp_id, "method": method, "config": config or {},
            "status": "evaluated",
            "original_ckpt": self.original_ckpt,
            "metrics": {
                "accuracy": acc, "latency_p50_ms": lat,
                "params_fp32_bytes": _params_f32_bytes(model),
                "elapsed_s": round(elapsed, 3), **meta,
            },
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._experiments[exp_id] = rec
        self._save()
        return rec

    def _record(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        rec.setdefault("id", hashlib.sha256(
            json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12])
        rec["status"] = rec.get("status", "recorded")
        self._experiments[rec["id"]] = rec
        self._save()
        return rec

    def compare(self, ids: Optional[List[str]] = None
                ) -> List[Dict[str, Any]]:
        """Side-by-side metrics for selected (or all) experiments."""
        sel = [self._experiments[i] for i in ids] if ids else \
            list(self._experiments.values())
        return sorted(sel, key=lambda r: r.get("metrics", {})
                      .get("accuracy", 0), reverse=True)

    def promote(self, exp_id: str, baseline_acc: float) -> Dict[str, Any]:
        """Gate: promote only if accuracy regression within threshold and
        the experiment was actually evaluated."""
        rec = self._experiments.get(exp_id)
        if rec is None:
            raise CompressError(f"unknown experiment {exp_id}")
        if rec["status"] != "evaluated":
            return {"promoted": False,
                    "reason": f"status={rec['status']} — only evaluated "
                              f"experiments can be promoted"}
        acc = rec["metrics"]["accuracy"]
        regression = baseline_acc - acc
        if regression > self.max_regression:
            return {"promoted": False,
                    "reason": f"accuracy regression {regression:.4f} "
                              f"> threshold {self.max_regression}"}
        rec["status"] = "promoted"
        rec["promoted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._save()
        return {"promoted": True, "accuracy": acc,
                "regression": regression,
                "note": "caller must still export artifact via "
                        "brain/neural/export.py and run task-level eval "
                        "before replacing the production checkpoint"}
