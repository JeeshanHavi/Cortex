"""compute/placement.py — heterogeneous compute placement.

Honest scope: this runtime (Ollama) does NOT expose tensor splitting,
layer placement, or multi-GPU partitioning APIs. What IS implementable:
device-topology report, compatibility validation, memory-capacity
estimates, transfer-cost estimates, and placement PLANS that map to
what the runtime can actually do (single-device selection, CPU vs GPU
preference via OLLAMA params). Multi-device tensor splitting is
reported as UNSUPPORTED unless a runtime explicitly provides it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

# interconnect bandwidth estimates GB/s — labeled ESTIMATES
_PCIE_GEN = {3: 8.0, 4: 16.0, 5: 32.0}   # x16 approx
_NUVLINK_BW = 50.0                        # GB/s aggregate estimate


def topology() -> Dict[str, Any]:
    """Device topology report from existing detector/backends."""
    try:
        from compute import detector, backends
        devices = detector.detect_gpus() if hasattr(
            detector, "detect_gpus") else []
        statuses = backends.BackendRegistry().probe_all(devices) \
            if devices else []
    except Exception as e:
        return {"devices": [], "error": str(e)[:200],
                "note": "detector unavailable"}
    return {"devices": [d.to_dict() if hasattr(d, "to_dict") else
                        vars(d) for d in devices],
            "backends": [{"kind": getattr(s, "kind", "?"),
                          "available": getattr(s, "available", None)}
                         for s in statuses],
            "cpu": {"threads": __import__("os").cpu_count()}}


def validate_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Check a placement plan against runtime capability. Rejects
    tensor-splitting plans for runtimes that don't support them."""
    runtime = plan.get("runtime", "ollama")
    strategy = plan.get("strategy", "single")
    reasons = []
    supported = {"single": True, "cpu_only": True,
                 "gpu_preferred": True, "cpu_gpu_split": False,
                 "multi_gpu_split": False, "tensor_parallel": False}
    # ollama: single-device only; no layer/tensor split API
    if runtime == "ollama":
        for k in ("cpu_gpu_split", "multi_gpu_split", "tensor_parallel"):
            supported[k] = False
    ok = supported.get(strategy, False)
    if not ok:
        reasons.append(
            f"strategy '{strategy}' unsupported by {runtime} — "
            "no tensor/layer partitioning API; use single-device")
    # memory capacity check
    devs = plan.get("devices", [])
    need_mb = plan.get("model_mb", 0)
    for d in devs:
        cap = d.get("mem_mb") or d.get("vram_mb")
        if cap and need_mb > cap * 0.9:
            reasons.append(f"{d.get('name','?')}: model {need_mb}MB "
                           f">90% of {cap}MB capacity")
    return {"ok": ok and not reasons, "reasons": reasons,
            "strategy": strategy, "runtime": runtime,
            "verified": False,
            "note": "plan validated statically — actual device "
                    "assignment needs runtime verification"}


def transfer_cost_estimate(model_mb: float, layers_split: int,
                           interconnect: str = "pcie4",
                           direction: str = "cpu_to_gpu") -> Dict[str, Any]:
    """ESTIMATE of split overhead — labeled, never presented as measured.
    Splitting only pays off if compute savings > transfer+synchronization."""
    bw = _PCIE_GEN.get(4 if "pcie4" in interconnect else
                       3 if "pcie3" in interconnect else 5, 16.0)
    if "nvlink" in interconnect:
        bw = _NUVLINK_BW
    # fraction of weights crossing the bus per token ≈ split share
    bytes_xfer = model_mb * 1024 * 1024 * (layers_split / 100.0)
    seconds = bytes_xfer / (bw * 1e9)
    return {"est_transfer_s": round(seconds, 4),
            "est_label": "ESTIMATE",
            "interconnect_bw_gbs": bw,
            "verdict": ("split likely NOT worth it — transfer cost "
                        "exceeds benefit on this interconnect"
                        if seconds > 0.05 else
                        "split may be viable — measure before adopting"),
            "recommendation": "keep single-device unless measured "
                              "benefit exceeds transfer+synchronization"}


def recommend(top: Dict[str, Any], model_mb: float) -> Dict[str, Any]:
    """Placement recommendation — conservative: single fastest device
    with capacity wins unless split provably helps."""
    devs = [d for d in top.get("devices", [])
            if (d.get("mem_mb") or d.get("vram_mb") or 0) > model_mb * 1.1]
    if not devs:
        return {"plan": "cpu_fallback", "reason": "no device has "
                "capacity for model + overhead"}
    # prefer discrete GPU > iGPU > CPU (heuristic, labeled)
    def score(d):
        n = (d.get("name") or "").lower()
        if "intel" in n or d.get("integrated"):
            return 1
        if d.get("vendor") == "NVIDIA" or "nvidia" in n or "radeon" in n:
            return 3
        return 2
    best = max(devs, key=score)
    return {"plan": "single_device", "device": best.get("name"),
            "reason": "single-device placement — no measured split "
                      "benefit; avoids transfer overhead",
            "alternatives": [d.get("name") for d in devs
                             if d is not best]}
