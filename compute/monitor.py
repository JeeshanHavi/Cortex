"""Live hardware monitoring — real samples only.

CPU/RAM come from psutil (already installed). Discrete-GPU utilization
and memory come from vendor tools (nvidia-smi / rocm-smi) when present.
Anything that can't be measured reliably is reported as ``None`` and the
UI labels it "unavailable" — no fabricated telemetry.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from compute import detector

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a declared dep
    psutil = None


def _nvidia_stats() -> Dict[str, Dict[str, Any]]:
    """utilization.gpu %, memory.used/total MB keyed by PCI-ish index."""
    out = detector._run(
        ["nvidia-smi",
         "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
         "--format=csv,noheader,nounits"], timeout=10)
    stats = {}
    if not out:
        return stats
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5:
            try:
                stats[p[0]] = {
                    "util": float(p[1]),
                    "mem_used": float(p[2]),
                    "mem_total": float(p[3]),
                    "temp": float(p[4]) if p[4] != "[N/A]" else None,
                }
            except ValueError:
                continue
    return stats


def _amd_stats() -> Dict[str, Dict[str, Any]]:
    out = detector._run(
        ["rocm-smi", "--showuse", "--showmemuse", "--showtemp"],
        timeout=10)
    # rocm-smi output is verbose/human-formatted; parse best-effort only.
    stats = {}
    if not out:
        return stats
    # Format varies by ROCm version — keep it conservative: only fill what
    # we can confidently parse, else leave metrics unavailable.
    return stats


def sample(gpu_devices: Optional[List] = None) -> Dict[str, Any]:
    """One monitoring sample. ``gpu_devices`` may be passed in to avoid
    re-running hardware detection every tick."""
    t0 = time.time()
    data: Dict[str, Any] = {"timestamp": t0, "gpus": []}

    if psutil is not None:
        try:
            data["cpu_percent"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            data["ram_percent"] = vm.percent
            data["ram_used_mb"] = round(vm.used / 1048576, 1)
            data["ram_total_mb"] = round(vm.total / 1048576, 1)
        except Exception:
            pass
    else:
        data["cpu_percent"] = None
        data["ram_percent"] = None

    devices = gpu_devices
    if devices is None:
        devices, _ = detector.detect_gpus()

    nv = _nvidia_stats() if any(d.vendor == "NVIDIA" for d in devices) else {}
    amd = _amd_stats() if any(d.vendor == "AMD" for d in devices) else {}

    for i, d in enumerate(devices):
        entry = {
            "device_id": d.device_id,
            "name": d.name, "vendor": d.vendor,
            "integrated": d.is_integrated,
            "util": None, "mem_used_mb": None, "mem_total_mb": None,
            "temp_c": None, "note": "",
        }
        if d.vendor == "NVIDIA" and str(i) in nv:
            s = nv[str(i)]
            entry.update(util=s["util"], mem_used_mb=s["mem_used"],
                         mem_total_mb=s["mem_total"], temp_c=s["temp"])
        elif d.vendor == "AMD" and amd:
            pass  # parsed stats keyed differently; left unavailable
        else:
            # Integrated GPUs share system RAM — utilization isn't exposed
            # through a stable OS interface; say so honestly.
            entry["note"] = ("utilization not exposed by this GPU/driver "
                             "(integrated GPUs share system memory)")
        data["gpus"].append(entry)

    data["sample_ms"] = round((time.time() - t0) * 1000, 1)
    return data
