"""HardwareDetector — OS/runtime-level GPU inventory.

Collects physical GPU information through platform tools only; it never
claims inference compatibility. Adapters decide whether a detected GPU
is usable by their backend.

Windows: WMI via PowerShell ``Get-CimInstance Win32_VideoController``
works without admin and covers NVIDIA/AMD/Intel uniformly.
Linux/macOS: falls back to ``lspci``/``system_profiler`` where present,
else returns an empty inventory with diagnostics.
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
from typing import Dict, List, Optional

from compute.models import GpuDevice

_IS_WIN = platform.system() == "Windows"

_VENDOR_MAP = [
    ("nvidia", "NVIDIA"), ("amd", "AMD"), ("advanced micro", "AMD"),
    ("ati", "AMD"), ("intel", "Intel"), ("radeon", "AMD"),
]

# Heuristics for integrated vs discrete when the OS doesn't say.
_INTEGRATED_HINTS = ("uhd", "iris", "hd graphics", "vega", "apu", "radeon(tm) graphics")
_DISCRETE_HINTS = ("geforce", "rtx", "gtx", "quadro", "radeon rx", "radeon pro",
                   "arc a", "radeon vii", "instinct")


def _vendor_of(name: str) -> str:
    low = name.lower()
    for needle, vendor in _VENDOR_MAP:
        if needle in low:
            return vendor
    return "Unknown"


def _is_integrated(name: str, adapter_ram_mb: Optional[int]) -> Optional[bool]:
    low = name.lower()
    if any(h in low for h in _DISCRETE_HINTS):
        return False
    if any(h in low for h in _INTEGRATED_HINTS):
        return True
    # Tiny "VRAM" figures on Windows WMI usually mean shared-memory iGPU
    if adapter_ram_mb is not None and adapter_ram_mb < 512:
        return True
    return None


def _run(cmd: List[str], timeout: int = 15) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout)
        return out.stdout if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_mb(value) -> Optional[int]:
    """WMI AdapterRAM is bytes as a (sometimes signed) integer."""
    try:
        mb = int(value) // (1024 * 1024)
        return mb if mb > 0 else None
    except (TypeError, ValueError):
        return None


def _wmi_video_controllers() -> List[GpuDevice]:
    """Windows: query Win32_VideoController via PowerShell CIM."""
    ps = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterRAM,DriverVersion,PNPDeviceID | "
        "ConvertTo-Json -Compress"
    )
    out = _run(["powershell", "-NoProfile", "-Command", ps])
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]
    devices = []
    for i, row in enumerate(data):
        name = str(row.get("Name") or "Unknown GPU")
        pnp = str(row.get("PNPDeviceID") or "")
        # PCI\VEN_10DE = NVIDIA, 1002 = AMD, 8086 = Intel
        ven = pnp.upper()
        vendor = ("NVIDIA" if "VEN_10DE" in ven else
                  "AMD" if "VEN_1002" in ven or "VEN_1022" in ven else
                  "Intel" if "VEN_8086" in ven else _vendor_of(name))
        ram = _parse_mb(row.get("AdapterRAM"))
        integrated = _is_integrated(name, ram)
        # iGPUs report a few MB of "dedicated" RAM in WMI — that's carve-out
        # bookkeeping, not real VRAM. Report shared/unknown instead.
        if integrated and ram is not None and ram < 1024:
            ram = None
        devices.append(GpuDevice(
            device_id=pnp or f"gpu-{i}",
            name=name, vendor=vendor,
            vram_total_mb=ram,
            is_integrated=integrated,
            driver_version=str(row.get("DriverVersion") or "") or None,
            raw={"source": "wmi"},
        ))
    return devices


def _lspci_video() -> List[GpuDevice]:
    if not shutil.which("lspci"):
        return []
    out = _run(["lspci", "-nn"])
    devices = []
    for line in (out or "").splitlines():
        if "VGA" not in line and "3D controller" not in line:
            continue
        m = re.search(r"([0-9a-f:.]+)\s+VGA", line)
        name = line.split(":", 1)[-1].strip()
        devices.append(GpuDevice(
            device_id=m.group(1).strip() if m else f"gpu-{len(devices)}",
            name=name, vendor=_vendor_of(name), is_integrated=None,
            raw={"source": "lspci"},
        ))
    return devices


def _macos_video() -> List[GpuDevice]:
    if platform.system() != "Darwin" or not shutil.which("system_profiler"):
        return []
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=20)
    try:
        data = json.loads(out or "{}")
    except json.JSONDecodeError:
        return []
    devices = []
    for g in data.get("SPDisplaysDataType", []):
        for chip in g.get("spdisplays_displays", []):
            name = chip.get("_name", "Unknown GPU")
            devices.append(GpuDevice(
                device_id=name.lower().replace(" ", "-"), name=name,
                vendor="Apple" if "apple" in name.lower() else _vendor_of(name),
                vram_total_mb=chip.get("spdisplays_vram"),
                is_integrated=True,
                driver_version=chip.get("spdisplays_revision"),
                raw={"source": "system_profiler"},
            ))
    return devices


def detect_gpus() -> tuple[List[GpuDevice], List[str]]:
    """Return (devices, diagnostics). Never raises."""
    diagnostics: List[str] = []
    try:
        if _IS_WIN:
            devices = _wmi_video_controllers()
            if not devices:
                diagnostics.append("WMI video controller query returned nothing")
        elif platform.system() == "Darwin":
            devices = _macos_video()
        else:
            devices = _lspci_video()
        if not devices:
            diagnostics.append("No GPU inventory source produced results")
        return devices, diagnostics
    except Exception as e:  # detection must never crash the app
        return [], [f"Hardware detection failed: {e}"]


# ---------------------------------------------------------------------------
# Backend-specific presence probes (runtime availability, not hardware)
# ---------------------------------------------------------------------------

def has_command(name: str) -> bool:
    return shutil.which(name) is not None


def command_version(name: str) -> Optional[str]:
    out = _run([name, "--version"], timeout=10)
    if out:
        return out.strip().splitlines()[0][:120]
    return None
