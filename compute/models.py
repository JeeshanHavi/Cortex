"""Typed data structures for the compute subsystem."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class BackendKind(str, enum.Enum):
    CPU = "cpu"
    NVIDIA_CUDA = "nvidia_cuda"
    AMD_ROCM = "amd_rocm"
    VULKAN = "vulkan"
    INTEL_OPENVINO = "intel_openvino"
    INTEL_SYCL = "intel_sycl"


class Availability(str, enum.Enum):
    """Honest backend availability states — never inferred from hardware
    names alone."""
    AVAILABLE = "available"                    # runtime + hardware present
    NO_HARDWARE = "no_hardware"                # backend OK, no compatible GPU
    MISSING_DEPENDENCY = "missing_dependency"  # SDK/driver/tool absent
    UNSUPPORTED = "unsupported"                # platform/backend combo impossible
    ERROR = "error"                            # detection itself failed


@dataclass
class GpuDevice:
    """A physical GPU as reported by the OS/runtime inventory."""
    device_id: str            # stable-ish id (e.g. PCI bus id or index key)
    name: str
    vendor: str               # "NVIDIA" | "AMD" | "Intel" | ...
    vram_total_mb: Optional[int] = None   # dedicated VRAM; None if shared/unknown
    vram_used_mb: Optional[int] = None
    is_integrated: Optional[bool] = None
    driver_version: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def memory_label(self) -> str:
        if self.vram_total_mb is None:
            return "shared memory" if self.is_integrated else "memory unknown"
        return f"{self.vram_total_mb / 1024:.1f} GB VRAM"


@dataclass
class BackendStatus:
    """Result of probing one backend adapter."""
    kind: BackendKind
    label: str
    availability: Availability
    detail: str = ""                       # human-readable reason
    devices: List[GpuDevice] = field(default_factory=list)
    capabilities: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        return self.availability == Availability.AVAILABLE and bool(self.devices)


@dataclass
class ComputeSelection:
    """Persisted user selection (see compute/settings.py)."""
    mode: str = "auto"            # auto | manual | cpu_only
    backend: str = "auto"         # BackendKind value or "auto"
    device_id: str = ""           # GpuDevice.device_id, "" = best/first
    cpu_threads: int = 0          # 0 = runtime default
    fallback_to_cpu: bool = True
    runtime: str = "auto"         # ollama | lmstudio | auto


@dataclass
class RuntimeInfo:
    """Status of a local inference runtime (Ollama / LM Studio)."""
    name: str
    reachable: bool
    base_url: str
    detail: str = ""
    supports_device_selection: bool = False
    env_controls: Dict[str, str] = field(default_factory=dict)
