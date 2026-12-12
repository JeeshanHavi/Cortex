"""Backend adapters — one per compute technology.

A backend is *available* only when both its runtime/SDK and compatible
hardware are present. Hardware detection alone never marks a backend
available.

Adapters are intentionally thin: heavy inference engines (Ollama,
llama.cpp, PyTorch, OpenVINO) remain external processes/services; these
adapters probe and report what they can control.
"""

from __future__ import annotations

import os
import shutil
from typing import Dict, List, Optional

from compute import detector
from compute.models import (
    Availability, BackendKind, BackendStatus, GpuDevice,
)


class BackendAdapter:
    """Common interface every compute backend implements."""

    kind: BackendKind
    label: str
    # Which detector.vendor values this backend can drive
    target_vendors: tuple = ()

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        raise NotImplementedError

    def select_devices(self, status: BackendStatus,
                       device_id: str) -> List[GpuDevice]:
        """Resolve a persisted device_id to a concrete device list."""
        if not device_id:
            return list(status.devices)
        for d in status.devices:
            if d.device_id == device_id:
                return [d]
        return []

    def runtime_controls(self, device: GpuDevice) -> Dict[str, str]:
        """Environment variables / launcher hints that restrict this
        backend to ``device`` when the runtime supports it."""
        return {}


# ---------------------------------------------------------------------------
# CPU — always available, no hardware requirements
# ---------------------------------------------------------------------------

class CpuBackend(BackendAdapter):
    kind = BackendKind.CPU
    label = "CPU"

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        import platform
        cpu = GpuDevice(
            device_id="cpu", name=platform.processor() or "CPU",
            vendor="CPU", vram_total_mb=None, is_integrated=None,
            raw={"synthetic": True, "threads": os.cpu_count() or 0})
        return BackendStatus(
            kind=self.kind, label=self.label,
            availability=Availability.AVAILABLE,
            detail="Always available",
            devices=[cpu],
            capabilities={
                "threads": os.cpu_count() or 0,
                "simd": "runtime-dependent",
            },
        )

    def runtime_controls(self, device: GpuDevice) -> Dict[str, str]:
        return {}


# ---------------------------------------------------------------------------
# NVIDIA CUDA — needs an NVIDIA GPU + a CUDA-capable runtime
# ---------------------------------------------------------------------------

class NvidiaCudaBackend(BackendAdapter):
    kind = BackendKind.NVIDIA_CUDA
    label = "NVIDIA CUDA"
    target_vendors = ("NVIDIA",)

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        devices = [d for d in all_devices if d.vendor == "NVIDIA"]
        diag: List[str] = []

        # Prefer nvidia-smi as proof of a working driver.
        smi = detector._run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"], timeout=15)
        if not smi:
            diag.append("nvidia-smi not found — driver may be missing")

        # CUDA toolkit check
        toolkit = (os.environ.get("CUDA_PATH")
                   or shutil.which("nvcc") is not None)
        torch_xpu = False
        try:
            import torch  # type: ignore
            torch_xpu = bool(torch.cuda.is_available())
        except Exception:
            pass

        if not devices:
            return BackendStatus(
                kind=self.kind, label=self.label,
                availability=Availability.NO_HARDWARE,
                detail="No NVIDIA GPU detected",
                diagnostics=diag)

        # Enrich VRAM from nvidia-smi when WMI reported shared/small values
        if smi:
            for i, line in enumerate(smi.strip().splitlines()):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4 and i < len(devices):
                    try:
                        devices[i].vram_total_mb = int(parts[1])
                        devices[i].vram_used_mb = int(parts[2])
                        devices[i].driver_version = parts[3] or devices[i].driver_version
                    except ValueError:
                        pass

        has_runtime = bool(smi) or toolkit or torch_xpu
        if has_runtime:
            avail, detail = Availability.AVAILABLE, "CUDA-capable runtime detected"
            caps = {"compute_capability": "see nvidia-smi",
                    "env_device_mask": "CUDA_VISIBLE_DEVICES"}
        else:
            avail = Availability.MISSING_DEPENDENCY
            detail = ("NVIDIA GPU found but no CUDA runtime detected "
                      "(install CUDA toolkit or use a CUDA-enabled engine "
                      "such as Ollama/llama.cpp with CUDA)")
            caps = {}
        return BackendStatus(kind=self.kind, label=self.label,
                             availability=avail, detail=detail,
                             devices=devices, capabilities=caps,
                             diagnostics=diag)

    def runtime_controls(self, device: GpuDevice) -> Dict[str, str]:
        idx = device.device_id.rsplit("\\", 1)[-1]  # PCI path tail
        return {"CUDA_VISIBLE_DEVICES": idx}


# ---------------------------------------------------------------------------
# AMD ROCm / HIP
# ---------------------------------------------------------------------------

class AmdRocmBackend(BackendAdapter):
    kind = BackendKind.AMD_ROCM
    label = "AMD ROCm"
    target_vendors = ("AMD",)

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        devices = [d for d in all_devices if d.vendor == "AMD"]
        smi = detector.command_version("rocm-smi") or detector._run(
            ["rocm-smi", "--showproductname"], timeout=15)
        hipify = detector.has_command("hipcc")
        diag: List[str] = []

        if smi:
            avail, detail = Availability.AVAILABLE, "ROCm runtime detected"
            caps = {"env_device_mask": "ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES"}
        elif devices:
            avail = Availability.MISSING_DEPENDENCY
            detail = ("AMD GPU found but ROCm is not installed or not on "
                      "PATH (install ROCm for supported GPUs, or use Vulkan)")
            caps = {}
        else:
            avail = Availability.NO_HARDWARE
            detail = "No AMD GPU detected"
            caps = {}
        if not smi and devices:
            diag.append("rocm-smi/hipcc not found on PATH")
        return BackendStatus(kind=self.kind, label=self.label,
                             availability=avail, detail=detail,
                             devices=devices, capabilities=caps,
                             diagnostics=diag)

    def runtime_controls(self, device: GpuDevice) -> Dict[str, str]:
        idx = device.device_id.rsplit("\\", 1)[-1]
        return {"ROCR_VISIBLE_DEVICES": idx, "HIP_VISIBLE_DEVICES": idx}


# ---------------------------------------------------------------------------
# Vulkan — vendor-agnostic GPU compute (works for Intel iGPU, NVIDIA, AMD)
# ---------------------------------------------------------------------------

class VulkanBackend(BackendAdapter):
    kind = BackendKind.VULKAN
    label = "Vulkan"

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        # Proof of Vulkan runtime: ICD registry entries on Windows, or the
        # vulkaninfo tool / loader library elsewhere.
        vulkan_present = False
        diag: List[str] = []
        if detector._IS_WIN:
            out = detector._run(
                ["reg", "query",
                 r"HKLM\SOFTWARE\Khronos\Vulkan\Drivers",
                 "/s"], timeout=10)
            vulkan_present = bool(out and ".json" in out.lower()
                                  or out and "icd" in out.lower())
            if not vulkan_present:
                # fallback: any driver json listed
                vulkan_present = bool(out and out.strip())
        else:
            vulkan_present = (detector.has_command("vulkaninfo")
                              or detector._run(["ldconfig", "-p"], timeout=10)
                              and "libvulkan" in (detector._run(
                                  ["ldconfig", "-p"], timeout=10) or ""))
        if not vulkan_present:
            diag.append("No Vulkan ICD/driver registered")

        if vulkan_present and all_devices:
            # Vulkan can target any GPU with a driver — mark all discrete
            # inventory entries as candidates.
            return BackendStatus(
                kind=self.kind, label=self.label,
                availability=Availability.AVAILABLE,
                detail="Vulkan runtime present; usable by Vulkan-enabled "
                       "engines (llama.cpp Vulkan build, etc.)",
                devices=list(all_devices),
                capabilities={"env_device_mask": "GGML_VK_VISIBLE_DEVICES"})
        if all_devices:
            return BackendStatus(
                kind=self.kind, label=self.label,
                availability=Availability.MISSING_DEPENDENCY,
                detail="GPUs detected but no Vulkan driver/ICD found",
                devices=list(all_devices), diagnostics=diag)
        return BackendStatus(kind=self.kind, label=self.label,
                             availability=Availability.NO_HARDWARE,
                             detail="No GPUs and no Vulkan runtime",
                             diagnostics=diag)

    def runtime_controls(self, device: GpuDevice) -> Dict[str, str]:
        return {"GGML_VK_VISIBLE_DEVICES": device.device_id}


# ---------------------------------------------------------------------------
# Intel OpenVINO — Intel iGPU (UHD/Iris Xe) and Arc dGPUs
# ---------------------------------------------------------------------------

class IntelOpenvinoBackend(BackendAdapter):
    kind = BackendKind.INTEL_OPENVINO
    label = "Intel OpenVINO"
    target_vendors = ("Intel",)

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        devices = [d for d in all_devices if d.vendor == "Intel"]
        diag: List[str] = []
        ov_available = False
        try:
            import openvino  # type: ignore
            ov_available = True
            ver = getattr(openvino, "__version__", "?")
            diag.append(f"OpenVINO {ver} installed")
        except ImportError:
            diag.append("openvino package not installed "
                        "(pip install openvino)")

        if not devices:
            return BackendStatus(kind=self.kind, label=self.label,
                                 availability=Availability.NO_HARDWARE,
                                 detail="No Intel GPU detected",
                                 diagnostics=diag)
        if ov_available:
            return BackendStatus(
                kind=self.kind, label=self.label,
                availability=Availability.AVAILABLE,
                detail="OpenVINO runtime + Intel GPU present",
                devices=devices, diagnostics=diag,
                capabilities={"note": "device selection via OpenVINO "
                                       "Core.compile_model(device_name=...)"})
        return BackendStatus(
            kind=self.kind, label=self.label,
            availability=Availability.MISSING_DEPENDENCY,
            detail="Intel GPU detected but 'openvino' package is not "
                   "installed — pip install openvino",
            devices=devices, diagnostics=diag)

    def runtime_controls(self, device: GpuDevice) -> Dict[str, str]:
        return {}  # OpenVINO selects device in code, not via env vars


# ---------------------------------------------------------------------------
# Intel SYCL (oneAPI) — placeholder adapter for dGPU-level control
# ---------------------------------------------------------------------------

class IntelSyclBackend(BackendAdapter):
    kind = BackendKind.INTEL_SYCL
    label = "Intel SYCL (oneAPI)"
    target_vendors = ("Intel",)

    def detect(self, all_devices: List[GpuDevice]) -> BackendStatus:
        devices = [d for d in all_devices if d.vendor == "Intel"]
        diag: List[str] = []
        has_setvars = detector.has_command("setvars.sh") or \
            detector.has_command("setvars.bat") or \
            os.path.exists(r"C:\Program Files (x86)\Intel\oneAPI\setvars.bat")
        has_dpcpp = detector.has_command("dpcpp") or has_setvars
        try:
            import intel_extension_for_pytorch  # type: ignore
            has_dpcpp = True
        except ImportError:
            pass
        if not devices:
            return BackendStatus(kind=self.kind, label=self.label,
                                 availability=Availability.NO_HARDWARE,
                                 detail="No Intel GPU detected",
                                 diagnostics=diag)
        if has_dpcpp:
            return BackendStatus(kind=self.kind, label=self.label,
                                 availability=Availability.AVAILABLE,
                                 detail="oneAPI SYCL toolchain detected",
                                 devices=devices,
                                 capabilities={"env_device_mask":
                                               "ONEAPI_DEVICE_SELECTOR / SYCL_DEVICE_FILTER"},
                                 diagnostics=diag)
        return BackendStatus(
            kind=self.kind, label=self.label,
            availability=Availability.UNSUPPORTED,
            detail="Intel GPU present but no oneAPI SYCL toolchain found "
                   "(install Intel oneAPI Base Toolkit)",
            devices=devices, diagnostics=diag)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class BackendRegistry:
    """Ordered registry of backend adapters (CPU last = ultimate fallback)."""

    def __init__(self, adapters: Optional[List[BackendAdapter]] = None):
        self._adapters: Dict[BackendKind, BackendAdapter] = {}
        for a in (adapters if adapters is not None else self._defaults()):
            self.register(a)

    @staticmethod
    def _defaults() -> List[BackendAdapter]:
        return [
            NvidiaCudaBackend(), AmdRocmBackend(), VulkanBackend(),
            IntelOpenvinoBackend(), IntelSyclBackend(), CpuBackend(),
        ]

    def register(self, adapter: BackendAdapter) -> None:
        self._adapters[adapter.kind] = adapter

    def get(self, kind) -> Optional[BackendAdapter]:
        if isinstance(kind, str):
            try:
                kind = BackendKind(kind)
            except ValueError:
                return None
        return self._adapters.get(kind)

    def all(self) -> List[BackendAdapter]:
        # Deterministic order: GPU backends first, CPU last
        order = [BackendKind.NVIDIA_CUDA, BackendKind.AMD_ROCM,
                 BackendKind.VULKAN, BackendKind.INTEL_OPENVINO,
                 BackendKind.INTEL_SYCL, BackendKind.CPU]
        return [self._adapters[k] for k in order if k in self._adapters]

    def probe_all(self, devices: List[GpuDevice]) -> List[BackendStatus]:
        return [a.detect(devices) for a in self.all()]
