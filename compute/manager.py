"""ComputeManager — coordinates discovery, selection, and diagnostics.

Discovery results are cached; callers should use ``refresh()`` after
hardware changes. All methods are safe to call from worker threads.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from typing import Dict, List, Optional, Tuple

import paths
from compute import detector, runtime as runtimes
from compute.backends import BackendAdapter, BackendRegistry
from compute.models import (
    Availability, BackendKind, BackendStatus, ComputeSelection, GpuDevice,
    RuntimeInfo,
)
from compute import settings as compute_settings


class ComputeManager:
    def __init__(self, registry: Optional[BackendRegistry] = None):
        self._registry = registry or BackendRegistry()
        self._lock = threading.Lock()
        self._devices: List[GpuDevice] = []
        self._statuses: Dict[BackendKind, BackendStatus] = {}
        self._detector_diag: List[str] = []
        self._runtime_statuses: List[RuntimeInfo] = []
        self._scanned = False

    # -- discovery ---------------------------------------------------------

    def refresh(self, force: bool = False) -> None:
        """Re-scan hardware and probe every backend. Thread-safe."""
        with self._lock:
            if self._scanned and not force:
                return
            devices, diag = detector.detect_gpus()
            self._devices = devices
            self._detector_diag = diag
            self._statuses = {
                s.kind: s for s in self._registry.probe_all(devices)
            }
            # Runtime probes do real HTTP — keep them out of the hot path
            self._runtime_statuses = []
            self._scanned = True

    def probe_runtimes(self) -> List[RuntimeInfo]:
        infos = runtimes.all_statuses()
        with self._lock:
            self._runtime_statuses = infos
        return infos

    def devices(self) -> List[GpuDevice]:
        self.refresh()
        with self._lock:
            return list(self._devices)

    def backend_statuses(self) -> List[BackendStatus]:
        self.refresh()
        with self._lock:
            return [self._statuses[k] for k in
                    sorted(self._statuses, key=lambda k: k.value)]

    def status_for(self, kind) -> Optional[BackendStatus]:
        self.refresh()
        with self._lock:
            if isinstance(kind, str):
                try:
                    kind = BackendKind(kind)
                except ValueError:
                    return None
            return self._statuses.get(kind)

    # -- selection ---------------------------------------------------------

    def resolve_backend(self, selection: ComputeSelection
                        ) -> tuple[Optional[BackendAdapter], Optional[BackendStatus], List[str]]:
        """Apply selection policy; returns (adapter, status, notes).

        ``auto`` prefers the first available GPU backend by capability
        order, else CPU. ``manual`` honours the requested backend even if
        unavailable (status explains why). ``cpu_only`` forces CPU.
        """
        self.refresh()
        notes: List[str] = []

        if selection.mode == "cpu_only":
            st = self._statuses.get(BackendKind.CPU)
            return (self._registry.get(BackendKind.CPU), st, notes)

        order: List[BackendKind] = []
        if selection.backend != "auto":
            try:
                order.append(BackendKind(selection.backend))
            except ValueError:
                notes.append(f"Unknown backend '{selection.backend}'")
        else:
            order = [s.kind for s in self.backend_statuses()
                     if s.kind != BackendKind.CPU]
        order.append(BackendKind.CPU)  # CPU is always the last resort

        for kind in order:
            st = self._statuses.get(kind)
            if st is None:
                continue
            if st.is_usable:
                devices = self._registry.get(kind).select_devices(
                    st, selection.device_id) if kind != BackendKind.CPU else []
                if kind != BackendKind.CPU and selection.device_id \
                        and not devices:
                    notes.append(
                        f"Device '{selection.device_id}' not found on "
                        f"{st.label}; using all detected devices")
                    devices = st.devices
                if kind == BackendKind.CPU or devices or not selection.device_id:
                    return self._registry.get(kind), st, notes
            elif selection.mode == "manual" and kind == order[0]:
                # Manual mode: report the requested backend's problem
                return self._registry.get(kind), st, notes + [
                    f"{st.label} unavailable: {st.detail}"]

        st = self._statuses.get(BackendKind.CPU)
        return self._registry.get(BackendKind.CPU), st, notes

    def effective_env(self, selection: Optional[ComputeSelection] = None
                      ) -> Dict[str, str]:
        """Env vars the configured runtime should launch with."""
        sel = selection or compute_settings.to_selection(
            compute_settings.load())
        adapter, st, _ = self.resolve_backend(sel)
        if adapter is None or st is None:
            return {}
        device_id = sel.device_id or (
            st.devices[0].device_id if st.devices else "")
        rt = runtimes.runtime_for(sel.runtime if sel.runtime != "auto"
                                  else self._active_runtime_name(sel))
        return rt.recommended_env(sel, st.kind.value, device_id)

    def _active_runtime_name(self, sel: ComputeSelection) -> str:
        # Honour brain.llm provider choice when it is a local runtime
        try:
            from brain import llm
            s = llm.load_settings()
            if s.get("provider") in runtimes.RUNTIMES:
                return s["provider"]
        except Exception:
            pass
        return "ollama"

    def ollama_launcher(self, path) -> str:
        """Write a launcher script that starts Ollama with the effective
        device-restriction env vars. Returns the path written."""
        env = self.effective_env()
        lines = ["@echo off", "rem Generated by Cortex ComputeManager",
                 "rem Restricts GPU visibility for the local LLM runtime."]
        for k, v in env.items():
            lines.append(f'set "{k}={v}"')
        lines += ["", "ollama serve", "pause"]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\r\n".join(lines) + "\r\n")
        return str(path)

    # -- applying saved preferences -----------------------------------------

    def apply_saved(self) -> Dict:
        """Apply persisted compute settings at startup.

        Regenerates the Ollama launcher so it always reflects the latest
        saved preferences, resolves which backend/device would be used,
        and reports runtime reachability. Safe to call from a thread.
        """
        sel = compute_settings.to_selection(compute_settings.load())
        adapter, st, notes = self.resolve_backend(sel)
        launcher = ""
        try:
            launcher = self.ollama_launcher(
                str(paths.DATA_DIR / "start_ollama_gpu.bat"))
        except Exception:
            pass
        rt = runtimes.runtime_for(sel.runtime if sel.runtime != "auto"
                                  else self._active_runtime_name(sel))
        info = rt.status()
        return {
            "selection": sel,
            "backend": st.label if st else "unknown",
            "backend_kind": st.kind.value if st else "",
            "usable": bool(st and st.is_usable),
            "notes": notes,
            "runtime": info.name,
            "runtime_reachable": info.reachable,
            "runtime_detail": info.detail,
            "env": rt.recommended_env(
                sel, st.kind.value if st else "", "") if st else {},
            "launcher": launcher,
        }

    def start_ollama(self) -> Tuple[bool, str]:
        """Start ``ollama serve`` with the saved device restrictions — but
        only when it isn't already running. A running server keeps its
        original environment, so GPU changes require a restart (use the
        generated ``start_ollama_gpu.bat``)."""
        info = runtimes.OllamaAdapter().status()
        if info.reachable:
            return False, ("Ollama is already running — it keeps the GPU "
                           "environment it was launched with. Stop it and "
                           "run DataBase/start_ollama_gpu.bat to apply "
                           "new device settings.")
        env = self.effective_env()
        merged = dict(os.environ)
        merged.update({k: v for k, v in env.items()})
        try:
            subprocess.Popen(
                ["ollama", "serve"], env=merged,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            return False, f"Could not start Ollama: {e}"
        return True, ("Ollama starting with compute settings "
                      f"({compute_settings.describe(compute_settings.load())}). "
                      "First model load may take a moment.")

    # -- diagnostics ---------------------------------------------------------

    def diagnostics(self) -> Dict:
        self.refresh()
        with self._lock:
            devices = list(self._devices)
            statuses = dict(self._statuses)
            diag = list(self._detector_diag)
        return {
            "devices": [
                {"id": d.device_id, "name": d.name, "vendor": d.vendor,
                 "memory": d.memory_label,
                 "integrated": d.is_integrated,
                 "driver": d.driver_version}
                for d in devices],
            "backends": [
                {"kind": s.kind.value, "label": s.label,
                 "availability": s.availability.value,
                 "usable": s.is_usable, "detail": s.detail,
                 "devices": len(s.devices),
                 "diagnostics": s.diagnostics}
                for s in statuses.values()],
            "detector": diag,
            "settings": compute_settings.describe(
                compute_settings.load()),
        }
