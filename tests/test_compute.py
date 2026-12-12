"""Unit tests for the compute subsystem — all hardware/runtime access is
mocked, so these run on any machine without GPUs or inference engines."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compute import detector, settings as cs
from compute.backends import BackendAdapter, BackendRegistry
from compute.manager import ComputeManager
from compute.models import (
    Availability, BackendKind, BackendStatus, ComputeSelection, GpuDevice,
)
from compute import runtime as runtimes


def gpu(vendor="NVIDIA", name="Test GPU", did="PCI\\VEN_1&0\\3"):
    return GpuDevice(device_id=did, name=name, vendor=vendor,
                     vram_total_mb=8192, is_integrated=False)


class FakeBackend(BackendAdapter):
    def __init__(self, kind, avail, devices):
        self.kind = kind
        self.label = kind.value
        self._avail = avail
        self._devices = devices

    def detect(self, all_devices):
        return BackendStatus(kind=self.kind, label=self.label,
                             availability=self._avail,
                             devices=self._devices)


class FakeRegistry(BackendRegistry):
    def __init__(self, adapters):
        self._adapters = {a.kind: a for a in adapters}


class TestModels(unittest.TestCase):
    def test_gpu_memory_label_shared(self):
        d = GpuDevice(device_id="x", name="Intel UHD", vendor="Intel",
                      vram_total_mb=None, is_integrated=True)
        self.assertIn("shared", d.memory_label)

    def test_status_usable_requires_available_and_devices(self):
        st = BackendStatus(kind=BackendKind.CPU, label="CPU",
                           availability=Availability.AVAILABLE)
        self.assertFalse(st.is_usable)  # no devices listed
        st.devices.append(gpu(vendor="CPU"))
        self.assertTrue(st.is_usable)


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._orig = cs.SETTINGS_PATH
        cs.SETTINGS_PATH = Path(self.tmp.name) / "compute_settings.json"

    def tearDown(self):
        cs.SETTINGS_PATH = self._orig
        self.tmp.cleanup()

    def test_defaults_and_roundtrip(self):
        s = cs.load()
        self.assertEqual(s["mode"], "auto")
        saved = cs.save({"mode": "manual", "backend": "nvidia_cuda",
                         "device_id": "PCI\\X", "cpu_threads": 8})
        self.assertEqual(saved["cpu_threads"], 8)
        self.assertEqual(cs.load()["backend"], "nvidia_cuda")

    def test_invalid_values_sanitized(self):
        saved = cs.save({"mode": "bogus", "backend": "warp_drive",
                         "cpu_threads": "abc", "runtime": "bad"})
        self.assertEqual(saved["mode"], "auto")
        self.assertEqual(saved["backend"], "auto")
        self.assertEqual(saved["cpu_threads"], 0)
        self.assertEqual(saved["runtime"], "auto")

    def test_missing_file_returns_defaults(self):
        self.assertFalse(cs.exists())
        self.assertEqual(cs.load()["mode"], "auto")

    def test_corrupt_file_returns_defaults(self):
        cs.SETTINGS_PATH.write_text("{not json", encoding="utf-8")
        self.assertEqual(cs.load()["mode"], "auto")

    def test_reset_restores_and_persists_defaults(self):
        cs.save({"mode": "manual", "backend": "nvidia_cuda",
                 "device_id": "PCI\\X"})
        data = cs.reset()
        self.assertEqual(data["mode"], "auto")
        self.assertEqual(data["backend"], "auto")
        self.assertEqual(data["device_id"], "")
        # persisted — a "restart" (fresh load) sees the defaults
        self.assertEqual(cs.load()["mode"], "auto")
        self.assertTrue(cs.exists())

    def test_save_is_atomic_no_tmp_left(self):
        cs.save({"mode": "cpu_only"})
        self.assertFalse(cs.SETTINGS_PATH.with_suffix(".tmp").exists())
        self.assertEqual(json.loads(
            cs.SETTINGS_PATH.read_text())["mode"], "cpu_only")

    def test_persistence_across_reload(self):
        """Simulates close/restart: save, then load in a 'new' read."""
        cs.save({"mode": "manual", "backend": "amd_rocm",
                 "device_id": "PCI\\Y", "fallback_to_cpu": False})
        s = cs.load()
        self.assertEqual(s["backend"], "amd_rocm")
        self.assertFalse(s["fallback_to_cpu"])
        self.assertEqual(s["device_id"], "PCI\\Y")


class TestManager(unittest.TestCase):
    def _manager(self, adapters, devices):
        reg = FakeRegistry(adapters)
        mgr = ComputeManager(registry=reg)
        with mock.patch.object(detector, "detect_gpus",
                               return_value=(devices, [])):
            mgr.refresh(force=True)
        return mgr

    def test_auto_prefers_first_available_gpu_backend(self):
        nvidia = gpu()
        adapters = [
            FakeBackend(BackendKind.NVIDIA_CUDA, Availability.AVAILABLE, [nvidia]),
            FakeBackend(BackendKind.CPU, Availability.AVAILABLE, []),
        ]
        # CPU adapter returns no devices but is_usable needs devices — give it one
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        mgr = self._manager([adapters[0], cpu], [nvidia])
        sel = ComputeSelection(mode="auto", backend="auto")
        adapter, st, _ = mgr.resolve_backend(sel)
        self.assertEqual(adapter.kind, BackendKind.NVIDIA_CUDA)

    def test_auto_falls_back_to_cpu_when_no_gpu_usable(self):
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        nvidia = FakeBackend(BackendKind.NVIDIA_CUDA,
                             Availability.MISSING_DEPENDENCY, [gpu()])
        mgr = self._manager([nvidia, cpu], [gpu()])
        adapter, st, _ = mgr.resolve_backend(ComputeSelection(mode="auto"))
        self.assertEqual(adapter.kind, BackendKind.CPU)

    def test_cpu_only_forces_cpu(self):
        nvidia = FakeBackend(BackendKind.NVIDIA_CUDA, Availability.AVAILABLE,
                             [gpu()])
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        mgr = self._manager([nvidia, cpu], [gpu()])
        adapter, _, _ = mgr.resolve_backend(ComputeSelection(mode="cpu_only"))
        self.assertEqual(adapter.kind, BackendKind.CPU)

    def test_manual_unavailable_reports_detail(self):
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        amd = FakeBackend(BackendKind.AMD_ROCM, Availability.NO_HARDWARE, [])
        mgr = self._manager([amd, cpu], [])
        sel = ComputeSelection(mode="manual", backend="amd_rocm")
        adapter, st, notes = mgr.resolve_backend(sel)
        self.assertEqual(adapter.kind, BackendKind.AMD_ROCM)
        self.assertTrue(notes)  # explains unavailability

    def test_manual_device_selection_filters(self):
        g1 = gpu(did="PCI\\A"); g2 = gpu(did="PCI\\B", name="GPU2")
        backend = FakeBackend(BackendKind.NVIDIA_CUDA, Availability.AVAILABLE,
                              [g1, g2])
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        mgr = self._manager([backend, cpu], [g1, g2])
        sel = ComputeSelection(mode="manual", backend="nvidia_cuda",
                               device_id="PCI\\B")
        adapter, st, _ = mgr.resolve_backend(sel)
        devs = adapter.select_devices(st, sel.device_id)
        self.assertEqual(len(devs), 1)
        self.assertEqual(devs[0].name, "GPU2")

    def test_missing_device_falls_back_with_note(self):
        g = gpu()
        backend = FakeBackend(BackendKind.NVIDIA_CUDA, Availability.AVAILABLE,
                              [g])
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        mgr = self._manager([backend, cpu], [g])
        sel = ComputeSelection(mode="auto", backend="auto",
                               device_id="PCI\\GONE")
        _, _, notes = mgr.resolve_backend(sel)
        self.assertTrue(any("not found" in n for n in notes))

    def test_diagnostics_shape(self):
        cpu = FakeBackend(BackendKind.CPU, Availability.AVAILABLE,
                          [gpu(vendor="CPU", name="cpu0", did="cpu")])
        mgr = self._manager([cpu], [gpu()])
        d = mgr.diagnostics()
        self.assertIn("devices", d)
        self.assertIn("backends", d)
        self.assertTrue(d["devices"])


class TestDetector(unittest.TestCase):
    def test_vendor_classification(self):
        self.assertEqual(detector._vendor_of("NVIDIA GeForce RTX 3060"), "NVIDIA")
        self.assertEqual(detector._vendor_of("Intel UHD Graphics 770"), "Intel")
        self.assertEqual(detector._vendor_of("AMD Radeon RX 6700"), "AMD")

    def test_integrated_classification(self):
        self.assertTrue(detector._is_integrated("Intel UHD Graphics", None))
        self.assertFalse(detector._is_integrated("NVIDIA GeForce RTX 3080", None))

    def test_detect_gpus_never_raises(self):
        devices, diag = detector.detect_gpus()
        self.assertIsInstance(devices, list)
        self.assertIsInstance(diag, list)

    def test_parse_mb(self):
        self.assertEqual(detector._parse_mb(8589934592), 8192)
        self.assertIsNone(detector._parse_mb("junk"))
        self.assertIsNone(detector._parse_mb(None))


class TestRuntimes(unittest.TestCase):
    def test_ollama_cpu_only_env_hides_gpus(self):
        env = runtimes.OllamaAdapter().recommended_env(
            ComputeSelection(mode="cpu_only"), "cpu", "")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "")

    def test_ollama_cuda_device_mask(self):
        env = runtimes.OllamaAdapter().recommended_env(
            ComputeSelection(mode="manual"), "nvidia_cuda",
            "PCI\\VEN_10DE&0\\2")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")

    def test_ollama_reports_device_selection_unsupported(self):
        self.assertFalse(runtimes.OllamaAdapter().supports_device_selection())

    def test_status_handles_unreachable(self):
        with mock.patch.object(runtimes.OllamaAdapter, "_get",
                               return_value=None):
            info = runtimes.OllamaAdapter().status()
            self.assertFalse(info.reachable)


if __name__ == "__main__":
    unittest.main()
