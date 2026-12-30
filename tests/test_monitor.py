"""Tests for live hardware monitoring — all probes mocked."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compute import monitor
from compute.models import GpuDevice


def gpu(vendor, name="GPU", did="PCI\\X", integrated=False):
    return GpuDevice(device_id=did, name=name, vendor=vendor,
                     is_integrated=integrated)


class TestMonitor(unittest.TestCase):
    def test_sample_shape(self):
        devices = [gpu("Intel", "Intel UHD", integrated=True)]
        with mock.patch.object(monitor.detector, "_run", return_value=None):
            data = monitor.sample(devices)
        self.assertIn("timestamp", data)
        self.assertIn("gpus", data)
        self.assertEqual(len(data["gpus"]), 1)
        g = data["gpus"][0]
        self.assertEqual(g["vendor"], "Intel")
        self.assertIsNone(g["util"])
        self.assertIn("not exposed", g["note"])

    def test_nvidia_stats_parsed(self):
        csv = "0, 42, 1024, 8192, 55\n1, 7, 512, 8192, [N/A]\n"
        with mock.patch.object(monitor.detector, "_run", return_value=csv):
            stats = monitor._nvidia_stats()
        self.assertEqual(stats["0"]["util"], 42.0)
        self.assertEqual(stats["0"]["mem_total"], 8192.0)
        self.assertEqual(stats["0"]["temp"], 55.0)
        self.assertIsNone(stats["1"]["temp"])

    def test_nvidia_gpu_gets_real_metrics(self):
        devices = [gpu("NVIDIA", "RTX 3060", did="0")]
        csv = "0, 55, 2048, 12288, 60\n"
        with mock.patch.object(monitor.detector, "_run", return_value=csv):
            data = monitor.sample(devices)
        g = data["gpus"][0]
        self.assertEqual(g["util"], 55.0)
        self.assertEqual(g["mem_used_mb"], 2048.0)
        self.assertEqual(g["temp_c"], 60.0)

    def test_nvidia_index_mismatch_stays_unavailable(self):
        # nvidia-smi index ordering may not match WMI order — don't guess
        devices = [gpu("NVIDIA", "RTX 3060", did="PCI\\A")]
        csv = "1, 55, 2048, 12288, 60\n"  # only index 1 present
        with mock.patch.object(monitor.detector, "_run", return_value=csv):
            data = monitor.sample(devices)
        # device at position 0 looks up nv["0"] -> missing -> unavailable
        g = data["gpus"][0]
        self.assertIsNone(g["util"])

    def test_no_gpu_tools_no_crash(self):
        devices = [gpu("AMD", "Radeon", integrated=False)]
        with mock.patch.object(monitor.detector, "_run", return_value=None):
            data = monitor.sample(devices)
        self.assertIsNone(data["gpus"][0]["util"])

    def test_cpu_fallback_without_psutil(self):
        devices = []
        with mock.patch.object(monitor, "psutil", None), \
             mock.patch.object(monitor.detector, "detect_gpus",
                               return_value=([], [])):
            data = monitor.sample()
        self.assertIsNone(data["cpu_percent"])
        self.assertIsNone(data["ram_percent"])


if __name__ == "__main__":
    unittest.main()
