"""Compute — modular GPU & compute backend management.

Detects physical hardware, registers compute backends (CUDA, ROCm,
Vulkan, OpenVINO, SYCL, CPU), persists user preferences, and reports
what the configured inference runtime can actually use.

Detection of a GPU never implies a backend can use it — adapters report
availability separately from hardware inventory.
"""
