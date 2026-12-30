"""Inference runtime adapters — Ollama / LM Studio.

Cortex reaches local models through these HTTP services (see
``brain/llm.py``). Neither exposes per-request GPU selection through its
API, so these adapters:

* report reachability and version,
* map a compute selection to the *environment variables* that must be
  set before the runtime starts (device visibility masks),
* state plainly when device selection is runtime-managed.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Dict, List, Optional

from compute.models import ComputeSelection, RuntimeInfo

TIMEOUT = 5


class RuntimeAdapter:
    name: str = ""
    base_url: str = ""

    def status(self) -> RuntimeInfo:
        raise NotImplementedError

    def recommended_env(self, selection: ComputeSelection,
                        backend_kind: str, device_id: str) -> Dict[str, str]:
        """Env vars to apply when launching this runtime."""
        return {}

    def supports_device_selection(self) -> bool:
        return False

    def notes(self) -> str:
        return ""


class OllamaAdapter(RuntimeAdapter):
    name = "Ollama"
    base_url = "http://localhost:11434"

    def _get(self, path: str) -> Optional[dict]:
        try:
            with urllib.request.urlopen(self.base_url + path,
                                        timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            return None

    def status(self) -> RuntimeInfo:
        data = self._get("/api/version")
        if data and data.get("version"):
            return RuntimeInfo(
                name=self.name, reachable=True, base_url=self.base_url,
                detail=f"v{data['version']} running",
                supports_device_selection=False,
                env_controls={
                    "CUDA_VISIBLE_DEVICES": "restricts NVIDIA GPUs",
                    "ROCR_VISIBLE_DEVICES": "restricts AMD GPUs",
                    "GGML_VK_VISIBLE_DEVICES": "restricts Vulkan devices "
                        "(requires a Vulkan-enabled llama.cpp build)",
                    "OLLAMA_NUM_GPU": "legacy layer-offload layers hint",
                })
        return RuntimeInfo(name=self.name, reachable=False,
                           base_url=self.base_url,
                           detail="not reachable — is `ollama serve` running?")

    def recommended_env(self, selection: ComputeSelection,
                        backend_kind: str, device_id: str) -> Dict[str, str]:
        """Map backend -> Ollama/llama.cpp env vars.

        Ollama picks its backend at server start; these vars must be set
        in the environment *before* ``ollama serve`` launches.
        """
        env: Dict[str, str] = {}
        if selection.mode == "cpu_only":
            # Hide all GPUs so llama.cpp falls back to CPU
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["ROCR_VISIBLE_DEVICES"] = ""
            env["HIP_VISIBLE_DEVICES"] = ""
            env["GGML_VK_VISIBLE_DEVICES"] = ""
            return env
        if backend_kind == "nvidia_cuda" and device_id:
            env["CUDA_VISIBLE_DEVICES"] = device_id.rsplit("\\", 1)[-1]
        elif backend_kind == "amd_rocm" and device_id:
            idx = device_id.rsplit("\\", 1)[-1]
            env["ROCR_VISIBLE_DEVICES"] = idx
            env["HIP_VISIBLE_DEVICES"] = idx
        elif backend_kind == "vulkan" and device_id:
            env["GGML_VK_VISIBLE_DEVICES"] = device_id
        # CPU thread cap applies regardless of backend
        try:
            threads = int(getattr(selection, "cpu_threads", 0) or 0)
        except (TypeError, ValueError):
            threads = 0
        if threads > 0:
            env["OLLAMA_NUM_THREAD"] = str(threads)
        return env

    def notes(self) -> str:
        return ("Ollama selects GPU backend at server startup — it cannot "
                "switch devices per request. Apply the generated launcher "
                "or set the environment variables, then restart Ollama.")


class LMStudioAdapter(RuntimeAdapter):
    name = "LM Studio"
    base_url = "http://localhost:1234/v1"

    def status(self) -> RuntimeInfo:
        try:
            req = urllib.request.Request(self.base_url + "/models")
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                json.loads(r.read().decode("utf-8"))
            return RuntimeInfo(
                name=self.name, reachable=True, base_url=self.base_url,
                detail="server reachable",
                supports_device_selection=False)
        except Exception:
            return RuntimeInfo(name=self.name, reachable=False,
                               base_url=self.base_url,
                               detail="not reachable — is LM Studio server "
                                      "running?")

    def notes(self) -> str:
        return ("LM Studio configures GPU offload in its own UI (GPU "
                "offload slider per model). This panel can detect your "
                "hardware but cannot change LM Studio's offload settings "
                "via its API.")


RUNTIMES: Dict[str, RuntimeAdapter] = {
    "ollama": OllamaAdapter(),
    "lmstudio": LMStudioAdapter(),
}


def runtime_for(name: str) -> RuntimeAdapter:
    return RUNTIMES.get(name, OllamaAdapter())


def all_statuses() -> List[RuntimeInfo]:
    return [a.status() for a in RUNTIMES.values()]
