"""compute/thermal.py — thermal/power-aware scheduling policy.

Telemetry sources (honest): GPU temp/util via monitor._nvidia_stats /
rocm-smi; battery via WMI Win32_Battery (Windows); CPU temp via WMI
MSAcpi_ThermalZoneTemperature — often absent, reported as unavailable,
never fabricated. No firmware/voltage/fan/OS-power manipulation — this
only ADVISES the scheduler (delay background work, shrink queues).

Hysteresis: state changes require sustained evidence (N consecutive
samples) and recovery requires sustained normal readings — prevents
oscillation on noisy telemetry.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

_lock = threading.Lock()
_state = {"level": "normal",          # normal|warm|hot|critical|battery
          "since": time.time(),
          "consecutive": 0,
          "last_telemetry": {},
          "policy": "auto",            # auto|desktop|battery|quiet|sustained|custom
          "history": []}
POLICIES = {
    # multipliers applied to background concurrency / queue caps
    "desktop":   {"bg_scale": 1.0, "bench_ok": True},
    "battery":   {"bg_scale": 0.4, "bench_ok": False},
    "quiet":     {"bg_scale": 0.3, "bench_ok": False},
    "sustained": {"bg_scale": 0.7, "bench_ok": True},
    "auto":      {"bg_scale": 1.0, "bench_ok": True},   # adapts below
}
# hysteresis: need this many consecutive samples to change level,
# and this many normal samples to recover
_ENTER_N, _EXIT_N = 3, 5


def _probe() -> Dict[str, Any]:
    """Best-effort telemetry — every field Optional, None = unavailable."""
    out: Dict[str, Any] = {"cpu_temp_c": None, "gpu_temp_c": None,
                           "gpu_util": None, "power_w": None,
                           "on_battery": None, "throttling": None,
                           "source": "none", "ts": time.time()}
    try:
        from compute import monitor
        stats = monitor.sample()
        gpus = stats.get("gpus") or []
        temps = [g.get("temp_c") for g in gpus if g.get("temp_c")]
        if temps:
            out["gpu_temp_c"] = max(temps)
            out["gpu_util"] = max((g.get("util") or 0)
                                  for g in gpus) or None
            out["source"] = "monitor"
    except Exception:
        pass
    try:
        import subprocess, json as _json
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue)"
             " | Select-Object -First 1 BatteryStatus | ConvertTo-Json"],
            capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            d = _json.loads(r.stdout)
            # BatteryStatus 1 = discharging (on battery)
            out["on_battery"] = bool(d.get("BatteryStatus") == 1)
            out["source"] = "wmi+monitor" if out["source"] != "none" \
                else "wmi"
    except Exception:
        pass
    return out


def _classify(t: Dict[str, Any]) -> str:
    """Map telemetry → level. Conservative: unknown sensors → normal
    (never throttle on missing data)."""
    if t.get("on_battery"):
        return "battery"
    gt = t.get("gpu_temp_c")
    if gt is not None:
        if gt >= 87:
            return "critical"
        if gt >= 80:
            return "hot"
        if gt >= 75:
            return "warm"
    return "normal"


def sample_once() -> Dict[str, Any]:
    """One telemetry+policy step with hysteresis. Returns current view."""
    global _state
    t = _probe()
    level = _classify(t)
    with _lock:
        _state["last_telemetry"] = t
        cur = _state["level"]
        pend_level = _state.get("pending_level")
        pend_n = _state.get("pending_n", 0)
        if level == cur:
            _state["pending_level"], _state["pending_n"] = None, 0
        elif level == pend_level:
            _state["pending_n"] = pend_n + 1
        else:
            _state["pending_level"], _state["pending_n"] = level, 1
        # escalate needs ENTER_N sustained; recovery to normal needs
        # EXIT_N; critical bypasses hysteresis (safety)
        need = _EXIT_N if level == "normal" else _ENTER_N
        if level == "critical" or _state["pending_n"] >= need:
            if level != cur:
                _state["level"] = level
                _state["pending_level"], _state["pending_n"] = None, 0
                _state["since"] = time.time()
                _state["history"].append(
                    {"ts": time.time(), "level": level,
                     "telemetry": {k: v for k, v in t.items()
                                   if k != "ts"}})
                _state["history"] = _state["history"][-100:]
        pol = POLICIES.get(_state["policy"], POLICIES["auto"])
        # auto policy: battery→battery rules, hot/critical→quiet-ish
        if _state["policy"] == "auto":
            if _state["level"] in ("hot", "critical"):
                pol = {"bg_scale": 0.3, "bench_ok": False}
            elif _state["level"] == "battery":
                pol = POLICIES["battery"]
            elif _state["level"] == "warm":
                pol = {"bg_scale": 0.6, "bench_ok": True}
            else:
                pol = POLICIES["desktop"]
        return {"level": _state["level"], "policy": _state["policy"],
                "effective": pol, "telemetry": t,
                "consecutive": _state["consecutive"]}


def set_policy(policy: str) -> str:
    if policy not in list(POLICIES) + ["custom"]:
        raise ValueError(f"unknown policy {policy}")
    with _lock:
        _state["policy"] = policy
    return policy


def advise() -> Dict[str, Any]:
    """What the scheduler should do NOW — consumed by governor/scheduler.
    Interactive work is never blocked by thermal policy."""
    v = sample_once()
    eff = v["effective"]
    return {"bg_scale": eff["bg_scale"], "bench_ok": eff["bench_ok"],
            "level": v["level"], "reason": _reason(v),
            "interactive_untouched": True}


def _reason(v: Dict[str, Any]) -> str:
    t = v["telemetry"]
    bits = []
    if t.get("gpu_temp_c") is not None:
        bits.append(f"gpu {t['gpu_temp_c']:.0f}C")
    if t.get("on_battery"):
        bits.append("on battery")
    if not bits:
        bits.append("no thermal sensors — conservative normal")
    return f"{v['level']} ({', '.join(bits)})"


def stats() -> Dict[str, Any]:
    with _lock:
        return {"level": _state["level"], "policy": _state["policy"],
                "since": _state["since"],
                "last_telemetry": _state["last_telemetry"],
                "transitions": len(_state["history"]),
                "history": _state["history"][-20:]}
