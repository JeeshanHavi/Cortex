"""CCTV / camera commands.

Commands: 'cctv snapshot', 'cctv start', 'cctv stop', 'cctv status',
'cctv events'. Snapshots and motion events land in ``DataBase/cctv/``.
"""

import paths
from voice.speak import speak
from vision import camera_monitor

_monitor = None


def _monitor():
    global _monitor
    if _monitor is None:
        _monitor = camera_monitor.MotionMonitor(on_motion=None)
    return _monitor


def snapshot():
    try:
        out = camera_monitor.snapshot()
        speak("Snapshot saved.")
        return f"Snapshot saved to {out}"
    except Exception as e:
        return f"Camera error: {e}"


def start(camera=0):
    global _monitor
    if _monitor is not None:
        return "CCTV monitor is already running."
    _monitor = camera_monitor.MotionMonitor(camera=camera)
    _monitor.start()
    speak("CCTV monitoring started.")
    return "CCTV monitoring started — motion events are being logged."


def stop():
    global _monitor
    if _monitor is None:
        return "CCTV monitor is not running."
    _monitor.stop()
    _monitor = None
    speak("CCTV monitoring stopped.")
    return "CCTV monitoring stopped."


def status():
    running = "running" if _monitor is not None else "stopped"
    return f"CCTV monitor is {running}."


def events(limit=10):
    evts = camera_monitor.recent_events(limit)
    if not evts:
        return "No CCTV events logged yet."
    lines = [f"[{e['ts']}] {e['kind']}: {e['detail']}" for e in evts]
    return "Recent CCTV events:\n" + "\n".join(lines)
