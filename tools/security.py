"""Home/office security: armed monitoring with motion-triggered alarm.

Commands: 'arm security', 'disarm security', 'security status'.

When armed, a background thread watches the webcam (see
``vision.camera_monitor``). Motion saves a snapshot to
``DataBase/cctv/`` and sounds the PC alarm. State persists in
``DataBase/security.json`` so it survives restarts (monitor itself does
not auto-start — re-arm each session).
"""

import json
import threading
import time

import paths
from voice.speak import speak

STATE_PATH = paths.DATA_DIR / "security.json"
ALARM_SECONDS = 8

_monitor = None
_monitor_lock = threading.Lock()


def _load_state():
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"armed": False, "camera": 0}


def _save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def is_armed():
    return bool(_load_state().get("armed"))


def _alarm():
    """Sound the alarm for ALARM_SECONDS (Windows beep loop)."""
    try:
        import winsound
        end = time.time() + ALARM_SECONDS
        while time.time() < end:
            winsound.Beep(2400, 180)
            winsound.Beep(1400, 180)
    except Exception:
        pass


def _on_motion(frame, ts):
    """Motion callback while armed: snapshot + alarm + spoken alert."""
    from vision import camera_monitor
    import cv2

    try:
        name = f"intrusion_{ts:%Y%m%d_%H%M%S}.jpg"
        out = camera_monitor.CCTV_DIR / name
        cv2.imwrite(str(out), frame)
        camera_monitor._log_event("intrusion", name)
    except Exception:
        pass
    threading.Thread(target=_alarm, daemon=True).start()
    speak("Motion detected. Security alert.")


def arm(camera=0, speak_confirmation=True):
    """Start the motion monitor and mark the system armed."""
    global _monitor
    with _monitor_lock:
        if _monitor is not None:
            return "Security is already armed."
        from vision.camera_monitor import MotionMonitor
        _monitor = MotionMonitor(camera=camera, on_motion=_on_motion)
        _monitor.start()
    state = _load_state()
    state.update({"armed": True, "camera": camera})
    _save_state(state)
    if speak_confirmation:
        speak("Security armed. Motion will trigger an alarm.")
    return "Security armed. I'll watch for motion and raise an alarm."


def disarm():
    """Stop the monitor and mark the system disarmed."""
    global _monitor
    with _monitor_lock:
        if _monitor is not None:
            _monitor.stop()
            _monitor = None
    state = _load_state()
    state["armed"] = False
    _save_state(state)
    speak("Security disarmed.")
    return "Security disarmed."


def status():
    state = _load_state()
    armed = "ARMED" if state.get("armed") else "disarmed"
    watching = _monitor is not None
    return f"Security is {armed}" + (" (monitor running)" if watching else "")


def monitor_active():
    return _monitor is not None
