"""Webcam monitor: motion detection, snapshots and clip recording.

Used by the security system (``tools.security``) and CCTV commands
(``tools.cctv``). Runs entirely on local OpenCV — no cloud calls.

Events are appended to ``DataBase/cctv/events.jsonl`` and snapshots/clips
land in ``DataBase/cctv/``.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import paths

CCTV_DIR = paths.DATA_DIR / "cctv"
CCTV_DIR.mkdir(exist_ok=True)
EVENTS_PATH = CCTV_DIR / "events.jsonl"


def _log_event(kind, detail=""):
    entry = {"ts": datetime.now().isoformat(timespec="seconds"),
             "kind": kind, "detail": detail}
    try:
        with EVENTS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    return entry


def recent_events(limit=20):
    """Return the most recent monitor events, newest first."""
    try:
        lines = EVENTS_PATH.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return []
    events = []
    for line in lines[-limit:]:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(events))


def snapshot(camera=0, filename=None):
    """Capture a single frame from ``camera``; returns the saved path."""
    import cv2

    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)  # DirectShow: faster on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera}")
    try:
        # Warm up: the first frames are often underexposed
        for _ in range(5):
            cap.read()
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera returned no frame")
    finally:
        cap.release()

    name = filename or f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    out = CCTV_DIR / name
    cv2.imwrite(str(out), frame)
    _log_event("snapshot", name)
    return out


class MotionMonitor:
    """Background motion detector for one camera.

    ``on_motion(frame, ts)`` is called (from the monitor thread) whenever
    motion exceeds ``threshold`` after ``cooldown`` seconds.
    """

    def __init__(self, camera=0, threshold=25_000, min_area=500,
                 cooldown=10.0, on_motion=None):
        self.camera = camera
        self.threshold = threshold      # changed-pixel count that counts as motion
        self.min_area = min_area        # ignore tiny blobs
        self.cooldown = cooldown
        self.on_motion = on_motion
        self._stop = None

    def start(self):
        import threading
        self._stop = threading.Event()
        t = threading.Thread(target=self._run, daemon=True,
                             name=f"camera-monitor-{self.camera}")
        t.start()
        return t

    def stop(self):
        if self._stop:
            self._stop.set()

    def _run(self):
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            _log_event("error", f"camera {self.camera} unavailable")
            return

        ok, prev = cap.read()
        if not ok:
            cap.release()
            return
        prev_gray = cv2.cvtColor(cv2.GaussianBlur(prev, (21, 21), 0),
                                 cv2.COLOR_BGR2GRAY)
        last_trigger = 0.0
        _log_event("monitor_start", f"camera {self.camera}")

        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.1)
                    continue
                gray = cv2.cvtColor(cv2.GaussianBlur(frame, (21, 21), 0),
                                    cv2.COLOR_BGR2GRAY)
                delta = cv2.absdiff(prev_gray, gray)
                thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
                thresh = cv2.dilate(thresh, None, iterations=2)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                area = sum(cv2.contourArea(c) for c in contours
                           if cv2.contourArea(c) > self.min_area)
                prev_gray = gray

                now = time.time()
                if area > self.threshold and now - last_trigger > self.cooldown:
                    last_trigger = now
                    _log_event("motion", f"{int(area)} px changed")
                    if self.on_motion:
                        try:
                            self.on_motion(frame, datetime.now())
                        except Exception:
                            pass
        finally:
            cap.release()
            _log_event("monitor_stop", f"camera {self.camera}")
