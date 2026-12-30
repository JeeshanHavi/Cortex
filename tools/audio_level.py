"""Realtime audio peak meter for the mini-player visualizer.

Polls the Windows Core Audio session peaks (~30 Hz) on a daemon thread and
exposes the loudest session's level via :func:`current`. Works for any
playback — mpv, browser, desktop apps — because it reads the mix going to
the speakers, not the player itself.

Requires ``pycaw`` (``pip install pycaw``). If it's missing or polling
fails, :func:`current` returns ``None`` and callers should fall back to a
simulated level.
"""

import threading
import time

_lock = threading.Lock()
_level = None        # latest raw peak 0..1, or None if unavailable
_smoothed = 0.0      # attack-fast / release-slow envelope for the UI
_thread = None
_started = False


def _poll():
    global _level, _smoothed
    from pycaw.pycaw import AudioUtilities, IAudioMeterInformation
    while True:
        try:
            best = 0.0
            for session in AudioUtilities.GetAllSessions():
                try:
                    if session.State != 1:  # AudioSessionState.Active
                        continue
                    meter = session._ctl.QueryInterface(
                        IAudioMeterInformation)
                    peak = meter.GetPeakValue()
                    if peak and peak > best:
                        best = peak
                except Exception:
                    continue
            with _lock:
                _level = best
                # fast attack, slow release — feels musical, not jittery
                if best > _smoothed:
                    _smoothed = best
                else:
                    _smoothed += (best - _smoothed) * 0.08
        except Exception:
            with _lock:
                _level = None
        # 10 Hz is plenty — the UI visualizer animates at ~10 fps anyway,
        # and each poll enumerates every audio session over COM.
        time.sleep(0.1)


def start():
    """Start the polling thread (idempotent)."""
    global _thread, _started
    if _started:
        return
    try:
        import pycaw  # noqa: F401
    except ImportError:
        return
    _started = True
    _thread = threading.Thread(target=_poll, daemon=True)
    _thread.start()


def current():
    """Latest smoothed peak level 0..1, or None if metering is unavailable."""
    with _lock:
        if _level is None:
            return None
        return _smoothed
