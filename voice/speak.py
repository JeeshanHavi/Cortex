"""Text-to-speech with a background queue.

``speak()`` returns immediately — utterances are spoken one at a time on
a single daemon worker thread, so a long reply never blocks the command
pipeline or the chat UI. The pyttsx3 engine is created lazily on that
worker (initializing it is expensive) and is only touched there, which
keeps it thread-safe.
"""

import queue
import threading

_engine = None
_engine_failed = False
_voice_enabled = True

_queue = queue.Queue()
_worker_lock = threading.Lock()
_worker_thread = None


def set_voice_enabled(enabled):
    """Turn spoken output on/off (profile preference / GUI toggle)."""
    global _voice_enabled
    _voice_enabled = bool(enabled)


def is_voice_enabled():
    return _voice_enabled


def _get_engine():
    """Return the shared pyttsx3 engine (worker thread only).

    Returns None if pyttsx3 isn't installed or fails to initialize.
    """
    global _engine, _engine_failed
    if _engine is not None or _engine_failed:
        return _engine
    try:
        import pyttsx3
        _engine = pyttsx3.init("sapi5")
        voices = _engine.getProperty("voices")
        if len(voices) > 1:
            _engine.setProperty("voice", voices[1].id)
        _engine.setProperty("rate", 180)
    except Exception as e:
        print(f"[speak] TTS unavailable: {e}")
        _engine_failed = True
    return _engine


def _tts_loop():
    while True:
        text = _queue.get()
        if text is None:
            return
        if not _voice_enabled:
            continue
        engine = _get_engine()
        if engine is None:
            continue
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[speak] TTS error: {e}")


def speak(text):
    """Queue ``text`` to be spoken aloud; returns the text immediately.

    Always returns the text so callers can display it regardless.
    """
    global _worker_thread
    text = str(text)
    if _voice_enabled and text.strip():
        with _worker_lock:
            if _worker_thread is None or not _worker_thread.is_alive():
                _worker_thread = threading.Thread(
                    target=_tts_loop, daemon=True, name="cortex-tts")
                _worker_thread.start()
        _queue.put_nowait(text)
    return text
