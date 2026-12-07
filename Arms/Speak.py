_engine = None
_engine_failed = False
_voice_enabled = True


def set_voice_enabled(enabled):
    """Turn spoken output on/off (profile preference / GUI toggle)."""
    global _voice_enabled
    _voice_enabled = bool(enabled)


def is_voice_enabled():
    return _voice_enabled


def _get_engine():
    """Return a shared pyttsx3 engine (initializing it is expensive).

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


def speak(text):
    """Speak ``text`` aloud (if voice is enabled and TTS available).

    Always returns the text so callers can display it regardless.
    """
    if _voice_enabled:
        engine = _get_engine()
        if engine is not None:
            try:
                engine.say(str(text))
                engine.runAndWait()
            except Exception as e:
                print(f"[speak] TTS error: {e}")
    return text
