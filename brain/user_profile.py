"""User profile store for Cortex.

Persists the user's details (name, contact info, contacts, preferences,
custom commands) to ``DataBase/user_profile.json``.

When the profile is updated, ``on_profile_updated()``:
  1. rewrites ``DataBase/user_memory.txt`` — a plain-text memory that is
     injected into every LLM prompt, so the model "knows" the user,
  2. refreshes the SPM function index,
  3. applies voice preference to the TTS engine.

This is how Cortex "retrains" on user details: the intent classifier
classifies commands, while personalization reaches the model through
persistent memory injected into its context on every call.
"""

import json

import paths

PROFILE_PATH = paths.DATA_DIR / "user_profile.json"
MEMORY_PATH = paths.DATA_DIR / "user_memory.txt"

DEFAULT_PROFILE = {
    "name": "",
    "email": "",
    "phone": "",
    "occupation": "",
    "city": "",
    "about": "",
    "music_folder": "",       # local folder Cortex searches before streaming
    "music_platform": "youtube_music",  # fallback streaming service
    "music_source": "local_first",      # local_first | internet_first | local_only | internet_only
    "preferences": {
        "voice": True,
        "language": "English",
        "response_style": "short",
        "theme": "dark",
    },
    "contacts": [],  # [{"name": "", "email": "", "phone": ""}]
    "custom_commands": [],  # [{"phrase": "", "response": ""}]
}


def _merge_defaults(data):
    merged = dict(DEFAULT_PROFILE)
    merged.update({k: v for k, v in data.items() if k in DEFAULT_PROFILE})
    for key in ("preferences",):
        sub = dict(DEFAULT_PROFILE[key])
        sub.update(merged.get(key) or {})
        merged[key] = sub
    for key in ("contacts", "custom_commands"):
        merged[key] = list(merged.get(key) or [])
    return merged


_PROFILE_CACHE = {"mtime": None, "data": None}


def load_profile():
    """Load the profile JSON, cached by file mtime.

    Called several times per message (contacts, custom commands, prompt
    context, prefs) — re-reading + re-parsing the file each time was the
    hot path on every command.
    """
    try:
        mtime = PROFILE_PATH.stat().st_mtime
    except OSError:
        mtime = None
    if _PROFILE_CACHE["data"] is not None and _PROFILE_CACHE["mtime"] == mtime:
        return _PROFILE_CACHE["data"]
    data = _merge_defaults({})
    if PROFILE_PATH.exists():
        try:
            data = _merge_defaults(
                json.loads(PROFILE_PATH.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    _PROFILE_CACHE["mtime"] = mtime
    _PROFILE_CACHE["data"] = data
    return data


def save_profile(data):
    PROFILE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _PROFILE_CACHE["data"] = None  # force reload even on coarse mtimes


def profile_context(max_chars=1500):
    """Format the profile as a compact block for LLM prompts."""
    p = load_profile()
    lines = ["User profile:"]
    for label, key in (("Name", "name"), ("Email", "email"), ("Phone", "phone"),
                       ("Occupation", "occupation"), ("City", "city")):
        if p.get(key):
            lines.append(f"- {label}: {p[key]}")
    if p.get("about"):
        lines.append(f"- About: {p['about']}")
    prefs = p.get("preferences", {})
    pref_bits = [f"{k}={v}" for k, v in prefs.items()]
    if pref_bits:
        lines.append("- Preferences: " + ", ".join(pref_bits))
    contacts = p.get("contacts", [])
    if contacts:
        bits = []
        for c in contacts:
            parts = [c.get("name", "")] + [x for x in (c.get("email"), c.get("phone")) if x]
            if any(parts):
                bits.append(" ".join(x for x in parts if x))
        if bits:
            lines.append("- Contacts: " + "; ".join(bits))
    customs = p.get("custom_commands", [])
    if customs:
        lines.append("- Custom commands: " + "; ".join(
            f'"{c.get("phrase", "")}" -> "{c.get("response", "")}"' for c in customs))
    text = "\n".join(lines)
    # Append explicit user memories when enabled (separate store from the
    # static profile — see brain/memory.py).
    try:
        from brain import memory as _mem
        block = _mem.context_block()
        if block:
            text += "\n\n" + block
    except Exception:
        pass
    return text[:max_chars]


def rewrite_memory():
    """Write the persistent user-memory file injected into prompts."""
    MEMORY_PATH.write_text(profile_context(max_chars=4000), encoding="utf-8")


def find_contact(query):
    """Look up a saved contact by name.

    Matches case-insensitively on the contact's name — exact match first,
    then substring in either direction ('jo' finds 'John'). Returns the
    contact dict or None.
    """
    q = (query or "").strip().lower()
    if not q:
        return None
    contacts = load_profile().get("contacts", [])
    for c in contacts:
        name = str(c.get("name", "")).strip().lower()
        if name == q:
            return c
    for c in contacts:
        name = str(c.get("name", "")).strip().lower()
        if name and (name in q or q in name):
            return c
    return None


def match_custom_command(user_input):
    """Return the custom response if ``user_input`` matches a saved phrase."""
    for cmd in load_profile().get("custom_commands", []):
        phrase = str(cmd.get("phrase", "")).strip().lower()
        if phrase and phrase in user_input:
            return cmd.get("response", "")
    return None


def on_profile_updated():
    """'Retrain' Cortex on the updated profile.

    Rewrites the user-memory file (injected into every LLM prompt),
    refreshes the SPM function index, and applies the voice preference.
    """
    profile = load_profile()
    rewrite_memory()

    try:
        from brain import self_programmer
        self_programmer.scan_function_index()
    except Exception:
        pass

    try:
        from voice.speak import set_voice_enabled
        set_voice_enabled(bool(profile.get("preferences", {}).get("voice", True)))
    except Exception:
        pass

    return profile
