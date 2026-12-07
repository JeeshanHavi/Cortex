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


def load_profile():
    if PROFILE_PATH.exists():
        try:
            return _merge_defaults(json.loads(PROFILE_PATH.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    return _merge_defaults({})


def save_profile(data):
    PROFILE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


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
    return "\n".join(lines)[:max_chars]


def rewrite_memory():
    """Write the persistent user-memory file injected into prompts."""
    MEMORY_PATH.write_text(profile_context(max_chars=4000), encoding="utf-8")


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
        from Nervous_sys import self_programmer
        self_programmer.scan_function_index()
    except Exception:
        pass

    try:
        from Arms.Speak import set_voice_enabled
        set_voice_enabled(bool(profile.get("preferences", {}).get("voice", True)))
    except Exception:
        pass

    return profile
