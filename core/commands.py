"""Command handlers — one per intent tag.

Signature: ``handler(user_input, ask) -> reply text``.

``user_input`` is already normalized (see ``core.intents.normalize``).
``ask`` is ``ask(question) -> answer`` — the CLI passes ``input``; GUIs
pass a chat-based prompter. Handlers may wrap ``ask`` to prefill answers
extracted from the user's own phrasing (e.g. "set timer for 5 minutes").
"""

import os
import re

from tools import web_auto, music_auto, media_control, date_time

from core import runtime
from core.intents import normalize

EXIT = "__EXIT__"

MEDIA_COMMANDS = [
    "play media", "pause media", "play next track", "play previous track",
    "mute media", "unmute media", "system volume up", "increase system volume",
    "system volume down", "decrease system volume",
    "increase system brightness", "decrease system brightness",
]

DATE_TIME_COMMANDS = [
    "what is the time", "what is the date", "the time", "the date",
    "date", "time", "whats the date", "whats the time",
]

# Real clock/date questions only — 'time machine', 'blind date',
# 'reverse the time' must NOT match just because they contain the word.
_DATE_TIME_RE = re.compile(
    r"\bwhat(?:'s|s| is| was)?\s+(?:the\s+|current\s+)?(?:time|date)\b"
    r"|\bwhat\s+(?:time|date|year|day|month)\s+is\s+it\b"
    r"|\bcurrent\s+(?:time|date|year|day|month)\b"
    r"|\b(?:time|date|year)\s+is\s+it\b"
    r"|\btell\s+(?:me\s+)?(?:the\s+)?(?:time|date)\b"
    r"|\btime\s+now\b|\bdate\s+today\b"
    r"|^[\s.,!?]*(?:what\s+)?(?:is\s+)?(?:the\s+|current\s+)?"
    r"(?:time|date|year|day|month)[\s.,!?]*$", re.I)


# ---------------------------------------------------------------------------
# Small extraction helpers — pull arguments out of natural phrasing so the
# user doesn't have to answer follow-up prompts when they already did.
# ---------------------------------------------------------------------------

def _strip_pattern(user_input, pattern):
    """Remove a leading command phrase; return the remaining argument text."""
    return re.sub(pattern, "", user_input, count=1, flags=re.IGNORECASE).strip(" .,!?")


def _prefill_ask(ask, *answers):
    """Wrap ``ask`` so the first N questions are answered from ``answers``.

    ``None`` entries are skipped (the real ``ask`` is used instead).
    """
    queue = [a for a in answers if a]

    def chained(question):
        if queue:
            return queue.pop(0)
        return ask(question)

    return chained


def _extract_minutes(user_input):
    m = re.search(r"(\d+)\s*(?:min(?:ute)?s?|hour)s?\b", user_input)
    if not m:
        return None
    value = int(m.group(1))
    if re.search(r"hour", m.group(0)):
        value *= 60
    return str(value)


def _extract_time(user_input):
    """Pull '7', '7:30', '7am', '19:00' out of an alarm command -> 'HH:MM'."""
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", user_input)
    if not m:
        return None
    hour, minute, meridiem = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if meridiem:
        if meridiem == "pm" and hour < 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
    elif hour <= 12 and re.search(r"\b(at|for|alarm)\b", user_input):
        hour += 12  # bare '7' with no meridiem likely means evening
    return f"{hour:02d}:{minute:02d}"


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _cmd_exit(user_input, ask):
    return EXIT


def _cmd_greeting(user_input, ask):
    name = ""
    try:
        from brain.user_profile import load_profile
        name = load_profile().get("name", "")
    except Exception:
        pass
    return f"Hello{' ' + name if name else ''}! How can I help you today?"


def _cmd_bye(user_input, ask):
    return "Goodbye! Let me know if you need anything else."


def _cmd_start_virtual_mouse(user_input, ask):
    return runtime.start_virtual_mouse()


def _cmd_stop_virtual_mouse(user_input, ask):
    return runtime.stop_virtual_mouse()


def _cmd_start_object_tracker(user_input, ask):
    return runtime.start_object_tracker()


def _cmd_stop_object_tracker(user_input, ask):
    return runtime.stop_object_tracker()


def _cmd_visit_site(user_input, ask):
    """'visit youtube', 'open google', or any 'visit/launch/open <site>'."""
    return web_auto.web_auto(user=user_input) or "Done."


def _close_windows_by_title(target):
    """Close visible top-level windows whose title contains ``target``.

    Pure Win32 (ctypes) — no pyautogui dependency. Returns the number of
    windows signalled with WM_CLOSE.
    """
    if os.name != "nt":
        return 0
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    needle = target.lower()
    matches = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if needle in buf.value.lower():
                    matches.append(hwnd)
        return True

    user32.EnumWindows(_enum_cb, 0)
    WM_CLOSE = 0x0010
    for hwnd in matches:
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    return len(matches)


def _cmd_close_site(user_input, ask):
    """'close youtube' / 'close google' — closes matching OS windows."""
    target = re.sub(
        r"^(?:close|closing|shut\s+down|switch\s+off|turn\s+off|"
        r"terminate|deactivate|exit)\s+", "", user_input).strip()
    if not target:
        return "Close what? Name the app or site."
    try:
        closed = _close_windows_by_title(target)
        if not closed:
            return f"Couldn't find an open window matching '{target}'."
        return f"Closed {closed} window(s) matching '{target}'."
    except Exception as e:
        return f"Couldn't close '{target}': {e}"


def _cmd_music(user_input, ask):
    """'play music kesari' plays directly; bare 'play music' asks."""
    query = _strip_pattern(
        user_input,
        r"^(?:please\s+)?(?:play|start|put\s+on|listen\s+to)\s+"
        r"(?:some\s+|a\s+|the\s+)?(?:music|song|tracks?)\b\s*")
    if not query:
        query = ask("Enter music name: ")
    if not query:
        return "No music query provided."
    return music_auto.play_music(query) or f"Playing: {query}"


def _cmd_send_email(user_input, ask):
    from tools import automated_email
    automated_email.email_info(ask=ask)
    return "Email flow finished."


def _cmd_set_alarm(user_input, ask):
    from tools import alarm_auto
    alarm_auto.set_alarm(ask=_prefill_ask(ask, _extract_time(user_input)))
    return "Alarm set."


def _cmd_set_timer(user_input, ask):
    from tools import alarm_auto
    alarm_auto.set_timer(ask=_prefill_ask(ask, _extract_minutes(user_input)))
    return "Timer finished."


def _cmd_generate_image(user_input, ask):
    prompt_text = _strip_pattern(
        user_input,
        r"^(?:please\s+)?(?:generate|create|make|draw|paint)\s+"
        r"(?:me\s+)?(?:an?\s+|the\s+|some\s+)?"
        r"(?:image|picture|photo|art|wallpaper|logo|drawing|portrait)\s*"
        r"(?:of|depicting|showing|for)?\s*")
    prompt_text = re.sub(r"^(?:of|a|an|the)\s+", "", prompt_text).strip()
    if not prompt_text:
        prompt_text = ask("Describe the image: ")
    if not prompt_text:
        return "No image description provided."
    from tools import image_generator
    image_generator.generate_image(prompt_text)
    return "Image generated and saved as generated_image.png."


def _cmd_search_images(user_input, ask):
    query = _strip_pattern(
        user_input,
        r"^(?:please\s+)?(?:search|find|scrape|google|look\s+up)\s+"
        r"(?:for\s+)?(?:some\s+|a\s+|the\s+)?"
        r"(?:images?|pictures?|photos?)\s*(?:of|for)?\s*")
    if not query:
        query = ask("Search query: ")
    if not query:
        return "No search query provided."
    from tools import img_scarpper
    img_scarpper.main(query=query)
    return f"Image search complete for '{query}'."


# ---------------------------------------------------------------------------
# Security / CCTV
# ---------------------------------------------------------------------------

def _cmd_arm_security(user_input, ask):
    from tools import security
    return security.arm()


def _cmd_disarm_security(user_input, ask):
    from tools import security
    return security.disarm()


def _cmd_security_status(user_input, ask):
    from tools import security
    return security.status()


def _cmd_cctv_snapshot(user_input, ask):
    from tools import cctv
    return cctv.snapshot()


def _cmd_cctv_start(user_input, ask):
    from tools import cctv
    return cctv.start()


def _cmd_cctv_stop(user_input, ask):
    from tools import cctv
    return cctv.stop()


def _cmd_cctv_status(user_input, ask):
    from tools import cctv
    return cctv.status()


def _cmd_cctv_events(user_input, ask):
    from tools import cctv
    return cctv.events()


# ---------------------------------------------------------------------------
# Desktop automation
# ---------------------------------------------------------------------------

def _cmd_screenshot(user_input, ask):
    from tools import desktop
    return desktop.screenshot()


def _cmd_lock_pc(user_input, ask):
    from tools import desktop
    return desktop.lock_pc()


def _cmd_list_windows(user_input, ask):
    from tools import desktop
    return desktop.list_windows()


def _cmd_iot_status(user_input, ask):
    from tools import iot
    return iot.status()


def _cmd_shutdown_pc(user_input, ask):
    from tools import desktop
    return desktop.shutdown_pc()


def _cmd_restart_pc(user_input, ask):
    from tools import desktop
    return desktop.restart_pc()


def _cmd_cancel_shutdown(user_input, ask):
    from tools import desktop
    return desktop.cancel_shutdown()


def call_contact(name, ask):
    """Dial a saved contact's phone number via the OS 'tel:' handler."""
    from brain.user_profile import find_contact
    contact = find_contact(name)
    if contact is None and len((name or "").split()) <= 4:
        name = ask("Who should I call? ") or name
        contact = find_contact(name)
    if contact is None:
        return (f"I don't have a contact named '{name}'. "
                "Add them under Profile → Contacts.")
    phone = str(contact.get("phone", "")).strip()
    label = contact.get("name") or name
    if not phone:
        return f"{label} has no phone number saved."
    try:
        if os.name == "nt":
            os.startfile(f"tel:{phone}")
        else:
            import webbrowser
            webbrowser.open(f"tel:{phone}")
        return f"Calling {label} at {phone}."
    except Exception as e:
        return f"Couldn't start the call: {e}"


# intent tag -> handler. Tags not listed here (or with no patterns) fall
# through to the keyword systems in ``core.pipeline``.
INTENT_HANDLERS = {
    "exit": _cmd_exit,
    "greeting": _cmd_greeting,
    "bye": _cmd_bye,
    "start virtual mouse": _cmd_start_virtual_mouse,
    "close virtual mouse": _cmd_stop_virtual_mouse,
    "start object tracker": _cmd_start_object_tracker,
    "close object tracker": _cmd_stop_object_tracker,
    "visit youtube": _cmd_visit_site,
    "visit google": _cmd_visit_site,
    "close google": _cmd_close_site,
    "close youtube": _cmd_close_site,
    "music": _cmd_music,
    "send email": _cmd_send_email,
    "set alarm": _cmd_set_alarm,
    "set timer": _cmd_set_timer,
    "generate image": _cmd_generate_image,
    "search images": _cmd_search_images,
    "arm security": _cmd_arm_security,
    "disarm security": _cmd_disarm_security,
    "security status": _cmd_security_status,
    "cctv snapshot": _cmd_cctv_snapshot,
    "cctv start": _cmd_cctv_start,
    "cctv stop": _cmd_cctv_stop,
    "cctv status": _cmd_cctv_status,
    "cctv events": _cmd_cctv_events,
    "screenshot": _cmd_screenshot,
    "lock pc": _cmd_lock_pc,
    "list windows": _cmd_list_windows,
    "iot status": _cmd_iot_status,
    "shutdown pc": _cmd_shutdown_pc,
    "restart pc": _cmd_restart_pc,
    "cancel shutdown": _cmd_cancel_shutdown,
}


def _contact_card(contact):
    name = str(contact.get("name") or "?")
    lines = [f"{name}:"]
    for label, key in (("Phone", "phone"), ("Email", "email")):
        v = str(contact.get(key, "")).strip()
        if v:
            lines.append(f"{label}: {v}")
    if len(lines) == 1:
        lines.append("no phone or email saved")
    return "\n".join(lines)


def contact_answer(user_input):
    """Instant answers about saved contacts — no LLM needed."""
    from brain.user_profile import find_contact
    q = user_input.strip().lower().rstrip("?.!")
    if not q:
        return None

    name, explicit = None, False
    m = re.match(r"(.+?)'s\s+(?:phone(?:\s+number)?|number|email|"
                 r"contact(?:\s+info)?|age|birthday|address)\b", q)
    if m:
        name, explicit = m.group(1).strip(), True
    else:
        m = re.match(r"(?:phone\s+number|number|phone|email|"
                     r"contact(?:\s+info)?|details?|info)\s+"
                     r"(?:of|for|about)\s+(.+)$", q)
        if m:
            name, explicit = m.group(1).strip(), True
        else:
            m = re.match(r"(?:who\s+is|who's|whos)\s+(.+)$", q)
            if m:
                name = m.group(1).strip()

    if name:
        name = re.sub(r"\s+(?:please|for me)$", "", name).strip()
        contact = find_contact(name)
        if contact is not None:
            return _contact_card(contact)
        if explicit:
            return (f"I don't have a contact named '{name}'. "
                    "Add them under Profile → Contacts.")
        return None

    # Bare name that matches a saved contact -> show the card.
    if re.fullmatch(r"[a-z][a-z .'-]{0,40}", q):
        contact = find_contact(q)
        if contact is not None:
            return _contact_card(contact)
    return None


def meta_answer(user_input):
    """Instant answers for questions about Cortex itself — no LLM needed."""
    q = user_input.strip().lower()

    if re.search(r"\b(?:who\s+(?:made|created|built|designed|wrote)\s+you|"
                 r"who\s+are\s+you|what\s+are\s+you|your\s+name|"
                 r"who\s+(?:is|was)\s+your\s+(?:creator|developer|maker)|"
                 r"about\s+yourself)\b", q):
        return ("I'm Cortex — a personal AI assistant running on this "
                "machine. I chat, automate your PC, handle media and "
                "vision tasks, and I can even write my own functions. "
                "I was created by Jeeshan Havi.")

    if re.search(r"\b(?:what\s+can\s+you\s+do|help|what\s+do\s+you\s+do|"
                 r"your\s+(?:features|capabilities|commands)|"
                 r"list\s+(?:your\s+)?(?:commands|features|abilities)|"
                 r"show\s+(?:me\s+)?(?:commands|features))\b", q):
        return ("Here's what I can do:\n"
                "• Chat & answer questions — facts and how-tos come from "
                "live web search, everything else uses the LLM.\n"
                "• Music — 'play music <song>' with a mini player, "
                "queue, up-next and seek.\n"
                "• Automation — open apps/sites, control mouse/keyboard, "
                "media keys, volume, brightness.\n"
                "• Alarms, timers, screenshots, window control, "
                "shutdown/restart.\n"
                "• Vision — virtual mouse, object tracking, CCTV "
                "snapshots.\n"
                "• Email, image generation/search, IoT devices, and "
                "custom commands from your profile.\n"
                "• I can even teach myself new functions when you ask "
                "for something I can't do yet.\n"
                "Type 'help' in the Commands tab for the full list.")

    return None


def keyword_handlers(user_input, ask):
    """Keyword-driven systems that have no intent patterns of their own."""
    # 'open app notepad' / 'launch app spotify' -> OS app launcher
    if re.search(r"\b(?:open|launch|start)\s+app\b", user_input):
        from tools import desktop
        return desktop.run(user_input)

    # Extended IoT: 'set thermostat to 22', 'dim lights to 50%',
    # 'lock the door', 'garage door status' — only fires when it finds
    # a real device, so it can't hijack normal commands.
    from tools import iot as _iot
    iot_reply = _iot.act(user_input)
    if iot_reply is not None:
        return iot_reply

    # Web automation catch-all: 'visit/launch/open <anything>'
    # (word boundaries — 'openai'/'reopen' must not trigger this)
    if any(re.search(rf"\b{action}\b", user_input)
           for action in ("visit", "launch", "open")):
        return web_auto.web_auto(user=user_input) or "Done."

    # Media control (play/pause/volume/brightness phrases)
    if any(command in user_input for command in MEDIA_COMMANDS):
        return media_control.main(user=user_input) or "Done."

    # 'next/previous track', 'fast forward', 'rewind' -> queue controls
    if re.match(r"(?:next|skip)(?:\s+track|\s+song)?\b", user_input):
        return music_auto.next_track()
    if re.match(r"(?:previous|prev)(?:\s+track|\s+song)?\b", user_input):
        return music_auto.prev_track()
    m = re.match(r"(?:fast\s+forward|forward|ff)(?:\s+(\d+)\s*(?:s|sec|seconds?)?)?\s*$",
                 user_input)
    if m:
        return music_auto.seek(int(m.group(1) or 30))
    m = re.match(r"(?:rewind|back)(?:\s+(\d+)\s*(?:s|sec|seconds?)?)?\s*$",
                 user_input)
    if m:
        return music_auto.seek(-int(m.group(1) or 15))

    # 'stop/pause/resume music' -> control the background player
    m = re.match(r"(stop|pause|resume|continue)\s+(?:the\s+)?music\b",
                 user_input)
    if m:
        fn = {"stop": music_auto.stop_music,
              "pause": music_auto.pause_music,
              "resume": music_auto.resume_music,
              "continue": music_auto.resume_music}[m.group(1)]
        return fn()

    # 'play <song/artist/anything>' -> music (media phrases handled above)
    m = re.match(r"play\b\s*(.*)", user_input)
    if m:
        query = m.group(1).strip() or ask("What should I play? ")
        return music_auto.play_music(query) or f"Playing: {query}"

    # Date / time — question-shaped matches only, so 'time machine'
    # and 'blind date' don't get answered with the clock.
    if _DATE_TIME_RE.search(user_input):
        return date_time.main(user=user_input) or "Done."

    # IoT / smart home: 'turn on the light', 'switch off the fan'
    m = re.match(r"(?:turn|switch)\s+(on|off)\s+(.+)", user_input)
    if m:
        from tools import iot
        return iot.control(m.group(2), turn_on=(m.group(1) == "on"))

    # Desktop automation: mouse, keyboard, typing, hotkeys, apps
    if re.match(r"(?:move|click|type|press|hotkey|scroll)\b", user_input):
        from tools import desktop
        return desktop.run(user_input)

    # 'call john' / 'phone mom' -> dial a saved contact
    m = re.match(r"(?:call|phone|dial)\s+(.+)", user_input)
    if m and len(m.group(1).split()) <= 4:
        return call_contact(m.group(1), ask)

    return None
