import json
import os
import threading

import paths
from Nervous_sys.brain import conversation
from Nervous_sys import self_programmer
from Nervous_sys.user_profile import match_custom_command
from Function.AppAuto import web_auto, music_auto
from Function.TaskAuto import media_control
from Function.GeneralAuto import date_time

EXIT = "__EXIT__"

# Track the state of background tasks
virtual_mouse_thread = None
object_tracker_thread = None
virtual_mouse_stop = threading.Event()
object_tracker_stop = threading.Event()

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


def load_intents(file_path):
    """Load intent tags mapped to their trigger phrases."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {intent["tag"]: intent["patterns"] for intent in data["intents"]}


intents_data = load_intents(paths.INTENTS_PATH)


def _matches(user_input, tag):
    return user_input in intents_data.get(tag, [])


def _start_virtual_mouse():
    global virtual_mouse_thread
    if virtual_mouse_thread and virtual_mouse_thread.is_alive():
        return "Virtual mouse is already running."
    from Computer_Vision import virtual_mouse
    virtual_mouse_stop.clear()
    virtual_mouse_thread = threading.Thread(
        target=virtual_mouse.v_mouse, kwargs={"stop_event": virtual_mouse_stop},
        daemon=True,
    )
    virtual_mouse_thread.start()
    return "Virtual mouse started. Say 'close virtual mouse' to stop it."


def _stop_virtual_mouse():
    if virtual_mouse_thread and virtual_mouse_thread.is_alive():
        virtual_mouse_stop.set()
        return "Stopping virtual mouse..."
    return "Virtual mouse is not currently running."


def _start_object_tracker():
    global object_tracker_thread
    if object_tracker_thread and object_tracker_thread.is_alive():
        return "Object tracker is already running."
    from Computer_Vision import object_tracking
    object_tracker_stop.clear()
    object_tracker_thread = threading.Thread(
        target=object_tracking.object_tracking,
        kwargs={"stop_event": object_tracker_stop},
        daemon=True,
    )
    object_tracker_thread.start()
    return "Object tracker started. Say 'close object tracker' to stop it."


def _stop_object_tracker():
    if object_tracker_thread and object_tracker_thread.is_alive():
        object_tracker_stop.set()
        return "Stopping object tracker..."
    return "Object tracker is not currently running."


def handle_command(user_input, ask=input):
    """Dispatch a user command and return Cortex's reply text.

    ``ask`` is a callable ``ask(question) -> answer`` used by commands
    that need follow-up input. The CLI passes ``input``; the GUI passes a
    chat-based prompter. Returns ``EXIT`` for the exit command.
    """
    user_input = user_input.strip().lower()
    if not user_input:
        return ""

    if _matches(user_input, "exit"):
        return EXIT

    # Virtual mouse handling
    if _matches(user_input, "start virtual mouse"):
        return _start_virtual_mouse()
    if _matches(user_input, "close virtual mouse"):
        return _stop_virtual_mouse()

    # Object tracker handling
    if _matches(user_input, "start object tracker"):
        return _start_object_tracker()
    if _matches(user_input, "close object tracker"):
        return _stop_object_tracker()

    # Web automation
    if any(action in user_input for action in ("visit", "launch", "open")):
        return web_auto.web_auto(user=user_input) or "Done."

    # Media control
    if any(command in user_input for command in MEDIA_COMMANDS):
        return media_control.main(user=user_input) or "Done."

    # Music
    if _matches(user_input, "music"):
        music_query = ask("Enter music name: ")
        return music_auto.play_music(user=music_query) or f"Playing: {music_query}"

    # Date / time
    if any(command in user_input for command in DATE_TIME_COMMANDS):
        return date_time.main(user=user_input) or "Done."

    # Email
    if _matches(user_input, "send email"):
        from Function.AppAuto import automated_email
        automated_email.email_info(ask=ask)
        return "Email flow finished."

    # Alarm / timer
    if _matches(user_input, "set alarm"):
        from Function.GeneralAuto import alarm_auto
        alarm_auto.set_alarm(ask=ask)
        return "Alarm set."
    if _matches(user_input, "set timer"):
        from Function.GeneralAuto import alarm_auto
        alarm_auto.set_timer(ask=ask)
        return "Timer finished."

    # Image generation
    if _matches(user_input, "generate image"):
        prompt_text = ask("Describe the image: ")
        from Function.TaskAuto import image_generator
        image_generator.generate_image(prompt_text)
        return "Image generated and saved as generated_image.png."

    # Image search / scraping
    if _matches(user_input, "search images"):
        query = ask("Search query: ")
        from Function.TaskAuto import img_scarpper
        img_scarpper.main(query=query)
        return f"Image search complete for '{query}'."

    # User-defined custom commands from the profile
    custom = match_custom_command(user_input)
    if custom is not None:
        return custom

    # Self-Programming Module: learned/generated functions, then the LLM
    # decides between generating a new function and plain conversation
    reply = self_programmer.try_handle(user_input)
    if reply is not None:
        return reply

    return conversation(user=user_input)


def deploy():
    while True:
        try:
            user_input = input("Enter your command: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting the program...")
            break

        if not user_input:
            continue

        reply = handle_command(user_input)
        if reply == EXIT:
            print("Exiting the program...")
            break
        if reply:
            print(f"Cortex: {reply}")


if __name__ == "__main__":
    deploy()
