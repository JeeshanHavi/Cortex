"""Cortex entry point — CLI deploy loop and backward-compat facade.

The real implementation lives in packages:

    core/    intents, command handlers, runtime state, pipeline
    brain/   LLM backends, conversation, self-programmer, user profile
    tools/   automation modules (web, media, email, image, ...)
    vision/  camera pipelines (virtual mouse, object tracking, ...)
    voice/   speech-to-text and text-to-speech
    ui/      desktop interface (Flet; Tkinter legacy fallback)

This module re-exports the names older code (e.g. the Tkinter GUI)
expects on ``cortex.*`` and provides the ``deploy()`` REPL.
"""

from core import commands, intents, runtime
from core.pipeline import handle_command

# Re-exports kept for backward compatibility
EXIT = commands.EXIT
intents_data = intents.intents_data
load_intents = intents.load_intents
handle_command = handle_command

# Vision runtime controls (gui.py Control tab uses these names)
_start_virtual_mouse = runtime.start_virtual_mouse
_stop_virtual_mouse = runtime.stop_virtual_mouse
_start_object_tracker = runtime.start_object_tracker
_stop_object_tracker = runtime.stop_object_tracker


def __getattr__(name):
    """Live re-export of runtime state (threads/events mutate in core)."""
    if name in ("virtual_mouse_thread", "object_tracker_thread",
                "virtual_mouse_stop", "object_tracker_stop"):
        return getattr(runtime, name)
    raise AttributeError(f"module 'cortex' has no attribute {name!r}")


def deploy():
    """Console REPL: type commands until 'exit'."""
    print("Cortex CLI — type a command, or 'exit' to quit.")
    while True:
        try:
            user_input = input("You: ").strip()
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
