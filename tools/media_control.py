import time

from voice.speak import speak

# Commands understood by media_control(), longest first for matching
KNOWN_COMMANDS = [
    "play next track",
    "play previous track",
    "play media",
    "pause media",
    "mute media",
    "unmute media",
    "increase system brightness",
    "decrease system brightness",
    "increase system volume",
    "decrease system volume",
    "system volume up",
    "system volume down",
]


def media_control(command, value=1):
    """
    Simulates media control commands using keyboard shortcuts.

    :param command: str, the media control command (e.g., play, pause, volume up, etc.)
    :param value: int, the number of times to press the key (default is 1)
    """
    try:
        import pyautogui
    except ImportError:
        print("Media control requires 'pyautogui': pip install pyautogui")
        return
    try:
        # Play/Pause
        if command in ("play media", "pause media"):
            pyautogui.press("playpause")
            speak(f"Media {command}ed.")

        # Next/Previous Track
        elif command == "play next track":
            pyautogui.press("nexttrack")
            speak("Skipped to the next track.")
        elif command == "play previous track":
            pyautogui.press("prevtrack")
            speak("Went back to the previous track.")

        # Mute/Unmute
        elif command in ("mute media", "unmute media"):
            pyautogui.press("volumemute")
            speak(f"Volume {command}d.")

        # Volume Control
        elif command in ("system volume up", "increase system volume"):
            for _ in range(value):
                pyautogui.press("volumeup")
                time.sleep(0.01)
            speak(f"Increased volume by {value} steps.")
        elif command in ("system volume down", "decrease system volume"):
            for _ in range(value):
                pyautogui.press("volumedown")
                time.sleep(0.01)
            speak(f"Decreased volume by {value} steps.")

        # Brightness Control
        elif command == "increase system brightness":
            for _ in range(value):
                pyautogui.press("brightnessup")
                time.sleep(0.1)
            speak(f"Increased brightness by {value} steps.")
        elif command == "decrease system brightness":
            for _ in range(value):
                pyautogui.press("brightnessdown")
                time.sleep(0.1)
            speak(f"Decreased brightness by {value} steps.")

        # Invalid Command
        else:
            print(f"Invalid command: {command}")
            speak(f"Sorry, I don't understand the command: {command}.")

    except Exception as e:
        print(f"An error occurred: {e}")
        speak("An error occurred while executing the command.")


def parse_command(user_input):
    """
    Parses free-form user input into a known command and repeat count.

    :param user_input: str, the raw input from the user
    :return: tuple (command, value)
    """
    text = " ".join(user_input.lower().split())

    # Extract a trailing number as the repeat count, if present
    value = 1
    words = text.split()
    if words and words[-1].isdigit():
        value = max(1, int(words[-1]))
        text = " ".join(words[:-1])

    # Longest matching known command wins (e.g. "play next track" over "play media")
    for command in sorted(KNOWN_COMMANDS, key=len, reverse=True):
        if command in text:
            return command, value

    # Friendly aliases
    aliases = {
        "volume up": "system volume up",
        "volume down": "system volume down",
        "increase volume": "increase system volume",
        "decrease volume": "decrease system volume",
        "brightness up": "increase system brightness",
        "brightness down": "decrease system brightness",
        "increase brightness": "increase system brightness",
        "decrease brightness": "decrease system brightness",
        "next": "play next track",
        "previous": "play previous track",
        "pause": "pause media",
        "play": "play media",
    }
    for alias, command in aliases.items():
        if alias in text:
            return command, value

    return text, value


def main(user):
    user_input = user
    command, value = parse_command(user_input)
    media_control(command, value)
    return command
