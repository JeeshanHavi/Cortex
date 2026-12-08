import os

import paths
import speech_recognition as sr


def listen():
    r = sr.Recognizer()
    r.pause_threshold = 1
    with sr.Microphone() as source:
        print("Listening...")
        audio = r.listen(source)
    try:
        print("Recognizing...")
        query = r.recognize_google(audio, language="en")
    except Exception:
        return ""

    query = str(query).lower()
    print(query)
    return query


def wakeup():
    key_command = listen()
    if "wake up" in key_command:
        os.startfile(str(paths.ROOT / "cortex.py"))


def main():
    while True:
        wakeup()


if __name__ == "__main__":
    main()
