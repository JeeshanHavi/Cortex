import speech_recognition as sr


def listen():
    r = sr.Recognizer()
    r.pause_threshold = 1

    with sr.Microphone() as source:
        print("Listening.....")
        audio = r.listen(source)

    try:
        print("Recognizing.....")
        query = r.recognize_google(audio, language="en-in")
        print(f"User : {query}")
    except sr.UnknownValueError:
        print("Could not understand audio.")
        return ""
    except sr.RequestError as e:
        print(f"Speech recognition service error: {e}")
        return ""
    except Exception as e:
        print(f"Microphone error: {e}")
        return ""

    return str(query).lower()


def mic():
    return listen()
