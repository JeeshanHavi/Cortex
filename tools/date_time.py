import datetime
import re
from voice.speak import speak

# Function to get the current date and time
def get_datetime_info():
    now = datetime.datetime.now()
    return f"Current date and time: {now.strftime('%Y-%m-%d %H:%M:%S')}"

def main(user):

    user_input = user

    if re.search(r"\b(?:time|date|day|month|year|clock|hour|minute)\b",
                 user_input, re.I):
        result = get_datetime_info()
        print(result)
        speak(result)
        return result
    else:
        result = "Sorry, I could not get that, you might like to try again"
        print(result)
        speak(result)
        return result
