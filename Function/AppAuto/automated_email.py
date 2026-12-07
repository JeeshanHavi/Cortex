import os
import smtplib
from email.message import EmailMessage

from Arms.Speak import speak


def send_email(receiver, subject, message):
    """Send an email via Gmail SMTP.

    Set the CORTEX_EMAIL and CORTEX_EMAIL_PASSWORD environment variables
    to your Gmail address and an app password.
    """
    sender = os.environ.get("CORTEX_EMAIL", "")
    password = os.environ.get("CORTEX_EMAIL_PASSWORD", "")
    if not sender or not password:
        raise RuntimeError(
            "Email credentials not configured. Set CORTEX_EMAIL and "
            "CORTEX_EMAIL_PASSWORD environment variables."
        )

    email = EmailMessage()
    email["From"] = sender
    email["To"] = receiver
    email["Subject"] = subject
    email.set_content(message)

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(sender, password)
        server.send_message(email)


email_list = {
    "shivansh": "shiva_soap@proton.me",
    "jeeshan": "jeeshanhavi@proton.me",
}


def email_info(ask=input):
    speak("To whom do you want to send the email?")
    name = ask("Recipient name: ").strip().lower()

    receiver = email_list.get(name)
    if receiver is None:
        speak(f"I don't have an email address for {name}.")
        print(f"Unknown recipient: {name}")
        return

    speak("What is the subject of your email?")
    subject = ask("Subject: ")

    speak("Tell me the text in your email")
    message = ask("Message: ")

    send_email(receiver, subject, message)
    speak("Your email is sent")
    print(f"Email sent to {receiver}")


if __name__ == "__main__":
    email_info()
