# Imports
import re

import paths
from voice.speak import speak

# Define the prompt template for the conversation
template = """
Answer the question below
try answering in short within 30 words
Do not elaborate your answers
Do not repeat your previous answers — answer the new question only.

Here is the conversation history: {context}

Question: {question}

Answer:
"""

# File to store conversations
conversation_file = paths.CHAT_LOG_PATH

# Keep only the most recent part of the history so the prompt stays bounded
MAX_CONTEXT_CHARS = 4000


def load_previous_conversations():
    """Load the tail of the conversation log for prompt context.

    Reads only the last bytes of the file — the log grows forever, and
    ``read()``-ing all of it on every LLM call gets slower over time.
    """
    try:
        size = conversation_file.stat().st_size
        with open(conversation_file, "rb") as file:
            # UTF-8 chars are <=4 bytes; 4x headroom keeps us under the cap
            file.seek(max(0, size - MAX_CONTEXT_CHARS * 4))
            return file.read().decode("utf-8", "ignore")[-MAX_CONTEXT_CHARS:]
    except OSError:
        return ""  # missing or unreadable file -> empty context


def save_conversation(user_input, ai_response):
    """Append the current conversation to the text file.

    Strips UI markers ([img]url, [link]label|url) so the saved log stays
    readable; link labels are kept as plain text.
    """
    clean = re.sub(r"\[img\]\S+", "", str(ai_response))
    clean = re.sub(r"\[link\]([^|\n]+)\|\S+", r"\1", clean)
    clean = re.sub(r"[ \t]+\n", "\n", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    with open(conversation_file, "a", encoding="utf-8") as file:
        file.write(f"\nUser:  {user_input}\nCortex: {clean}\n")
    # Keep the log bounded — it only ever feeds the tail-read above.
    try:
        if conversation_file.stat().st_size > 400_000:
            tail = conversation_file.read_bytes()[-200_000:]
            conversation_file.write_bytes(tail)
    except OSError:
        pass


def conversation(user):
    # Load previous conversations into context, plus the user's profile
    from brain.user_profile import profile_context
    context = profile_context() + "\n\n" + load_previous_conversations()
    user_input = user

    # Invoke the configured LLM (Ollama or OpenAI-compatible API)
    from brain import llm
    prompt = template.format(context=context, question=user_input)
    result = llm.invoke(prompt)

    # Speak the response and print it
    print(f"Cortex: {speak(result)}")

    # Save the current conversation to the text file
    save_conversation(user_input, result)
    return result
