# Imports
import paths
from Arms.Speak import speak

# Define the prompt template for the conversation
template = """
Answer the question below
try answering in short within 30 words
Do not elaborate your answers

Here is the conversation history: {context}

Question: {question}

Answer:
"""

# File to store conversations
conversation_file = paths.CHAT_LOG_PATH

# Keep only the most recent part of the history so the prompt stays bounded
MAX_CONTEXT_CHARS = 4000


def load_previous_conversations():
    """Load previous conversations from a text file."""
    try:
        with open(conversation_file, "r", encoding="utf-8") as file:
            return file.read()[-MAX_CONTEXT_CHARS:]
    except FileNotFoundError:
        return ""  # Return empty string if file does not exist


def save_conversation(user_input, ai_response):
    """Append the current conversation to the text file."""
    with open(conversation_file, "a", encoding="utf-8") as file:
        file.write(f"\nUser:  {user_input}\nCortex: {ai_response}\n")


def conversation(user):
    # Load previous conversations into context, plus the user's profile
    from Nervous_sys.user_profile import profile_context
    context = profile_context() + "\n\n" + load_previous_conversations()
    user_input = user

    # Invoke the configured LLM (Ollama or OpenAI-compatible API)
    from Nervous_sys import llm
    prompt = template.format(context=context, question=user_input)
    result = llm.invoke(prompt)

    # Speak the response and print it
    print(f"Cortex: {speak(result)}")

    # Save the current conversation to the text file
    save_conversation(user_input, result)
    return result
