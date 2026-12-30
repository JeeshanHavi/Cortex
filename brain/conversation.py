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
    readable; link labels are kept as plain text. Skipped entirely when
    conversation retention is disabled in privacy settings.
    """
    try:
        from brain import privacy
        if not privacy.load().get("keep_chat_log", True):
            return
    except Exception:
        pass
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


def conversation(user, task_kind="chat", on_chunk=None):
    # Load previous conversations into context, plus the user's profile.
    # The assembled context is cached by source-file signatures — profile
    # edits and new chat-log appends invalidate automatically.
    from brain.user_profile import profile_context
    from core import cachehierarchy as ch

    ctx_layer = ch.layer("prefix", max_entries=8, ttl=600)
    try:
        from brain import user_profile as up
        psig = str(up.PROFILE_PATH.stat().st_mtime_ns) \
            if up.PROFILE_PATH.exists() else "none"
    except Exception:
        psig = "?"
    try:
        csig = f"{conversation_file.stat().st_mtime_ns}:" \
               f"{conversation_file.stat().st_size}"
    except OSError:
        csig = "none"
    try:
        from brain import llm as _llm
        ssig = ch.key_hash(_llm.load_settings().get("model", ""),
                           _llm.load_settings().get("temperature", ""))
    except Exception:
        ssig = "?"
    ck = ch.prefix_key(psig, csig, "", ssig)
    context = ctx_layer.get(ck)
    if context is None:
        context = profile_context() + "\n\n" + \
            load_previous_conversations()
        ctx_layer.set(ck, context)
    user_input = user

    # Invoke the configured LLM via the policy-driven orchestrator
    # (privacy boundary → rate limits → profile → network/memory/latency)
    from brain import orchestrator
    prompt = template.format(context=context, question=user_input)
    res = orchestrator.execute(prompt, task_kind=task_kind,
                               on_chunk=on_chunk)
    result = res.get("text") or ""
    if not result and res.get("error"):
        raise RuntimeError(res["error"])

    # Speak the response and print it
    print(f"Cortex: {speak(result)}")

    # Save the current conversation to the text file
    save_conversation(user_input, result)
    return result
