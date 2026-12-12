"""The Cortex command pipeline.

    normalize -> best intent -> keyword systems -> custom commands
             -> self-programming module -> LLM conversation
"""

from brain import self_programmer
from brain.conversation import conversation
from brain.user_profile import match_custom_command

from core import commands
from core.intents import best_intent, normalize


def _save(user_input, reply):
    """Persist every exchange to the chat log (conversation() saves its
    own LLM replies, so this covers commands/router/SPM paths)."""
    try:
        from brain.conversation import save_conversation
        save_conversation(user_input, reply)
    except Exception:
        pass


def handle_command(user_input, ask=input, web=False, on_chunk=None):
    """Dispatch a user command and return Cortex's reply text.

    ``ask`` is a callable ``ask(question) -> answer`` used by commands
    that need follow-up input. The CLI passes ``input``; GUIs pass a
    chat-based prompter. Returns ``commands.EXIT`` for the exit command.

    ``web=True`` is the restricted mode used by the web bridge: it skips
    intents, keyword automation, custom commands and the self-programmer
    so remote visitors can only chat and use read-only answer routes —
    they cannot control this device.
    """
    user_input = normalize(user_input)
    if not user_input:
        return ""

    if not web:
        # 1. Best-matching intent from intents.json
        handler = commands.INTENT_HANDLERS.get(best_intent(user_input))
        if handler is not None:
            reply = handler(user_input, ask)
            _save(user_input, reply)
            return reply

        # 2. Keyword-driven automation (media, date/time, generic web)
        reply = commands.keyword_handlers(user_input, ask)
        if reply is not None:
            _save(user_input, reply)
            return reply

        # 3. User-defined custom commands from the profile
        custom = match_custom_command(user_input)
        if custom is not None:
            _save(user_input, custom)
            return custom

    # 4. Router: meta/contact/math/images/wiki/web -> (else LLM path).
    #    These never touch the LLM, so they're fast on any hardware.
    from core import router
    reply = router.dispatch(user_input)
    if reply is not None:
        _save(user_input, reply)
        return reply

    if not web:
        # 5. Self-Programming Module: learned/generated functions, then
        #    the LLM decides between generating a new function and chat
        reply = self_programmer.try_handle(user_input)
        if reply is not None:
            _save(user_input, reply)
            return reply

    return conversation(user=user_input, on_chunk=on_chunk)
