"""Query router — decides how each user message should be handled.

Sorting order (first match wins):

    meta   - questions about Cortex itself (instant canned answers)
    math   - arithmetic/algebra-ish problems (safe AST evaluator)
    web    - general-knowledge questions (search + extractive summary)
    llm    - everything else -> Self-Programming Module / conversation

Commands (intents, keyword automation, custom commands) are handled
earlier in the pipeline and never reach the router.
"""

import re

from core import commands
from tools import (image_search, instant, math_solver, web_answer,
                   wiki_answer)

# Polite/vocative prefixes stripped before classification so
# "please tell me about X", "hey cortex what is Y", "can you explain Z"
# reach the fast routes instead of falling through to the LLM.
_PREFIX = re.compile(
    r"^\s*(?:please|kindly|hey|hi|hello|yo|ok(?:ay)?|so|well|um|uh|"
    r"cortex|hey cortex|hi cortex|ok cortex|alright|just|"
    r"can you|could you|would you|will you|do you|did you|"
    r"i was wondering|i wonder|i want to know|i'd like to know|"
    r"do you know|did you know|"
    r"tell me about|tell me more about|tell me|"
    r"can you tell me|could you tell me)\b[\s,\-:]*",
    re.I)


# Bare greetings — the prefix stripper would otherwise eat 'hi'/'hello'
# and drop them into the slow LLM path.
_GREETING = re.compile(
    r"^(?:hi+|hello+|hey+|yo|sup|howdy|hiya|greetings|"
    r"good\s+(?:morning|afternoon|evening|night))\b"
    r"(?:\s+(?:there|cortex|assistant|bot))*[.! ]*$", re.I)


def _strip_prefix(q):
    """Remove leading pleasantries/vocatives, repeatedly."""
    prev = None
    while prev != q:
        prev = q
        q = _PREFIX.sub("", q, count=1).strip(" ,.-:!?")
    return q


def classify(user_input):
    """Return the route name for ``user_input``."""
    q = _strip_prefix(user_input.strip())
    if not q:
        return "llm"
    if commands.meta_answer(q) is not None:
        return "meta"
    if math_solver.looks_like_math(q):
        return "math"
    if instant.detect(q):
        return "instant"
    if image_search.looks_like_image_query(q):
        return "images"
    if wiki_answer.looks_like_wiki(q):
        return "wiki"
    if web_answer._search_query(q) is not None:
        return "web"
    if wiki_answer.looks_like_topic(q):
        return "topic"
    return "llm"


def dispatch(user_input):
    """Route ``user_input`` and return the reply text, or None for 'llm'."""
    raw = user_input.strip()
    if _GREETING.match(raw):
        return "Hello! How can I help you today?"
    q = _strip_prefix(raw)
    if not q:
        return None
    # Saved contacts take precedence over wiki/topic lookups —
    # 'who is john' should find YOUR john, not a wiki disambiguation.
    reply = commands.contact_answer(q)
    if reply is not None:
        return reply
    route = classify(q)
    if route == "meta":
        return commands.meta_answer(q)
    if route == "math":
        return math_solver.try_solve(q)
    if route == "instant":
        reply = instant.answer(q)
        if reply is not None:
            return reply
        route = "llm"
    if route == "images":
        return image_search.answer(q)
    if route == "wiki":
        reply = wiki_answer.try_answer(q)
        if reply is not None:
            return reply
        # Wikipedia had nothing — fall through to web search
        route = "web"
    if route == "topic":
        reply = wiki_answer.answer_topic(q)
        if reply is not None:
            return reply
        # Bare topic Wikipedia couldn't place — try web search phrased
        # as a question before giving up to the slow LLM path.
        try:
            from brain.user_profile import load_profile
            prefs = load_profile().get("preferences", {}) or {}
        except Exception:
            prefs = {}
        if prefs.get("web_answers", True):
            reply = web_answer.answer("what is " + q)
            if reply is not None:
                return reply
        route = "llm"
    if route == "web":
        # honour the web_answers preference
        try:
            from brain.user_profile import load_profile
            prefs = load_profile().get("preferences", {}) or {}
        except Exception:
            prefs = {}
        if not prefs.get("web_answers", True):
            return None
        return web_answer.try_answer(q)
    return None
