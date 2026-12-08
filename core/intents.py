"""Intent loading and fuzzy phrase matching.

Intents live in ``DataBase/intents.json`` as ``{tag, patterns}`` pairs.
Matching is token-based: every significant word of a pattern must appear
in the user's input *in order* (gaps allowed), with filler words ignored.
The intent whose longest pattern matches wins, so specific phrases beat
generic ones ("close virtual mouse" > "virtual mouse").
"""

import json
import re

import paths

INTENTS_PATH = paths.INTENTS_PATH

# Filler words ignored when matching intents, so "generate AN image" and
# "close THE virtual mouse" still hit their patterns.
_STOPWORDS = {
    "a", "an", "the", "some", "any", "your", "my", "me", "to", "for",
    "of", "in", "on", "please", "can", "could", "you", "i", "it", "this",
    "that", "is", "are", "up", "do", "does",
}


def load_intents(file_path=INTENTS_PATH):
    """Load intent tags mapped to their trigger phrases."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {intent["tag"]: intent["patterns"] for intent in data["intents"]}


intents_data = load_intents()

# Precomputed (pattern_length, pattern_tokens) per intent — patterns are
# static, so tokenizing them on every user input was wasted work.
_COMPILED = {}


def _compile_patterns():
    global _COMPILED
    _COMPILED = {
        tag: [(len(normalize(p)), _tokens(p)) for p in patterns]
        for tag, patterns in intents_data.items()
    }


def reload_intents():
    """Re-read intents.json (e.g. after it was edited)."""
    global intents_data
    intents_data = load_intents()
    _compile_patterns()
    return intents_data


def normalize(text):
    """Lowercase, collapse whitespace, trim edge punctuation."""
    text = re.sub(r"\s+", " ", (text or "").strip().lower())
    return text.strip(" .,!?;:")


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text))
            if t not in _STOPWORDS]


def contains_phrase(text, phrase):
    """Ordered token match: every significant word of ``phrase`` must
    appear in ``text`` in order (not necessarily contiguously).

    "play some music for me" hits "play music", "close the virtual
    mouse" hits "close virtual mouse", while "this" never hits "hi".
    """
    pattern_tokens = _tokens(phrase)
    if not pattern_tokens:
        return False
    tokens = iter(_tokens(text))
    return all(any(tok == p for tok in tokens) for p in pattern_tokens)


def _pattern_matches(user_tokens, pattern_tokens):
    """Match precomputed pattern tokens against input tokens.

    Multi-word patterns use ordered subsequence matching. Single-word
    patterns must be the FIRST significant token — otherwise "type hello
    world" would greet instead of typing, and "set a timer" could trip
    on the bare "timer" pattern.
    """
    if not pattern_tokens:
        return False
    if len(pattern_tokens) == 1:
        return bool(user_tokens) and user_tokens[0] == pattern_tokens[0]
    tokens = iter(user_tokens)
    return all(any(tok == p for tok in tokens) for p in pattern_tokens)


def best_intent(user_input):
    """Return the tag of the intent with the longest matching pattern.

    Scoring by pattern length makes specific phrases beat generic ones.
    Ties resolve to whichever intent appears first in intents.json.
    """
    if not _COMPILED:
        _compile_patterns()
    user_tokens = _tokens(user_input)
    best_tag, best_len = None, 0
    for tag, patterns in _COMPILED.items():
        for plen, pattern_tokens in patterns:
            if plen > best_len and _pattern_matches(
                    user_tokens, pattern_tokens):
                best_tag, best_len = tag, plen
    return best_tag
