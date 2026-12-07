import re
from typing import List

import numpy as np

try:
    import nltk
    from nltk.stem import PorterStemmer
    _HAS_NLTK = True
except ImportError:
    nltk = None
    PorterStemmer = None
    _HAS_NLTK = False


class _SimpleStemmer:
    """Minimal suffix-stripping fallback when NLTK isn't installed."""

    _SUFFIXES = ("ing", "ed", "es", "s")

    def stem(self, word):
        for suffix in self._SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[: -len(suffix)]
        return word


stemmer = PorterStemmer() if _HAS_NLTK else _SimpleStemmer()

_nltk_ready = False


def _ensure_nltk_data():
    """Make sure the NLTK data needed for tokenization is available."""
    global _nltk_ready
    if _nltk_ready or not _HAS_NLTK:
        return
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            pass
    _nltk_ready = True


def tokenize(sentence: str) -> List[str]:
    """Tokenizes a sentence into words."""
    if _HAS_NLTK:
        _ensure_nltk_data()
        try:
            return nltk.word_tokenize(sentence)
        except LookupError:
            pass
    # Fallback: split on word boundaries, keeping punctuation as tokens
    return re.findall(r"\w+|[^\w\s]", sentence)


def clean_text(text: str) -> str:
    # Cleans the input text by removing punctuation and special characters.
    return re.sub(r"[^a-zA-Z0-9\s]", "", text)


def stem(word: str, method: str = "porter") -> str:
    # Stems a word (method kept for API compatibility; 'lemmatization'
    # currently maps to the same stemmer).
    word = word.lower()
    if method in ("porter", "lemmatization"):
        return stemmer.stem(word)
    raise ValueError("Method must be 'porter' or 'lemmatization'.")


def bag_of_words(tokenize_sentence: List[str], words: List[str], method: str = "porter") -> np.ndarray:
    """Creates a bag-of-words vector for a tokenized sentence.

    ``words`` is expected to already be stemmed (as produced by
    ``Train.preprocess_data``), so each vocabulary word is compared
    directly against the stemmed sentence tokens.
    """
    sentence_words = {stem(w, method) for w in tokenize_sentence}

    bag = np.zeros(len(words), dtype=np.float32)
    for idx, w in enumerate(words):
        if w in sentence_words:
            bag[idx] = 1

    return bag
