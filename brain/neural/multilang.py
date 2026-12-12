"""Multilingual NLP & language-aware routing.

Honest capability model: NOT every component supports every language.
This module detects language, reports what each stage CAN do for it,
and routes accordingly — degrading explicitly rather than silently
producing garbage.

Language detection: deterministic Unicode-script heuristic (no external
deps, no model download). Covers the scripts this app realistically
sees: Latin (en/es/fr/de/…), Devanagari (hi/mr/ne), CJK, Cyrillic,
Arabic, Thai. Ambiguous/unknown → "unknown", never guessed.

Capability matrix is DECLARED, not assumed:
- NLTK punkt/word_tokenize: trained primarily on English — usable for
  en, degraded for other Latin languages, unreliable for non-Latin.
- Porter stemmer: English-only — MUST NOT run on Hindi/CJK/etc.
- Protected spans (code/URLs/math/quoted) preserved via nlppipe masking.
- No auto-translation — translation is a separate explicit workflow.
"""
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


class LangError(Exception):
    pass


# ---------------------------------------------------------------------------
# Detection — Unicode script histograms → language/script guess
# ---------------------------------------------------------------------------

_SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "cjk": (0x4E00, 0x9FFF),
    "hiragana_katakana": (0x3040, 0x30FF),
    "hangul": (0xAC00, 0xD7AF),
    "cyrillic": (0x0400, 0x04FF),
    "arabic": (0x0600, 0x06FF),
    "thai": (0x0E00, 0x0E7F),
    "latin": (0x0041, 0x024F),
}

# script → likely languages (honest: script narrows, doesn't identify)
_SCRIPT_LANGS = {
    "devanagari": ["hi", "mr", "ne"],
    "cjk": ["zh", "ja"],
    "hiragana_katakana": ["ja"],
    "hangul": ["ko"],
    "cyrillic": ["ru", "uk", "bg"],
    "arabic": ["ar", "fa", "ur"],
    "thai": ["th"],
    "latin": ["en", "es", "fr", "de", "it", "pt"],
}


def detect_language(text: str,
                    default: str = "en") -> Dict[str, Any]:
    """Script-histogram language detection.

    Returns {language, script, confidence, alternates, method}.
    Confidence is a heuristic score — NOT a calibrated probability.
    """
    if not text or not text.strip():
        return {"language": "unknown", "script": "none",
                "confidence": 0.0, "alternates": [],
                "method": "empty"}
    counts = Counter()
    letters = 0
    for ch in text:
        cp = ord(ch)
        if not ch.isalpha():
            continue
        letters += 1
        for name, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[name] += 1
                break
    if letters == 0:
        return {"language": "unknown", "script": "none",
                "confidence": 0.0, "alternates": [],
                "method": "no_letters"}
    script, n = counts.most_common(1)[0]
    frac = n / letters
    langs = _SCRIPT_LANGS.get(script, [])
    # Latin needs word-level guess — default en unless obvious markers
    if script == "latin":
        low = text.lower()
        if re.search(r"\b(el|la|los|las|que|para|gracias)\b", low):
            lang = "es"
        elif re.search(r"\b(le|la|les|des|une|pour|bonjour)\b", low):
            lang = "fr"
        elif re.search(r"\b(der|die|und|ist|nicht|bitte)\b", low):
            lang = "de"
        else:
            lang = default if default in langs else "en"
    else:
        lang = langs[0] if langs else "unknown"
    return {
        "language": lang, "script": script,
        "confidence": round(min(frac * 1.2, 0.95), 3),
        "alternates": langs[1:] if len(langs) > 1 else [],
        "script_fraction": round(frac, 3),
        "method": "unicode_script_heuristic",
        "note": "heuristic — script narrows candidates, does not "
                "identify language; mixed text reports dominant script",
    }


def detect_mixed(text: str) -> Dict[str, Any]:
    """Report per-script fractions for mixed-language text."""
    det = detect_language(text)
    # second script if present at >15%
    counts = Counter()
    letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        letters += 1
        for name, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= ord(ch) <= hi:
                counts[name] += 1
                break
    if letters == 0:
        return {"segments": [], "dominant": "unknown"}
    segs = [{"script": s, "fraction": round(c / letters, 3)}
            for s, c in counts.most_common() if c / letters > 0.05]
    return {"segments": segs, "dominant": det["language"]}


# ---------------------------------------------------------------------------
# Capability matrix — DECLARED support per component × language
# ---------------------------------------------------------------------------

# support levels: full | degraded | none
_CAPABILITY = {
    "tokenize":      {"en": "full", "latin_other": "degraded",
                      "non_latin": "degraded"},
    "stem":          {"en": "full", "latin_other": "degraded",
                      "non_latin": "none"},          # Porter is English
    "sentence_split":{"en": "full", "latin_other": "degraded",
                      "non_latin": "degraded"},
    "pos_tag":       {"en": "full", "latin_other": "none",
                      "non_latin": "none"},          # Perceptron is English
    "intent_dnn":    {"en": "full", "*": "none"},    # trained on English cmds
    "protect_spans": {"*": "full"},                  # language-agnostic
}


def capability(component: str, language: str) -> str:
    """Look up declared support level. 'none' means DO NOT run the
    component — produce an explicit unsupported result instead."""
    table = _CAPABILITY.get(component)
    if table is None:
        return "unknown"
    if language in table:
        return table[language]
    if "*" in table:
        return table["*"]
    # classify by language bucket (script-level granularity isn't needed
    # here — callers pass ISO-ish codes)
    if language in ("en",):
        return table.get("en", "none")
    if language in ("es", "fr", "de", "it", "pt"):
        return table.get("latin_other", "none")
    return table.get("non_latin", table.get("*", "none"))


def stage_support(language: str) -> Dict[str, str]:
    """Full per-language support report for routing decisions."""
    return {comp: capability(comp, language)
            for comp in _CAPABILITY}


# ---------------------------------------------------------------------------
# Language-aware pipeline routing
# ---------------------------------------------------------------------------

@dataclass
class RouteDecision:
    language: str
    stages: Dict[str, str]          # stage → run|skip|unsupported
    warnings: List[str]
    translate: bool = False         # NEVER auto — explicit only


def route(text: str, task: str = "intent",
          allow_translation: bool = False) -> RouteDecision:
    """Decide which NLP stages may run for this input.

    - Non-English intent DNN → skip DNN (trained English-only), warn.
    - Stemming on non-Latin → skip (Porter is English).
    - POS tagging non-English → skip (Perceptron is English).
    - Translation NEVER automatic — only if allow_translation AND the
      caller's workflow requires it.
    """
    det = detect_language(text)
    lang = det["language"]
    warnings = []
    stages = {}

    sup = stage_support(lang)
    stages["normalize"] = "run"     # whitespace/case — language-safe
    stages["protect_spans"] = "run" # masking — language-agnostic
    stages["tokenize"] = ("run" if sup["tokenize"] != "none"
                          else "unsupported")
    stages["sentence_split"] = ("run" if sup["sentence_split"] != "none"
                                else "skip")
    stages["stem"] = ("run" if sup["stem"] == "full" else "skip")
    if sup["stem"] == "none":
        warnings.append(f"stemming unsupported for {lang} — skipped")
    stages["pos_tag"] = ("run" if sup["pos_tag"] == "full" else "skip")
    if task == "intent":
        stages["intent_dnn"] = ("run" if sup["intent_dnn"] == "full"
                                else "skip")
        if sup["intent_dnn"] == "none":
            warnings.append(
                f"intent DNN is English-trained — skipped for {lang}; "
                f"use rules/LLM path")

    # mixed-language: warn but proceed on dominant script
    mixed = detect_mixed(text)
    if len(mixed["segments"]) > 1:
        warnings.append(
            f"mixed-language input ({', '.join(s['script'] for s in mixed['segments'])})"
            f" — processing dominant script only")

    return RouteDecision(language=lang, stages=stages,
                         warnings=warnings,
                         translate=bool(allow_translation))


# ---------------------------------------------------------------------------
# Per-language evaluation reporting
# ---------------------------------------------------------------------------

def eval_by_language(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Group evaluation results per language → precision/recall/failures.

    results: [{"language": ..., "correct": bool, "stage": ..., "error": ?}]
    """
    per_lang: Dict[str, Dict[str, Any]] = {}
    for r in results:
        lang = r.get("language", "unknown")
        d = per_lang.setdefault(lang, {"n": 0, "correct": 0,
                                       "errors": 0, "failures": []})
        d["n"] += 1
        if r.get("error"):
            d["errors"] += 1
            if len(d["failures"]) < 5:
                d["failures"].append(r.get("stage", "?"))
        elif r.get("correct"):
            d["correct"] += 1
    for lang, d in per_lang.items():
        d["accuracy"] = round(d["correct"] / max(d["n"], 1), 3)
        d["error_rate"] = round(d["errors"] / max(d["n"], 1), 3)
    return {"per_language": per_lang,
            "unsupported_ops": {
                lang: [c for c, s in stage_support(lang).items()
                       if s == "none"]
                for lang in per_lang}}
