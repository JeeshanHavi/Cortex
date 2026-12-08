"""Instant answers for common queries — local computation or one fast
API call, never the LLM.

Covers: time/date, weather, jokes, news, currency conversion,
translation, and system stats.
"""

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime

_UA = {"User-Agent": "Cortex/1.0 (personal assistant)"}
_TIMEOUT = 6

# ------------------------------------------------------------------
# detection
# ------------------------------------------------------------------

_PATTERNS = [
    ("time", re.compile(
        r"\bwhat(?:'s|s| is| was)?\s+(?:the\s+|current\s+)?time\b|"
        r"\bwhat\s+time\s+is\s+it\b|\btime\s+is\s+it\b|"
        r"\bcurrent\s+time\b|\btime\s+now\b|"
        r"^(?:the\s+)?time\s*[?.!]*\s*$", re.I)),
    ("date", re.compile(
        r"\b(?:what|which) day is (?:it|today)\b|\bwhat(?:'s| is)?\s+"
        r"(?:the\s+)?(?:date|today)\b|\bcurrent date\b|"
        r"\bday of the week\b", re.I)),
    ("weather", re.compile(
        r"\bweather\b|\btemperature\b|\bis it raining\b|"
        r"\bhow (?:hot|cold) is\b", re.I)),
    ("joke", re.compile(
        r"\bjoke\b|\bmake me laugh\b|\bcrack (?:a|me)\b|"
        r"\bfunny\b", re.I)),
    ("news", re.compile(
        r"\bnews\b|\bheadlines?\b|\bwhat(?:'s| is) happening\b|"
        r"\blatest (?:updates?|developments?)\b", re.I)),
    ("currency", re.compile(
        r"\b(?:convert|conversion|exchange rate|rate of|"
        r"[a-z]{3}\s+(?:to|in|into)\s+[a-z]{3})\b", re.I)),
    ("translate", re.compile(
        r"\btranslate\b|\bhow (?:do|to) you say\b|"
        r"\bin\s+[a-z]+\s*\?", re.I)),
    ("system", re.compile(
        r"\b(?:cpu|ram|memory|disk|battery|gpu|processor)\s+"
        r"(?:usage|status|level|health|temp)\b|"
        r"\b(?:cpu|ram|memory|disk|battery)\s+(?:usage|status)\b|"
        r"\bhow much (?:ram|memory|disk|storage|battery)\b", re.I)),
]

_LANGS = {
    "english": "en", "spanish": "es", "french": "fr", "german": "de",
    "hindi": "hi", "tamil": "ta", "telugu": "te", "japanese": "ja",
    "korean": "ko", "chinese": "zh", "mandarin": "zh", "arabic": "ar",
    "russian": "ru", "italian": "it", "portuguese": "pt", "bengali": "bn",
    "marathi": "mr", "urdu": "ur", "punjabi": "pa", "gujarati": "gu",
    "kannada": "kn", "malayalam": "ml", "punjabi": "pa", "thai": "th",
    "vietnamese": "vi", "turkish": "tr", "dutch": "nl", "swedish": "sv",
    "polish": "pl", "ukrainian": "uk", "greek": "el", "hebrew": "he",
}
_CURRENCIES = {
    "usd": "USD", "us dollar": "USD", "dollar": "USD", "inr": "INR",
    "rupee": "INR", "rupees": "INR", "indian rupee": "INR", "eur": "EUR",
    "euro": "EUR", "euros": "EUR", "gbp": "GBP", "pound": "GBP",
    "pounds": "GBP", "jpy": "JPY", "yen": "JPY", "cny": "CNY",
    "yuan": "CNY", "aud": "AUD", "cad": "CAD", "aed": "AED",
    "dirham": "AED", "sar": "SAR", "riyal": "SAR", "sgd": "SGD",
    "hkd": "HKD", "krw": "KRW", "won": "KRW", "chf": "CHF",
}


def detect(user_input):
    """Return the instant-answer kind for ``user_input``, or None."""
    q = user_input.strip()
    # leading personal phrasing stays with the LLM ("my cpu usage" etc.)
    if re.match(r"^\s*(?:my|me|you|your|we|us|our)\b", q, re.I):
        return None
    for kind, pat in _PATTERNS:
        if pat.search(q):
            return kind
    return None


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def _get_json(url):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))


def _get_text(url):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return resp.read().decode("utf-8", "ignore")


# ------------------------------------------------------------------
# handlers
# ------------------------------------------------------------------

def _time(q):
    now = datetime.now()
    return now.strftime("It's %I:%M %p — %A, %B %d, %Y.")


def _date(q):
    now = datetime.now()
    return (f"Today is {now.strftime('%A, %B %d, %Y')} — "
            f"week {now.isocalendar().week} of the year.")


def _weather(q):
    m = re.search(r"(?:weather|temperature|raining|hot|cold)(?:\s+in)?\s+"
                  r"([a-zA-Z][a-zA-Z .'-]{1,40})?$", q, re.I)
    city = (m.group(1) or "").strip(" ?.!") if m else ""
    city = re.sub(r"^(?:the\s+)?(?:in|at|for)\s+", "", city, flags=re.I)
    city = re.sub(r"^(?:current\s+)?(?:weather|temperature|"
                  r"is it raining|how hot|how cold)(?:\s+in|\s+at|\s+for)?"
                  r"\s*", "", city, flags=re.I).strip(" ?.!")
    if not city or city.lower() in ("today", "tomorrow", "outside",
                                    "here", "now"):
        return ("Which city? Try 'weather in Mumbai' or "
                "'temperature in Delhi'.")
    try:
        data = _get_json(
            "https://wttr.in/" + urllib.parse.quote(city)
            + "?format=j1&lang=en")
        cur = (data.get("current_condition") or [{}])[0]
        desc = ((cur.get("weatherDesc") or [{}])[0].get("value")
                or "unknown")
        temp = cur.get("temp_C", "?")
        feels = cur.get("FeelsLikeC", "?")
        hum = cur.get("humidity", "?")
        wind = cur.get("windspeedKmph", "?")
        return (f"{city.title()}: {desc}, {temp}°C "
                f"(feels like {feels}°C), humidity {hum}%, "
                f"wind {wind} km/h.")
    except Exception:
        return None


_JOKES = [
    "Why don't scientists trust atoms? Because they make up everything.",
    "I told my computer I needed a break — now it won't stop sending me "
    "KitKat ads.",
    "Why did the scarecrow win an award? Because he was outstanding in "
    "his field.",
    "Parallel lines have so much in common — it's a shame they'll never "
    "meet.",
    "I used to play piano by ear, but now I use my hands.",
]


def _joke(q):
    try:
        data = _get_json(
            "https://official-joke-api.appspot.com/random_joke")
        setup, punch = data.get("setup"), data.get("punchline")
        if setup and punch:
            return f"{setup}\n{punch}"
    except Exception:
        pass
    import random
    return random.choice(_JOKES)


def _news(q):
    topic = re.sub(
        r"^(?:what(?:'s| is)?\s+)?(?:the\s+)?(?:latest\s+)?(?:news|"
        r"headlines?|updates?|developments?)\s+(?:about|on|of|for)?\s*",
        "", q, flags=re.I).strip(" ?.!")
    topic = re.sub(r"^(?:about|on|of|for)\s+", "", topic, flags=re.I)
    query = topic if topic else "top stories"
    url = ("https://news.google.com/rss/search?q="
           + urllib.parse.quote(query)
           + "&hl=en-US&gl=US&ceid=US:en")
    xml = _get_text(url)
    root = ET.fromstring(xml)
    items = root.findall(".//item")[:5]
    if not items:
        return None
    lines = [f"Top stories on {query}:"]
    for it in items:
        title = (it.findtext("title") or "").strip()
        if title:
            lines.append(f"• {title}")
    return "\n".join(lines)


def _currency(q):
    # 'convert 100 usd to inr' | 'usd to inr' | '100 dollars in euros'
    m = re.search(r"(\d+(?:\.\d+)?)?\s*"
                  r"([a-zA-Z ]+?)\s+(?:to|in|into)\s+([a-zA-Z ]+?)\s*$", q,
                  re.I)
    if not m:
        return None
    amount = float(m.group(1)) if m.group(1) else 1.0

    def _cur(name):
        k = name.strip().lower()
        return (_CURRENCIES.get(k)
                or _CURRENCIES.get(k.rstrip("s") if k.endswith("s")
                                   else k + "s"))

    src, dst = _cur(m.group(2)), _cur(m.group(3))
    if not src or not dst or src == dst:
        return None
    try:
        data = _get_json(f"https://open.er-api.com/v6/latest/{src}")
        rate = (data.get("rates") or {}).get(dst)
        if rate is None:
            return None
        total = amount * rate
        return (f"{amount:g} {src} = {total:,.2f} {dst} "
                f"(1 {src} ≈ {rate:.4f} {dst})")
    except Exception:
        return None


def _translate(q):
    # 'translate hello to spanish' | 'how do you say hello in french'
    m = (re.search(r"translate\s+(.+?)\s+(?:to|into|in)\s+([a-zA-Z ]+)$",
                   q, re.I)
         or re.search(r"how\s+(?:do|to)\s+you\s+say\s+(.+?)\s+in\s+"
                      r"([a-zA-Z ]+)$", q, re.I))
    if not m:
        return None
    text, lang_name = m.group(1).strip(' "'), m.group(2).strip().lower()
    dst = _LANGS.get(lang_name)
    if not dst:
        # maybe a 2-letter code already
        dst = lang_name if re.fullmatch(r"[a-z]{2}", lang_name) else None
    if not dst:
        return None
    # Google Translate's free gtx endpoint — no key needed.
    url = ("https://translate.googleapis.com/translate_a/single?"
           f"client=gtx&sl=en&tl={dst}&dt=t&q="
           + urllib.parse.quote(text))
    try:
        data = _get_json(url)
        parts = data[0] if isinstance(data, list) and data else []
        out = "".join(seg[0] for seg in parts if seg and seg[0])
        if out:
            return f"\"{text}\" → {out}"
    except Exception:
        pass
    # Fallback: MyMemory
    try:
        data = _get_json(
            "https://api.mymemory.translated.net/get?q="
            + urllib.parse.quote(text) + f"&langpair=en|{dst}")
        out = (data.get("responseData") or {}).get("translatedText")
        if out and out.lower() != "testvalue":
            return f"\"{text}\" → {out}"
    except Exception:
        pass
    return None


def _system(q):
    try:
        import psutil
    except ImportError:
        return "System stats need psutil (pip install psutil)."
    ql = q.lower()
    parts = []
    if "cpu" in ql or "processor" in ql:
        parts.append(f"CPU: {psutil.cpu_percent(interval=0.3)}%")
    if "gpu" in ql:
        parts.append("GPU stats aren't available without extra drivers.")
    if any(k in ql for k in ("ram", "memory")):
        vm = psutil.virtual_memory()
        parts.append(f"RAM: {vm.percent}% used "
                     f"({vm.used // 2**30}/{vm.total // 2**30} GB)")
    if any(k in ql for k in ("disk", "storage")):
        du = psutil.disk_usage("C:\\" if __import__("os").name == "nt"
                               else "/")
        parts.append(f"Disk C: {du.percent}% used "
                     f"({du.free // 2**30} GB free)")
    if "battery" in ql:
        bat = psutil.sensors_battery()
        if bat:
            parts.append(f"Battery: {bat.percent}%"
                         + (" (charging)" if bat.power_plugged else ""))
        else:
            parts.append("No battery detected (desktop?).")
    if not parts:
        parts.append(f"CPU {psutil.cpu_percent(interval=0.2)}% | "
                     f"RAM {psutil.virtual_memory().percent}%")
    return " | ".join(parts)


_HANDLERS = {
    "time": _time,
    "date": _date,
    "weather": _weather,
    "joke": _joke,
    "news": _news,
    "currency": _currency,
    "translate": _translate,
    "system": _system,
}


def answer(user_input):
    """Return an instant reply for ``user_input``, or None."""
    kind = detect(user_input)
    if not kind:
        return None
    try:
        return _HANDLERS[kind](user_input)
    except Exception:
        return None
