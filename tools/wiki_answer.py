"""Wikipedia answers for definitional queries — fast, no LLM, no scraping.

Handles "describe X", "what is X", "who is X", "explain X", "define X",
"tell me about X" via the Wikipedia opensearch + page-summary REST APIs.
Queries that are really factual lookups ("capital of", "population of",
prices, scores...) are skipped so they still go to web search.
"""

import difflib
import json
import re
import urllib.parse
import urllib.request

_UA = {"User-Agent": "Cortex/1.0 (personal assistant)"}
_TIMEOUT = 5

# Short-lived cache — repeated lookups skip the network entirely.
_CACHE = {}
_CACHE_TTL = 3600

_LEAD = re.compile(
    r"^\s*(?:describe|describing|explain|define|tell me about|"
    r"what is the meaning of|who is|who was|what are|what is)\s+",
    re.I)

# Remainders that signal a factual lookup, not a definition — leave those
# for web search ("what is the capital of france", "who won the match").
_SKIP = re.compile(
    r"\b(?:capital|population|president|prime minister|currency|"
    r"distance|height|weight|price|cost|score|weather|time|date|"
    r"age|born|died|won|losing|versus|vs\.?|recipe|how to|best|top|"
    r"many|much|old|tall|long|far|fast|slow|latest|trend|fashion|"
    r"popular|viral|current|happening)\b", re.I)


def looks_like_wiki(user_input):
    """Return the topic to look up, or None."""
    q = user_input.strip()
    m = _LEAD.match(q)
    if not m:
        return None
    topic = q[m.end():].strip(" ?.!")
    # drop leading articles — 'a pangolin' searches badly, 'pangolin' hits
    # the exact article title
    topic = re.sub(r"^(?:a|an|the)\s+", "", topic, flags=re.I)
    if not topic or len(topic.split()) > 8 or _SKIP.search(topic):
        return None
    # personal questions stay with the LLM/profile
    if re.search(r"\b(?:my|me|you|your|we|us|our)\b", topic, re.I):
        return None
    return topic


# --- bare-topic route -------------------------------------------------
# Queries like "cannizaro reaction" or "black holes" have no question
# words — they're topic lookups, not chat. Route them to Wikipedia too,
# but with strict match validation so gibberish still reaches the LLM.

_TOPIC_OK = re.compile(r"^[A-Za-z][A-Za-z0-9\s'\-]{0,60}$")
_TOPIC_CHAT = re.compile(
    r"\b(?:tell|say|give|write|make|sing|joke|jokes|story|stories|"
    r"poem|song|lyrics|please|can you|could you|would you|want|need|"
    r"let's|lets|show me|teach me)\b", re.I)
_TOPIC_PERSONAL = re.compile(r"\b(?:my|me|you|your|we|us|our|i|i'm|im)\b",
                             re.I)
_TOPIC_GREETING = re.compile(
    r"^(?:hi+|hello+|hey+|yo|sup|namaste|greetings|konichiwa|"
    r"hola|bonjour|ciao|annyeong|salam|namaste|"
    r"good\s+(?:morning|afternoon|evening|night))\b", re.I)

# Bare affirmations/chat words — 'yes', 'no', 'ok' are answers, not topics.
_TOPIC_CHATWORD = re.compile(
    r"^(?:yes|yeah|yep|yup|no|nope|nah|ok(?:ay)?|sure|thanks|thank you|"
    r"please|maybe|perhaps|cool|nice|great|awesome|got it|"
    r"i see|right|true|wow|lol|haha|"
    r"more|most|less|enough|same|different|other|another|next|"
    r"last|first|second|third)\b[.! ]*$", re.I)

# Interjections, reactions, and bare question words — conversational
# noise, not encyclopedic topics. 'huh', 'really?', 'what' belong to
# the LLM/chat path.
_TOPIC_INTERJECTION = re.compile(
    r"^(?:huh|hm+|hmm+|mm+|uh|um|er|ah|oh|eh|yo|sup|wow|whoa|yikes|"
    r"oops|whoops|damn|dammit|geez|jeez|bruh|bro|dude|fam|sis|"
    r"bestie|fr|ong|lmao|rofl|"
    r"what|why|how|when|where|who|whom|whose|which|"
    r"really|seriously|honestly|actually|literally|basically|"
    r"no way|for real|you sure|you kidding|kidding|joking|"
    r"never mind|nevermind|forget it|whatever|anyway|anyways|"
    r"idk|dunno|dky)\b[.!? ]*$", re.I)

# Anaphoric follow-ups — 'new one', 'another one', 'the other thing'
# refer to conversation context the topic lookup can't see. These go
# to the LLM, which has the history.
_TOPIC_ANAPHORA = re.compile(
    r"^(?:(?:new|another|other|next|last|first|same|different|more|"
    r"that|this|the)\s+){0,2}(?:one|thing|stuff|joke|story|question|"
    r"answer|example|version|song|poem|one on me)\b[.!? ]*$", re.I)

# A lone very long token is almost always keyboard mash or a pasted
# blob, not a topic. Real dictionary terms rarely exceed ~20 chars;
# longer ones still reach the LLM which can discuss them anyway.
_TOPIC_MAX_SINGLE_TOKEN = 20


# Consonant runs this long essentially don't occur in English words —
# keyboard rows ('asdfghjkl', 'qwertyuiop') and random mash trip it.
_CONSONANT_RUN = re.compile(r"[bcdfghjklmnpqrstvwxzy]{7,}")

# Literal keyboard rows/columns — never legitimate topics.
_KEYBOARD_MASH = {
    "qwertyuiop", "asdfghjkl", "zxcvbnm",
    "qaz", "wsx", "edc", "rfv", "tgb", "yhn", "ujm",
    "qazwsx", "wsxedc", "rfvtgb", "yhnujm",
}


def _looks_like_gibberish(q):
    """Cheap structural check: lone overlong token, no vowels, or an
    impossible consonant cluster."""
    words = q.split()
    if len(words) == 1:
        w = words[0]
        if len(w) > _TOPIC_MAX_SINGLE_TOKEN:
            return True
        if not re.search(r"[aeiouy]", w, re.I):
            return True
    if any(_CONSONANT_RUN.search(w) for w in words):
        return True
    if any(w.lower() in _KEYBOARD_MASH for w in words):
        return True
    return False


def looks_like_topic(user_input):
    """Return the topic for a bare noun-phrase query, or None."""
    q = user_input.strip().rstrip("?.!")
    q = re.sub(r"^(?:a|an|the)\s+", "", q, flags=re.I)
    if not _TOPIC_OK.match(q):
        return None
    words = q.split()
    if not 1 <= len(words) <= 6:
        return None
    if (_TOPIC_CHAT.search(q) or _TOPIC_PERSONAL.search(q)
            or _TOPIC_GREETING.search(q) or _TOPIC_CHATWORD.match(q)
            or _TOPIC_INTERJECTION.match(q)
            or _TOPIC_ANAPHORA.match(q)
            or _looks_like_gibberish(q)):
        return None
    return q


def _get_json(url):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _query_page(title):
    """One API call: exact-title page with intro extract + thumbnail.

    ``titles=`` matches the title exactly (redirects are followed), so
    'pangolin' lands on the Pangolin article — not a disambiguation page
    or an unrelated lead image like the loose REST summary did.
    """
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "prop": "extracts|pageimages|info",
        "exintro": "1", "explaintext": "1", "exsectionformat": "plain",
        "redirects": "1", "titles": title,
        "piprop": "thumbnail", "pithumbsize": "400",
    }
    url = ("https://en.wikipedia.org/w/api.php?"
           + urllib.parse.urlencode(params))
    try:
        data = _get_json(url)
    except Exception:
        return {}
    pages = (data.get("query") or {}).get("pages") or []
    return pages[0] if pages else {}


def _fields(page):
    extract = (page.get("extract") or "").strip()
    # strip leaked markup artifacts like "Paris[b] is"
    extract = re.sub(r"\[[a-zA-Z]\]", "", extract)
    title = page.get("title") or ""
    img = (page.get("thumbnail") or {}).get("source") or ""
    link = ("https://en.wikipedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"))) if title else ""
    return extract, title, link, img


def _is_dab(page, extract=""):
    t = (page.get("title") or "").lower()
    e = (extract or "").lower()[:300]
    return "disambiguation" in t or "may refer to" in e


def _opensearch_candidates(topic, limit=5):
    url = ("https://en.wikipedia.org/w/api.php?action=opensearch"
           f"&limit={limit}&namespace=0&format=json&search="
           + urllib.parse.quote(topic))
    try:
        _q, titles, _d, _urls = _get_json(url)
    except Exception:
        return []
    return titles or []


def _answer_topic(topic, strict=False):
    """Look up ``topic`` on Wikipedia; return the formatted reply or None.

    ``strict`` requires the resolved page to be a close match for the
    topic (used for bare-topic queries so unrelated pages never hijack
    chat). Lead-in queries ("what is X") are trusted more loosely.
    """
    import time
    # 'assam's rhinoceros' -> 'assam rhinoceros' — possessives hurt search
    topic = re.sub(r"(\w)'s\b", r"\1", topic)
    key = topic.lower()
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    cands = None

    nt = _norm(topic)

    def _match(candidate_title):
        """Containment or fuzzy match — rejects 'shantnu'->Shandong but
        accepts 'einstein'->Albert Einstein and plurals."""
        a = _norm(candidate_title)
        if not a or not nt:
            return False
        if a == nt or a in nt or nt in a:
            return True
        # Short topics need real containment — fuzzy ratio is too loose
        # ('shantnu' ~ 'shantou' ~0.83, 'iit' inside 'iitkharagpur').
        if len(nt) <= 8:
            return False
        return difflib.SequenceMatcher(None, a, nt).ratio() >= 0.72

    def close_enough(candidate_title):
        return _match(candidate_title)

    # Exact-title lookup and opensearch are independent — run them in
    # parallel so a miss doesn't cost two sequential round-trips.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_page = ex.submit(_query_page, topic)
        f_cands = ex.submit(_opensearch_candidates, topic)
        page = f_page.result()
        cands = f_cands.result()
    extract, title, link, img = _fields(page)

    # 2) Miss or empty -> pick the best opensearch candidate that
    #    actually matches the topic (never a loose first hit).
    if page.get("missing") or not extract:
        best = next((c for c in cands if _norm(c) == nt), None)
        if best is None:
            best = next((c for c in cands if _match(c)), None)
        if best:
            page = _query_page(best)
            extract, title, link, img = _fields(page)
            if not _match(title):
                return None

    # 3) Disambiguation page -> try the first non-dab search candidate.
    #    Skipped for very short topics ('iit', 'java') — picking one
    #    arbitrary sense is misleading; let web search explain instead.
    if extract and _is_dab(page, extract) and len(nt) > 4:
        for cand in cands:
            if _norm(cand) == _norm(title):
                continue
            p2 = _query_page(cand)
            e2, t2, l2, i2 = _fields(p2)
            if e2 and not _is_dab(p2, e2) and _match(t2):
                extract, title, link, img = e2, t2, l2, i2
                break

    # Still a disambiguation page -> nothing useful to say.
    if not extract or _is_dab(page, extract):
        return None
    reply = extract
    if len(reply) > 1200:
        reply = reply[:1200].rsplit(" ", 1)[0] + "…"
    reply += f"\n\n— Wikipedia: {title}"
    if link:
        reply += f" ({link})"
    if img:
        reply += f"\n[img]{img}"
    if len(_CACHE) >= 200:
        _CACHE.clear()
    _CACHE[key] = (time.time(), reply)
    return reply


def answer(user_input):
    """Return a Wikipedia summary for a 'what is X'-style query, or None."""
    topic = looks_like_wiki(user_input)
    if not topic:
        return None
    return _answer_topic(topic)


def answer_topic(user_input):
    """Return a Wikipedia summary for a bare topic query, or None."""
    topic = looks_like_topic(user_input)
    if not topic:
        return None
    return _answer_topic(topic, strict=True)


def try_answer(user_input):
    return answer(user_input)
