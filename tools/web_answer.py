"""Fast answers for general-knowledge questions via web search.

Simple factual queries — recipes, facts, definitions, places, how-to —
are answered from live search results with a light extractive summary.
No LLM inference is involved, so replies are fast and cost the local
hardware nothing. Anything that doesn't match (personal questions,
chat, ambiguous phrasing) returns ``None`` and falls through to the
normal conversation pipeline.

Search backend: DuckDuckGo's HTML endpoint — no API key required.
"""

import html
import json
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                     "AppleWebKit/537.36 Cortex/1.0"}
_TIMEOUT = 10
_MAX_SNIPPET_CHARS = 600
_MAX_ANSWER_CHARS = 700

# Question openers that signal a factual lookup.
_QUESTION_START = re.compile(
    r"^(?:who|what|when|where|why|how|which|whose|whom|is|are|was|were|"
    r"do|does|did|can|could|name|define|meaning of|best|top)\b", re.I)

# Explicit web-search phrasing — 'google X', 'search for X', 'look up X'.
_SEARCH_PHRASE = re.compile(
    r"^(?:google|search(?:\s+(?:for|the web|online|up))?|"
    r"look\s*up|find\s+out(?:\s+about)?)\s+", re.I)

# 'tell me about X' / 'give me a recipe' — lead phrases contain 'me' but
# the remainder is a perfectly good search query, so they're peeled off
# before the personal-question check.
_ABOUT_PHRASE = re.compile(
    r"^(?:tell\s+me\s+(?:more\s+)?about|tell\s+about|give\s+me|"
    r"show\s+me|get\s+me|find\s+me|i\s+want|i\s+need)\s+", re.I)

# Factual keywords anywhere in the message.
_FACTUAL = re.compile(
    r"\b(?:recipe(?:\s+for)?|capital of|population of|currency of|"
    r"president of|prime minister|distance between|\bbest\b|top \d+|"
    r"who (?:is|was|are)|"
    r"what (?:is|are|was|were)|define|meaning of|how (?:many|much|old|"
    r"tall|long|far)|when (?:is|was|did)|where (?:is|are|was|were)|"
    r"trending|popular|viral|latest|what'?s hot|what'?s new|"
    r"current events|in the news)\b",
    re.I)

# Personal/chat phrasing that must stay with the LLM/profile.
_PERSONAL = re.compile(
    r"\b(?:my|mine|me|i|you|your|yours|we|us|our|myself|yourself)\b",
    re.I)
_CHAT = re.compile(
    r"^(?:hi+|hello|hey|yo|sup|thanks|thank you|ok(?:ay)?|yes|no|"
    r"bye|goodbye|good morning|good night)\b", re.I)
_TRIVIA = re.compile(
    r"\b(?:how are you|how'?s it going|what'?s up|who are you|"
    r"what are you)\b", re.I)

_WORD = re.compile(r"[a-z0-9]+")

# Queries that deserve a real recipe/how-to extraction, not just snippets.
_RECIPE_QUERY = re.compile(
    r"\b(?:recipe|recipes|how to (?:make|cook|bake|prepare|build)|"
    r"how do i (?:make|cook|bake|prepare)|"
    r"pizza|pasta|curry|stew|stir[\s-]?fry|fried rice|burger|"
    r"sandwich|soup|salad|cake|cookie|brownie|bread|dosa|idli|"
    r"biryani|noodles?|ramen|tacos?|sushi|dumplings?|shawarma|"
    r"paneer|butter chicken|biryani|fried chicken|pancakes?)\b", re.I)

# Queries whose answers live inside articles — how-tos, roundups, explainers.
# These get the top result's page fetched and summarized, not just snippets.
_DEEP_QUERY = re.compile(
    r"\b(?:how to|how do i|best|top \d*|guide|tips?|ways to|why does|"
    r"why is|why do|what causes?|explain|meaning of|history of|"
    r"difference between|vs\.?|versus|review|tutorial|steps to|"
    r"ideas for|things to do|latest|trend(?:s|ing)?|trending|"
    r"fashion|style|outfit|clothing|season|popular|viral|"
    r"what'?s (?:hot|new|popular|trending|viral|latest)|"
    r"current|happening|sensation|craze|must[- ]have|runway|"
    r"celebrity|street style|everyone'?s?\s+talking|"
    r"in (?:fashion|style|tech|gaming|music)\b)", re.I)

# Short-lived answer cache — repeated questions skip the network entirely.
_CACHE = {}
_CACHE_TTL = 600          # seconds
_CACHE_MAX = 200


def _search_query(user_input):
    """Return the query to search for, or None if this isn't a web answer."""
    q = user_input.strip()
    if len(q) < 4 or _CHAT.match(q) or _TRIVIA.search(q):
        return None
    m = _ABOUT_PHRASE.match(q)
    if m:
        q = q[m.end():].strip(" ?.!")
        return q if q and not _PERSONAL.search(q) else None
    if _PERSONAL.search(q):
        return None
    m = _SEARCH_PHRASE.match(q)
    if m:
        q = q[m.end():].strip(" ?.!")
        return q or None
    if not (_QUESTION_START.match(q) or _FACTUAL.search(q)):
        return None
    # A bare question word ("what?", "how?") carries no query content.
    if re.fullmatch(
            r"(?:what|who|whom|whose|which|when|where|why|how|"
            r"is|are|was|were|do|does|did|can|could|should|would|"
            r"will|shall)\b[?.! ]*", q, re.I):
        return None
    return q


class _DDGParser(HTMLParser):
    """Extract (title, snippet, url) triples from DDG lite results."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self._kind = None       # 'title' | 'snippet'
        self._href = ""
        self._text = []
        self._title = ""
        self._title_href = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        cls = attrs.get("class", "")
        if tag == "a" and "result-link" in cls:
            self._kind = "title"
            self._href = attrs.get("href", "")
            self._text = []
        elif "result-snippet" in cls:
            self._kind = "snippet"
            self._text = []

    def handle_data(self, data):
        if self._kind:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag not in ("a", "td") or not self._kind:
            return
        text = " ".join("".join(self._text).split())
        if self._kind == "title":
            self._title = text
            self._title_href = self._href
        else:
            url = self._title_href or ""
            m = re.search(r"uddg=([^&]+)", url)
            if m:
                url = urllib.parse.unquote(m.group(1))
            self.results.append((self._title, text, url))
            self._title = ""
            self._title_href = ""
        self._kind = None
        self._text = []


def _search(query, limit=5):
    """Return [(title, snippet, url)] from DuckDuckGo Lite."""
    url = ("https://lite.duckduckgo.com/lite/?q="
           + urllib.parse.quote(query))
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        page = resp.read().decode("utf-8", "ignore")
    parser = _DDGParser()
    parser.feed(page)
    return parser.results[:limit]


def _fetch_page(url, limit=400_000):
    """Fetch a page's HTML (capped) for structured-data extraction."""
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=6) as resp:
        return resp.read(limit).decode("utf-8", "ignore")


def _fetch_many(urls, workers=3, budget=9.0):
    """Fetch several pages concurrently -> [(url, html)].

    Bounded by ``budget`` seconds total — slow/drip-feeding pages are
    abandoned so a bad site can't stall the answer.
    """
    from concurrent.futures import ThreadPoolExecutor, wait

    def one(u):
        try:
            return u, _fetch_page(u)
        except Exception:
            return u, ""

    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        futs = [ex.submit(one, u) for u in urls]
        done, _pending = wait(futs, timeout=budget)
        return [f.result() for f in done]
    finally:
        ex.shutdown(wait=False)


def _ld_json_blocks(page):
    """Yield parsed JSON-LD objects from a page."""
    for m in re.finditer(
            r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>'
            r'(.*?)</script>', page, re.S | re.I):
        try:
            data = json.loads(html.unescape(m.group(1)).strip())
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            yield data
            graph = data.get("@graph")
            if isinstance(graph, list):
                yield from graph


def _recipe_from_page(page):
    """Extract a schema.org Recipe from page JSON-LD, or None."""
    for obj in _ld_json_blocks(page):
        if not isinstance(obj, dict):
            continue
        types = obj.get("@type")
        types = types if isinstance(types, list) else [types]
        if "Recipe" not in types:
            continue
        name = obj.get("name") or ""
        ingredients = obj.get("recipeIngredient") or []
        instructions = obj.get("recipeInstructions") or []

        def _text(item):
            if isinstance(item, str):
                return item.strip()
            if isinstance(item, dict):
                return str(item.get("text") or item.get("name") or "")
            return ""

        def _steps_of(node):
            """Flatten recipeInstructions incl. nested HowToSections."""
            out = []
            items = node if isinstance(node, list) else [node]
            for it in items:
                if isinstance(it, str):
                    if it.strip():
                        out.append(it.strip())
                elif isinstance(it, dict):
                    sub = it.get("itemListElement")
                    if sub:
                        out.extend(_steps_of(sub))
                    else:
                        t = _text(it)
                        if t:
                            out.append(t)
            return out

        steps = [s for s in _steps_of(instructions) if s]
        ings = [_text(i) for i in
                (ingredients if isinstance(ingredients, list)
                 else [ingredients])]
        ings = [s for s in ings if s]
        if not (ings or steps):
            continue
        lines = []
        if name:
            lines.append(name)
        if ings:
            lines += ["", "Ingredients:"] + [f"- {i}" for i in ings[:20]]
        if steps:
            lines += ["", "Steps:"] + [
                f"{n}. {s}" for n, s in enumerate(steps[:15], 1)]
        return "\n".join(lines)
    return None


def _page_image(page):
    """og:image / twitter:image URL from a page's HTML, or ""."""
    for m in re.finditer(r"(?is)<meta\b[^>]*>", page):
        tag = m.group(0)
        if not re.search(r"(?:property|name)=[\"'](?:og:image|"
                         r"twitter:image)", tag):
            continue
        c = re.search(r"content=[\"']([^\"']+)", tag)
        if c:
            u = html.unescape(c.group(1)).strip()
            if u.startswith("http"):
                return u
    return ""


def _collect_images(pages, limit=3):
    """Up to ``limit`` unique og:image URLs across fetched pages."""
    imgs = []
    for _u, page in pages:
        img = _page_image(page) if page else ""
        if img and img not in imgs:
            imgs.append(img)
        if len(imgs) >= limit:
            break
    return imgs


def _with_images(reply, images):
    for u in images:
        reply += f"\n[img]{u}"
    return reply


def _recipe_answer(query, results):
    """Try to pull a real recipe from the top results' pages (parallel)."""
    urls = [u for _t, _s, u in results[:3] if u and u.startswith("http")]
    fetched = _fetch_many(urls)
    images = _collect_images(fetched)
    for url, page in fetched:
        if not page:
            continue
        recipe = _recipe_from_page(page)
        if recipe:
            title = next((t for t, _s, u in results if u == url), url)
            reply = (recipe + f"\n\n— via {title or url}"
                     + f"\n[link]{title or url}|{url}")
            return _with_images(reply, images)
    return None


def _text_from_html(page):
    """Main article text from raw HTML via trafilatura (naive fallback)."""
    try:
        import trafilatura
        text = trafilatura.extract(page, include_comments=False,
                                   include_tables=False)
        if text:
            return text
    except Exception:
        pass
    # Fallback: strip tags/script/style with a bare-bones parser.
    try:
        page = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>",
                      " ", page)
        page = re.sub(r"(?s)<[^>]+>", " ", page)
        return html.unescape(re.sub(r"\s+", " ", page)).strip()
    except Exception:
        return ""


def _sentences(text):
    return [s.strip() for s in
            re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 30]


def _deep_answer(query, results, terms):
    """Fetch the top result pages (parallel) and summarize the best one."""
    urls = [u for _t, _s, u in results[:2] if u and u.startswith("http")]
    fetched = _fetch_many(urls)
    images = _collect_images(fetched)
    for url, page in fetched:
        if not page:
            continue
        text = _text_from_html(page)
        if len(text) < 400:
            continue
        sents = _sentences(text)
        if not sents:
            continue
        # Score sentences by query-term overlap; earlier text wins ties.
        # Skip nav-menu/title-case junk ("Dell XPS 13, HP OmniBook...").
        scored = []
        for i, s in enumerate(sents[:80]):
            words = s.split()
            if len(words) < 5:
                continue
            caps = sum(1 for w in words if w[:1].isupper()) / len(words)
            if caps > 0.6:
                continue
            low = s.lower()
            score = sum(2 for t in terms if t in low) - i * 0.05
            scored.append((score, i, s))
        scored.sort(key=lambda x: -x[0])
        picked = sorted(scored[:5], key=lambda x: x[1])
        body = " ".join(s for _s, _i, s in picked)
        reply = _trim(body, _MAX_ANSWER_CHARS)
        if len(reply) > 120:
            title = next((t for t, _s, u in results if u == url), url)
            return _with_images(
                reply + f"\n\n— via {title or url}"
                + f"\n[link]{title or url}|{url}", images)
    return None


def _terms(query):
    return {t for t in _WORD.findall(query.lower())
            if len(t) > 2 and t not in {
                "the", "and", "for", "you", "your", "what", "when", "where",
                "which", "who", "how", "why", "are", "was", "were", "does",
                "did", "can", "could", "should", "would", "there", "their"}}


def _score(result, terms):
    title, snippet, _url = result
    hay = f"{title} {snippet}".lower()
    return sum(1 for t in terms if t in hay)


def _trim(text, limit):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def answer(user_input):
    """Answer ``user_input`` from web search, or None to fall through."""
    query = _search_query(user_input)
    if not query:
        return None
    import time
    key = query.lower()
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    try:
        results = _search(query)
    except Exception:
        return None
    if not results:
        return None

    terms = _terms(query)
    ranked = sorted(results, key=lambda r: _score(r, terms),
                    reverse=True)

    # Recipe/how-to queries: try to extract a real recipe (ingredients +
    # steps) from the top result's structured data before falling back to
    # the snippet summary.
    if _RECIPE_QUERY.search(query):
        recipe = _recipe_answer(query, ranked)
        if recipe:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.clear()
            _CACHE[key] = (time.time(), recipe)
            return recipe

    # Article-style queries (how-to, best-of, explainers): pull the real
    # page content and summarize it instead of stitching snippets.
    if _DEEP_QUERY.search(query):
        deep = _deep_answer(query, ranked, terms)
        if deep:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.clear()
            _CACHE[key] = (time.time(), deep)
            return deep

    best = ranked[0]
    # Merge the top snippets into one compact extractive summary.
    parts = []
    for title, snippet, _url in ranked[:3]:
        if not snippet:
            continue
        # Drop the leading query echo often found in snippets.
        s = re.sub(rf"^{re.escape(query)}[\s:—-]*", "", snippet,
                   flags=re.I)
        parts.append(_trim(s, 220))
    summary = " ".join(dict.fromkeys(parts)) or _trim(best[1], 350)
    sources = ", ".join(dict.fromkeys(t for t, _s, _u in ranked[:3] if t))
    reply = _trim(summary, _MAX_ANSWER_CHARS)
    if sources:
        reply += f"\n\n— via {sources}"
    # Clickable source links (rendered by the chat UI).
    seen_u = set()
    for t, _s, u in ranked[:3]:
        if u and u.startswith("http") and u not in seen_u:
            seen_u.add(u)
            reply += f"\n[link]{t or u}|{u}"

    # Snippet answers never fetch pages, so there are no og:images —
    # grab related pictures from Wikimedia Commons instead.
    try:
        from tools import image_search
        topic = re.sub(
            r"^(?:what|who|whom|whose|when|where|why|how|which|is|are|"
            r"was|were|do|does|did|can|could|name|define|tell me about|"
            r"tell me)\s+", "", query, flags=re.I).strip(" ?.!")
        topic = re.sub(r"^(?:a|an|the)\s+", "", topic, flags=re.I)
        for u in image_search.search(topic, count=3):
            reply += f"\n[img]{u}"
    except Exception:
        pass

    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = (time.time(), reply)
    return reply


def try_answer(user_input):
    """Pipeline hook: web answer for general questions, else None."""
    return answer(user_input)
