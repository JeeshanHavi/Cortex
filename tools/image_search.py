"""Image search via DuckDuckGo's unofficial i.js endpoint.

Handles "pictures/photos/images of X", "show me pictures of X",
"what does X look like". Returns direct image URLs which the chat UI
renders as clickable thumbnails.
"""

import json
import re
import time
import urllib.parse
import urllib.request

_UA = {"User-Agent": "Mozilla/5.0"}
_TIMEOUT = 8
_CACHE = {}
_CACHE_TTL = 3600

_LEAD = re.compile(
    r"^\s*(?:show\s+me\s+)?(?:pictures?|photos?|images?|wallpapers?|"
    r"pics?|photos?)\s+(?:of|for)\s+(.+?)\s*$", re.I)
_LOOKS = re.compile(r"^\s*what\s+does\s+(.+?)\s+look\s+like\s*$", re.I)


def looks_like_image_query(user_input):
    """Return the image-search topic, or None."""
    q = user_input.strip().rstrip("?.!")
    m = _LEAD.match(q) or _LOOKS.match(q)
    if not m:
        return None
    topic = m.group(1).strip()
    topic = re.sub(r"^(?:a|an|the)\s+", "", topic, flags=re.I)
    topic = re.sub(r"\s+(?:in|on)\s+(?:the\s+)?(?:real\s+)?world\s*$",
                   "", topic, flags=re.I)
    if not topic or len(topic.split()) > 8:
        return None
    return topic


def _vqd(query):
    url = "https://duckduckgo.com/?q=" + urllib.parse.quote(query)
    try:
        html = urllib.request.urlopen(
            urllib.request.Request(url, headers=_UA),
            timeout=_TIMEOUT).read().decode("utf-8", "ignore")
    except Exception:
        return None
    m = (re.search(r'vqd=([\d-]+)&', html)
         or re.search(r'vqd="([\d-]+)"', html))
    return m.group(1) if m else None


def _commons(query, count):
    """Wikimedia Commons search -> direct thumbnail URLs (reliable)."""
    url = ("https://commons.wikimedia.org/w/api.php?action=query"
           "&format=json&formatversion=2&generator=search&gsrnamespace=6"
           f"&gsrlimit={count * 2}&prop=imageinfo&iiprop=url|mime"
           "&iiurlwidth=800&gsrsearch=" + urllib.parse.quote(query))
    try:
        data = json.loads(urllib.request.urlopen(
            urllib.request.Request(url, headers=_UA),
            timeout=_TIMEOUT).read().decode("utf-8", "ignore"))
    except Exception:
        return []
    urls = []
    for p in (data.get("query", {}).get("pages") or []):
        ii = (p.get("imageinfo") or [{}])[0]
        mime = ii.get("mime", "")
        u = ii.get("thumburl") or ii.get("url") or ""
        if u.startswith("http") and mime.startswith("image/") \
                and "svg" not in mime:
            urls.append(u)
        if len(urls) >= count:
            break
    return urls


def _ddg(query, count):
    """DuckDuckGo i.js image search (fallback — often bot-challenged)."""
    vqd = _vqd(query)
    if not vqd:
        return []
    url = ("https://duckduckgo.com/i.js?l=us-en&o=json&vqd=" + vqd
           + "&q=" + urllib.parse.quote(query) + "&f=,,,&p=1")
    try:
        data = json.loads(urllib.request.urlopen(
            urllib.request.Request(url, headers=_UA),
            timeout=_TIMEOUT).read().decode("utf-8", "ignore"))
    except Exception:
        return []
    urls = []
    for r in data.get("results", []):
        u = (r.get("image") or "").strip()
        if u.startswith("http") and u not in urls:
            urls.append(u)
        if len(urls) >= count:
            break
    return urls


def search(query, count=6):
    """Return up to ``count`` direct image URLs for ``query``."""
    key = query.lower()
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    urls = _commons(query, count) or _ddg(query, count)
    if len(_CACHE) >= 100:
        _CACHE.clear()
    _CACHE[key] = (time.time(), urls)
    return urls


def answer(user_input):
    """Return a reply with [img] markers for an image query, or None."""
    topic = looks_like_image_query(user_input)
    if not topic:
        return None
    urls = search(topic, count=4)
    if not urls:
        return None
    reply = f"Here are some pictures of {topic}:"
    for u in urls:
        reply += f"\n[img]{u}"
    return reply
