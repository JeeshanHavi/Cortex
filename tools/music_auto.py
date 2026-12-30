"""Music playback for Cortex.

Flow:
  1. If the user's profile says local playback is allowed, search the
     configured ``music_folder`` for an audio file matching the query
     (fuzzy token match on the filename).
  2. Otherwise — or when nothing matches — open the user's chosen
     streaming platform (YouTube Music, Spotify, ...) in the browser.

The source preference (``music_source`` in the profile) controls the
order: ``local_first`` (default), ``internet_first``, ``local_only`` or
``internet_only``.
"""

import os
import re
import socket
import subprocess
import threading
import urllib.parse
import webbrowser
from pathlib import Path

AUDIO_EXTS = {
    ".mp3", ".flac", ".wav", ".ogg", ".m4a", ".aac", ".wma",
    ".opus", ".aiff", ".alac", ".ape",
}

# Query words that carry no identity — stripped before matching/URLs.
_QUERY_STOPWORDS = {
    "play", "music", "song", "songs", "track", "tracks", "by", "the",
    "a", "an", "on", "put", "some", "me", "please",
}

# platform key -> (display label, search-url template with {} for query)
PLATFORMS = {
    "youtube_music": ("YouTube Music",
                      "https://music.youtube.com/search?q={}"),
    "youtube": ("YouTube",
                "https://www.youtube.com/results?search_query={}"),
    "spotify": ("Spotify", "https://open.spotify.com/search/{}"),
    "apple_music": ("Apple Music",
                    "https://music.apple.com/search?term={}"),
    "soundcloud": ("SoundCloud", "https://soundcloud.com/search?q={}"),
    "deezer": ("Deezer", "https://www.deezer.com/search/{}"),
    "amazon_music": ("Amazon Music", "https://music.amazon.com/search/{}"),
}
DEFAULT_PLATFORM = "youtube_music"


def _query_tokens(query):
    return [t for t in re.findall(r"[a-z0-9]+", query.lower())
            if t not in _QUERY_STOPWORDS]


def _name_tokens(stem):
    return set(re.findall(r"[a-z0-9]+", stem.lower().replace("_", " ")))


def _find_local(query, folder):
    """Best-matching audio file under ``folder``, or None.

    Score = number of significant query tokens present in the filename.
    'alan walker faded' matches 'Alan Walker - Faded.mp3' perfectly.
    """
    root = Path(folder)
    if not folder or not root.is_dir():
        return None
    tokens = _query_tokens(query)
    if not tokens:
        return None
    best, best_score = None, 0
    try:
        candidates = [p for p in root.rglob("*")
                      if p.suffix.lower() in AUDIO_EXTS]
    except OSError:
        return None
    for path in candidates:
        name_tokens = _name_tokens(path.stem)
        score = sum(1 for t in tokens if t in name_tokens)
        if score > best_score or (score == best_score and score and
                                  best is not None and
                                  len(path.name) < len(best.name)):
            best, best_score = path, score
    return best if best_score else None


def _play_file(path):
    try:
        if os.name == "nt":
            os.startfile(str(path))  # noqa: S606 - local file, user-chosen
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(path)])
        _mark_external(path.stem, "Local file")
        return f"Playing local file: {path.name}"
    except Exception as e:
        return f"Found '{path.name}' but couldn't play it: {e}"


# Platforms yt-dlp can actually fetch audio from — everything else needs
# the service's own desktop app (installed + logged in) for real playback.
_YTDLP_SEARCH_PREFIX = {
    "youtube": "ytsearch1:",
    "youtube_music": "ytsearch1:",
    "soundcloud": "scsearch1:",
}

# Desktop-app requirements for platforms we can't stream ourselves.
# Each entry: display name, candidate exe paths, login-evidence paths,
# and an optional URI scheme that opens a search inside the app.
_DESKTOP_APPS = {
    "spotify": {
        "name": "Spotify",
        "exes": [
            r"%APPDATA%\Spotify\Spotify.exe",
            r"%LOCALAPPDATA%\Microsoft\WindowsApps\Spotify.exe",
            r"C:\Program Files\WindowsApps\SpotifyAB.SpotifyMusic*\Spotify.exe",
        ],
        "login_dirs": [r"%APPDATA%\Spotify\Users"],
        "uri": "spotify:search:{}",
    },
    "apple_music": {
        "name": "Apple Music",
        "exes": [],   # UWP app — checked via Get-AppxPackage below
        "login_dirs": [],
        "uri": "",
        "uwp": "AppleMusic",
    },
    "soundcloud": {
        "name": "SoundCloud",
        "exes": [
            r"%LOCALAPPDATA%\SoundCloud\SoundCloud.exe",
            r"%LOCALAPPDATA%\Programs\SoundCloud\SoundCloud.exe",
            r"C:\Program Files\SoundCloud\SoundCloud.exe",
        ],
        "login_dirs": [r"%APPDATA%\SoundCloud"],
        "uri": "soundcloud://search?q={}",
    },
    "deezer": {
        "name": "Deezer",
        "exes": [
            r"%LOCALAPPDATA%\Programs\Deezer\Deezer.exe",
            r"C:\Program Files\Deezer\Deezer.exe",
            r"C:\Program Files (x86)\Deezer\Deezer.exe",
        ],
        "login_dirs": [r"%APPDATA%\Deezer"],
        "uri": "",
    },
    "amazon_music": {
        "name": "Amazon Music",
        "exes": [
            r"%LOCALAPPDATA%\Amazon Music\Amazon Music.exe",
            r"C:\Program Files\Amazon Music\Amazon Music.exe",
            r"C:\Program Files (x86)\Amazon Music\Amazon Music.exe",
        ],
        "login_dirs": [r"%APPDATA%\Amazon Music"],
        "uri": "",
    },
}

_APP_STATUS_CACHE = {}


def _glob_first(patterns):
    import glob
    for pat in patterns:
        expanded = os.path.expandvars(pat)
        hits = glob.glob(expanded)
        if hits:
            return hits[0]
    return None


def _uwp_installed(name_fragment):
    """Check for a UWP app (e.g. Apple Music) via Get-AppxPackage."""
    try:
        import subprocess
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-AppxPackage -Name *{name_fragment}*).Name"],
            capture_output=True, text=True, timeout=15)
        return name_fragment.lower() in out.stdout.lower()
    except Exception:
        return False


def app_status(platform_key):
    """Return {'installed': bool, 'logged_in': bool|None, 'name': str}.

    'logged_in' is a best-effort heuristic based on the app's data folder
    existing — None means we can't tell.
    """
    if platform_key in _YTDLP_SEARCH_PREFIX or platform_key in (
            "youtube", "youtube_music"):
        return {"installed": True, "logged_in": True,
                "name": PLATFORMS.get(platform_key, (platform_key,))[0]}
    spec = _DESKTOP_APPS.get(platform_key)
    if not spec:
        return {"installed": True, "logged_in": None,
                "name": PLATFORMS.get(platform_key, (platform_key,))[0]}
    if platform_key not in _APP_STATUS_CACHE:
        if spec.get("uwp"):
            installed = _uwp_installed(spec["uwp"])
        else:
            installed = bool(_glob_first(spec["exes"]))
        logged_in = None
        if installed and spec["login_dirs"]:
            logged_in = any(
                os.path.isdir(os.path.expandvars(d))
                and os.listdir(os.path.expandvars(d))
                for d in spec["login_dirs"])
        _APP_STATUS_CACHE[platform_key] = {
            "installed": installed, "logged_in": logged_in,
            "name": spec["name"]}
    return _APP_STATUS_CACHE[platform_key]


def platform_hint(platform_key):
    """Human-readable requirement for platforms needing a desktop app."""
    status = app_status(platform_key)
    if status["installed"]:
        if status["logged_in"] is False:
            return (f"{status['name']} is installed — please log in with "
                    f"your account, then ask again.")
        return None  # ready to go
    return (f"Please install {status['name']} and log in with your "
            f"account to play music on it.")


def _launch_app_search(platform_key, query):
    """Try to open the search inside the desktop app via its URI scheme."""
    spec = _DESKTOP_APPS.get(platform_key)
    if not spec or not spec.get("uri"):
        return False
    import subprocess
    uri = spec["uri"].format(urllib.parse.quote(query))
    try:
        if os.name == "nt":
            os.startfile(uri)  # noqa: S606 - registered URI scheme
        else:
            subprocess.Popen(["xdg-open", uri])
        return True
    except Exception:
        return False


def _resolve_watch_url(query, platform_key):
    """Resolve the top search result to a watch URL — metadata only,
    nothing is downloaded. Returns None if yt-dlp can't help."""
    try:
        import yt_dlp
    except ImportError:
        return None
    prefix = _YTDLP_SEARCH_PREFIX.get(platform_key)
    if not prefix:
        return None
    with _ipv4_only():
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True,
                                   "noplaylist": True,
                                   "socket_timeout": 30,
                                   "extract_flat": "in_playlist"}) as ydl:
                info = ydl.extract_info(prefix + query, download=False)
        except Exception:
            return None

    entries = (info or {}).get("entries") or []
    first = entries[0] if entries else info
    if not first:
        return None
    url = first.get("webpage_url")
    vid = first.get("id")
    if platform_key == "youtube_music" and vid:
        return f"https://music.youtube.com/watch?v={vid}"
    if platform_key == "youtube" and vid:
        return f"https://www.youtube.com/watch?v={vid}"
    return url


# ---------------------------------------------------------------------------
# Background playback via libmpv — streams audio directly, no browser tab,
# no ads (ad insertion is a client-side thing; a direct stream has none).
# ---------------------------------------------------------------------------

_PLAYER = None
_PLAYER_LOCK = threading.Lock()
_LAST_PLAY = {"query": "", "label": "", "thumb": "", "duration": None}
# True when playback was handed to something we can't control — a browser
# tab, a local file in the OS player, or a desktop app. The mini player
# still shows what's playing, just without progress/controls.
_EXTERNAL = {"active": False}


def _mark_external(query, label):
    _LAST_PLAY.update(query=query, label=label, thumb="", duration=None)
    _EXTERNAL["active"] = True


def _ipv4_only():
    """Context manager forcing IPv4 — this machine's IPv6 route is dead
    and DNS returns AAAA records first, which makes connections hang."""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        orig = socket.getaddrinfo

        def _v4(host, port, family=0, *a, **kw):
            return [r for r in orig(host, port, family, *a, **kw)
                    if r[0] == socket.AF_INET]

        socket.getaddrinfo = _v4
        try:
            yield
        finally:
            socket.getaddrinfo = orig
    return _cm()


def _get_player():
    """Lazily create the persistent mpv player (audio-only, no window)."""
    global _PLAYER
    with _PLAYER_LOCK:
        if _PLAYER is None:
            vendor = Path(__file__).resolve().parent / "vendor"
            if vendor.is_dir():
                os.environ["PATH"] = (str(vendor) + os.pathsep +
                                      os.environ.get("PATH", ""))
            import mpv
            _PLAYER = mpv.MPV(
                vid="no",              # never open a video window
                force_window="no",
                idle=True,
                ytdl=False,            # we resolve streams ourselves
                cache="yes",
                really_quiet=True,
            )
        return _PLAYER


def _search_watches(query, platform_key, count=5):
    """Search the platform and return up to ``count`` watch/page URLs.

    Metadata only — nothing is downloaded. Each entry is
    ``(watch_url, title)``.
    """
    try:
        import yt_dlp
    except ImportError:
        return []
    prefix = _YTDLP_SEARCH_PREFIX.get(platform_key)
    if not prefix:
        return []
    # yt-dlp accepts 'ytsearch5:' / 'scsearch5:' style prefixes
    m = re.match(r"(\D+?)(\d*):?$", prefix)
    search_prefix = f"{m.group(1)}{count}:" if m else f"{prefix}{count}:"
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "socket_timeout": 30, "extract_flat": "in_playlist"}
    with _ipv4_only():
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(search_prefix + query, download=False)
        except Exception:
            return []
    entries = (info or {}).get("entries") or []
    if not entries and info:
        entries = [info]
    watches = []
    for e in entries[:count]:
        url = (e or {}).get("webpage_url")
        vid = (e or {}).get("id")
        if not url and vid and platform_key in ("youtube", "youtube_music"):
            url = f"https://www.youtube.com/watch?v={vid}"
        if url:
            thumbs = (e or {}).get("thumbnails") or []
            thumb = (thumbs[-1] or {}).get("url") if thumbs else ""
            watches.append((url, (e or {}).get("title") or "", thumb))
    return watches


def _stream_for_watch(watch_url):
    """Resolve a watch/page URL to a direct audio stream URL."""
    try:
        import yt_dlp
    except ImportError:
        return None
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "socket_timeout": 30}
    with _ipv4_only():
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                full = ydl.extract_info(watch_url, download=False)
        except Exception:
            return None
    if not full:
        return None
    audio = [f for f in full.get("formats", [])
             if f.get("vcodec") in (None, "none")
             and f.get("acodec") not in (None, "none") and f.get("url")]
    if not audio:
        return None
    best = max(audio, key=lambda f: (f.get("abr") or 0, f.get("tbr") or 0))
    return {"url": best.get("url"),
            "duration": full.get("duration"),
            "title": full.get("title") or "",
            "thumbnail": full.get("thumbnail") or ""}


def _resolve_stream(query, platform_key):
    """Top search result -> direct stream URL (kept for compatibility)."""
    watches = _search_watches(query, platform_key, count=1)
    if not watches:
        return None
    return _stream_for_watch(watches[0][0])


def _video_id(url):
    """Extract a YouTube video id from a watch/youtu.be/shorts URL."""
    m = re.search(r"(?:[?&]v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{6,})",
                  url or "")
    return m.group(1) if m else None


def _fetch_related(video_id, count=25):
    """YouTube's auto-generated 'Mix' for a video — effectively endless
    up-next suggestions straight from YouTube itself."""
    try:
        import yt_dlp
    except ImportError:
        return []
    url = (f"https://www.youtube.com/watch?v={video_id}"
           f"&list=RD{video_id}")
    opts = {"quiet": True, "no_warnings": True, "noplaylist": False,
            "socket_timeout": 30, "extract_flat": "in_playlist",
            "playlistend": count + 1}
    with _ipv4_only():
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception:
            return []
    entries = (info or {}).get("entries") or []
    watches = []
    for e in entries[1:count + 1]:  # skip the seed video itself
        e = e or {}
        vid = e.get("id")
        if not vid:
            continue
        wurl = e.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
        thumbs = e.get("thumbnails") or []
        thumb = (thumbs[-1] or {}).get("url") if thumbs else ""
        watches.append((wurl, e.get("title") or "", thumb))
    return watches


# Playback queue — filled with the top search results; when it runs low,
# YouTube's related-video Mix refills it so 'next' never really ends.
_QUEUE = []          # [(watch_url, title, thumb_url), ...]
_QUEUE_POS = -1      # index of the track currently playing
_QUEUE_PLATFORM = ""
_LAST_WATCH = ""     # watch URL of whatever is playing now
_LAST_QUERY = ""     # original search that built the queue


def _play_queue_entry():
    """Resolve and play the queue entry at _QUEUE_POS. Returns title."""
    global _QUEUE_POS, _LAST_WATCH
    while 0 <= _QUEUE_POS < len(_QUEUE):
        watch, title, thumb = _QUEUE[_QUEUE_POS]
        stream = _stream_for_watch(watch)
        if stream and stream.get("url"):
            player = _get_player()
            player.play(stream["url"])
            _LAST_PLAY["query"] = title or stream.get("title") or watch
            _LAST_PLAY["label"] = PLATFORMS.get(
                _QUEUE_PLATFORM, (_QUEUE_PLATFORM,))[0]
            _LAST_PLAY["thumb"] = (stream.get("thumbnail")
                                   or thumb or "")
            _LAST_PLAY["duration"] = stream.get("duration")
            _LAST_WATCH = watch
            _EXTERNAL["active"] = False
            return title or stream.get("title") or watch
        _QUEUE_POS += 1  # unplayable entry — skip it
    return None


def _extend_queue():
    """Top up the queue so 'next' effectively never ends.

    YouTube platforms pull the auto-generated Mix for the current video —
    varied, YouTube-sourced suggestions like the real up-next feed. Other
    platforms fall back to fresh search results for the same query.
    """
    global _QUEUE
    if not _LAST_QUERY or _QUEUE_PLATFORM not in _YTDLP_SEARCH_PREFIX:
        return 0
    have = {u for u, _t, _th in _QUEUE}
    added = 0
    vid = _video_id(_LAST_WATCH)
    if _QUEUE_PLATFORM in ("youtube", "youtube_music") and vid:
        for w, _t, _th in _fetch_related(vid, count=25):
            if w not in have:
                _QUEUE.append((w, _t, _th))
                have.add(w)
                added += 1
    if added < 5:
        for r in _search_watches(_LAST_QUERY, _QUEUE_PLATFORM, count=25):
            if r[0] not in have:
                _QUEUE.append(r)
                have.add(r[0])
                added += 1
    return added


_REFILLING = False


def _refill_worker():
    global _REFILLING
    try:
        _extend_queue()
    finally:
        _REFILLING = False


def _maybe_refill():
    """Kick off a background queue refill when fewer than 8 tracks remain.

    Runs on a daemon thread — yt-dlp searches take seconds and must never
    block the UI or playback thread.
    """
    global _REFILLING
    if _REFILLING or not _LAST_QUERY:
        return
    if _QUEUE_PLATFORM not in _YTDLP_SEARCH_PREFIX:
        return
    if len(_QUEUE) - _QUEUE_POS - 1 >= 8:
        return
    _REFILLING = True
    threading.Thread(target=_refill_worker, daemon=True).start()


def _play_stream(query, platform_key):
    """Search, queue the top results, and play the first one."""
    watches = _search_watches(query, platform_key)
    if not watches:
        return None
    global _QUEUE, _QUEUE_POS, _QUEUE_PLATFORM, _LAST_QUERY
    _QUEUE = watches
    _QUEUE_POS = 0
    _QUEUE_PLATFORM = platform_key
    _LAST_QUERY = query
    title = _play_queue_entry()
    if title is None:
        return None
    label = PLATFORMS.get(platform_key, (platform_key,))[0]
    return f"Playing '{title}' on {label} — running in the background."


def now_playing():
    """Return playback state for the UI mini player, or None."""
    if _PLAYER is not None:
        try:
            if not (_PLAYER.idle_active or _PLAYER.eof_reached):
                try:
                    paused = bool(_PLAYER.pause)
                except Exception:
                    paused = False
                pos = dur = None
                try:
                    pos = _PLAYER.time_pos
                    dur = _PLAYER.duration or _LAST_PLAY.get("duration")
                except Exception:
                    pass
                return {**_LAST_PLAY, "paused": paused,
                        "pos": pos, "dur": dur, "external": False}
        except Exception:
            pass
    if _EXTERNAL["active"] and _LAST_PLAY.get("query"):
        return {**_LAST_PLAY, "paused": False, "pos": None,
                "dur": _LAST_PLAY.get("duration"), "external": True}
    return None


def up_next(limit=4):
    """Queued tracks after the current one — (title, thumb) pairs."""
    _maybe_refill()  # keep the queue topped up — never-ending up next
    return [(t, th) for _u, t, th in _QUEUE[_QUEUE_POS + 1:]
            if t][:limit]


def play_queue_item(index):
    """Play the queue entry at absolute ``index`` (0-based)."""
    global _QUEUE_POS
    if not (0 <= index < len(_QUEUE)):
        return "Nothing queued — play a song first."
    _QUEUE_POS = index
    title = _play_queue_entry()
    if title is None:
        return next_track()  # skip unplayable entries
    return f"Now playing: {title}"


def _external_note():
    """Message for transport controls when playback is external."""
    if _EXTERNAL["active"]:
        label = _LAST_PLAY.get("label") or "an external player"
        return (f"'{_LAST_PLAY.get('query')}' is playing in {label} — "
                f"control it there.")
    return None


def pause_music():
    """Pause whatever the background player is playing."""
    note = _external_note()
    if note:
        return note
    if _PLAYER is not None:
        try:
            _PLAYER.pause = True
            return "Music paused."
        except Exception:
            pass
    return "Nothing is playing right now."


def resume_music():
    note = _external_note()
    if note:
        return note
    if _PLAYER is not None:
        try:
            _PLAYER.pause = False
            return "Music resumed."
        except Exception:
            pass
    return "Nothing is playing right now."


def stop_music():
    """Stop playback entirely."""
    was_external = _EXTERNAL["active"]
    _EXTERNAL["active"] = False
    if _PLAYER is not None:
        try:
            _PLAYER.command("stop")
            return "Music stopped."
        except Exception:
            pass
    if was_external:
        return "Cleared it from the mini player."
    return "Nothing is playing right now."


def next_track():
    """Skip to the next queued search result."""
    global _QUEUE_POS
    note = _external_note()
    if note and not _QUEUE:
        return note
    if not _QUEUE:
        return "Nothing queued — play a song first."
    if _QUEUE_POS + 1 >= len(_QUEUE):
        # Refill from YouTube's related Mix — the queue effectively never ends
        added = _extend_queue()
        if _QUEUE_POS + 1 >= len(_QUEUE):
            return ("End of the queue — say 'play <song>' for more."
                    if not added else "Couldn't fetch more suggestions.")
    _QUEUE_POS += 1
    title = _play_queue_entry()
    if title is None:
        return next_track()  # skip unplayable entries
    return f"Now playing: {title}"


def prev_track():
    """Go back to the previous queued track."""
    global _QUEUE_POS
    if _EXTERNAL["active"] and not _QUEUE:
        return _external_note()
    if _QUEUE_POS <= 0:
        return "Already at the start of the queue."
    _QUEUE_POS -= 1
    title = _play_queue_entry()
    if title is None:
        return prev_track()
    return f"Now playing: {title}"


def seek_to(seconds):
    """Jump to an absolute position (seconds) in the current track."""
    if _EXTERNAL["active"]:
        return _external_note()
    if _PLAYER is None:
        return "Nothing is playing right now."
    try:
        _PLAYER.command("seek", str(int(seconds)), "absolute")
        return f"Jumped to {int(seconds)}s."
    except Exception as e:
        return f"Seek failed: {e}"


def seek(seconds):
    """Jump forward (positive) or back (negative) by ``seconds``."""
    if _EXTERNAL["active"]:
        return _external_note()
    if _PLAYER is None:
        return "Nothing is playing right now."
    try:
        _PLAYER.command("seek", str(int(seconds)), "relative")
        direction = "ahead" if seconds >= 0 else "back"
        return f"Jumped {direction} {abs(int(seconds))}s."
    except Exception as e:
        return f"Seek failed: {e}"


def _play_platform(query, platform_key):
    label, template = PLATFORMS.get(platform_key, PLATFORMS[DEFAULT_PLATFORM])
    # Preferred path: background stream via mpv — no tab, no ads.
    played = _play_stream(query, platform_key)
    if played:
        return played
    # Platforms we can't stream need their desktop app installed + logged in.
    if platform_key not in _YTDLP_SEARCH_PREFIX:
        hint = platform_hint(platform_key)
        if hint:
            return hint
        if _launch_app_search(platform_key, query):
            _mark_external(query, label)
            return (f"Opened {label} search for '{query}' in the app — "
                    f"press play there.")
    # Fallback: open the watch page (or search page) in the browser.
    watch = _resolve_watch_url(query, platform_key)
    url = watch or template.format(urllib.parse.quote(query))
    try:
        webbrowser.open(url)
        if watch:
            _mark_external(query, label)
        return (f"Playing '{query}' on {label}."
                if watch else f"Opened {label} search for '{query}'.")
    except Exception as e:
        return f"Couldn't open {label}: {e}"


def play_music(query):
    """Play ``query`` — local library first if configured, else platform."""
    query = (query or "").strip()
    if not query:
        return "No music query provided."

    try:
        from brain.user_profile import load_profile
        profile = load_profile()
    except Exception:
        profile = {}

    folder = (profile.get("music_folder") or "").strip()
    platform = profile.get("music_platform") or DEFAULT_PLATFORM
    source = profile.get("music_source") or "local_first"

    if source in ("local_first", "local_only"):
        local = _find_local(query, folder)
        if local:
            return _play_file(local)
        if source == "local_only":
            where = folder or "your music folder"
            return f"'{query}' isn't in {where}. Set source to 'internet first' to stream it."

    return _play_platform(query, platform)
