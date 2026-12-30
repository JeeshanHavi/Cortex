"""Cortex web bridge — chat with Cortex from any browser.

Run it (from anywhere):

    python "web hosting/server.py" [port]

or double-click START_WEB.bat.

Serves a mobile-friendly chat page and forwards messages to the same
``handle_command`` pipeline the desktop GUI uses — all processing stays
on this machine. A PIN is required so the public URL can't be abused.

Remote access (friend on mobile data, different network): expose the
local port with a tunnel, then send your friend the printed https URL
plus the PIN:

    cloudflared tunnel --url http://localhost:8000
    ssh -R 80:localhost:8000 nokey@localhost.run
"""

import base64
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from core.pipeline import handle_command          # noqa: E402
from core import commands                          # noqa: E402

INDEX = HERE / "index.html"
_lock = threading.Lock()


def _pin():
    """PIN from token.txt if present, else a random one for this run."""
    f = HERE / "token.txt"
    if f.exists():
        t = f.read_text(encoding="utf-8").strip()
        if t:
            return t
    return f"{secrets.randbelow(900000) + 100000}"


PIN = _pin()


def _ask(question):
    """Web chat is one message per request — no interactive follow-ups."""
    return ""


_chat_gen = 0
_chat_gen_lock = threading.Lock()


def chat(message):
    """Full-featured web chat — the complete pipeline runs on this
    machine (commands, music, automation, LLM); the visitor only sees
    the text reply. PIN-gated, so treat the PIN like a password.

    New messages supersede in-flight ones: each request bumps a
    generation counter, and a worker still running an older generation
    has its result discarded (the thread can't be killed, but the reply
    is dropped — same as the desktop Stop button). Returns None when
    superseded.
    """
    global _chat_gen
    with _chat_gen_lock:
        _chat_gen += 1
        gen = _chat_gen
    box = {}

    def work():
        try:
            box["reply"] = handle_command(message, ask=_ask)
        except Exception as e:
            box["reply"] = f"Something went wrong: {e}"
        box["done"] = True

    threading.Thread(target=work, daemon=True).start()
    while not box.get("done"):
        with _chat_gen_lock:
            if gen != _chat_gen:
                return None
        time.sleep(0.15)
    reply = box.get("reply")
    if reply == commands.EXIT:
        return "Goodbye! I'll be here if you need me."
    text = str(reply or "")
    # Music plays on THIS pc — give the visitor a link to play the same
    # track on their own phone.
    low = text.lower()
    if "youtube" in low and ("play" in low or "music" in low):
        # Prefer an embedded player: pull the actual video id of what
        # just started playing so it can run on the visitor's phone.
        vid = ""
        try:
            from tools import music_auto as _ma
            watch = getattr(_ma, "_LAST_WATCH", "") or ""
            vid = _ma._video_id(watch) if watch else ""
        except Exception:
            vid = ""
        if vid:
            text += f"\n[yt]{vid}"
        else:
            q = re.sub(
                r"^\s*(?:please\s+)?(?:play|put on)\s+(?:some\s+|the\s+)?"
                r"(?:music\s+|song\s+)?", "", message, flags=re.I)
            q = q.strip(" ?.!")
            if q:
                url = ("https://www.youtube.com/results?search_query="
                       + urllib.parse.quote(q))
                text += f"\n[link]▶ Play \"{q}\" on your device|{url}"
    return text


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._send(200, '{"ok": true}')
        else:
            self._send(404, '{"error": "not found"}')

    def do_POST(self):
        if self.path == "/api/identify":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                self._send(400, '{"error": "bad request"}')
                return
            if payload.get("token") != PIN:
                self._send(403, '{"error": "wrong PIN"}')
                return
            try:
                img = base64.b64decode(payload.get("image", ""))
            except Exception:
                img = b""
            if not img:
                self._send(400, '{"error": "empty image"}')
                return
            try:
                from tools import vision_id
                reply = vision_id.identify(img)
            except Exception:
                reply = None
            if reply:
                self._send(200, json.dumps({"reply": reply},
                                           ensure_ascii=False))
            else:
                self._send(200, '{"error": "vision unavailable — '
                                'check API Settings"}')
            return
        if self.path != "/api/chat":
            self._send(404, '{"error": "not found"}')
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._send(400, '{"error": "bad request"}')
            return
        if payload.get("token") != PIN:
            self._send(403, '{"error": "wrong PIN"}')
            return
        message = str(payload.get("message") or "").strip()
        if not message:
            self._send(400, '{"error": "empty message"}')
            return
        try:
            reply = chat(message)
        except Exception as e:
            reply = f"Something went wrong: {e}"
        if reply is None:
            self._send(200, '{"superseded": true}')
        else:
            self._send(200, json.dumps({"reply": reply},
                                       ensure_ascii=False))

    def log_message(self, *args):
        pass


_httpd = None
_thread = None
PORT = 8000


def server_running():
    return _httpd is not None


def start_server(port=8000):
    """Start the bridge in a daemon thread. Returns False if already up."""
    global _httpd, _thread, PORT
    if _httpd is not None:
        return False
    PORT = port
    _httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    _thread = threading.Thread(target=_httpd.serve_forever, daemon=True)
    _thread.start()
    return True


def stop_server():
    global _httpd, _thread
    if _httpd is None:
        return
    _httpd.shutdown()
    _httpd.server_close()
    _httpd = None
    _thread = None


# -- tunnel (cloudflared quick tunnel, auto-downloaded; ssh fallback) ---

_tunnel_proc = None
_tunnel_thread = None
_tunnel_supervisor = None
_tunnel_stop = False
TUNNEL_URL = None

CF_DIR = ROOT / "DataBase"
CF_EXE = CF_DIR / "cloudflared.exe"
CF_DOWNLOAD = ("https://github.com/cloudflare/cloudflared/releases/"
               "latest/download/cloudflared-windows-amd64.exe")


def tunnel_running():
    if _tunnel_proc is not None:
        return _tunnel_proc.poll() is None
    return _tunnel_supervisor is not None and _tunnel_supervisor.is_alive()


def tunnel_url():
    if _tunnel_proc is not None and _tunnel_proc.poll() is not None:
        return None
    return TUNNEL_URL


def _cloudflared_exe():
    """Path to cloudflared: PATH first, then the downloaded copy."""
    found = shutil.which("cloudflared")
    if found:
        return found
    if CF_EXE.exists():
        return str(CF_EXE)
    return None


def _download_cloudflared():
    """Download the cloudflared binary once (~35 MB) into DataBase/."""
    try:
        CF_DIR.mkdir(exist_ok=True)
        tmp = CF_EXE.with_suffix(".download")
        urllib.request.urlretrieve(CF_DOWNLOAD, tmp)
        tmp.replace(CF_EXE)
        return str(CF_EXE)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return None


def _spawn_tunnel(cmd, url_pattern):
    """Launch a tunnel process and watch its output for the public URL.

    ``url_pattern`` is a regex that only matches the real tunnel URL —
    tunnel tools print other https links (terms pages etc.) first.
    """
    global _tunnel_proc, _tunnel_thread, TUNNEL_URL
    TUNNEL_URL = None
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        _tunnel_proc = None
        return False
    _tunnel_proc = proc

    def _reader():
        global TUNNEL_URL
        try:
            for line in proc.stdout:
                m = re.search(url_pattern, line)
                if m:
                    TUNNEL_URL = m.group(0).rstrip(".,);")
        except Exception:
            pass

    _tunnel_thread = threading.Thread(target=_reader, daemon=True)
    _tunnel_thread.start()
    return True


def _tunnel_main(port):
    """Supervisor loop — (re)spawns the tunnel if it dies, so the public
    link heals itself instead of silently going NXDOMAIN."""
    global _tunnel_stop, TUNNEL_URL
    first = True
    while not _tunnel_stop:
        if not first:
            TUNNEL_URL = None          # stale URL must not be shown
            time.sleep(3)              # brief backoff before respawn
        first = False
        exe = _cloudflared_exe() or _download_cloudflared()
        if _tunnel_stop:
            return
        if exe:
            _spawn_tunnel([exe, "tunnel", "--url",
                           f"http://localhost:{port}", "--no-autoupdate"],
                          r"https://[^\s'\"]*\.trycloudflare\.com")
        else:
            # Fallback: localhost.run via built-in ssh (flakier, no install)
            _spawn_tunnel([
                "ssh", "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=30",
                "-o", "ExitOnForwardFailure=yes",
                "-R", f"80:localhost:{port}", "nokey@localhost.run"],
                r"https://[^\s'\"]*lhr\.life")
        proc = _tunnel_proc
        # wait until the tunnel process exits (or we're stopped)
        while proc is not None and proc.poll() is None \
                and not _tunnel_stop:
            time.sleep(2)
        if _tunnel_stop:
            return


def start_tunnel(port=None):
    """Start a public tunnel in the background. Always returns True —
    cloudflared is downloaded automatically on first use."""
    global _tunnel_supervisor, _tunnel_stop
    if tunnel_running():
        return True
    port = port or PORT or 8000
    TUNNEL_URL = None
    _tunnel_stop = False
    _tunnel_supervisor = threading.Thread(
        target=_tunnel_main, args=(port,), daemon=True)
    _tunnel_supervisor.start()
    return True


def stop_tunnel():
    global _tunnel_proc, _tunnel_thread, _tunnel_supervisor, TUNNEL_URL
    global _tunnel_stop
    _tunnel_stop = True
    if _tunnel_proc is not None:
        try:
            _tunnel_proc.terminate()
        except Exception:
            pass
        try:
            _tunnel_proc.wait(timeout=5)
        except Exception:
            try:
                _tunnel_proc.kill()
            except Exception:
                pass
    _tunnel_proc = None
    _tunnel_thread = None
    _tunnel_supervisor = None
    TUNNEL_URL = None


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    ip = lan_ip()
    print("=" * 58)
    print(" Cortex web bridge is running")
    print(f"  This PC:   http://localhost:{port}")
    print(f"  Same WiFi: http://{ip}:{port}")
    print(f"  PIN:       {PIN}")
    print("=" * 58)
    print("For remote access (friend on mobile data), run this in")
    print("ANOTHER terminal, then send them the https URL + PIN:")
    print(f"  cloudflared tunnel --url http://localhost:{port}")
    print(f"  (or) ssh -R 80:localhost:{port} nokey@localhost.run")
    print("=" * 58)
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
