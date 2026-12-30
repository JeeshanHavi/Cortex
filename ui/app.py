"""Cortex desktop UI — Flet edition.

Run with:  python gui.py        (or:  python -m ui.app)

Layout: left navigation rail + content pane with six views —
Chat, Commands, Activity, Control, API Settings, Profile.

All blocking work (LLM calls, automation, vision pipelines) runs on
worker threads via ``page.run_thread``; ``ask()`` prompts are posted back
to the chat and answered by the user's next message.
"""

import asyncio
import base64
import io
import math
import random
import re
import threading
import time
import webbrowser

import flet as ft

import cortex
import paths
from brain import llm
from compute.manager import ComputeManager
from compute import settings as compute_settings
from brain.user_profile import load_profile, save_profile, on_profile_updated
from core import intents, runtime
from core.pipeline import handle_command
from tools import music_auto, audio_level
from voice.speak import set_voice_enabled, is_voice_enabled

# ---- premium dark developer palette (design tokens) -------------------
BG = "#0B0D12"          # app-background
PANEL = "#171C26"       # surface-secondary / elevated panels
SIDEBAR = "#0F1219"     # sidebar-background
ACCENT = "#8B9CFF"      # accent-primary (indigo)
ACCENT2 = "#56C8E8"     # accent-secondary (cyan)
TEXT = "#E8ECF3"        # text-primary
MUTED = "#8A94A6"       # supporting text (between secondary & muted)
ENTRY = "#11151D"       # surface-primary inputs
BTN = "#202735"         # surface-hover buttons
BORDER = "#272E3A"      # border-primary
GREEN = "#55C99A"       # status-success
RED = "#F07886"         # status-error
AMBER = "#E7B86A"       # status-warning
ON_ACCENT = "#0B0D12"   # text/icons drawn on the light accent

THEMES = {
    "noir": dict(
        BG="#0B0D12", PANEL="#171C26", SIDEBAR="#0F1219",
        ACCENT="#8B9CFF", ACCENT2="#56C8E8",
        TEXT="#E8ECF3", MUTED="#8A94A6", ENTRY="#11151D",
        BTN="#202735", BORDER="#272E3A", mode="dark"),
}

_LOGO_CACHE = {}


# ---- flower logo (ported from chrome.html) ----------------------------
# Bare flower — no tile/background. Petals are cubic-bezier paths in
# normalized coords (outer radius = 1.0), unbinding from a bundled angle
# into 6 pinwheel positions — same math as the web intro.
FLOWER_RGBA = (250, 250, 250, 255)

# path = start point, then cubic segments ((c1, c2, end), ...)
_PETAL_OUTER = [(-0.04, -0.10),
                ((-0.18, -0.46), (-0.05, -0.84), (0.24, -0.97)),
                ((0.46, -0.74), (0.48, -0.40), (0.26, -0.12)),
                ((0.16, -0.04), (0.04, -0.03), (-0.04, -0.10))]
_PETAL_INNER = [(0.03, -0.18),
                ((0.14, -0.17), (0.23, -0.22), (0.29, -0.31)),
                ((0.37, -0.47), (0.34, -0.66), (0.21, -0.78)),
                ((0.05, -0.66), (-0.02, -0.41), (0.03, -0.18))]


def _bezier(p0, c1, c2, p1, n=26):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        pts.append((mt ** 3 * p0[0] + 3 * mt * mt * t * c1[0]
                    + 3 * mt * t * t * c2[0] + t ** 3 * p1[0],
                    mt ** 3 * p0[1] + 3 * mt * mt * t * c1[1]
                    + 3 * mt * t * t * c2[1] + t ** 3 * p1[1]))
    return pts


def _path_mask(size, path):
    """Rasterize a normalized bezier path into an 'L' mask."""
    from PIL import Image, ImageDraw
    R = size * 0.46
    cx = cy = size / 2

    def px(p):
        return (cx + p[0] * R, cy + p[1] * R)

    pts = [px(path[0])]
    cur = path[0]
    for seg in path[1:]:
        c1, c2, end = seg
        pts += [px(p) for p in _bezier(cur, c1, c2, end)[1:]]
        cur = end
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m


_SPRITE_CACHE = {}


def _flower_sprite(size):
    """One crescent petal sprite (white, hollow window) at `size` px."""
    if size in _SPRITE_CACHE:
        return _SPRITE_CACHE[size]
    from PIL import Image, ImageChops
    outer = _path_mask(size, _PETAL_OUTER)
    inner = _path_mask(size, _PETAL_INNER)
    mask = ImageChops.subtract(outer, inner)   # petal = outer minus window
    arr = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    arr.paste(Image.new("RGBA", (size, size), FLOWER_RGBA), (0, 0), mask)
    _SPRITE_CACHE[size] = arr
    return arr


def _flower_frame(unbind, zoom, opacity, size):
    """Render one intro frame: petals at `unbind` progress, `zoom`, fade."""
    from PIL import Image, ImageDraw
    sp = _flower_sprite(size)
    cx = cy = size / 2
    R = size * 0.46
    flower = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    for i in range(6):
        stagger = i * 0.035
        lt = min(1.0, max(0.0, (unbind - stagger) / (1 - stagger * 0.8)))
        e = 1 - (1 - lt) ** 3                     # easeOutCubic
        ang = -0.35 + (math.radians(i * 60) + 0.35) * e
        pscale = (0.72 + 0.28 * e) * zoom
        ws = max(8, int(size * pscale))
        layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        layer.paste(sp.resize((ws, ws), Image.BILINEAR),
                    ((size - ws) // 2, (size - ws) // 2))
        # canvas rotate() is clockwise; PIL rotate() is counter-clockwise
        layer = layer.rotate(-math.degrees(ang), resample=Image.BILINEAR,
                             center=(cx, cy))
        flower = Image.alpha_composite(flower, layer)
    # central dot (radius 0.135 normalized, drawn pre-zoom like the canvas)
    dr = 0.135 * R
    ImageDraw.Draw(flower).ellipse(
        [cx - dr, cy - dr, cx + dr, cy + dr], fill=FLOWER_RGBA)
    # entrance zoom about center + opacity fade
    if zoom != 1.0:
        wz = max(8, int(size * zoom))
        big = flower.resize((wz, wz), Image.BILINEAR)
        frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        frame.paste(big, ((size - wz) // 2, (size - wz) // 2))
        flower = frame
    if opacity < 1.0:
        a = flower.getchannel("A").point(lambda v: int(v * opacity))
        flower.putalpha(a)
    return flower


def _png_b64(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _logo_png_b64(c1, c2):
    """Static logo = fully-unbound flower."""
    return _png_b64(_flower_frame(1.0, 1.0, 1.0, 384))


_LOGO_SPIN_GIF = None


def _logo_spin_gif_b64():
    """Animated logo GIF — idle holds + spin/unwind cycles, seamless.

    Idle gaps are random 1-10s (re-rolled each app launch) baked in as
    per-frame durations, so the GIF loops forever with no src swaps.
    """
    global _LOGO_SPIN_GIF
    if _LOGO_SPIN_GIF is not None:
        return _LOGO_SPIN_GIF
    from PIL import Image
    S, n = 192, 30
    # one anim cycle: 360° spin + full unwind, ends where it starts
    anim = []
    for i in range(n):
        t = i / n
        fl = _flower_frame(0.5 + 0.5 * math.cos(2 * math.pi * t),
                           1.0, 1.0, S)
        fl = fl.rotate(t * 360.0, resample=Image.BILINEAR,
                       center=(S / 2, S / 2))
        anim.append(fl.convert("RGB").convert("P", palette=Image.ADAPTIVE))
    idle = _flower_frame(1.0, 1.0, 1.0, S).convert("RGB").convert(
        "P", palette=Image.ADAPTIVE)

    frames, durations = [], []
    for _ in range(6):                       # ~6 cycles per loop
        gap = random.uniform(1, 10)          # random idle seconds
        frames.append(idle)
        durations.append(int(gap * 1000))
        frames.extend(anim)
        durations.extend([60] * n)

    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)
    _LOGO_SPIN_GIF = base64.b64encode(buf.getvalue()).decode()
    return _LOGO_SPIN_GIF


def apply_theme():
    """Apply the fixed minimal black & white palette."""
    global BG, PANEL, SIDEBAR, ACCENT, ACCENT2, TEXT, MUTED
    global ENTRY, BTN, BORDER
    t = THEMES["noir"]
    BG, PANEL, SIDEBAR = t["BG"], t["PANEL"], t["SIDEBAR"]
    TEXT, MUTED, ENTRY, BTN, BORDER = (t["TEXT"], t["MUTED"],
                                     t["ENTRY"], t["BTN"], t["BORDER"])
    ACCENT = t["ACCENT"]
    ACCENT2 = t["ACCENT2"]
    return t

NAV_ITEMS = [
    ("chat", "Chat", ft.Icons.CHAT_BUBBLE_OUTLINE),
    ("history", "History", ft.Icons.HISTORY),
    ("commands", "Commands", ft.Icons.LIST_ALT),
    ("activity", "Activity", ft.Icons.TERMINAL),
    ("console", "Console", ft.Icons.BUG_REPORT_OUTLINED),
    ("models", "Models", ft.Icons.SMART_TOY_OUTLINED),
    ("bench", "Benchmark", ft.Icons.SPEED_OUTLINED),
    ("knowledge", "Knowledge", ft.Icons.LIBRARY_BOOKS_OUTLINED),
    ("flows", "Workflows", ft.Icons.ACCOUNT_TREE_OUTLINED),
    ("memory", "Memory", ft.Icons.PSYCHOLOGY_OUTLINED),
    ("control", "Control", ft.Icons.GAMEPAD),
    ("iot", "IoT", ft.Icons.DEVICES),
    ("web", "Web", ft.Icons.WIFI),
    ("hardware", "Hardware", ft.Icons.DEVELOPER_BOARD),
    ("monitor", "Monitor", ft.Icons.MONITOR_HEART_OUTLINED),
    ("settings", "API Settings", ft.Icons.SETTINGS),
    ("profile", "Profile", ft.Icons.PERSON_OUTLINE),
]

# Sidebar grouping — every NAV_ITEMS key must appear exactly once.
NAV_GROUPS = [
    ("Workspace", ["chat", "history", "knowledge", "flows", "control"]),
    ("AI Infrastructure", ["models", "bench", "hardware", "monitor",
                           "settings"]),
    ("System", ["commands", "activity", "console", "iot", "web"]),
    ("Personal", ["memory", "profile"]),
]

_ITEM_META = {k: (label, icon) for k, label, icon in NAV_ITEMS}


class CortexApp:
    def __init__(self, page: ft.Page):
        self.page = page
        self._loop = None
        self._pending = None      # (box, event) for ask()
        self._busy = False
        self._voice = is_voice_enabled()
        self._palette = None
        self._view = "chat"
        self._status_labels = {}  # name -> ft.Text for control polling

        # Chat state
        self.messages = ft.Column(scroll=ft.ScrollMode.AUTO, expand=True,
                                  spacing=10)
        self.typing = ft.Text("", size=11, color=MUTED, italic=True,
                              animate_opacity=450)
        # Animated hexagon badge shown while Cortex is reasoning
        self._think_badge = self._logo_badge(30)
        self._think_badge.visible = False
        self._think_row = ft.Row([self._think_badge, self.typing],
                                 spacing=8)
        self.input = ft.TextField(
            hint_text="Type a command or message...",
            expand=True, dense=True,
            bgcolor=ENTRY, color=TEXT, border_color=BORDER,
            on_submit=lambda e: self._on_send(),
        )
        self.send_btn = ft.Container(
            ft.Icon(ft.Icons.SEND, color=ON_ACCENT, size=20),
            width=48, height=48, border_radius=24,
            alignment=ft.Alignment.CENTER, ink=True,
            gradient=ft.LinearGradient(
                begin=ft.Alignment.CENTER_LEFT,
                end=ft.Alignment.CENTER_RIGHT,
                colors=[ACCENT, ACCENT2]),
            on_click=lambda e: self._on_send())
        self.stop_btn = ft.IconButton(
            icon=ft.Icons.CANCEL, icon_size=22, icon_color="#f87171",
            tooltip="Stop current task",
            on_click=lambda e: self._on_stop(), visible=False)
        self.cam_btn = ft.IconButton(
            icon=ft.Icons.VIDEOCAM, icon_size=20, icon_color=ACCENT,
            tooltip="Live camera vision",
            on_click=lambda e: self._toggle_vision())
        self._vision_open = False
        self._vision_panel = None
        self._vision_stop = None
        self._task = None          # asyncio TaskFuture of the running job
        self.mic_btn = ft.TextButton("Mic", on_click=lambda e: self._on_mic())
        self.voice_btn = ft.TextButton(
            f"Voice: {'On' if self._voice else 'Off'}",
            on_click=lambda e: self._on_voice_toggle())

        # Activity state
        self.activity = ft.Column(scroll=ft.ScrollMode.AUTO, expand=True,
                                  spacing=2)

        # API settings state
        self._s_mode = ft.Dropdown(
            label="Mode", width=280, color=TEXT,
            options=[ft.dropdown.Option(m, m.replace("_", " ").title())
                     for m in llm.MODES],
            value="api_first", bgcolor=ENTRY, border_color=BORDER)
        self._s_provider = ft.Dropdown(
            label="Provider", width=280, color=TEXT,
            options=[ft.dropdown.Option(k, p["label"])
                     for k, p in llm.PROVIDERS.items()],
            bgcolor=ENTRY, border_color=BORDER)
        self._s_key = ft.TextField(label="API key", password=True, width=380,
                                   color=TEXT, bgcolor=ENTRY, border_color=BORDER)
        self._s_url = ft.TextField(label="Base URL", width=380, color=TEXT,
                                   bgcolor=ENTRY, border_color=BORDER)
        self._s_model = ft.TextField(label="Model", width=380, color=TEXT,
                                     bgcolor=ENTRY, border_color=BORDER)
        self._s_temp = ft.TextField(label="Temperature", width=120, color=TEXT,
                                    bgcolor=ENTRY, border_color=BORDER)
        self._s_status = ft.Text("", size=12, color=MUTED)

        # Privacy controls (stored separately from API credentials)
        from brain import privacy as _privacy
        _priv = _privacy.load()
        self._s_offline = ft.Checkbox(
            label="Offline mode — block all cloud API requests",
            value=_priv.get("offline_mode", False))
        self._s_memory = ft.Checkbox(
            label="Memory — inject saved facts into prompts",
            value=_priv.get("memory_enabled", True))
        self._s_chatlog = ft.Checkbox(
            label="Keep chat log — persist conversation history",
            value=_priv.get("keep_chat_log", True))
        self._s_cloudfb = ft.Checkbox(
            label="Allow cloud fallback if local inference fails",
            value=_priv.get("cloud_fallback", False))

        # Hardware acceleration state
        self._compute = ComputeManager()
        self._h_mode = ft.Dropdown(
            label="Compute mode", width=240, color=TEXT,
            options=[ft.dropdown.Option("auto", "Auto"),
                     ft.dropdown.Option("manual", "Manual"),
                     ft.dropdown.Option("cpu_only", "CPU only")],
            bgcolor=ENTRY, border_color=BORDER)
        self._h_backend = ft.Dropdown(
            label="Backend", width=300, color=TEXT,
            options=[], bgcolor=ENTRY, border_color=BORDER)
        self._h_device = ft.Dropdown(
            label="Device", width=340, color=TEXT,
            options=[], bgcolor=ENTRY, border_color=BORDER)
        self._h_runtime = ft.Dropdown(
            label="Inference runtime", width=200, color=TEXT,
            options=[ft.dropdown.Option("auto", "Auto"),
                     ft.dropdown.Option("ollama", "Ollama"),
                     ft.dropdown.Option("lmstudio", "LM Studio")],
            bgcolor=ENTRY, border_color=BORDER)
        self._h_threads = ft.TextField(label="CPU threads (0 = default)",
                                       width=180, color=TEXT,
                                       bgcolor=ENTRY, border_color=BORDER)
        self._h_fallback = ft.Checkbox(label="Fall back to CPU",
                                       value=True)
        self._h_status = ft.Text("", size=12, color=MUTED)
        self._h_diag = ft.Text("", size=11, color=MUTED, selectable=True)
        self._h_devinfo = ft.Column(spacing=4)
        self._h_reset_armed = False
        self._h_reset_btn = ft.TextButton(
            "Reset to Defaults",
            on_click=lambda e: self._reset_hardware(),
            style=ft.ButtonStyle(color="#f87171"))

        # Profile state
        self._p = load_profile()
        self._p_fields = {
            k: ft.TextField(label=k.capitalize(), value=str(self._p.get(k, "")),
                            width=260, color=TEXT, bgcolor=ENTRY,
                            border_color=BORDER)
            for k in ("name", "email", "phone", "occupation", "city")
        }
        self._p_about = ft.TextField(label="About / notes", multiline=True,
                                     min_lines=3, width=560, color=TEXT,
                                     bgcolor=ENTRY, border_color=BORDER,
                                     value=self._p.get("about", ""))
        self._p_status = ft.Text("", size=12, color=MUTED)

        # Music playback preferences
        self._m_folder = ft.TextField(
            label="Music folder", width=380, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER,
            hint_text="e.g. D:\\Music — searched before streaming")
        self._m_platform = ft.Dropdown(
            label="Music platform", width=240, color=TEXT,
            options=[ft.dropdown.Option(k, v[0])
                     for k, v in music_auto.PLATFORMS.items()],
            bgcolor=ENTRY, border_color=BORDER,
            on_select=lambda e: self._music_platform_changed())
        self._m_source = ft.Dropdown(
            label="Playback source", width=240, color=TEXT,
            options=[
                ft.dropdown.Option("local_first", "Local folder first"),
                ft.dropdown.Option("internet_first", "Internet first"),
                ft.dropdown.Option("local_only", "Local folder only"),
                ft.dropdown.Option("internet_only", "Internet only"),
            ],
            bgcolor=ENTRY, border_color=BORDER)
        self._browse_btn = ft.TextButton(
            "Browse...", on_click=lambda e: self._browse_music_folder(),
            style=ft.ButtonStyle(color=ACCENT))
        # Shows whether the chosen platform's desktop app is ready
        self._m_app_status = ft.Text("", size=11, color=MUTED)

        # Contacts — name/phone/email, used by email & call commands
        self._contacts = []
        self._c_name = ft.TextField(label="Name", width=170, color=TEXT,
                                    bgcolor=ENTRY, border_color=BORDER)
        self._c_phone = ft.TextField(label="Phone", width=140, color=TEXT,
                                     bgcolor=ENTRY, border_color=BORDER)
        self._c_email = ft.TextField(label="Email", width=200, color=TEXT,
                                     bgcolor=ENTRY, border_color=BORDER)
        self._contacts_list = ft.Column(spacing=4)
        self._contacts_status = ft.Text("", size=11, color=MUTED)

        self._build_shell()

    # ------------------------------------------------------------------
    # Shell / navigation
    # ------------------------------------------------------------------

    def _build_shell(self):
        page = self.page
        page.title = "Cortex"
        apply_theme()
        page.theme_mode = ft.ThemeMode.DARK
        page.window.width = 1240
        page.window.height = 780
        page.window.min_width = 1024
        page.window.min_height = 660
        page.padding = 0
        page.bgcolor = BG

        # Sidebar
        nav = ft.Column(spacing=4, width=230, scroll=ft.ScrollMode.AUTO)
        self._nav_title = ft.Text("C O R T E X", size=20,
                                  weight=ft.FontWeight.BOLD, color=TEXT)
        self._nav_sub = ft.Text("personal AI assistant", size=11,
                                color=MUTED)
        self._nav_badge = self._logo_badge(40)
        nav.controls.append(ft.Container(
            ft.Row([self._nav_badge,
                ft.Column([self._nav_title, self._nav_sub], spacing=0)],
                spacing=10),
            padding=ft.Padding.symmetric(horizontal=8, vertical=6)))
        nav.controls.append(ft.Divider(color=BORDER, height=20))
        self._nav_buttons = {}
        self._nav_indicators = {}
        self._nav_group_headers = []
        _first_group = True
        for group_name, keys in NAV_GROUPS:
            header = ft.Text(group_name.upper(), size=9, color=MUTED,
                             weight=ft.FontWeight.BOLD,
                             font_family="Consolas")
            self._nav_group_headers.append(header)
            nav.controls.append(ft.Container(header, padding=ft.Padding.only(
                left=8, top=10 if _first_group else 4, bottom=2)))
            _first_group = False
            for key in keys:
                label, icon = _ITEM_META[key]
                ind = ft.Container(width=3, height=15, border_radius=2,
                                   bgcolor=ACCENT, opacity=0,
                                   animate_opacity=200)
                lbl = ft.Text(label, size=13, color=TEXT)
                btn = ft.TextButton(
                    content=ft.Row([ind, ft.Icon(icon, size=18, color=TEXT),
                                    lbl], spacing=10),
                    tooltip=label,
                    style=ft.ButtonStyle(padding=10, bgcolor=BTN),
                    on_click=lambda e, k=key: self._nav(k),
                )
                nav.controls.append(btn)
                self._nav_buttons[key] = btn
                self._nav_indicators[key] = ind
        nav.controls.append(ft.Divider(color=BORDER, height=20))

        # Appearance customization lives in the Profile tab

        self.status_text = ft.Text("Ready", size=11, color=MUTED)
        nav.controls.append(self.status_text)

        # Mini player — hidden until the background music player is active
        # NCS-style visualizer: a ring of radial bars whose heights follow a
        # pseudo-spectrum derived from the playback position — it freezes
        # when paused and dances to the wall clock for external playback.
        # _animate_player() repositions/resizes the bars every tick.
        self._viz_bars = [
            ft.Container(width=3, height=4, border_radius=1.5,
                         bgcolor=ACCENT, opacity=0.85)
            for _ in range(28)]
        # Precomputed ring geometry — the animation loop just looks these up
        # instead of running trig per bar per frame.
        _n = len(self._viz_bars)
        self._viz_cos, self._viz_sin, self._viz_rot = [], [], []
        self._viz_p1, self._viz_p2 = [], []
        for i in range(_n):
            ang = i * (2 * math.pi / _n) - math.pi / 2
            self._viz_cos.append(20 * math.cos(ang))
            self._viz_sin.append(20 * math.sin(ang))
            self._viz_rot.append(ang + math.pi / 2)
            self._viz_p1.append(i * 0.8)
            self._viz_p2.append(i * 1.9)
        self._player_viz = ft.Container(
            width=56, height=56,
            content=ft.Stack(self._viz_bars, width=56, height=56))
        self._player_title = ft.Text("", size=11, color=TEXT, max_lines=1,
                                     overflow=ft.TextOverflow.ELLIPSIS,
                                     opacity=1.0)
        self._player_state = ft.Text("", size=10, color=MUTED)
        # One UI-style progress pill: rounded track + accent fill that
        # glides smoothly because _animate_player() updates it at ~10 fps.
        self._track_w = 150.0
        self._progress_fill = ft.Container(
            height=6, border_radius=3, bgcolor=ACCENT, width=0,
            animate_size=120)
        self._progress_track = ft.Container(
            expand=True, height=6, border_radius=3, bgcolor=ENTRY,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            alignment=ft.Alignment.CENTER_LEFT,
            on_size_change=lambda e: setattr(self, "_track_w", e.width or 150),
            on_tap_down=self._on_progress_seek,
            content=self._progress_fill)
        self._player_time = ft.Text("", size=9, color=MUTED)
        # Transport row — compact uniform buttons so all six fit the
        # narrow sidebar without clipping.
        def _ib(icon, click, size=18, color=TEXT):
            return ft.IconButton(
                icon=icon, icon_size=size, icon_color=color, on_click=click,
                size_constraints=ft.BoxConstraints(max_width=30,
                                                   max_height=30),
                style=ft.ButtonStyle(padding=ft.Padding.all(2)))
        self._player_toggle = _ib(ft.Icons.PAUSE,
                                  lambda e: self._player_toggle_click(),
                                  color=ACCENT)
        # Up-next list — tile rows styled like the Commands tab, scrollable,
        # and expanded to use all the sidebar space below the player.
        self._upnext_header = ft.Text("Up next", size=9, color=MUTED,
                                      weight=ft.FontWeight.BOLD)
        self._upnext_box = ft.Column(spacing=4, scroll=ft.ScrollMode.AUTO,
                                     expand=True)
        self.player_box = ft.Container(
            ft.Column([
                ft.Row([self._player_viz,
                        ft.Column([self._player_title, self._player_state],
                                  spacing=0, expand=True)], spacing=10),
                ft.Row([self._progress_track, self._player_time],
                       spacing=8),
                ft.Row([
                    _ib(ft.Icons.SKIP_PREVIOUS, lambda e: self._player_prev()),
                    _ib(ft.Icons.REPLAY_10, lambda e: self._player_seek(-10)),
                    self._player_toggle,
                    _ib(ft.Icons.FORWARD_10, lambda e: self._player_seek(10)),
                    _ib(ft.Icons.SKIP_NEXT, lambda e: self._player_next()),
                    _ib(ft.Icons.STOP, lambda e: self._player_stop_click(),
                        color=MUTED),
                ], alignment=ft.MainAxisAlignment.CENTER, spacing=2,
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
                ft.Divider(color=BORDER, height=10),
                self._upnext_header,
                self._upnext_box,
            ], spacing=6, expand=True),
            visible=False, border_radius=10, border=ft.Border.all(1, BORDER),
            bgcolor=PANEL, padding=10, expand=True)
        nav.controls.append(self.player_box)

        self.body = ft.Container(expand=True, bgcolor=BG, padding=24,
                                 animate_offset=180, animate_opacity=180)
        self._sidebar_box = ft.Container(nav, width=230, bgcolor=SIDEBAR,
                                         padding=16)

        # Top toolbar — page title left; model/provider/compute + palette
        # right. Height stays slim (~48px) per the design spec.
        self._tb_title = ft.Text("Chat", size=14, weight=ft.FontWeight.BOLD,
                                 color=TEXT)
        self._tb_sub = ft.Text("", size=10, color=MUTED)
        self._tb_compute = ft.Text("", size=10, color=MUTED)
        self._tb_inspector_btn = ft.IconButton(
            icon=ft.Icons.VIEW_SIDEBAR, icon_size=18,
            icon_color=MUTED, tooltip="Toggle inspector",
            on_click=lambda e: self._inspector_toggle())
        self._tb_model = ft.Dropdown(
            width=170, dense=True, text_size=11, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            options=[ft.dropdown.Option("", "(default)")],
            tooltip="Active model — changes apply to the next request",
            on_select=lambda e: self._tb_model_changed())
        self._inspector_open = False
        self._inspector_box = ft.Container(width=0, visible=False)
        self._toolbar = ft.Container(
            ft.Row([
                ft.Column([self._tb_title, self._tb_sub], spacing=0),
                ft.Container(expand=True),
                self._tb_model,
                self._tb_compute,
                ft.Container(width=1, height=18, bgcolor=BORDER),
                self._tb_inspector_btn,
                ft.TextButton("Ctrl+K",
                              on_click=lambda e: self._toggle_palette(),
                              style=ft.ButtonStyle(
                                  color=MUTED, padding=4)),
            ], spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            height=48, padding=ft.Padding.symmetric(horizontal=16),
            bgcolor=PANEL,
            border=ft.Border(bottom=ft.BorderSide(1, BORDER)))
        page.add(ft.Row([
            self._sidebar_box,
            ft.Column([ft.Row([self.body, self._inspector_box],
                              expand=True, spacing=0)],
                      expand=True, spacing=0),
        ], expand=True, spacing=0))
        self._refresh_look()
        self._refresh_tb_model()

    def _refresh_tb_model(self):
        """Populate the toolbar model dropdown from real sources."""
        try:
            from brain import model_manager
            names = sorted({m["name"] for m in model_manager.local_models()}
                           | {m["name"] for m in model_manager.cloud_models()})
            cur = ""
            try:
                cur = llm.load_settings().get("model", "")
            except Exception:
                pass
            self._tb_model.options = [
                ft.dropdown.Option("", "(default)")] + [
                ft.dropdown.Option(n, n[:26]) for n in names]
            self._tb_model.value = cur if cur in names else ""
        except Exception:
            pass
        try:
            self._tb_model.update()
        except Exception:
            pass

    def _tb_model_changed(self):
        """Toolbar model picker → persist via llm settings."""
        try:
            s = llm.load_settings()
            model = self._tb_model.value or ""
            # empty = provider default: clear the override
            s["model"] = model
            llm.save_settings(s)
            self.log_activity(f"Model set via toolbar: {model or 'default'}")
            self._toast(f"Model: {model or 'provider default'}")
        except Exception as e:
            self._toast(f"Model change failed: {e}", error=True)

    # ------------------------------------------------------------------
    # Right inspector — contextual details, available on demand
    # ------------------------------------------------------------------

    def _inspector_toggle(self):
        self._inspector_open = not self._inspector_open
        self._tb_inspector_btn.icon = (
            ft.Icons.VIEW_COLUMN if self._inspector_open
            else ft.Icons.VIEW_SIDEBAR)
        if self._inspector_open:
            self._inspector_box.width = 300
            self._inspector_box.visible = True
            self._inspector_box.content = self._build_inspector()
        else:
            self._inspector_box.width = 0
            self._inspector_box.visible = False
            self._inspector_box.content = None
        try:
            self.page.update()
        except Exception:
            pass

    def _build_inspector(self):
        """Contextual details for the current view — real state only."""
        rows = []
        view = self._view
        try:
            if view == "chat":
                rows += self._insp_inference()
                rows.append(ft.Text("Tip: Ctrl+K opens the command palette.",
                                    size=10, color=MUTED))
            elif view == "models":
                rows += self._insp_model()
            elif view == "hardware":
                rows += self._insp_compute()
            elif view == "knowledge":
                from knowledge import index as kb
                docs = kb.list_documents()
                rows.append(self._insp_row("Documents", str(len(docs))))
                rows.append(self._insp_row("Chunks indexed",
                                           str(sum(d.get("chunks", 0)
                                                   for d in docs))))
            elif view == "memory":
                from brain import memory, privacy
                rows.append(self._insp_row(
                    "Entries", str(len(memory.list_entries()))))
                rows.append(self._insp_row(
                    "Memory enabled",
                    "yes" if privacy.load().get("memory_enabled") else "no"))
            elif view == "monitor":
                rows.append(ft.Text(
                    "Live metrics update every 2s while this tab is open. "
                    "Unavailable values mean the OS/driver doesn't expose "
                    "them — they are never estimated.",
                    size=11, color=MUTED))
            elif view == "settings":
                s = llm.load_settings()
                rows.append(self._insp_row("Mode", s["mode"]))
                rows.append(self._insp_row("Provider",
                                           llm.PROVIDERS[s["provider"]]["label"]))
                rows.append(self._insp_row("Model", llm.describe(s)))
            else:
                rows.append(ft.Text(
                    "No contextual details for this page.",
                    size=11, color=MUTED))
        except Exception as e:
            rows.append(ft.Text(f"Inspector error: {e}", size=11,
                                color=RED))
        return ft.Container(
            ft.Column([
                ft.Text("Inspector", size=13, weight=ft.FontWeight.BOLD,
                        color=ACCENT),
                ft.Divider(color=BORDER, height=10),
                ft.Column(rows, spacing=8,
                          horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
            ], spacing=8,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
            width=284, padding=14, bgcolor=PANEL,
            border=ft.Border(left=ft.BorderSide(1, BORDER)))

    def _insp_row(self, label, value):
        return ft.Row([
            ft.Text(label, size=11, color=MUTED, width=110),
            ft.Text(str(value), size=11, color=TEXT, expand=True,
                    selectable=True),
        ], spacing=8)

    def _insp_inference(self):
        rows = [self._insp_row("Provider", llm.describe())]
        s = compute_settings.load()
        rows.append(self._insp_row("Compute", compute_settings.describe(s)))
        try:
            adapter, st, notes = self._compute.resolve_backend(
                compute_settings.to_selection(s))
            rows.append(self._insp_row(
                "Backend", st.label if st else "unknown"))
            if st and st.devices:
                d = st.devices[0]
                rows.append(self._insp_row(
                    "Device", f"{d.name} ({d.memory_label})"))
        except Exception:
            pass
        return rows

    def _insp_model(self):
        from brain import model_manager
        rows = [self._insp_row("Active model", model_manager.active_model())]
        try:
            s = llm.load_settings()
            rows.append(self._insp_row(
                "Provider", llm.PROVIDERS[s["provider"]]["label"]))
        except Exception:
            pass
        local = model_manager.local_models()
        rows.append(self._insp_row("Local models", str(len(local))))
        return rows

    def _insp_compute(self):
        s = compute_settings.load()
        rows = [self._insp_row("Mode", s["mode"]),
                self._insp_row("Backend", s["backend"]),
                self._insp_row("Device", s["device_id"] or "auto"),
                self._insp_row("CPU threads", str(s["cpu_threads"] or "default")),
                self._insp_row("CPU fallback",
                               "on" if s["fallback_to_cpu"] else "off")]
        return rows

    def _nav(self, view, animate=False):
        self._view = view
        for key, btn in self._nav_buttons.items():
            btn.style = ft.ButtonStyle(
                padding=10,
                bgcolor=PANEL if key == view else BTN,
                color=ACCENT if key == view else TEXT)
        builders = {
            "chat": self._view_chat,
            "history": self._view_history,
            "commands": self._view_commands,
            "activity": self._view_activity,
            "console": self._view_console,
            "models": self._view_models,
            "bench": self._view_bench,
            "knowledge": self._view_knowledge,
            "flows": self._view_flows,
            "memory": self._view_memory,
            "control": self._view_control,
            "iot": self._view_iot,
            "web": self._view_web,
            "hardware": self._view_hardware,
            "monitor": self._view_monitor,
            "settings": self._view_settings,
            "profile": self._view_profile,
        }
        for key, ind in self._nav_indicators.items():
            ind.opacity = 1.0 if key == view else 0.0
            ind.bgcolor = ACCENT
        self.body.content = builders[view]()
        # toolbar reflects the active page + inference backend
        try:
            label = next((l for k, l, _ in NAV_ITEMS if k == view), view)
            self._tb_title.value = label
            self._tb_sub.value = llm.describe()
            self._tb_compute.value = compute_settings.describe(
                compute_settings.load())
        except Exception:
            pass
        # keep the inspector content fresh while it's open
        if self._inspector_open:
            try:
                self._inspector_box.content = self._build_inspector()
            except Exception:
                pass
        # subtle slide+fade transition between views
        self.body.offset = ft.Offset(0.04, 0)
        self.body.opacity = 0.0
        self.page.update()

        async def _reveal():
            await asyncio.sleep(0.03)
            self.body.offset = ft.Offset(0, 0)
            self.body.opacity = 1.0
            try:
                self.body.update()
            except Exception:
                pass
        self.page.run_task(_reveal)

    def _logo_badge(self, px, spin=False):
        """Cortex logo badge — static PNG, or the animated GIF if spin."""
        c1, c2 = self._grad_pair()
        if spin:
            src = "data:image/gif;base64," + _logo_spin_gif_b64()
        else:
            src = ("data:image/png;base64," + _logo_png_b64(c1, c2))
        img = ft.Image(src=src, width=px, height=px)
        badge = ft.Container(img, width=px, height=px)
        badge._logo_img = img   # lets _refresh_look re-tint on theme change
        badge._spin = spin
        return badge

    def _grad_pair(self):
        """Active gradient colors — the fixed white→gray accent pair."""
        return ACCENT, ACCENT2

    def _refresh_look(self):
        """Re-apply the palette to persistent widgets and rebuild the view."""
        page = self.page
        page.bgcolor = BG
        page.theme_mode = ft.ThemeMode.DARK
        try:
            self._sidebar_box.bgcolor = SIDEBAR
            self.body.bgcolor = BG
            self._nav_title.color = TEXT
            self._nav_sub.color = MUTED
            self.status_text.color = MUTED
            self.send_btn.gradient = ft.LinearGradient(
                begin=ft.Alignment.CENTER_LEFT,
                end=ft.Alignment.CENTER_RIGHT,
                colors=list(self._grad_pair()))
            for b in self._viz_bars:
                b.bgcolor = ACCENT
            c1, c2 = self._grad_pair()
            for badge in (getattr(self, "_think_badge", None),
                          getattr(self, "_header_badge", None),
                          getattr(self, "_nav_badge", None)):
                if getattr(badge, "_spin", False):
                    continue        # animated GIF — don't flatten it
                img = getattr(badge, "_logo_img", None)
                if img is not None:
                    img.src = ("data:image/png;base64," +
                               _logo_png_b64(c1, c2))
            self._progress_fill.bgcolor = ACCENT
            self._player_toggle.icon_color = ACCENT
            self.cam_btn.icon_color = ACCENT
            self.typing.color = MUTED
            self.input.bgcolor = ENTRY
            self.input.color = TEXT
            self.input.border_color = BORDER
        except Exception:
            pass
        if self._view != "profile":
            self._nav(self._view)
        try:
            page.update()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Chat view
    # ------------------------------------------------------------------

    def _view_chat(self):
        self._header_badge = self._logo_badge(46, spin=True)
        return ft.Column([
            ft.Row([self._header_badge,
                ft.Text("Cortex", size=22, weight=ft.FontWeight.BOLD,
                        color=TEXT)], spacing=10),
            ft.Text("Ask anything — commands, questions, or automation.",
                    size=12, color=MUTED),
            ft.Divider(color=BORDER, height=16),
            ft.Container(self.messages, expand=True, border_radius=12,
                         bgcolor=PANEL, padding=14),
            self._think_row,
            ft.Container(
                ft.Row([self.input, self.cam_btn, self.mic_btn,
                        self.voice_btn, self.stop_btn, self.send_btn],
                       spacing=8),
                border_radius=12, border=ft.Border.all(1, BORDER),
                bgcolor=PANEL, padding=8),
        ], expand=True, spacing=10,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _bubble(self, text, who, _md_out=None):
        if who == "user":
            return ft.Container(
                ft.Text(text, color=TEXT, size=13, selectable=True),
                bgcolor="#16324a", border_radius=12, padding=12,
                alignment=ft.Alignment.CENTER_RIGHT)
        if who == "sys":
            return ft.Text(text, size=11, color=MUTED, italic=True)
        # Replies may embed "[img]<url>" markers (Wikipedia, image
        # search, article pages) — render them as clickable thumbnails.
        img_urls = re.findall(r"\[img\](\S+)", text)
        if img_urls:
            text = re.sub(r"\n?\[img\]\S+", "", text).strip()
        # "[link]label|url" markers -> clickable source links.
        link_marks = re.findall(r"\[link\]([^|\n]+)\|(\S+)", text)
        if link_marks:
            text = re.sub(r"\n?\[link\][^|\n]+\|\S+", "", text).strip()

        def _thumb(url, w, h):
            def _open(_e, u=url):
                self._open_image_viewer(u)
            return ft.GestureDetector(
                content=ft.Container(
                    ft.Image(src=url, width=w, height=h,
                             fit=ft.BoxFit.COVER, border_radius=8),
                    border_radius=8,
                    clip_behavior=ft.ClipBehavior.ANTI_ALIAS),
                on_tap=_open)

        controls = []
        if img_urls:
            if len(img_urls) == 1:
                controls.append(_thumb(img_urls[0], 170, 110))
            else:
                # horizontal scrollable row of thumbnails
                controls.append(ft.Row(
                    [_thumb(u, 110, 78) for u in img_urls[:8]],
                    spacing=6, scroll=ft.ScrollMode.AUTO))
        if link_marks:
            def _link(label, url):
                def _open(_e, u=url):
                    try:
                        webbrowser.open(u)
                    except Exception:
                        pass
                return ft.GestureDetector(
                    content=ft.Text(label.strip()[:60], size=11,
                                    color=ACCENT, italic=True,
                                    selectable=False),
                    on_tap=_open)
            controls.append(ft.Row(
                [_link(l, u) for l, u in link_marks[:4]],
                spacing=10, scroll=ft.ScrollMode.AUTO))
        def _copy(_e, t=text):
            try:
                import win32clipboard
                win32clipboard.OpenClipboard()
                try:
                    win32clipboard.EmptyClipboard()
                    win32clipboard.SetClipboardData(
                        win32clipboard.CF_UNICODETEXT, t)
                finally:
                    win32clipboard.CloseClipboard()
                self._toast("Reply copied to clipboard")
            except Exception:
                self._toast("Copy failed", error=True)

        _mdc = self._md(text)
        if _md_out is not None:
            _md_out.append(_mdc)
        controls += [
            _mdc,
            ft.Row([
                ft.IconButton(icon=ft.Icons.COPY_OUTLINED, icon_size=14,
                              tooltip="Copy reply",
                              on_click=_copy,
                              style=ft.ButtonStyle(
                                  color=MUTED,
                                  padding=ft.Padding.all(2))),
                ft.Text("", size=4),
            ], spacing=0),
        ]
        body = ft.Column(controls, spacing=0, tight=True)
        return ft.Container(body, bgcolor=BTN, border_radius=12, padding=12)

    def _md(self, text):
        """Render assistant text as Markdown; fall back to plain Text."""
        try:
            return ft.Markdown(
                text or "", selectable=True,
                extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
                code_theme="github-dark",
                md_style_sheet=ft.MarkdownStyleSheet(
                    p_text_style=ft.TextStyle(size=13, color=TEXT),
                    code_text_style=ft.TextStyle(
                        font_family="Consolas", size=12, color=TEXT),
                    table_body_text_style=ft.TextStyle(size=12, color=TEXT)))
        except Exception:
            return ft.Text(text, color=TEXT, size=13, selectable=True)

    def _open_image_viewer(self, url):
        """Show a tapped chat image full-size inside the app (tap to close)."""
        try:
            w = self.page.width or 900
            h = self.page.height or 700
            viewer = ft.GestureDetector(
                content=ft.Container(
                    ft.Image(src=url, width=w * 0.9, height=h * 0.85,
                             fit=ft.BoxFit.CONTAIN),
                    bgcolor="#e6101217", alignment=ft.Alignment.CENTER),
                on_tap=lambda _e: self._close_image_viewer(viewer))
            self.page.overlay.append(viewer)
            self.page.update()
        except Exception:
            try:
                webbrowser.open(url)
            except Exception:
                pass

    def _close_image_viewer(self, viewer):
        try:
            self.page.overlay.remove(viewer)
            self.page.update()
        except Exception:
            pass

    # ---------- live camera vision ----------
    def _toggle_vision(self):
        if self._vision_open:
            self._close_vision()
        else:
            self._open_vision()

    def _open_vision(self):
        try:
            w = self.page.width or 900
            h = self.page.height or 700
            pw, ph = min(880, w * 0.82), min(620, h * 0.78)
            img = ft.Image(width=pw, height=ph - 90,
                           fit=ft.BoxFit.CONTAIN, src="")
            cap = ft.Text("Starting camera…", size=12, color=MUTED,
                          text_align=ft.TextAlign.CENTER)
            panel = ft.Container(
                ft.Column([
                    ft.Text("Live Vision", size=15, weight=ft.FontWeight.BOLD,
                            color=TEXT),
                    img, cap,
                    ft.Row([ft.TextButton("Close",
                                          on_click=lambda e: self._close_vision())],
                           alignment=ft.MainAxisAlignment.CENTER),
                ], spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                bgcolor=PANEL, border_radius=14, padding=16,
                border=ft.Border.all(1, BORDER),
                width=pw + 32, height=ph)
            wrap = ft.Container(
                panel, width=w, height=h,
                bgcolor="rgba(0,0,0,0.55)",
                alignment=ft.Alignment.CENTER)
            self._vision_img = img
            self._vision_cap = cap
            self._vision_panel = wrap
            self.page.overlay.append(wrap)
            self.page.update()
            self._vision_open = True
            self._vision_stop = threading.Event()
            threading.Thread(target=self._vision_loop, daemon=True).start()
        except Exception as e:
            self._say(f"Could not open camera: {e}", "sys")

    async def _vision_update(self, b64, caption):
        try:
            self._vision_img.src = "data:image/jpeg;base64," + b64
            if caption is not None:
                self._vision_cap.value = caption
            self._vision_img.update()
            self._vision_cap.update()
        except Exception:
            pass

    def _vision_loop(self):
        import base64
        import cv2
        from tools import vision_id
        cap = None
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(0)
        except Exception:
            cap = None
        if cap is None or not cap.isOpened():
            if self._loop:
                asyncio.run_coroutine_threadsafe(
                    self._vision_update("", "Camera not available"),
                    self._loop)
            return
        last_det = 0.0
        try:
            while not self._vision_stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.15)
                    continue
                ok2, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ok2:
                    continue
                jpg = buf.tobytes()
                caption = None
                now = time.time()
                if now - last_det > 2.5:
                    last_det = now
                    try:
                        dets = vision_id._yolo_detect(jpg)
                        if dets is None:
                            caption = "Vision unavailable"
                        elif dets:
                            caption = " • ".join(
                                f"{lbl} {int(c * 100)}%"
                                for lbl, c in dets[:5])
                        else:
                            caption = "no clear objects"
                    except Exception:
                        caption = "Vision unavailable"
                b64 = base64.b64encode(jpg).decode()
                if self._loop:
                    asyncio.run_coroutine_threadsafe(
                        self._vision_update(b64, caption), self._loop)
                time.sleep(0.12)   # ~8 fps preview
        finally:
            try:
                cap.release()
            except Exception:
                pass

    def _close_vision(self, *_):
        self._vision_open = False
        if self._vision_stop is not None:
            self._vision_stop.set()
        if self._vision_panel is not None:
            try:
                self.page.overlay.remove(self._vision_panel)
                self.page.update()
            except Exception:
                pass
            self._vision_panel = None

    async def _scroll_bottom(self):
        try:
            await self.messages.scroll_to(offset=-1, duration=200)
        except Exception:
            pass  # control not laid out yet — next update will catch up

    def _say(self, text, who="bot"):
        self.messages.controls.append(self._bubble(text, who))
        try:
            self.messages.update()
            self.page.run_task(self._scroll_bottom)
        except Exception:
            pass  # not mounted yet — the next page.update() will catch it

    def _on_send(self):
        text = (self.input.value or "").strip()
        if not text:
            return
        self.input.value = ""
        try:
            self.page.run_task(self.input.focus)
        except Exception:
            pass

        # Pending ask()? This message is the answer.
        if self._pending:
            box, ev = self._pending
            box["answer"] = text
            ev.set()
            self._pending = None
            self._say(text, "user")
            return

        if self._busy:
            self._say("Cortex is still working on the previous request.", "sys")
            return

        self._say(text, "user")
        self._busy = True
        self.status_text.value = "Thinking..."
        self.typing.value = "Cortex is thinking."
        self.typing.opacity = 0.35
        self._think_badge.visible = True
        self._think_badge.opacity = 1.0
        self.stop_btn.visible = True
        self.page.update()

        async def work():
            import queue as _queue
            q = _queue.Queue()
            holder = []
            try:
                bub = self._bubble("", "bot", _md_out=holder)
                self.messages.controls.append(bub)
                self.messages.update()
            except Exception:
                holder = []
            md = holder[0] if holder else None
            self._stream_done = asyncio.Event()
            self._stream_buf = []

            def on_chunk(c):
                try:
                    q.put_nowait(c)
                except Exception:
                    pass

            async def drainer():
                # Drain ALL queued chunks, then join ONCE per cycle —
                # joining per chunk was O(n²) copying on long replies.
                while True:
                    got = False
                    while True:
                        try:
                            c = q.get_nowait()
                        except _queue.Empty:
                            break
                        self._stream_buf.append(c)
                        got = True
                    if got and md is not None:
                        try:
                            md.value = "".join(self._stream_buf)
                            self.page.update()
                        except Exception:
                            pass
                    if self._stream_done.is_set() and q.empty():
                        break
                    await asyncio.sleep(0.04)
                if md is not None and self._stream_buf:
                    try:
                        md.value = "".join(self._stream_buf)
                        self.page.update()
                    except Exception:
                        pass

            disp = asyncio.to_thread(
                self._dispatch, text, on_chunk=on_chunk)
            drain_t = asyncio.create_task(drainer())
            try:
                reply = await disp
            except asyncio.CancelledError:
                self._stream_done.set()
                try:
                    await drain_t
                except Exception:
                    pass
                raise
            except Exception as e:
                reply = f"Something went wrong: {e}"
            self._stream_done.set()
            try:
                await drain_t
            except Exception:
                pass
            await self._finish(reply, streamed_md=md)
        self._task = self.page.run_task(work)

    def _dispatch(self, text, on_chunk=None):
        self.log_activity(f"> {text}")
        reply = handle_command(text, ask=self.ask, on_chunk=on_chunk)
        self.log_activity(f"< {str(reply)[:300]}")
        return reply

    async def _finish(self, reply, streamed_md=None):
        self._busy = False
        self._task = None
        self.stop_btn.visible = False
        self.typing.value = ""
        self.typing.opacity = 1.0
        self._think_badge.visible = False
        self.status_text.value = "Ready"
        quitting = reply == cortex.EXIT
        if quitting:
            self._say("Goodbye! I'll be here if you need me.", "bot")
        elif reply:
            has_marks = "[img]" in str(reply) or "[link]" in str(reply)
            if streamed_md is not None and not has_marks:
                # Streamed bubble already in the list — set final text.
                try:
                    streamed_md.value = str(reply)
                except Exception:
                    self._say(str(reply), "bot")
            elif streamed_md is not None and has_marks:
                # Reply contains [img]/[link] markers — the Markdown
                # control can't render them; rebuild as a full bubble
                # so images/links get their real controls.
                try:
                    if self.messages.controls:
                        self.messages.controls.pop()
                except Exception:
                    pass
                self._say(str(reply), "bot")
            else:
                self._say(str(reply), "bot")
        elif streamed_md is not None and \
                not getattr(self, "_stream_buf", None):
            # Nothing streamed and no reply — drop the empty placeholder.
            try:
                if self.messages.controls:
                    self.messages.controls.pop()
            except Exception:
                pass
        self.page.update()
        if quitting:
            # Give the goodbye bubble a beat to render, then close the app.
            async def _quit():
                await asyncio.sleep(0.8)
                try:
                    self.page.window.close()
                except Exception:
                    pass
            self.page.run_task(_quit)

    def _on_stop(self):
        """Cancel the running task and unblock the UI.

        The worker thread itself can't be killed once running — its result
        is simply discarded. Any pending ask() prompt is cleared so the
        next message isn't mistaken for its answer.
        """
        task, self._task = self._task, None
        self._busy = False
        self._pending = None
        self.stop_btn.visible = False
        self.typing.value = ""
        self.typing.opacity = 1.0
        self._think_badge.visible = False
        self.status_text.value = "Ready"
        if task is not None:
            try:
                task.cancel()
            except Exception:
                pass
        self._say("Stopped.", "sys")
        self.page.update()

    def ask(self, question):
        """Blocking ask() for commands needing follow-up input."""
        box, ev = {}, threading.Event()
        asyncio.run_coroutine_threadsafe(self._post_question(question), self._loop)
        self._pending = (box, ev)
        ev.wait(timeout=300)
        return box.get("answer", "")

    async def _post_question(self, question):
        self.log_activity(f"? {question}")
        self._say(question, "bot")
        self.page.update()

    def _on_mic(self):
        self.mic_btn.disabled = True
        self.mic_btn.content = "..."
        self.page.update()

        def work():
            try:
                from voice.listen import listen
                text = listen() or ""
            except Exception:
                text = ""
            asyncio.run_coroutine_threadsafe(self._mic_done(text), self._loop)
        threading.Thread(target=work, daemon=True).start()

    async def _mic_done(self, text):
        self.mic_btn.disabled = False
        self.mic_btn.content = "Mic"
        if text:
            self.input.value = text
        else:
            self._say("Didn't catch that — try again.", "sys")
        self.page.update()

    def _on_voice_toggle(self):
        self._voice = not self._voice
        set_voice_enabled(self._voice)
        self.voice_btn.content = f"Voice: {'On' if self._voice else 'Off'}"
        self.page.update()

    # ------------------------------------------------------------------
    # Commands view
    # ------------------------------------------------------------------

    _COMMAND_INFO = {
        "greeting": "Say hello / wake Cortex",
        "bye": "Say goodbye",
        "exit": "Quit Cortex",
        "start virtual mouse": "Hand-tracking mouse control",
        "close virtual mouse": "Stop virtual mouse",
        "start object tracker": "YOLOv10 + DeepSORT object tracking",
        "close object tracker": "Stop object tracker",
        "visit youtube": "Open YouTube",
        "visit google": "Open Google",
        "close google": "Close Google",
        "close youtube": "Close YouTube",
        "music": "Play music (e.g. 'play music kesari')",
        "send email": "Compose and send an email",
        "set alarm": "Set an audio alarm ('set alarm for 7am')",
        "set timer": "Set a countdown timer ('set timer for 5 minutes')",
        "generate image": "Generate an image ('generate image of a cat')",
        "search images": "Search & download images",
        "arm security": "Arm motion-detection alarm",
        "disarm security": "Disarm security monitor",
        "security status": "Show security state",
        "cctv snapshot": "Capture a camera snapshot",
        "cctv start": "Start CCTV motion logging",
        "cctv stop": "Stop CCTV monitor",
        "cctv status": "Show CCTV state",
        "cctv events": "Show recent camera events",
        "screenshot": "Save a desktop screenshot",
        "lock pc": "Lock the workstation",
        "list windows": "List open windows",
        "iot status": "Show IoT/smart-home status",
        "shutdown pc": "Shut down the PC (60s countdown)",
        "restart pc": "Restart the PC",
        "cancel shutdown": "Abort a pending shutdown",
    }

    def _view_commands(self):
        col = ft.Column(spacing=6, scroll=ft.ScrollMode.AUTO, expand=True,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        col.controls.append(ft.Text("Commands", size=20,
                                    weight=ft.FontWeight.BOLD, color=TEXT))
        col.controls.append(ft.Text("Click Run to try it in chat.", size=12,
                                    color=MUTED))

        def section(title):
            return ft.Text(title.upper(), size=11, weight=ft.FontWeight.BOLD,
                           color=ACCENT)

        col.controls.append(section("Built-in Commands"))
        for tag, desc in self._COMMAND_INFO.items():
            for phrase in intents.intents_data.get(tag, [tag])[:3]:
                col.controls.append(self._cmd_row(phrase, desc))

        col.controls.append(section("System & Media"))
        for phrase, desc in [
            ("what is the time", "Speak current time/date"),
            ("play media", "Play/pause media"),
            ("play next track", "Next track"),
            ("system volume up", "Raise volume"),
            ("increase system brightness", "Raise brightness"),
            ("move mouse to 500 400", "Move mouse (desktop automation)"),
            ("type hello world", "Type text (desktop automation)"),
            ("press enter", "Press a key"),
            ("turn on the light", "IoT device on (needs config)"),
        ]:
            col.controls.append(self._cmd_row(phrase, desc))

        return ft.Column([col], expand=True,
                         horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _cmd_row(self, phrase, desc):
        return ft.Container(
            ft.Row([
                ft.Text(phrase, size=12, weight=ft.FontWeight.BOLD,
                        color=TEXT, width=280),
                ft.Text(desc, size=11, color=MUTED, expand=True),
                ft.TextButton("Run", on_click=lambda e, p=phrase: self._run(p),
                              style=ft.ButtonStyle(color=ACCENT)),
            ], spacing=10),
            border=ft.Border.all(1, BORDER), border_radius=8, padding=8,
            bgcolor=PANEL)

    def _run(self, phrase):
        self._nav("chat")
        self.input.value = phrase
        self._on_send()

    # ------------------------------------------------------------------
    # Activity view
    # ------------------------------------------------------------------

    def _view_activity(self):
        return ft.Column([
            ft.Row([ft.Text("Activity", size=20, weight=ft.FontWeight.BOLD,
                           color=TEXT, expand=True),
                    ft.TextButton("Copy", on_click=lambda e: self._copy_activity(),
                                  style=ft.ButtonStyle(color=ACCENT)),
                    ft.TextButton("Clear", on_click=lambda e: self._clear_activity(),
                                  style=ft.ButtonStyle(color=MUTED))]),
            ft.Container(self.activity, expand=True, border_radius=12,
                         bgcolor=PANEL, padding=14,
                         border=ft.Border.all(1, BORDER)),
        ], expand=True, spacing=10,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def log_activity(self, text):
        """Thread-safe-ish append to the Activity view."""
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        if self._loop:
            asyncio.run_coroutine_threadsafe(self._post_activity(line), self._loop)
        else:
            self.activity.controls.append(ft.Text(line, size=11, color=MUTED,
                                                  font_family="Consolas",
                                                  selectable=True))

    async def _post_activity(self, line):
        self.activity.controls.append(ft.Text(line, size=11, color=MUTED,
                                              font_family="Consolas",
                                              selectable=True))
        # cap at ~400 lines
        if len(self.activity.controls) > 400:
            del self.activity.controls[:100]
        self.activity.update()

    def _load_chat_history(self):
        """Preload the persisted chat log (ChatData.txt) into Activity."""
        try:
            path = paths.CHAT_LOG_PATH
            if not path.exists():
                return
            tail = path.read_text(
                encoding="utf-8", errors="ignore")[-30000:]
            lines = [l for l in tail.splitlines() if l.strip()]
            if not lines:
                return
            self.activity.controls.append(ft.Text(
                "— saved chat history —", size=11, color=ACCENT,
                font_family="Consolas", italic=True, selectable=True))
            for l in lines[-300:]:
                self.activity.controls.append(ft.Text(
                    l, size=11, color=MUTED, font_family="Consolas",
                    selectable=True))
        except Exception:
            pass

    def _copy_activity(self):
        """Copy the saved chat log to the clipboard."""
        try:
            text = paths.CHAT_LOG_PATH.read_text(
                encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        try:
            import win32clipboard
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(
                    win32clipboard.CF_UNICODETEXT, text)
            finally:
                win32clipboard.CloseClipboard()
        except ImportError:
            import subprocess
            subprocess.run(["clip"], input=text, text=True)
        self.log_activity("Chat log copied to clipboard.")

    def _clear_activity(self):
        self.activity.controls.clear()
        self.activity.update()

    # ------------------------------------------------------------------
    # Control view
    # ------------------------------------------------------------------

    def _view_control(self):
        grid = ft.GridView(
            expand=True, runs_count=2, max_extent=340,
            child_aspect_ratio=2.6, spacing=10, run_spacing=10)

        def card(title, rows):
            col = ft.Column([ft.Text(title, size=13, weight=ft.FontWeight.BOLD,
                                     color=ACCENT)] + rows, spacing=6)
            return ft.Container(col, border_radius=12, bgcolor=PANEL,
                                border=ft.Border.all(1, BORDER), padding=14)

        def row(name, status_fn=None, actions=()):
            status = ft.Text("—", size=11, color=MUTED)
            if status_fn:
                try:
                    status.value = str(status_fn())
                except Exception:
                    pass
            btns = [ft.TextButton(t, on_click=lambda e, f=f: self._ctrl(f),
                                  style=ft.ButtonStyle(color=ACCENT))
                    for _, t, f in actions]
            self._status_labels[name] = status
            return ft.Row([ft.Text(name, size=12, color=TEXT, width=170),
                           status, ft.Row(btns, spacing=4)],
                          alignment=ft.MainAxisAlignment.START)

        grid.controls.append(card("Vision", [
            row("Virtual Mouse",
                lambda: "Running" if runtime.virtual_mouse_thread
                and runtime.virtual_mouse_thread.is_alive() else "Stopped",
                [("Start", "Start", runtime.start_virtual_mouse),
                 ("Stop", "Stop", runtime.stop_virtual_mouse)]),
            row("Object Tracker",
                lambda: "Running" if runtime.object_tracker_thread
                and runtime.object_tracker_thread.is_alive() else "Stopped",
                [("Start", "Start", runtime.start_object_tracker),
                 ("Stop", "Stop", runtime.stop_object_tracker)]),
        ]))
        grid.controls.append(card("Voice & Security", [
            row("Voice Output", lambda: "On" if is_voice_enabled() else "Off",
                [("Toggle", "Toggle", self._voice_toggle)]),
            row("Security", lambda: __import__("tools.security", fromlist=["x"]).status(),
                [("Arm", "Arm", lambda: __import__("tools.security", fromlist=["x"]).arm()),
                 ("Disarm", "Disarm", lambda: __import__("tools.security", fromlist=["x"]).disarm())]),
            row("CCTV", lambda: __import__("tools.cctv", fromlist=["x"]).status(),
                [("Snap", "Snapshot", lambda: __import__("tools.cctv", fromlist=["x"]).snapshot()),
                 ("Events", "Events", lambda: __import__("tools.cctv", fromlist=["x"]).events())]),
        ]))
        grid.controls.append(card("System", [
            row("Data Folder", "Open DataBase",
                [("Open", "Open", lambda: __import__("os").startfile(str(paths.DATA_DIR)))]),
            row("Generated Functions", "Open folder",
                [("Open", "Open", self._open_generated)]),
            row("Intent Model", "Retrain",
                [("Run", "Run", self._retrain)]),
            row("Chat Memory", "Clear ChatData.txt",
                [("Clear", "Clear", self._clear_memory)]),
        ]))
        grid.controls.append(card("Status", [
            row("LLM Backend", lambda: llm.describe(),
                [("Configure", "Configure", lambda: "__nav__:settings")]),
            row("SPM Learned", lambda: f"{len(__import__('brain.self_programmer', fromlist=['x']).load_generated_intents())} functions",
                [("Rebuild", "Rebuild", self._rebuild_index)]),
            row("Refresh", None, [("Refresh", "Refresh", self._refresh_control)]),
        ]))
        return ft.Column([ft.Text("Control", size=20, weight=ft.FontWeight.BOLD,
                                  color=TEXT), grid], expand=True, spacing=10,
                         horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _ctrl(self, fn):
        """Run a control action off the UI thread (camera/system calls
        can block for seconds), then refresh on the UI thread."""
        async def work():
            try:
                result = await asyncio.to_thread(fn)
            except Exception as e:
                result = f"Control action failed: {e}"
            if isinstance(result, str) and result.startswith("__nav__:"):
                self._nav(result.split(":", 1)[1])
                return
            if result:
                self.log_activity(str(result))
            self._refresh_control()
        self.page.run_task(work)

    def _refresh_control(self):
        # The control cards rebuild themselves, so just re-render the view
        if self._view == "control":
            self._nav("control")

    def _voice_toggle(self):
        set_voice_enabled(not is_voice_enabled())
        return f"Voice {'enabled' if is_voice_enabled() else 'disabled'}."

    def _open_generated(self):
        gen = paths.ROOT / "tools" / "generated"
        gen.mkdir(exist_ok=True)
        __import__("os").startfile(str(gen))
        return "Opened generated functions folder."

    def _rebuild_index(self):
        from brain import self_programmer
        n = len(self_programmer.scan_function_index())
        return f"Function index rebuilt: {n} functions"

    def _retrain(self):
        def work():
            try:
                import subprocess, sys
                result = subprocess.run(
                    [sys.executable, "-m", "brain.neural.train"],
                    capture_output=True, text=True, timeout=1800,
                    cwd=str(paths.ROOT))
                tail = (result.stdout or "")[-400:]
                self.log_activity(f"Training finished.\n{tail}")
            except Exception as e:
                self.log_activity(f"Training failed: {e}")
        threading.Thread(target=work, daemon=True).start()
        return "Retraining intent model..."

    def _clear_memory(self):
        try:
            paths.CHAT_LOG_PATH.write_text("", encoding="utf-8")
            return "Conversation memory cleared."
        except Exception as e:
            return f"Failed to clear memory: {e}"

    # ------------------------------------------------------------------
    # API Settings view
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # IoT view
    # ------------------------------------------------------------------

    def _iot_card(self, title, rows):
        return ft.Container(
            ft.Column(
                [ft.Text(title.upper(), size=11, weight=ft.FontWeight.BOLD,
                         color=ACCENT)] + rows, spacing=4),
            border_radius=12, bgcolor=PANEL,
            border=ft.Border.all(1, BORDER), padding=14)

    def _iot_action(self, fn):
        """Run an IoT call on a worker thread, log it, refresh the view."""
        async def work():
            try:
                result = await asyncio.to_thread(fn)
            except Exception as e:
                result = f"IoT action failed: {e}"
            if result:
                self.log_activity(str(result))
            if self._view == "iot":
                self._nav("iot")
        self.page.run_task(work)

    def _iot_btn(self, label, fn):
        return ft.TextButton(
            label, on_click=lambda e, f=fn: self._iot_action(f),
            style=ft.ButtonStyle(color=ACCENT))

    def _iot_entity_row(self, st):
        from tools import iot
        eid = st.get("entity_id", "")
        domain = eid.split(".")[0]
        attrs = st.get("attributes", {}) or {}
        label = attrs.get("friendly_name") or eid
        state = st.get("state", "?")
        unit = attrs.get("unit_of_measurement") or ""
        state_text = ft.Text(f"{state}{unit}", size=11, color=MUTED)
        btns = []
        if domain in ("light", "switch", "fan", "media_player"):
            btns = [self._iot_btn("On", lambda d=domain, e=eid:
                                  iot._svc(d, "turn_on", e)),
                    self._iot_btn("Off", lambda d=domain, e=eid:
                                  iot._svc(d, "turn_off", e))]
        elif domain == "cover":
            btns = [self._iot_btn("Open", lambda e=eid:
                                  iot._svc("cover", "open_cover", e)),
                    self._iot_btn("Close", lambda e=eid:
                                  iot._svc("cover", "close_cover", e))]
        elif domain == "lock":
            btns = [self._iot_btn("Lock", lambda e=eid:
                                  iot._svc("lock", "lock", e)),
                    self._iot_btn("Unlock", lambda e=eid:
                                  iot._svc("lock", "unlock", e))]
        elif domain == "climate":
            def _mode(mode, e=eid):
                return iot._svc("climate", "set_hvac_mode", e,
                                {"hvac_mode": mode})
            btns = [self._iot_btn("Heat", lambda: _mode("heat")),
                    self._iot_btn("Cool", lambda: _mode("cool")),
                    self._iot_btn("Off", lambda: _mode("off"))]
        return ft.Row(
            [ft.Text(label, size=12, color=TEXT, width=190,
                     max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
             state_text, ft.Row(btns, spacing=2)],
            alignment=ft.MainAxisAlignment.START)

    def _iot_sensor_row(self, st):
        eid = st.get("entity_id", "")
        attrs = st.get("attributes", {}) or {}
        label = attrs.get("friendly_name") or eid
        state = st.get("state", "?")
        unit = attrs.get("unit_of_measurement") or ""
        return ft.Row([
            ft.Text(label, size=12, color=MUTED, width=190,
                    max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
            ft.Text(f"{state}{unit}", size=11, color=MUTED)],
            alignment=ft.MainAxisAlignment.START)

    def _iot_ha_view(self, col):
        from tools import iot
        try:
            states = iot._ha_request(
                "GET", "/api/states", iot.load_settings()["ha_token"])
        except Exception as e:
            col.controls.append(ft.Text(
                f"Home Assistant unreachable: {e}", size=12, color=MUTED))
            return
        controllable = {"light", "switch", "fan", "cover", "lock",
                        "media_player", "climate"}
        sensors = {"sensor", "binary_sensor"}
        devices, sens = [], []
        for st in states:
            domain = st.get("entity_id", "").split(".")[0]
            if domain in controllable:
                devices.append(st)
            elif domain in sensors:
                sens.append(st)
        devices.sort(key=lambda s: s.get("entity_id", ""))
        sens.sort(key=lambda s: s.get("entity_id", ""))
        col.controls.append(self._iot_card(
            "Devices",
            [self._iot_entity_row(st) for st in devices[:60]]
            or [ft.Text("No controllable devices found.", size=11,
                        color=MUTED)]))
        col.controls.append(self._iot_card(
            "Sensors",
            [self._iot_sensor_row(st) for st in sens[:60]]
            or [ft.Text("No sensors found.", size=11, color=MUTED)]))

    def _iot_devices_view(self, col):
        from tools import iot
        devices = iot.load_devices()

        # ---- add-device form ----
        self._iot_dname = ft.TextField(
            label="Name", width=130, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER)
        self._iot_dtype = ft.Dropdown(
            label="Type", width=150, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER, value="custom",
            options=[ft.dropdown.Option(k, v["label"])
                     for k, v in iot.DEVICE_TYPES.items()])
        self._iot_dip = ft.TextField(
            label="IP (optional)", width=115, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER)
        self._iot_don = ft.TextField(
            label="On URL", width=165, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER)
        self._iot_doff = ft.TextField(
            label="Off URL", width=165, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER)
        self._iot_dsnap = ft.TextField(
            label="Snapshot URL (cameras)", width=180, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER)
        self._iot_brand = ft.Dropdown(
            label="Brand", width=140, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER, value="",
            options=[ft.dropdown.Option("", "—"),
                     ft.dropdown.Option("kasa", "TP-Link Kasa"),
                     ft.dropdown.Option("tuya", "Tuya / Smart Life"),
                     ft.dropdown.Option("hue", "Philips Hue"),
                     ft.dropdown.Option("yeelight", "Yeelight")])
        self._iot_dkey = ft.TextField(
            label="Local key (Tuya)", width=190, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER)
        self._iot_did = ft.TextField(
            label="Device ID (Tuya)", width=150, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER)
        self._iot_status = ft.Text("", size=11, color=MUTED)

        def _add(e):
            name = (self._iot_dname.value or "").strip()
            if not name:
                self._iot_status.value = "Give the device a name first."
                self._iot_status.update()
                return
            iot.add_device(
                name, self._iot_dtype.value or "custom",
                ip=(self._iot_dip.value or "").strip(),
                on_url=(self._iot_don.value or "").strip(),
                off_url=(self._iot_doff.value or "").strip(),
                snapshot_url=(self._iot_dsnap.value or "").strip(),
                brand=self._iot_brand.value or "",
                local_key=(self._iot_dkey.value or "").strip(),
                device_id=(self._iot_did.value or "").strip())
            self._iot_status.value = f"Added '{name}'."
            self.log_activity(f"IoT device added: {name}")
            self._nav("iot")

        col.controls.append(ft.Container(
            ft.Column([
                ft.Text("Add Device", size=12, weight=ft.FontWeight.BOLD,
                        color=TEXT),
                ft.Row([self._iot_dname, self._iot_dtype, self._iot_dip],
                       spacing=8),
                ft.Row([self._iot_don, self._iot_doff, self._iot_dsnap],
                       spacing=8),
                ft.Row([self._iot_brand, self._iot_dkey, self._iot_did],
                       spacing=8),
                ft.Row([ft.FilledButton("Add Device", on_click=_add,
                                        bgcolor=ACCENT, color=ON_ACCENT),
                        self._iot_status], spacing=10),
            ], spacing=8),
            border_radius=12, bgcolor=PANEL,
            border=ft.Border.all(1, BORDER), padding=12))

        # ---- network scan ----
        self._iot_scan_status = ft.Text("", size=11, color=MUTED)
        self._iot_scan_results = ft.Column(spacing=4)

        def _scan(e):
            self._iot_scan_status.value = "Scanning network…"
            self._iot_scan_status.update()
            self._iot_scan_results.controls.clear()
            self._iot_scan_results.update()

            async def _done(found, err):
                self._iot_scan_status.value = (
                    f"Scan complete — {len(found)} device(s) found."
                    if not err else f"Scan failed: {err}")
                self._iot_scan_status.update()
                self._iot_scan_results.controls.clear()
                for f in found:
                    ports = ", ".join(str(p) for p in
                                      sorted(f["ports"])[:4])
                    self._iot_scan_results.controls.append(ft.Row([
                        ft.Text(f["ip"], size=12, color=TEXT, width=110),
                        ft.Text(f"{f['guess']}  [{ports}]", size=11,
                                color=MUTED, expand=True),
                        ft.TextButton("Add",
                                      on_click=lambda e, f=f:
                                      self._iot_add_found(f),
                                      style=ft.ButtonStyle(
                                          color=ACCENT, padding=2))]))
                self._iot_scan_results.update()

            def work():
                try:
                    found = iot.scan_network()
                    err = None
                except Exception as ex:
                    found, err = [], str(ex)
                if self._loop:
                    asyncio.run_coroutine_threadsafe(
                        _done(found, err), self._loop)

            threading.Thread(target=work, daemon=True).start()

        col.controls.append(ft.Container(
            ft.Column([
                ft.Row([ft.Text("Network Scan", size=12,
                               weight=ft.FontWeight.BOLD, color=TEXT,
                               expand=True),
                        ft.TextButton("Scan",
                                      on_click=_scan,
                                      style=ft.ButtonStyle(color=ACCENT))]),
                ft.Text("Probes your Wi-Fi network for cameras, smart "
                        "plugs, hubs and other IoT devices.", size=10,
                        color=MUTED),
                self._iot_scan_status,
                self._iot_scan_results,
            ], spacing=6),
            border_radius=12, bgcolor=PANEL,
            border=ft.Border.all(1, BORDER), padding=12))

        # ---- device list ----
        def _del(n):
            iot.remove_device(n)
            self.log_activity(f"IoT device removed: {n}")
            self._nav("iot")

        def _add_found(f):
            guess = f["guess"].lower()
            dtype = ("camera" if "camera" in guess or "nvr" in guess
                     else "plug" if "plug" in guess
                     else "custom")
            iot.add_device(f["ip"], dtype, ip=f["ip"])
            self.log_activity(
                f"IoT: added found device {f['ip']} ({f['guess']})")
            self._nav("iot")

        if not devices:
            col.controls.append(ft.Text(
                "No devices yet — add one above or scan your network.",
                size=12, color=MUTED))
            return
        rows = []
        for dev in devices[:40]:
            name = dev.get("name", "?")
            sub = iot.device_kind(dev) + (
                f" — {dev['ip']}" if dev.get("ip") else "")
            ctrls = [
                ft.Icon(getattr(ft.Icons, iot.device_icon(dev),
                                ft.Icons.DEVICE_HUB),
                        size=18, color=ACCENT),
                ft.Column([ft.Text(name, size=12, color=TEXT,
                                   max_lines=1,
                                   overflow=ft.TextOverflow.ELLIPSIS),
                           ft.Text(sub, size=10, color=MUTED)],
                          spacing=0, expand=True)]
            if dev.get("on_url") or dev.get("off_url"):
                ctrls += [
                    self._iot_btn("On", lambda n=name:
                                  iot._device_call(n, True)),
                    self._iot_btn("Off", lambda n=name:
                                  iot._device_call(n, False))]
            if dev.get("snapshot_url"):
                ctrls.append(ft.TextButton(
                    "View", on_click=lambda e, u=dev["snapshot_url"]:
                    self._open_image_viewer(u),
                    style=ft.ButtonStyle(color=ACCENT, padding=2)))
            ctrls.append(ft.IconButton(
                icon=ft.Icons.DELETE_OUTLINE, icon_size=16,
                icon_color="#f87171", tooltip="Remove device",
                on_click=lambda e, n=name: _del(n)))
            rows.append(ft.Container(
                ft.Row(ctrls, spacing=8,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                border_radius=8, bgcolor=ENTRY,
                padding=ft.Padding.symmetric(horizontal=10, vertical=6)))
        col.controls.append(self._iot_card("My Devices", rows))

    def _view_iot(self):
        from tools import iot
        col = ft.Column([
            ft.Row([ft.Text("IoT", size=20, weight=ft.FontWeight.BOLD,
                           color=TEXT, expand=True),
                    ft.TextButton("Refresh",
                                  on_click=lambda e: self._nav("iot"),
                                  style=ft.ButtonStyle(color=ACCENT))]),
        ], expand=True, spacing=10, scroll=ft.ScrollMode.AUTO,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        try:
            status = iot.status()
        except Exception as e:
            status = f"Error: {e}"
        col.controls.append(ft.Container(
            ft.Text(status, size=12, color=TEXT), border_radius=12,
            bgcolor=PANEL, border=ft.Border.all(1, BORDER), padding=14))
        settings = iot.load_settings()
        self._iot_devices_view(col)
        if settings.get("ha_url") and settings.get("ha_token"):
            self._iot_ha_view(col)
        return col

    # -- web hosting -------------------------------------------------

    def _web_server(self):
        """Import 'web hosting/server.py' (dir name has a space)."""
        import importlib.util
        import os
        mod = getattr(self, "_web_mod", None)
        if mod is None:
            here = os.path.dirname(os.path.abspath(__file__))
            path = os.path.abspath(os.path.join(
                here, "..", "web hosting", "server.py"))
            spec = importlib.util.spec_from_file_location(
                "cortex_web_server", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._web_mod = mod
        return mod

    def _view_web(self):
        mod = self._web_server()
        running = mod.server_running()
        sharing = running or mod.tunnel_running()
        port = mod.PORT if running else 8000
        url = mod.tunnel_url()
        pin = getattr(self, "_web_pin_value", mod.PIN)

        if url:
            status = f"● Sharing — {url}"
        elif mod.tunnel_running():
            status = "● Tunnel connecting…"
        elif running:
            status = f"● Server running — http://localhost:{port}"
        else:
            status = "○ Stopped"
        col = ft.Column([
            ft.Row([ft.Text("Web Hosting", size=20,
                           weight=ft.FontWeight.BOLD, color=TEXT,
                           expand=True)]),
        ], expand=True, spacing=10, scroll=ft.ScrollMode.AUTO,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

        def _toggle_share(e):
            if mod.server_running() or mod.tunnel_running():
                mod.stop_tunnel()
                mod.stop_server()
                self.log_activity("Web sharing stopped.")
            else:
                try:
                    mod.start_server(8000)
                except Exception as ex:
                    self.log_activity(f"Web server failed: {ex}")
                    self._nav("web")
                    return
                res = mod.start_tunnel(8000)
                if res == "ssh-not-found":
                    self.log_activity(
                        "ssh not found — server is running but no "
                        "public link. Use cloudflared instead (see "
                        "below).")
                elif res is True:
                    self.log_activity(
                        "Sharing started — public link will appear "
                        "below in a few seconds.")
                else:
                    self.log_activity("Tunnel failed to start.")
            self._nav("web")

        def _save_pin(e):
            import os
            p = (pin_field.value or "").strip()
            if not p:
                self.log_activity("PIN cannot be empty.")
                return
            mod.PIN = p
            self._web_pin_value = p
            token_path = os.path.join(
                os.path.dirname(mod.__file__), "token.txt")
            with open(token_path, "w", encoding="utf-8") as f:
                f.write(p + "\n")
            self.log_activity(f"Web PIN updated to {p}.")
            self._nav("web")

        def _open(e):
            import webbrowser
            webbrowser.open(f"http://localhost:{port}")

        pin_field = ft.TextField(
            label="Access PIN", value=pin, width=160, dense=True,
            password=True, can_reveal_password=True)
        col.controls.append(ft.Container(
            ft.Column([
                ft.Text(status, size=13, color=GREEN if running else MUTED),
                ft.Text(
                    "Share the link + PIN — visitors get chat and "
                    "answers only. No device control, commands, music, "
                    "IoT or file access over web.",
                    size=11, color=MUTED)], spacing=6),
            border_radius=12, bgcolor=PANEL,
            border=ft.Border.all(1, BORDER), padding=14))

        col.controls.append(self._iot_card("Access", [
            ft.Row([pin_field,
                    ft.FilledButton("Save PIN", on_click=_save_pin),
                    ft.TextButton("Open Page", on_click=_open,
                                  style=ft.ButtonStyle(color=ACCENT))],
                   alignment=ft.MainAxisAlignment.START,
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
        ]))

        share_rows = [
            ft.FilledButton(
                "Stop Sharing" if sharing else "Start Sharing",
                icon=ft.Icons.STOP if sharing else ft.Icons.PUBLIC,
                on_click=_toggle_share),
        ]
        if url:
            def _copy(e, u=url):
                self.page.set_clipboard(u)
                self.log_activity(f"Link copied: {u}")
            share_rows.append(ft.TextButton(
                "Copy Link", on_click=_copy,
                style=ft.ButtonStyle(color=ACCENT)))
            share_rows.append(ft.TextButton(
                "Open", on_click=lambda e: __import__("webbrowser")
                .open(url),
                style=ft.ButtonStyle(color=ACCENT)))
        col.controls.append(self._iot_card("Sharing", share_rows))

        if url:
            col.controls.append(self._iot_card("Public link", [
                ft.Text(url, size=14, color=GREEN, selectable=True,
                        weight=ft.FontWeight.BOLD),
                ft.Text("Send this link + your PIN to your friend.",
                        size=11, color=MUTED),
            ]))

        col.controls.append(self._iot_card("Trouble?", [
            ft.Text(
                "Normally you won't need this. If you click "
                "\"Start Sharing\" and no link appears after ~10 "
                "seconds, check your internet connection and click "
                "\"Stop Sharing\" then \"Start Sharing\" again.\n\n"
                "The public link changes every time you start sharing "
                "— that's normal. Just copy the newest one and send "
                "it with your PIN.",
                size=11, color=MUTED, selectable=True),
        ]))

        # Keep refreshing while the tunnel is still finding its URL.
        if mod.tunnel_running() and not mod.tunnel_url():
            async def _later():
                await asyncio.sleep(4)
                if self._view == "web":
                    self._nav("web")
            self.page.run_task(_later)
        return col

    def _view_settings(self):
        s = llm.load_settings()
        self._s_mode.value = s["mode"]
        self._s_provider.value = s["provider"]
        self._s_key.value = s.get("api_key", "")
        self._s_url.value = s.get("base_url", "")
        self._s_model.value = s.get("model", "")
        self._s_temp.value = str(s.get("temperature", 0.5))
        self._s_status.value = f"Active: {llm.describe(s)}"
        from brain import privacy as _privacy
        _priv = _privacy.load()
        self._s_offline.value = _priv.get("offline_mode", False)
        self._s_memory.value = _priv.get("memory_enabled", True)
        self._s_chatlog.value = _priv.get("keep_chat_log", True)
        self._s_cloudfb.value = _priv.get("cloud_fallback", False)

        return ft.Column([
            ft.Text("API Settings", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Pick a brain: local Ollama/LM Studio or any OpenAI-compatible API.",
                    size=12, color=MUTED),
            ft.Row([self._s_mode, self._s_provider], spacing=12),
            self._s_key, self._s_url, self._s_model, self._s_temp,
            ft.Container(
                ft.Column([
                    ft.Text("Privacy", size=13, weight=ft.FontWeight.BOLD,
                            color=ACCENT),
                    self._s_offline, self._s_memory,
                    self._s_chatlog, self._s_cloudfb,
                ], spacing=6,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
            ft.Row([
                ft.FilledButton("Save Settings", on_click=lambda e: self._save_llm(),
                                bgcolor=ACCENT, color=ON_ACCENT),
                ft.TextButton("Test Connection", on_click=lambda e: self._test_llm(),
                              style=ft.ButtonStyle(color=ACCENT)),
                self._s_status,
            ], spacing=12),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _collect_llm(self):
        try:
            temp = float(self._s_temp.value or 0.5)
        except ValueError:
            temp = 0.5
        return {
            "mode": self._s_mode.value or "api_first",
            "provider": self._s_provider.value or "ollama",
            "api_key": self._s_key.value or "",
            "base_url": self._s_url.value or "",
            "model": self._s_model.value or "",
            "temperature": temp,
        }

    def _save_llm(self):
        data = llm.save_settings(self._collect_llm())
        # Privacy prefs live in their own store — never mixed with credentials
        from brain import privacy
        privacy.save({
            "offline_mode": bool(self._s_offline.value),
            "memory_enabled": bool(self._s_memory.value),
            "keep_chat_log": bool(self._s_chatlog.value),
            "cloud_fallback": bool(self._s_cloudfb.value),
        })
        self._s_status.value = f"Saved — active: {llm.describe(data)}"
        self.page.update()
        self.log_activity(f"LLM settings saved: {llm.describe(data)}")
        try:
            from core import events
            events.info("settings", "llm_saved", llm.describe(data))
        except Exception:
            pass

    def _test_llm(self):
        data = self._collect_llm()
        self._s_status.value = "Testing connection..."
        self.page.update()

        def work():
            ok, msg = llm.test_connection(data)
            self._s_status.value = ("OK — " if ok else "Failed — ") + msg
            self.log_activity(f"LLM test: {msg}")
            self.page.update()
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # History view — searchable past exchanges from ChatData.txt
    # ------------------------------------------------------------------

    def _hist_pairs(self):
        """Parse the chat log into [(user_text, cortex_text), ...].

        Cached by (mtime_ns, size) — the log only appends, so an
        unchanged signature means identical pairs; avoids re-running the
        regex over a multi-MB file on every History render/search keystroke.
        """
        try:
            st = paths.CHAT_LOG_PATH.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return []
        cache = getattr(self, "_hist_cache", None)
        if cache and cache["sig"] == sig:
            return cache["pairs"]
        try:
            text = paths.CHAT_LOG_PATH.read_text(
                encoding="utf-8", errors="ignore")
        except OSError:
            return []
        pairs = re.findall(
            r"User:\s+(.*?)\nCortex:\s+(.*?)(?=\nUser:|\Z)",
            text, re.S)
        pairs = [(u.strip(), c.strip()) for u, c in pairs if u.strip()]
        self._hist_cache = {"sig": sig, "pairs": pairs}
        return pairs

    def _view_history(self):
        self._hist_status = ft.Text("", size=12, color=MUTED)
        self._hist_list = ft.Column(spacing=4)
        self._hist_detail = ft.Column(spacing=6, scroll=ft.ScrollMode.AUTO,
                                      expand=True)
        self._hist_search = ft.TextField(
            label="Search history", width=300, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            on_change=lambda e: self._render_history())
        self._render_history()
        return ft.Column([
            ft.Text("History", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Past conversations from the chat log. Select an "
                    "exchange to view it or load it back into the chat.",
                    size=12, color=MUTED),
            ft.Row([self._hist_search, self._hist_status], spacing=12),
            ft.Row([
                ft.Container(ft.Column([self._hist_list], spacing=4,
                                       scroll=ft.ScrollMode.AUTO, expand=True),
                             width=420),
                ft.VerticalDivider(width=20, color=BORDER),
                ft.Container(self._hist_detail, expand=True, padding=8,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
            ], spacing=0, expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH, expand=True)

    def _render_history(self):
        q = (self._hist_search.value or "").lower()
        pairs = self._hist_pairs()
        if q:
            pairs = [(u, c) for u, c in pairs
                     if q in u.lower() or q in c.lower()]
        # newest first, cap the list for responsiveness
        rows = []
        for i, (u, c) in enumerate(reversed(pairs[-200:])):
            idx = len(pairs) - 1 - i
            snippet = re.sub(r"\s+", " ", u)[:80]
            rows.append(ft.Container(
                ft.Row([
                    ft.Text(f"#{idx + 1}", size=10, color=MUTED, width=36),
                    ft.Text(snippet, size=12, color=TEXT, expand=True,
                            max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                ], spacing=6),
                ink=True, border_radius=6, padding=6,
                on_click=lambda e, p=(u, c): self._hist_show(p)))
        self._hist_list.controls = rows or [ft.Text(
            "No matching exchanges.", size=12, color=MUTED)]
        self._hist_status.value = f"{len(pairs)} exchanges"

    def _hist_show(self, pair):
        u, c = pair
        self._hist_detail.controls = [
            ft.Text("You", size=11, color=ACCENT2,
                    weight=ft.FontWeight.BOLD),
            ft.Text(u, size=13, color=TEXT, selectable=True),
            ft.Divider(color=BORDER, height=12),
            ft.Text("Cortex", size=11, color=ACCENT,
                    weight=ft.FontWeight.BOLD),
            self._md(c),
            ft.Divider(color=BORDER, height=12),
            ft.FilledButton("Load into chat",
                            on_click=lambda e: self._hist_load(pair),
                            bgcolor=ACCENT, color=ON_ACCENT),
            ft.TextButton("Export this exchange",
                          on_click=lambda e: self._hist_export(pair),
                          style=ft.ButtonStyle(color=ACCENT)),
            ft.TextButton("Export all",
                          on_click=lambda e: self._hist_export_all(),
                          style=ft.ButtonStyle(color=ACCENT)),
        ]
        try:
            self._hist_detail.update()
        except Exception:
            pass

    def _hist_export(self, pair):
        u, c = pair
        import json as _json
        from datetime import datetime
        rec = {"user": u, "reply": c,
               "exported": datetime.now().isoformat(timespec="seconds")}
        out = str(paths.DATA_DIR / "history_export.json")
        with open(out, "w", encoding="utf-8") as f:
            f.write(_json.dumps(rec, indent=2, ensure_ascii=False))
        self._hist_status.value = f"Exported to {out}"
        self._toast(f"Exported exchange to {out}")

    def _hist_export_all(self):
        import json as _json
        from datetime import datetime
        pairs = self._hist_pairs()
        out = str(paths.DATA_DIR / "history_export_all.json")
        with open(out, "w", encoding="utf-8") as f:
            f.write(_json.dumps({
                "exported": datetime.now().isoformat(timespec="seconds"),
                "count": len(pairs),
                "exchanges": [{"user": u, "reply": c}
                              for u, c in pairs],
            }, indent=2, ensure_ascii=False))
        self._hist_status.value = f"Exported {len(pairs)} exchanges"
        self._toast(f"Exported {len(pairs)} exchanges")

    def _toast(self, msg, error=False):
        """Small unobtrusive snackbar notification."""
        try:
            self.page.show_snack_bar(ft.SnackBar(
                content=ft.Text(msg, size=12,
                                color=ON_ACCENT if not error else RED),
                bgcolor=ENTRY if not error else "#3a1f24",
                duration=3000,
                behavior=ft.SnackBarBehavior.FLOATING,
                margin=ft.margin.only(bottom=20, right=20)))
        except Exception:
            pass

    def _hist_load(self, pair):
        u, c = pair
        self.messages.controls.clear()
        self.messages.controls.append(self._bubble(u, "user"))
        self.messages.controls.append(self._bubble(c, "bot"))
        self._nav("chat")

    # ------------------------------------------------------------------
    # Models view — local (Ollama) + cloud provider models
    # ------------------------------------------------------------------

    def _view_models(self):
        from brain import model_manager
        self._mdl_status = ft.Text("", size=12, color=MUTED)
        self._mdl_list = ft.Column(spacing=4)
        self._mdl_pull_name = ft.TextField(
            label="Model to pull (e.g. llama3.2:3b)", width=320, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER)
        self._mdl_armed = {"delete": None}
        self._mdl_selected = None
        self._mdl_detail = ft.Column(spacing=6)
        self._mdl_temp = ft.TextField(label="Temperature (blank = global)",
                                      width=200, color=TEXT,
                                      bgcolor=ENTRY, border_color=BORDER)
        self._mdl_ctx = ft.TextField(label="Context window (Ollama)",
                                     width=160, color=TEXT,
                                     bgcolor=ENTRY, border_color=BORDER)
        self._load_models()
        return ft.Column([
            ft.Text("Models", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Local models are served by Ollama; cloud models are "
                    "API-accessible through the configured providers.",
                    size=12, color=MUTED),
            ft.Row([
                ft.TextField(label="Search", width=260, color=TEXT,
                             bgcolor=ENTRY, border_color=BORDER,
                             on_change=lambda e: self._render_models()),
                ft.TextButton("Refresh", on_click=lambda e: self._load_models(),
                              style=ft.ButtonStyle(color=ACCENT)),
                self._mdl_status,
            ], spacing=12),
            ft.Row([self._mdl_pull_name,
                    ft.FilledButton("Pull", on_click=lambda e: self._pull_model(),
                                    bgcolor=ACCENT, color=ON_ACCENT)],
                   spacing=8),
            ft.Container(self._mdl_list, padding=8,
                         border=ft.Border.all(1, BORDER), border_radius=8,
                         bgcolor=PANEL),
            ft.Container(
                ft.Column([
                    ft.Text("Model settings", size=13,
                            weight=ft.FontWeight.BOLD, color=ACCENT),
                    ft.Text("Click a model above, then adjust per-model "
                            "overrides. Only knobs the runtime supports are "
                            "applied.", size=11, color=MUTED),
                    self._mdl_detail,
                    ft.Row([self._mdl_temp, self._mdl_ctx,
                            ft.FilledButton("Save prefs",
                                            on_click=lambda e: self._mdl_save_prefs(),
                                            bgcolor=ACCENT, color=ON_ACCENT)],
                           spacing=8),
                ], spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _load_models(self):
        self._mdl_status.value = "Loading models..."
        try:
            self.page.update()
        except Exception:
            pass

        def work():
            from brain import model_manager
            try:
                data = model_manager.all_models()
            except Exception as e:
                data = {"local": [], "cloud": []}
                self._mdl_status.value = f"Load failed: {e}"
            self._models_cache = data
            self._render_models()
            if not data["local"] and not data["cloud"]:
                self._mdl_status.value = "No models found — is Ollama running?"
            else:
                self._mdl_status.value = (
                    f"{len(data['local'])} local · {len(data['cloud'])} cloud")
            try:
                self.page.update()
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _render_models(self):
        data = getattr(self, "_models_cache", {"local": [], "cloud": []})
        active = None
        try:
            from brain import model_manager
            active = model_manager.active_model()
        except Exception:
            pass
        rows = []
        for m in data.get("local", []) + data.get("cloud", []):
            is_active = (m["name"] == active)
            src = "Ollama" if m["source"] == "ollama" else m.get("provider", "Cloud")
            size = f"{m['size_mb']} MB" if m.get("size_mb") else "—"
            mod = (m.get("modified") or "")[:10]
            name_lbl = ft.Text(m["name"], size=12, color=TEXT,
                               weight=ft.FontWeight.BOLD if is_active else None)
            badges = ft.Row([
                ft.Text(src, size=10, color=ACCENT2),
                ft.Text("· active" if is_active else "", size=10,
                       color=GREEN),
            ], spacing=4)
            actions = [ft.TextButton(
                "Set default", on_click=lambda e, mm=m: self._set_default(mm),
                style=ft.ButtonStyle(color=ACCENT, padding=4))]
            if m["source"] == "ollama":
                armed = self._mdl_armed.get("delete") == m["name"]
                actions.append(ft.TextButton(
                    "Delete again" if armed else "Delete",
                    on_click=lambda e, mm=m: self._delete_model(mm),
                    style=ft.ButtonStyle(
                        color=RED if armed else MUTED, padding=4)))
            sel = (m["name"] == self._mdl_selected)
            rows.append(ft.Container(
                ft.Row([ft.Container(name_lbl, width=220),
                        ft.Container(badges, width=140),
                        ft.Text(size, size=11, color=MUTED, width=80),
                        ft.Text(mod, size=11, color=MUTED, width=90),
                        ft.Row(actions, spacing=4)],
                       spacing=8),
                ink=True, border_radius=6,
                border=ft.Border.all(
                    1, ACCENT if sel else BORDER) if sel else None,
                padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                on_click=lambda e, mm=m: self._mdl_select(mm),
                bgcolor=ENTRY if sel else None))
        self._mdl_list.controls = rows or [ft.Text(
            "No models yet — pull one above or configure a cloud provider "
            "in API Settings.", size=12, color=MUTED)]

    def _set_default(self, m):
        from brain import model_manager
        provider = m.get("provider_key") or (
            "ollama" if m["source"] == "ollama" else "openai")
        model_manager.set_default(provider, m["name"])
        self._mdl_status.value = f"Default set: {m['name']} ({provider})"
        self._render_models()
        self.page.update()
        self.log_activity(f"Default model set: {m['name']}")

    def _delete_model(self, m):
        name = m["name"]
        if self._mdl_armed.get("delete") != name:
            self._mdl_armed["delete"] = name
            self._mdl_status.value = f"Click Delete again to remove {name}"
            self._render_models()
            self.page.update()
            return
        self._mdl_armed["delete"] = None

        def work():
            from brain import model_manager
            ok = model_manager.delete_model(name)
            self._mdl_status.value = (
                f"Deleted {name}" if ok else f"Delete failed: {name}")
            self._load_models()
        threading.Thread(target=work, daemon=True).start()

    def _pull_model(self):
        name = (self._mdl_pull_name.value or "").strip()
        if not name:
            self._mdl_status.value = "Enter a model name first"
            self.page.update()
            return
        self._mdl_status.value = f"Pulling {name} — this can take a while..."
        self.page.update()

        def work():
            from brain import model_manager
            ok = model_manager.pull_model(name)
            self._mdl_status.value = (
                f"Pull started for {name}" if ok
                else f"Pull failed — is Ollama running?")
            self.log_activity(f"Model pull {'started' if ok else 'failed'}: {name}")
            self._load_models()
        threading.Thread(target=work, daemon=True).start()

    def _mdl_select(self, m):
        """Show per-model details + load saved prefs into the form."""
        self._mdl_selected = m["name"]
        from brain import model_prefs
        prefs = model_prefs.for_model(m["name"])
        self._mdl_temp.value = ("" if prefs.get("temperature") is None
                                else str(prefs["temperature"]))
        self._mdl_ctx.value = ("" if not prefs.get("num_ctx")
                               else str(prefs["num_ctx"]))
        src = ("Ollama (local)" if m["source"] == "ollama"
               else f"{m.get('provider', 'cloud')} (API)")
        det = m.get("details") or {}
        fam = det.get("family") or det.get("parameter_size") or ""
        bits = [f"{m['name']} · {src}"]
        if m.get("size_mb"):
            bits.append(f"{m['size_mb']} MB")
        if fam:
            bits.append(str(fam))
        self._mdl_detail.controls = [ft.Text(" · ".join(bits), size=12,
                                             color=TEXT, selectable=True)]
        self._render_models()
        try:
            self._mdl_detail.update()
            self.page.update()
        except Exception:
            pass

    def _mdl_save_prefs(self):
        if not self._mdl_selected:
            self._mdl_status.value = "Select a model first"
            self.page.update()
            return
        from brain import model_prefs
        prefs = model_prefs.save_for_model(self._mdl_selected, {
            "temperature": self._mdl_temp.value,
            "num_ctx": self._mdl_ctx.value,
        })
        self._mdl_status.value = (
            f"Prefs saved for {self._mdl_selected}: "
            + (", ".join(f"{k}={v}" for k, v in prefs.items()) or "cleared"))
        self.page.update()
        self.log_activity(f"Model prefs saved: {self._mdl_selected}")

    # ------------------------------------------------------------------
    # Knowledge base view — local document retrieval
    # ------------------------------------------------------------------

    def _view_knowledge(self):
        from knowledge import index as kb
        self._kb_status = ft.Text("", size=12, color=MUTED)
        self._kb_docs = ft.Column(spacing=4)
        self._kb_results = ft.Column(spacing=6)
        self._kb_search = ft.TextField(
            label="Search documents", width=320, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            on_submit=lambda e: self._kb_do_search())
        self._kb_ask = ft.TextField(
            label="Ask a question about your documents", expand=True,
            color=TEXT, bgcolor=ENTRY, border_color=BORDER)
        self._kb_answer = ft.Column(spacing=6)
        self._kb_render_docs()
        return ft.Column([
            ft.Text("Knowledge Base", size=20, weight=ft.FontWeight.BOLD,
                    color=TEXT),
            ft.Text("Import local text documents; Cortex retrieves relevant "
                    "excerpts to answer questions. Files are never modified "
                    "or uploaded unless your active provider is a cloud API.",
                    size=12, color=MUTED),
            ft.Row([
                ft.FilledButton("Import Document",
                                on_click=lambda e: self._kb_import(),
                                bgcolor=ACCENT, color=ON_ACCENT),
                ft.TextButton("Rebuild Index",
                              on_click=lambda e: self._kb_rebuild(),
                              style=ft.ButtonStyle(color=ACCENT)),
                self._kb_status,
            ], spacing=12),
            ft.Container(
                ft.Column([
                    ft.Text("Documents", size=13, weight=ft.FontWeight.BOLD,
                            color=ACCENT),
                    self._kb_docs,
                ], spacing=6,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
            ft.Row([self._kb_search,
                    ft.TextButton("Search", on_click=lambda e: self._kb_do_search(),
                                  style=ft.ButtonStyle(color=ACCENT))],
                   spacing=8),
            self._kb_results,
            ft.Row([self._kb_ask,
                    ft.FilledButton("Ask", on_click=lambda e: self._kb_do_ask(),
                                    bgcolor=ACCENT, color=ON_ACCENT)],
                   spacing=8),
            self._kb_answer,
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _kb_render_docs(self):
        from knowledge import index as kb
        rows = []
        for d in kb.list_documents():
            rows.append(ft.Row([
                ft.Text(d["name"], size=12, color=TEXT, expand=True,
                        max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                ft.Text(f"{d.get('chunks', '?')} chunks", size=10,
                       color=MUTED, width=80),
                ft.Text(d.get("added", ""), size=10, color=MUTED, width=110),
                ft.TextButton("Remove", on_click=lambda e, i=d["id"]: self._kb_remove(i),
                              style=ft.ButtonStyle(color=RED, padding=4)),
            ], spacing=8))
        self._kb_docs.controls = rows or [ft.Text(
            "No documents imported yet.", size=12, color=MUTED)]

    def _kb_import(self):
        self._kb_status.value = "Pick a file..."
        self.page.update()

        def work():
            import tkinter as tk
            from tkinter import filedialog
            from knowledge import index as kb
            root = tk.Tk()
            root.withdraw()
            try:
                path = filedialog.askopenfilename(
                    parent=root,
                    filetypes=[("Supported", ";".join("*" + e for e in sorted(kb.SUPPORTED_EXTS))),
                               ("All files", "*.*")])
            finally:
                root.destroy()
            if not path:
                self._kb_status.value = ""
                self.page.update()
                return
            try:
                res = kb.import_file(path)
                self._kb_status.value = res["message"]
                self.log_activity(f"KB import: {res['message']}")
                try:
                    from core import events
                    events.info("knowledge", "doc_import", res["message"])
                except Exception:
                    pass
            except Exception as e:
                self._kb_status.value = f"Import failed: {e}"
            self._kb_render_docs()
            try:
                self.page.update()
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _kb_rebuild(self):
        self._kb_status.value = "Rebuilding index..."
        self.page.update()

        def work():
            from knowledge import index as kb
            n = kb.rebuild_index()
            self._kb_status.value = f"Index rebuilt — {n} chunks"
            self._kb_render_docs()
            try:
                self.page.update()
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _kb_remove(self, doc_id):
        from knowledge import index as kb
        kb.remove_document(doc_id)
        self._kb_status.value = "Document removed from index (file kept)"
        self._kb_render_docs()
        self.page.update()

    def _kb_do_search(self):
        q = (self._kb_search.value or "").strip()
        if not q:
            return
        from knowledge import index as kb
        hits = kb.search(q)
        rows = []
        for h in hits:
            rows.append(ft.Container(
                ft.Column([
                    ft.Text(f"{h['doc']} · score {h['score']}", size=11,
                            color=ACCENT2),
                    ft.Text(h["text"][:300] + ("…" if len(h["text"]) > 300 else ""),
                            size=12, color=TEXT),
                ], spacing=2),
                padding=6, border=ft.Border.all(1, BORDER), border_radius=6,
                bgcolor=PANEL))
        self._kb_results.controls = rows or [ft.Text(
            "No matching excerpts.", size=12, color=MUTED)]
        self.page.update()

    def _kb_do_ask(self):
        q = (self._kb_ask.value or "").strip()
        if not q:
            return
        self._kb_answer.controls = [ft.Text("Thinking...", size=12,
                                            color=MUTED, italic=True)]
        self.page.update()

        def work():
            from knowledge import index as kb
            try:
                res = kb.ask(q)
            except Exception as e:
                res = {"answer": f"Error: {e}", "sources": []}
            controls = []
            if res.get("answer"):
                controls.append(ft.Markdown(
                    res["answer"], selectable=True,
                    extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED))
            if res.get("sources"):
                src = "; ".join(f"{s['doc']} (excerpt {s['idx'] + 1})"
                                for s in res["sources"][:5])
                controls.append(ft.Text(f"Sources: {src}", size=10,
                                        color=MUTED))
            if not controls:
                controls.append(ft.Text(res.get("message", "No answer."),
                                        size=12, color=MUTED))
            self._kb_answer.controls = controls
            try:
                self.page.update()
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # Memory view — explicit saved facts injected into prompts
    # ------------------------------------------------------------------

    def _view_memory(self):
        from brain import memory, privacy
        priv = privacy.load()
        self._mem_enabled = ft.Checkbox(
            label="Memory enabled (inject saved facts into prompts)",
            value=priv.get("memory_enabled", True))
        self._mem_status = ft.Text("", size=12, color=MUTED)
        self._mem_list = ft.Column(spacing=4)
        self._mem_text = ft.TextField(
            label="New memory", width=380, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER)
        self._mem_cat = ft.TextField(
            label="Category", width=140, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER, value="fact")
        self._mem_search = ft.TextField(
            label="Search", width=220, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            on_change=lambda e: self._render_memory())
        self._render_memory()
        return ft.Column([
            ft.Text("Memory", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Facts Cortex remembers across conversations. Entries "
                    "are only added when you save them here — nothing is "
                    "stored silently.", size=12, color=MUTED),
            ft.Row([self._mem_enabled,
                    ft.TextButton("Save toggle",
                                  on_click=lambda e: self._mem_save_toggle(),
                                  style=ft.ButtonStyle(color=ACCENT)),
                    self._mem_status], spacing=12),
            ft.Row([self._mem_search], spacing=8),
            ft.Container(
                ft.Column([
                    ft.Text("Saved entries", size=13, weight=ft.FontWeight.BOLD,
                            color=ACCENT),
                    self._mem_list,
                ], spacing=6,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
            ft.Row([self._mem_text, self._mem_cat,
                    ft.FilledButton("Remember", on_click=lambda e: self._mem_add(),
                                    bgcolor=ACCENT, color=ON_ACCENT),
                    ft.TextButton("Export", on_click=lambda e: self._mem_export(),
                                  style=ft.ButtonStyle(color=ACCENT)),
                    ft.TextButton("Clear all", on_click=lambda e: self._mem_clear(),
                                  style=ft.ButtonStyle(color=RED))],
                   spacing=8, wrap=True),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _render_memory(self):
        from brain import memory
        q = (self._mem_search.value or "") if hasattr(self, "_mem_search") else ""
        rows = []
        for e in memory.list_entries(q):
            state = "" if e.get("enabled", True) else " · disabled"
            rows.append(ft.Row([
                ft.Text(e.get("text", ""), size=12, color=TEXT, expand=True),
                ft.Text(f"{e.get('category', 'fact')} · {e.get('created', '')}{state}",
                       size=10, color=MUTED, width=160),
                ft.TextButton("Delete", on_click=lambda ev, i=e["id"]: self._mem_delete(i),
                              style=ft.ButtonStyle(color=RED, padding=4)),
            ], spacing=8))
        self._mem_list.controls = rows or [ft.Text("No memories saved.",
                                                   size=12, color=MUTED)]

    def _mem_save_toggle(self):
        from brain import privacy
        priv = privacy.load()
        priv["memory_enabled"] = bool(self._mem_enabled.value)
        privacy.save(priv)
        self._mem_status.value = ("Memory " +
            ("enabled" if priv["memory_enabled"] else "disabled"))
        self.page.update()

    def _mem_add(self):
        from brain import memory
        text = (self._mem_text.value or "").strip()
        if not text:
            self._mem_status.value = "Enter something to remember"
            self.page.update()
            return
        memory.add(text, self._mem_cat.value or "fact")
        self._mem_text.value = ""
        self._mem_status.value = "Saved — will be used in future prompts"
        self._render_memory()
        self.page.update()
        self.log_activity(f"Memory added: {text[:60]}")

    def _mem_delete(self, entry_id):
        from brain import memory
        memory.delete(entry_id)
        self._mem_status.value = "Memory deleted"
        self._render_memory()
        self.page.update()

    def _mem_export(self):
        from brain import memory
        out = str(paths.DATA_DIR / "memory_export.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(memory.export_text())
        self._mem_status.value = f"Exported to {out}"
        self.page.update()

    def _mem_clear(self):
        from brain import memory
        n = memory.clear()
        self._mem_status.value = f"Cleared {n} memories"
        self._render_memory()
        self.page.update()
        self.log_activity("Memory cleared")

    # ------------------------------------------------------------------
    # Console view — structured event log (core/events.py)
    # ------------------------------------------------------------------

    _SEV_COLOR = {"debug": MUTED, "info": ACCENT2, "warning": AMBER,
                  "error": RED, "critical": RED}

    def _view_console(self):
        from core import events
        self._ev_status = ft.Text("", size=11, color=MUTED)
        self._policy_dd = ft.Dropdown(
            label="Quality profile", width=170, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER, value="")
        self._gov_status = ft.Text("", size=10, color=MUTED,
                                   font_family="Consolas")
        self._exec_stats = ft.Text("", size=10, color=MUTED,
                                   font_family="Consolas")
        self._fill_policy_dd()
        self._refresh_governance()
        self._ev_search = ft.TextField(
            label="Filter events", width=260, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            on_change=lambda e: self._render_events(),
            on_submit=lambda e: self._render_events())
        self._ev_severity = ft.Dropdown(
            label="Severity", width=130, dense=True, color=TEXT,
            options=[ft.dropdown.Option("", "All")] + [
                ft.dropdown.Option(s, s.title()) for s in events.SEVERITIES],
            value="", bgcolor=ENTRY, border_color=BORDER,
            on_select=lambda e: self._render_events())
        self._ev_component = ft.Dropdown(
            label="Component", width=160, dense=True, color=TEXT,
            options=[ft.dropdown.Option("", "All")],
            value="", bgcolor=ENTRY, border_color=BORDER,
            on_select=lambda e: self._render_events())
        self._ev_list = ft.Column(spacing=2, scroll=ft.ScrollMode.AUTO,
                                  expand=True)
        self._ev_detail = ft.Column(spacing=6, scroll=ft.ScrollMode.AUTO,
                                    expand=True)
        # populate component filter from the log itself
        try:
            comps = events.components()
            self._ev_component.options = [
                ft.dropdown.Option("", "All")] + [
                ft.dropdown.Option(c, c) for c in comps]
        except Exception:
            pass
        self._render_events()
        return ft.Column([
            ft.Text("Developer Console", size=20, weight=ft.FontWeight.BOLD,
                    color=TEXT),
            ft.Text("Structured event log — secrets are redacted before "
                    "writing; conversation contents are never logged.",
                    size=12, color=MUTED),
            ft.Row([
                self._ev_search, self._ev_severity, self._ev_component,
                self._policy_dd,
                ft.TextButton("Refresh", on_click=lambda e: self._render_events(),
                              style=ft.ButtonStyle(color=ACCENT)),
                ft.TextButton("Export", on_click=lambda e: self._ev_export(),
                              style=ft.ButtonStyle(color=ACCENT)),
                ft.TextButton("Clear", on_click=lambda e: self._ev_clear(),
                              style=ft.ButtonStyle(color=RED)),
                self._ev_status,
            ], spacing=10, wrap=True),
            ft.Row([
                ft.Container(ft.Column([self._ev_list], spacing=2,
                                       scroll=ft.ScrollMode.AUTO,
                                       expand=True),
                             width=560, padding=6,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
                ft.VerticalDivider(width=16, color=BORDER),
                ft.Container(self._ev_detail, expand=True, padding=10,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
            ], spacing=0, expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH, expand=True)

    def _render_events(self):
        from core import events
        evs = events.read_events(
            limit=400,
            severity=self._ev_severity.value or "",
            component=self._ev_component.value or "",
            query=self._ev_search.value or "")
        rows = []
        for e in evs:
            sev = e.get("severity", "info")
            color = self._SEV_COLOR.get(sev, MUTED)
            rows.append(ft.Container(
                ft.Row([
                    ft.Text(e.get("time", "")[11:19], size=10,
                           color=MUTED, font_family="Consolas", width=62),
                    ft.Text(sev[:4].upper(), size=9, color=color,
                           font_family="Consolas", width=42),
                    ft.Text(e.get("component", ""), size=11, color=ACCENT2,
                           width=90, max_lines=1,
                           overflow=ft.TextOverflow.ELLIPSIS),
                    ft.Text(e.get("event", ""), size=11, color=TEXT,
                           expand=True, max_lines=1,
                           overflow=ft.TextOverflow.ELLIPSIS),
                ], spacing=6),
                ink=True, border_radius=4, padding=4,
                on_click=lambda ev, e=e: self._ev_show(e)))
        self._ev_list.controls = rows or [ft.Text(
            "No events yet — they appear as the app runs.",
            size=12, color=MUTED)]
        self._ev_status.value = f"{len(evs)} events"
        try:
            self._ev_list.update()
        except Exception:
            pass

    def _ev_show(self, e):
        import json as _json
        self._ev_detail.controls = [
            ft.Text(f"{e.get('severity', '').upper()} · "
                    f"{e.get('component', '')} · {e.get('time', '')}",
                    size=11, color=self._SEV_COLOR.get(
                        e.get("severity", ""), MUTED),
                    font_family="Consolas"),
            ft.Text(e.get("event", ""), size=13, color=TEXT,
                    weight=ft.FontWeight.BOLD, selectable=True),
        ]
        if e.get("detail"):
            self._ev_detail.controls.append(ft.Text(
                e["detail"], size=12, color=MUTED, selectable=True))
        if e.get("data"):
            self._ev_detail.controls.append(ft.Text(
                _json.dumps(e["data"], indent=2, ensure_ascii=False)[:2000],
                size=10, color=ACCENT2, font_family="Consolas",
                selectable=True))
        try:
            self._ev_detail.update()
        except Exception:
            pass

    def _ev_export(self):
        from core import events
        out = str(paths.DATA_DIR / "event_log_export.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(events.export_text())
        self._ev_status.value = f"Exported to {out}"
        self.page.update()

    def _fill_policy_dd(self):
        try:
            from brain import policies
            profs = policies.all_profiles()
            cur = policies.active()
            self._policy_dd.options = [
                ft.dropdown.Option(k, v["label"]) for k, v in profs.items()]
            self._policy_dd.value = cur
            self._policy_dd.on_select = lambda e: self._policy_changed()
        except Exception:
            pass

    def _policy_changed(self):
        try:
            from brain import policies
            policies.set_active(self._policy_dd.value or "balanced")
            self.log_activity(f"Quality profile → "
                              f"{self._policy_dd.value}")
            self._toast(f"Profile: {policies.describe()}")
            self._refresh_governance()
        except Exception as e:
            self._toast(f"Profile change failed: {e}", error=True)

    def _refresh_governance(self):
        try:
            from core import governor
            from brain import execution
            st = governor.status()
            lanes = ", ".join(f"{n}:{l['active']}"
                              for n, l in st["lanes"].items()) or "idle"
            self._gov_status.value = (
                f"governor {'PAUSED' if st['paused'] else 'run'} · "
                f"mem {st['in_use_mb']}/{st['budget_mb']}MB · {lanes}")
            es = execution.stats(hours=24)
            avg = es.get("avg_latency_ms")
            self._exec_stats.value = (
                f"24h: {es['total']} reqs · {es['ok']} ok · "
                f"avg {avg if avg is not None else '—'}ms")
        except Exception:
            pass
        try:
            self.page.update()
        except Exception:
            pass

    def _ev_clear(self):
        from core import events
        n = events.clear()
        self._ev_status.value = f"Cleared log ({n} bytes)"
        self._render_events()
        self.page.update()
        try:
            events.info("console", "log_cleared")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Monitor view — live hardware metrics (real samples only)
    # ------------------------------------------------------------------

    def _metric_card(self, title):
        val = ft.Text("—", size=20, weight=ft.FontWeight.BOLD, color=TEXT)
        bar = ft.ProgressBar(value=0, color=ACCENT, bgcolor=ENTRY,
                             height=6, border_radius=3)
        note = ft.Text("", size=10, color=MUTED)
        card = ft.Container(
            ft.Column([ft.Text(title, size=11, color=MUTED),
                       ft.Row([val, note], spacing=8), bar],
                      spacing=6),
            padding=12, border=ft.Border.all(1, BORDER), border_radius=8,
            bgcolor=PANEL, width=210)
        return card, val, bar, note

    def _view_monitor(self):
        from compute import monitor
        self._mon_paused = False
        self._mon_devices = self._compute.devices()
        self._mon_status = ft.Text("Starting sampler...", size=11,
                                   color=MUTED)
        self._mon_pause_btn = ft.TextButton(
            "Pause", on_click=lambda e: self._mon_toggle_pause(),
            style=ft.ButtonStyle(color=ACCENT))

        cpu_card, self._mon_cpu_val, self._mon_cpu_bar, _ = \
            self._metric_card("CPU")
        ram_card, self._mon_ram_val, self._mon_ram_bar, _ = \
            self._metric_card("System RAM")
        self._mon_overview = ft.Row([cpu_card, ram_card], spacing=12)

        self._mon_gpu_col = ft.Column(spacing=8)
        self._mon_render_gpus()
        # kick an immediate sample so the page isn't empty
        threading.Thread(target=self._mon_sample_once, daemon=True).start()

        return ft.Column([
            ft.Text("Hardware Monitor", size=20, weight=ft.FontWeight.BOLD,
                    color=TEXT),
            ft.Text("Live samples every 2s. Metrics that can't be measured "
                    "are labeled unavailable — nothing is estimated.",
                    size=12, color=MUTED),
            ft.Row([self._mon_pause_btn, self._mon_status], spacing=12),
            self._mon_overview,
            ft.Text("Detected GPUs", size=13, weight=ft.FontWeight.BOLD,
                    color=ACCENT),
            self._mon_gpu_col,
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _mon_render_gpus(self):
        self._mon_gpu_cards = {}
        rows = []
        for d in self._mon_devices:
            kind = ("iGPU" if d.is_integrated else
                    "dGPU" if d.is_integrated is False else "GPU")
            title = f"{d.name} · {d.vendor} · {kind}"
            card, val, bar, note = self._metric_card(title)
            # second bar for memory
            mem_bar = ft.ProgressBar(value=0, color=ACCENT2, bgcolor=ENTRY,
                                     height=6, border_radius=3)
            mem_lbl = ft.Text("mem —", size=10, color=MUTED)
            card.content.controls.extend([
                ft.Row([mem_lbl, note], spacing=8), mem_bar])
            self._mon_gpu_cards[d.device_id] = {
                "val": val, "bar": bar, "mem_bar": mem_bar,
                "mem_lbl": mem_lbl, "note": note}
            rows.append(card)
        self._mon_gpu_col.controls = rows or [ft.Text(
            "No GPUs detected — CPU-only system.", size=12, color=MUTED)]

    def _mon_toggle_pause(self):
        self._mon_paused = not self._mon_paused
        self._mon_pause_btn.content = "Resume" if self._mon_paused else "Pause"
        self._mon_status.value = ("Paused" if self._mon_paused
                                  else "Resumed")
        self.page.update()

    def _mon_sample_once(self):
        from compute import monitor
        try:
            data = monitor.sample(self._mon_devices)
            self._mon_apply(data)
        except Exception as e:
            self._mon_status.value = f"Sampler error: {e}"
        try:
            self.page.update()
        except Exception:
            pass

    def _mon_apply(self, data):
        import datetime
        cpu = data.get("cpu_percent")
        ram = data.get("ram_percent")
        self._mon_cpu_val.value = f"{cpu:.0f}%" if cpu is not None else "n/a"
        self._mon_cpu_bar.value = (cpu or 0) / 100
        self._mon_ram_val.value = f"{ram:.0f}%" if ram is not None else "n/a"
        self._mon_ram_bar.value = (ram or 0) / 100
        for g in data.get("gpus", []):
            card = self._mon_gpu_cards.get(g.get("device_id", ""))
            if card is None:
                continue
            if g.get("util") is not None:
                card["val"].value = f"{g['util']:.0f}%"
                card["bar"].value = g["util"] / 100
            else:
                card["val"].value = "unavailable"
                card["bar"].value = 0
            if g.get("mem_total_mb"):
                card["mem_lbl"].value = (
                    f"mem {g['mem_used_mb']:.0f}/{g['mem_total_mb']:.0f} MB")
                card["mem_bar"].value = min(
                    1.0, (g["mem_used_mb"] or 0) / g["mem_total_mb"])
            else:
                card["mem_lbl"].value = "mem shared/unavailable"
                card["mem_bar"].value = 0
            if g.get("temp_c") is not None:
                card["note"].value = f"{g['temp_c']:.0f}°C"
            elif g.get("note"):
                card["note"].value = g["note"]
            else:
                card["note"].value = ""
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        extra = f" · {data.get('sample_ms', 0):.0f} ms" if data.get("sample_ms") else ""
        self._mon_status.value = f"Updated {ts}{extra}"

    async def _monitor_loop(self):
        """Poll hardware metrics while the Monitor tab is visible."""
        from compute import monitor
        while True:
            try:
                if getattr(self, "_view", "") == "monitor" and \
                        not getattr(self, "_mon_paused", True):
                    data = await asyncio.get_running_loop().run_in_executor(
                        None, monitor.sample, self._mon_devices)
                    if getattr(self, "_view", "") == "monitor":
                        self._mon_apply(data)
                        try:
                            self.page.update()
                        except Exception:
                            pass
                await asyncio.sleep(2)
            except Exception:
                await asyncio.sleep(5)

    # ------------------------------------------------------------------
    # Benchmark view — real latency/throughput per model
    # ------------------------------------------------------------------

    def _view_bench(self):
        from brain import benchmark
        self._b_status = ft.Text("", size=12, color=MUTED)
        self._b_model = ft.Dropdown(
            label="Model", width=320, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            options=[ft.dropdown.Option("", "(active default)")])
        self._b_runs = ft.TextField(
            label="Runs", width=80, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER, value="3",
            keyboard_type=ft.KeyboardType.NUMBER)
        self._b_probe = ft.Dropdown(
            label="Probe", width=160, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            options=[
                ft.dropdown.Option("latency", "Latency (short reply)"),
                ft.dropdown.Option("throughput", "Throughput (count to 30)"),
            ], value="latency")
        self._b_results = ft.Column(spacing=4, scroll=ft.ScrollMode.AUTO,
                                    expand=True)
        self._b_history = ft.Column(spacing=2, scroll=ft.ScrollMode.AUTO,
                                    expand=True)
        self._b_fill_models()
        self._render_bench_history()
        return ft.Column([
            ft.Text("Benchmark", size=20, weight=ft.FontWeight.BOLD,
                    color=TEXT),
            ft.Text("Measures real round-trip latency and output "
                    "throughput through the configured provider chain. "
                    "Results persist in DataBase/benchmarks.json.",
                    size=12, color=MUTED),
            ft.Row([
                self._b_model, self._b_runs, self._b_probe,
                ft.FilledButton("Run benchmark",
                                  icon=ft.Icons.PLAY_ARROW,
                                  style=ft.ButtonStyle(
                                      bgcolor=ACCENT, color=ON_ACCENT),
                                  on_click=lambda e: self._bench_run()),
                ft.TextButton("Refresh history",
                              on_click=lambda e: self._render_bench_history(),
                              style=ft.ButtonStyle(color=ACCENT)),
                self._b_status,
            ], spacing=10, wrap=True),
            ft.Row([
                ft.Container(ft.Column([ft.Text("Latest results",
                                                size=13, color=MUTED),
                                        self._b_results], spacing=6),
                             expand=2, padding=12,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
                ft.VerticalDivider(width=16, color=BORDER),
                ft.Container(ft.Column([ft.Text("History",
                                                size=13, color=MUTED),
                                        self._b_history], spacing=4),
                             expand=1, padding=12,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
            ], spacing=0, expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH, expand=True)

    def _b_fill_models(self):
        try:
            from brain import model_manager
            names = sorted({m["name"] for m in model_manager.local_models()}
                           | {m["name"] for m in model_manager.cloud_models()})
            self._b_model.options = [
                ft.dropdown.Option("", "(active default)")] + [
                ft.dropdown.Option(n, n) for n in names]
        except Exception:
            pass

    def _bench_run(self):
        from brain import benchmark
        try:
            runs = max(1, min(10, int(self._b_runs.value or "3")))
        except ValueError:
            runs = 3
        model = self._b_model.value or ""
        probe = self._b_probe.value or "latency"
        self._b_status.value = "Benchmarking…"
        self._b_results.controls = [ft.Text("Running…", color=MUTED)]
        try:
            self._b_results.update()
        except Exception:
            pass

        def work():
            return benchmark.run_benchmark(model=model, runs=runs,
                                           probe=probe)

        def done(t):
            res = t.result()
            if res.get("avg_seconds") is None:
                self._b_status.value = f"Failed: {res.get('error', '?')}"
            else:
                self._b_status.value = (f"Done: {res['model']} "
                                        f"{res['avg_seconds']}s avg "
                                        f"({res['runs']} runs)")
            self._render_bench_result(res)
            self._render_bench_history()
            try:
                self.page.update()
            except Exception:
                pass

        from core import async_tasks as _tasks

        async def _run():
            try:
                return await asyncio.wrap_future(
                    _tasks.submit("bench", work))
            except Exception as e:
                return {"model": model, "probe": probe, "runs": 0,
                        "avg_seconds": None, "min_seconds": None,
                        "max_seconds": None, "chars_per_second": 0,
                        "timestamp": "", "error": str(e)[:300]}

        self.page.run_task(_run).add_done_callback(done)

    def _render_bench_result(self, res):
        color = RED if res.get("error") and not res.get("avg_seconds") \
            else GREEN
        self._b_results.controls = [
            ft.Text(f"{res['model']} — {res['probe']}",
                    size=13, color=TEXT, weight=ft.FontWeight.BOLD),
            ft.Row([
                self._bench_stat("Avg", f"{res['avg_seconds']}s"
                                 if res.get("avg_seconds") else "—"),
                self._bench_stat("Min", f"{res['min_seconds']}s"
                                 if res.get("min_seconds") else "—"),
                self._bench_stat("Max", f"{res['max_seconds']}s"
                                 if res.get("max_seconds") else "—"),
                self._bench_stat("Chars/s",
                                 f"{res.get('chars_per_second', 0)}"),
                self._bench_stat("Runs", str(res.get("runs", 0))),
            ], spacing=18),
            ft.Text(res.get("timestamp", ""), size=10, color=MUTED),
        ]
        if res.get("error"):
            self._b_results.controls.append(
                ft.Text(f"Error: {res['error']}", size=11, color=RED))
        try:
            self._b_results.update()
        except Exception:
            pass

    def _bench_stat(self, label, value):
        return ft.Column([
            ft.Text(value, size=15, color=ACCENT2,
                   font_family="Consolas"),
            ft.Text(label, size=10, color=MUTED),
        ], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.CENTER)

    def _render_bench_history(self):
        from brain import benchmark
        try:
            rows = benchmark.history(limit=30)
        except Exception:
            rows = []
        self._b_history.controls = [
            ft.Text(f"{r.get('timestamp','')[5:16]}  "
                    f"{r.get('model','?')[:22]:22}  "
                    f"{r.get('avg_seconds') or '—':>7}s  "
                    f"{r.get('probe','')}",
                    size=10, color=MUTED if not r.get("error") else RED,
                    font_family="Consolas", selectable=True)
            for r in rows] or [ft.Text("No benchmarks yet.",
                                       size=11, color=MUTED)]
        try:
            self._b_history.update()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Workflows view — saved automation sequences (core/workflows.py)
    # ------------------------------------------------------------------

    def _view_flows(self):
        from core import workflows
        self._flow_list = ft.Column(spacing=4, scroll=ft.ScrollMode.AUTO,
                                    expand=True)
        self._flow_detail = ft.Column(spacing=6, scroll=ft.ScrollMode.AUTO,
                                      expand=True)
        self._flow_status = ft.Text("", size=11, color=MUTED)
        self._render_flows()
        return ft.Column([
            ft.Row([
                ft.Text("Workflows", size=20, weight=ft.FontWeight.BOLD,
                        color=TEXT),
                ft.Container(expand=True),
                ft.FilledButton("New workflow", icon=ft.Icons.ADD,
                                  style=ft.ButtonStyle(
                                      bgcolor=ACCENT, color=ON_ACCENT),
                                  on_click=lambda e: self._flow_edit(None)),
            ]),
            ft.Text("Saved sequences of commands, run through the normal "
                    "pipeline. Use {{step_0}}, {{step_1}}… in later steps "
                    "to reuse earlier replies.", size=12, color=MUTED),
            ft.Row([
                ft.Container(ft.Column([self._flow_list], spacing=4,
                                       scroll=ft.ScrollMode.AUTO,
                                       expand=True),
                             width=380, padding=8,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
                ft.VerticalDivider(width=16, color=BORDER),
                ft.Container(ft.Column([self._flow_detail,
                                        self._flow_status], spacing=8),
                             expand=True, padding=10,
                             border=ft.Border.all(1, BORDER),
                             border_radius=8, bgcolor=PANEL),
            ], spacing=0, expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START),
        ], spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH, expand=True)

    def _render_flows(self):
        from core import workflows
        rows = []
        for w in workflows.list_workflows():
            rows.append(ft.Container(
                ft.Column([
                    ft.Text(w["name"], size=13, color=TEXT,
                           weight=ft.FontWeight.W_600),
                    ft.Text(f"{len(w.get('steps', []))} steps · "
                            f"{w.get('runs', 0)} runs · "
                            f"{w.get('last_status', 'never run')}",
                            size=10, color=MUTED),
                ], spacing=2),
                ink=True, border_radius=6, padding=8,
                border=ft.Border.all(1, BORDER),
                on_click=lambda e, n=w["name"]: self._flow_show(n)))
        self._flow_list.controls = rows or [ft.Text(
            "No workflows yet — create one to automate command sequences.",
            size=12, color=MUTED)]
        try:
            self._flow_list.update()
        except Exception:
            pass

    def _flow_show(self, name):
        from core import workflows
        w = workflows.get(name)
        self._flow_detail.controls = []
        if not w:
            try:
                self._flow_detail.update()
            except Exception:
                pass
            return
        self._flow_detail.controls = [
            ft.Text(w["name"], size=15, color=TEXT,
                    weight=ft.FontWeight.BOLD),
            ft.Text(w.get("description") or "(no description)",
                    size=11, color=MUTED),
            ft.Text(f"Created {w.get('created','?')} · "
                    f"{w.get('runs',0)} runs · last: "
                    f"{w.get('last_status','never')}", size=10, color=MUTED),
        ]
        sched = w.get("schedule") or {}
        if sched:
            try:
                from core import scheduler
                nxt = scheduler.next_run_for(w)
            except Exception:
                nxt = None
            label = (f"every {sched.get('minutes')} min"
                     if sched.get("kind") == "interval"
                     else f"daily {sched.get('time','')}")
            self._flow_detail.controls.append(ft.Text(
                f"Schedule: {label} · next run: {nxt or '—'}",
                size=10, color=ACCENT2, font_family="Consolas"))
        for i, s in enumerate(w.get("steps", [])):
            self._flow_detail.controls.append(ft.Text(
                f"{i + 1}. {s}", size=12, color=TEXT,
                font_family="Consolas", selectable=True))
        self._flow_detail.controls.append(ft.Row([
            ft.FilledButton("Run", icon=ft.Icons.PLAY_ARROW,
                              style=ft.ButtonStyle(bgcolor=ACCENT,
                                                   color=ON_ACCENT),
                              on_click=lambda e: self._flow_run(name)),
            ft.TextButton("Edit", on_click=lambda e: self._flow_edit(w),
                          style=ft.ButtonStyle(color=ACCENT)),
            ft.TextButton("Export", on_click=lambda e: self._flow_export(w),
                          style=ft.ButtonStyle(color=ACCENT)),
            ft.TextButton("Delete", on_click=lambda e: self._flow_delete(w),
                          style=ft.ButtonStyle(color=RED)),
        ], spacing=6))
        try:
            self._flow_detail.update()
        except Exception:
            pass

    def _flow_edit(self, wf):
        from core import workflows
        name_f = ft.TextField(label="Name", value=(wf or {}).get("name", ""),
                              dense=True, color=TEXT, bgcolor=ENTRY,
                              border_color=BORDER, width=300)
        desc_f = ft.TextField(label="Description (optional)",
                              value=(wf or {}).get("description", ""),
                              dense=True, color=TEXT, bgcolor=ENTRY,
                              border_color=BORDER, width=300)
        steps_f = ft.TextField(
            label="Steps — one command per line",
            value="\n".join((wf or {}).get("steps", [])),
            dense=True, color=TEXT, bgcolor=ENTRY, border_color=BORDER,
            width=460, min_lines=6, max_lines=14)
        sched = (wf or {}).get("schedule") or {}
        self._sched_kind = ft.Dropdown(
            label="Schedule", width=140, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            options=[
                ft.dropdown.Option("manual", "Manual only"),
                ft.dropdown.Option("interval", "Every N minutes"),
                ft.dropdown.Option("daily", "Daily at time"),
            ], value=sched.get("kind") or "manual")
        self._sched_minutes = ft.TextField(
            label="Minutes", width=90, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            value=str(sched.get("minutes", 60)),
            keyboard_type=ft.KeyboardType.NUMBER,
            visible=sched.get("kind") == "interval")
        self._sched_time = ft.TextField(
            label="HH:MM", width=90, dense=True, color=TEXT,
            bgcolor=ENTRY, border_color=BORDER,
            value=sched.get("time", "08:00"),
            visible=sched.get("kind") == "daily")

        def _sched_changed(e):
            k = self._sched_kind.value
            self._sched_minutes.visible = k == "interval"
            self._sched_time.visible = k == "daily"
            try:
                self.page.update()
            except Exception:
                pass
        self._sched_kind.on_select = _sched_changed
        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Text("Workflow", color=TEXT),
            content=ft.Column([name_f, desc_f, steps_f,
                               ft.Row([self._sched_kind,
                                       self._sched_minutes,
                                       self._sched_time], spacing=8)],
                              spacing=10, tight=True),
            actions=[
                ft.TextButton("Cancel",
                              on_click=lambda e: self._close_dlg(dlg)),
                ft.FilledButton("Save",
                                  style=ft.ButtonStyle(bgcolor=ACCENT,
                                                       color=ON_ACCENT),
                                  on_click=lambda e: self._flow_save(
                                      dlg, name_f, desc_f, steps_f)),
            ])
        self.page.show_dialog(dlg)

    def _close_dlg(self, dlg):
        try:
            dlg.open = False
            self.page.update()
        except Exception:
            pass

    def _flow_save(self, dlg, name_f, desc_f, steps_f):
        from core import workflows
        sched = {}
        k = getattr(self, "_sched_kind", None) and self._sched_kind.value
        if k == "interval":
            try:
                sched = {"kind": "interval",
                         "minutes": int(self._sched_minutes.value or "60")}
            except ValueError:
                self._flow_status.value = "Interval must be a number"
                try:
                    self._flow_status.update()
                except Exception:
                    pass
                return
        elif k == "daily":
            sched = {"kind": "daily",
                     "time": (self._sched_time.value or "08:00").strip()}
        steps = [s for s in (steps_f.value or "").splitlines() if s.strip()]
        try:
            w = workflows.save(name_f.value or "", steps,
                               desc_f.value or "", schedule=sched)
        except ValueError as e:
            self._flow_status.value = f"Error: {e}"
            try:
                self._flow_status.update()
            except Exception:
                pass
            return
        self._close_dlg(dlg)
        self._render_flows()
        self._flow_show(w["name"])
        self.page.update()

    def _flow_run(self, name):
        from core import workflows
        self._flow_status.value = f"Running '{name}'…"
        try:
            self._flow_status.update()
        except Exception:
            pass

        def work():
            return workflows.run(name, handle=handle_command)

        def done(t):
            res = t.result()
            if res.get("ok"):
                self._flow_status.value = (f"'{name}' completed "
                                           f"({len(res['steps'])} steps)")
            else:
                self._flow_status.value = f"'{name}' failed: {res.get('error')}"
            self.log_activity(f"Workflow '{name}': "
                         f"{'ok' if res.get('ok') else res.get('error')}")
            self._render_flows()
            self._flow_show(name)
            try:
                self.page.update()
            except Exception:
                pass

        from core import async_tasks as _tasks

        async def _run():
            try:
                return await asyncio.wrap_future(
                    _tasks.submit("workflow", work))
            except Exception as e:
                return {"ok": False, "error": str(e)[:300],
                        "steps": [], "workflow": name}

        self.page.run_task(_run).add_done_callback(done)

    def _flow_export(self, wf):
        import json as _json
        from core import workflows
        out = str(paths.DATA_DIR / f"workflow_{wf['name']}.json")
        with open(out, "w", encoding="utf-8") as f:
            f.write(workflows.export(wf["name"]))
        self._flow_status.value = f"Exported to {out}"
        try:
            self._flow_status.update()
        except Exception:
            pass

    def _flow_delete(self, wf):
        from core import workflows
        workflows.delete(wf["name"])
        self._flow_detail.controls = []
        self._flow_status.value = f"Deleted '{wf['name']}'"
        self._render_flows()
        self.page.update()

    # ------------------------------------------------------------------
    # Hardware acceleration view
    # ------------------------------------------------------------------

    _AVAIL_ICON = {
        "available": ("●", "#4ade80"),
        "no_hardware": ("○", MUTED),
        "missing_dependency": ("◐", "#fbbf24"),
        "unsupported": ("✕", "#f87171"),
        "error": ("!", "#f87171"),
    }

    def _view_hardware(self):
        s = compute_settings.load()
        self._h_mode.value = s["mode"]
        self._h_runtime.value = s["runtime"]
        try:
            self._h_threads.value = str(s["cpu_threads"] or "")
        except Exception:
            self._h_threads.value = ""
        self._h_fallback.value = s["fallback_to_cpu"]
        self._h_status.value = f"Saved: {compute_settings.describe(s)}"
        self._h_diag.value = ""
        self._h_devinfo.controls = []
        # dropdowns are populated by the background scan in _scan_hardware
        self._scan_hardware()
        return ft.Column([
            ft.Text("Hardware Acceleration", size=20,
                    weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Configure GPU backends for local inference. "
                    "Cloud API routing is managed in API Settings.",
                    size=12, color=MUTED),
            ft.Container(
                ft.Column([
                    ft.Text("Compute Mode", size=13,
                            weight=ft.FontWeight.BOLD, color=ACCENT),
                    ft.Text("Auto picks the best usable backend; Manual "
                            "honours your selection; CPU only disables "
                            "GPU acceleration.", size=11, color=MUTED),
                    ft.Row([self._h_mode, self._h_backend, self._h_device],
                           spacing=12, wrap=True),
                    ft.Row([self._h_runtime, self._h_threads,
                            self._h_fallback], spacing=12, wrap=True),
                ], spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8,
                padding=10, bgcolor=PANEL),
            ft.Container(
                ft.Column([
                    ft.Text("Detected Hardware", size=13,
                            weight=ft.FontWeight.BOLD, color=ACCENT),
                    self._h_devinfo,
                ], spacing=6,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8,
                padding=10, bgcolor=PANEL),
            ft.Container(
                ft.Column([
                    ft.Text("Backend Status", size=13,
                            weight=ft.FontWeight.BOLD, color=ACCENT),
                    self._h_diag,
                ], spacing=6,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8,
                padding=10, bgcolor=PANEL),
            ft.Row([
                ft.FilledButton("Save", on_click=lambda e: self._save_hardware(),
                                bgcolor=ACCENT, color=ON_ACCENT),
                ft.TextButton("Rescan", on_click=lambda e: self._scan_hardware(),
                              style=ft.ButtonStyle(color=ACCENT)),
                ft.TextButton("Probe Runtimes",
                              on_click=lambda e: self._probe_runtimes(),
                              style=ft.ButtonStyle(color=ACCENT)),
                ft.TextButton("Ollama GPU Launcher",
                              on_click=lambda e: self._gen_ollama_launcher(),
                              style=ft.ButtonStyle(color=ACCENT)),
                ft.FilledButton("Apply & Start Ollama",
                                on_click=lambda e: self._apply_runtime(),
                                bgcolor=ACCENT, color=ON_ACCENT),
                self._h_reset_btn,
                self._h_status,
            ], spacing=12, wrap=True),
        ], spacing=14,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _populate_hardware_controls(self):
        """Fill backend/device dropdowns from cached scan results."""
        try:
            statuses = self._compute.backend_statuses()
        except Exception:
            return
        opts = [ft.dropdown.Option("auto", "Auto")]
        for st in statuses:
            icon, color = self._AVAIL_ICON.get(st.availability.value,
                                               ("?", MUTED))
            suffix = "" if st.is_usable else f" — {st.availability.value.replace('_', ' ')}"
            opts.append(ft.dropdown.Option(
                st.kind.value, f"{icon} {st.label}{suffix}"))
        self._h_backend.options = opts
        # device list comes from the currently selected backend, else all GPUs
        sel_backend = self._h_backend.value or "auto"
        devices = []
        if sel_backend != "auto":
            st = self._compute.status_for(sel_backend)
            devices = st.devices if st else []
        else:
            devices = self._compute.devices()
        devices = [d for d in devices if d.vendor != "CPU"]
        dev_opts = [ft.dropdown.Option("", "Auto / default")]
        for d in devices:
            kind = "iGPU" if d.is_integrated else (
                "dGPU" if d.is_integrated is False else "GPU")
            dev_opts.append(ft.dropdown.Option(
                d.device_id,
                f"{d.name} ({kind}, {d.vendor}, {d.memory_label})"))
        self._h_device.options = dev_opts
        saved = compute_settings.load()
        if self._h_backend.value is None:
            self._h_backend.value = saved["backend"]
        if self._h_device.value is None:
            self._h_device.value = saved["device_id"]

    def _scan_hardware(self):
        self._h_status.value = "Scanning hardware..."
        self.page.update()

        def work():
            try:
                self._compute.refresh(force=True)
                infos = self._compute.probe_runtimes()
                self._populate_hardware_controls()
                self._h_devinfo.controls = self._device_rows()
                self._h_diag.value = self._diag_text(infos)
                self.page.update()
            except Exception as e:
                self._h_status.value = f"Scan failed: {e}"
                try:
                    self.page.update()
                except Exception:
                    pass
        threading.Thread(target=work, daemon=True).start()

    def _device_rows(self):
        rows = []
        for d in self._compute.devices():
            kind = ("Integrated" if d.is_integrated else
                    "Discrete" if d.is_integrated is False else "Unknown")
            rows.append(ft.Text(
                f"{d.name} — {d.vendor} · {kind} · {d.memory_label}"
                + (f" · driver {d.driver_version}" if d.driver_version else ""),
                size=12, color=TEXT))
        if not rows:
            rows.append(ft.Text("No GPUs detected (CPU-only system or "
                                "detection unavailable).", size=12,
                                color=MUTED))
        return rows

    def _diag_text(self, runtime_infos):
        lines = []
        for st in self._compute.backend_statuses():
            icon, color = self._AVAIL_ICON.get(st.availability.value,
                                               ("?", MUTED))
            state = "usable" if st.is_usable else st.availability.value
            lines.append(f"{icon} {st.label}: {state} — {st.detail}")
            for d in st.diagnostics:
                lines.append(f"    · {d}")
        for info in runtime_infos:
            mark = "up" if info.reachable else "down"
            sel = " (device selection: runtime-managed)" \
                if not info.supports_device_selection else ""
            lines.append(f"◆ {info.name} {mark}: {info.detail}{sel}")
        det = self._compute.diagnostics().get("detector", [])
        for d in det:
            lines.append(f"    · {d}")
        return "\n".join(lines) or "No diagnostics available."

    def _save_hardware(self):
        try:
            threads = int(self._h_threads.value or 0)
        except ValueError:
            threads = 0
        data = compute_settings.save({
            "mode": self._h_mode.value or "auto",
            "backend": self._h_backend.value or "auto",
            "device_id": self._h_device.value or "",
            "runtime": self._h_runtime.value or "auto",
            "cpu_threads": threads,
            "fallback_to_cpu": bool(self._h_fallback.value),
        })
        self._h_reset_armed = False
        self._h_reset_btn.content = "Reset to Defaults"
        # Honest feedback: prefs are stored now; a running Ollama keeps its
        # launch-time GPU env, so device changes need the generated .bat.
        self._h_status.value = (
            f"Saved — {compute_settings.describe(data)} · "
            "applies on next launch (restart Ollama via "
            "start_ollama_gpu.bat for device changes)")
        self.page.update()
        self.log_activity(f"Compute settings saved: "
                          f"{compute_settings.describe(data)}")
        try:
            from core import events
            events.info("settings", "compute_saved",
                        compute_settings.describe(data))
        except Exception:
            pass

    def _reset_hardware(self):
        """Two-click confirm: first click arms, second restores defaults."""
        if not self._h_reset_armed:
            self._h_reset_armed = True
            self._h_reset_btn.content = "Click again to confirm reset"
            self._h_status.value = "Reset will restore Auto / CPU fallback defaults."
            self.page.update()
            return
        self._h_reset_armed = False
        self._h_reset_btn.content = "Reset to Defaults"
        data = compute_settings.reset()
        # reflect defaults in the controls immediately
        self._nav("hardware")
        self._h_status.value = (f"Defaults restored — {compute_settings.describe(data)} "
                                "· takes effect on next launch")
        self.page.update()
        self.log_activity("Compute settings reset to defaults")

    def _probe_runtimes(self):
        self._h_status.value = "Probing runtimes..."
        self.page.update()

        def work():
            infos = self._compute.probe_runtimes()
            rt_lines = "\n".join(
                f"{'up' if i.reachable else 'down'}: {i.name} — {i.detail}"
                for i in infos)
            self._h_diag.value = (self._h_diag.value + "\n\n" + rt_lines
                                  if self._h_diag.value else rt_lines)
            self._h_status.value = "Runtime probe complete"
            try:
                self.page.update()
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _gen_ollama_launcher(self):
        self._save_hardware()  # launcher must reflect current selections
        try:
            path = self._compute.ollama_launcher(
                str(paths.DATA_DIR / "start_ollama_gpu.bat"))
            self._h_status.value = f"Launcher written: {path}"
            self.log_activity(f"Ollama GPU launcher written: {path}")
        except Exception as e:
            self._h_status.value = f"Launcher failed: {e}"
        self.page.update()

    def _apply_runtime(self):
        """Save current widget values, regenerate the launcher, and start
        Ollama with the configured device restrictions if it is offline."""
        self._save_hardware()
        self._h_status.value = "Applying compute settings..."
        self.page.update()

        def work():
            try:
                info = self._compute.apply_saved()
                ok, msg = self._compute.start_ollama()
                self._h_status.value = msg
                self.log_activity(f"Compute apply: {msg}")
                try:
                    from core import events
                    events.info("compute", "runtime_apply", msg)
                except Exception:
                    pass
            except Exception as e:
                self._h_status.value = f"Apply failed: {e}"
            try:
                self.page.update()
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # Profile view
    # ------------------------------------------------------------------

    def _view_profile(self):
        p = load_profile()
        for k, f in self._p_fields.items():
            f.value = str(p.get(k, ""))
        self._p_about.value = p.get("about", "")
        self._m_folder.value = p.get("music_folder", "")
        self._m_platform.value = p.get("music_platform") or "youtube_music"
        self._m_source.value = p.get("music_source") or "local_first"
        self._contacts = [dict(c) for c in p.get("contacts", [])]
        self._render_contacts()
        self._p_status.value = ""
        self._music_platform_changed()
        return ft.Column([
            ft.Text("Profile", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Cortex remembers these details in every prompt.",
                    size=12, color=MUTED),
            ft.Container(
                ft.Column([
                    ft.Text("Personal Details", size=13,
                            weight=ft.FontWeight.BOLD, color=ACCENT),
                    ft.Row(list(self._p_fields.values()), wrap=True,
                           spacing=12, run_spacing=8),
                    self._p_about,
                ], spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
            ft.Container(
                ft.Column([
                    ft.Text("Music Settings", size=13,
                            weight=ft.FontWeight.BOLD, color=ACCENT),
                    ft.Text("Folder is searched first; if the song isn't "
                            "there, it opens on the chosen platform.",
                            size=11, color=MUTED),
                    ft.Row([self._m_folder, self._browse_btn], spacing=8),
                    ft.Row([self._m_platform, self._m_source], spacing=12),
                    self._m_app_status,
                ], spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
            ft.Container(
                ft.Column([
                    ft.Text("Contacts", size=13, weight=ft.FontWeight.BOLD,
                            color=ACCENT),
                    ft.Text("Say 'email <name>' or 'call <name>' and "
                            "Cortex uses these details.", size=11, color=MUTED),
                    ft.Row([self._c_name, self._c_phone, self._c_email,
                            ft.FilledButton("Add", on_click=lambda e: self._add_contact(),
                                            bgcolor=ACCENT, color=ON_ACCENT)],
                           spacing=8),
                    self._contacts_list,
                    self._contacts_status,
                ], spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                border=ft.Border.all(1, BORDER), border_radius=8, padding=10,
                bgcolor=PANEL),
            ft.Row([
                ft.FilledButton("Save Profile", on_click=lambda e: self._save_profile(),
                                bgcolor=ACCENT, color=ON_ACCENT),
                self._p_status,
            ], spacing=12),
        ], spacing=14, scroll=ft.ScrollMode.AUTO,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _save_profile(self):
        data = {k: f.value or "" for k, f in self._p_fields.items()}
        data["about"] = self._p_about.value or ""
        data["music_folder"] = (self._m_folder.value or "").strip()
        data["music_platform"] = self._m_platform.value or "youtube_music"
        data["music_source"] = self._m_source.value or "local_first"
        data["contacts"] = [dict(c) for c in self._contacts]
        data["preferences"] = self._p.get("preferences", {})
        data["custom_commands"] = self._p.get("custom_commands", [])
        try:
            save_profile(data)
            self._p = load_profile()
            on_profile_updated()
            self._p_status.value = "Saved — Cortex has learned your details."
        except Exception as e:
            self._p_status.value = f"Error: {e}"
        self.page.update()

    # -- contacts ----------------------------------------------------

    def _render_contacts(self):
        self._contacts_list.controls.clear()
        for i, c in enumerate(self._contacts):
            bits = [c.get("name", "")] + [x for x in
                   (c.get("phone"), c.get("email")) if x]
            self._contacts_list.controls.append(ft.Row([
                ft.Text(" — ".join(bits), size=12, color=TEXT, expand=True),
                ft.TextButton("Remove", on_click=lambda e, i=i: self._remove_contact(i),
                              style=ft.ButtonStyle(color=MUTED)),
            ], spacing=8))
        if not self._contacts:
            self._contacts_list.controls.append(
                ft.Text("No contacts yet.", size=11, color=MUTED, italic=True))
        try:
            self._contacts_list.update()
        except Exception:
            pass

    def _add_contact(self):
        name = (self._c_name.value or "").strip()
        if not name:
            self._contacts_status.value = "Name is required."
            self.page.update()
            return
        self._contacts.append({
            "name": name,
            "phone": (self._c_phone.value or "").strip(),
            "email": (self._c_email.value or "").strip(),
        })
        self._c_name.value = self._c_phone.value = self._c_email.value = ""
        self._contacts_status.value = "Contact added — hit Save Profile."
        self._render_contacts()
        self.page.update()

    def _remove_contact(self, i):
        if 0 <= i < len(self._contacts):
            del self._contacts[i]
            self._contacts_status.value = "Contact removed — hit Save Profile."
            self._render_contacts()
            self.page.update()

    def _browse_music_folder(self):
        """Open a native folder picker on a worker thread (it blocks)."""
        self._browse_btn.disabled = True
        self._browse_btn.content = "Pick..."
        self.page.update()

        def work():
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            try:
                folder = filedialog.askdirectory(parent=root) or ""
            finally:
                root.destroy()
            asyncio.run_coroutine_threadsafe(self._folder_picked(folder), self._loop)

        threading.Thread(target=work, daemon=True).start()

    # -- mini player -------------------------------------------------

    async def _player_loop(self):
        """Keep the sidebar mini player in sync with the music player.

        Heavy refresh (title, progress, up-next) runs once a second; the
        dancing-ring/title animation ticks at ~10 fps. Any exception is
        swallowed so the loop can never die silently.
        """
        tick = 0
        while True:
            try:
                await asyncio.sleep(0.05)
                tick += 1
                if tick % 20 == 0:
                    self._update_player_box()
                self._animate_player()
            except Exception:
                await asyncio.sleep(0.5)

    def _sync_player(self):
        """Push mini-player changes — control-level update is the reliable
        path; page.update() is kept as a fallback for older layouts."""
        try:
            self.player_box.update()
        except Exception:
            pass

    def _animate_player(self):
        """~10 fps animation for the mini player.

        The ring of bars follows a pseudo-spectrum derived from the
        playback position — it freezes when paused and dances to the wall
        clock for external playback. Also drives the progress pill and the
        title pulse.
        """
        info = music_auto.now_playing()
        if info is None:
            if self.player_box.visible or getattr(self, "_viz_playing", False):
                self.player_box.visible = False
                self._viz_playing = False
                for bar in self._viz_bars:
                    bar.height = 4
                    bar.opacity = 0.85
                self._progress_fill.width = 0
            self._sync_player()
            return
        was_playing = getattr(self, "_viz_playing", False)
        self._viz_playing = True
        self.player_box.visible = True
        if not was_playing:
            # hidden -> visible transition needs a player_box-level patch
            self._sync_player()
        # real speaker peak when available; simulated spectrum otherwise
        if not getattr(self, "_meter_started", False):
            audio_level.start()
            self._meter_started = True
        level = audio_level.current()
        pos = info.get("pos")
        t = pos if pos is not None else time.monotonic()
        paused = bool(info.get("paused"))
        damp = 0.25 if paused else 1.0

        # --- ring of radial bars (NCS-style) -------------------------
        # Geometry/phases are precomputed — this loop only does arithmetic.
        amp = None if level is None else min(1.0, level * 1.8)
        env = 0.7 + 0.3 * math.sin(t * 1.3)          # slow breathing swell
        sin, cos = math.sin, math.cos
        for i, bar in enumerate(self._viz_bars):
            pseudo = (0.6 * sin(t * 2.4 + self._viz_p1[i])
                      + 0.4 * sin(t * 5.1 + self._viz_p2[i]))
            pseudo = 0.5 + 0.5 * pseudo                # 0..1 texture
            if amp is None:
                v = pseudo * damp * env                # fallback: simulated
            else:
                # real level sets the loudness; pseudo adds per-bar texture
                v = amp * (0.3 + 0.7 * pseudo)
            h = 4 + v * 15
            bar.left = 26.5 + self._viz_cos[i]
            bar.top = 26.5 + self._viz_sin[i] - h / 2
            bar.height = h
            bar.rotate = self._viz_rot[i]
            bar.opacity = 0.4 + 0.6 * min(1.0, v * 1.4)

        # --- progress pill (One UI style) ----------------------------
        dur = info.get("dur")
        if dur:
            frac = min(1.0, max(0.0, (pos or 0) / dur))
            self._progress_fill.width = frac * self._track_w
            txt = f"{self._fmt_time(pos)} / {self._fmt_time(dur)}"
        else:
            self._progress_fill.width = 0
            txt = self._fmt_time(pos) or ""

        # Push only the animated subtrees — much cheaper than a full
        # player_box patch every frame.
        try:
            self._player_viz.update()
            self._progress_fill.update()
        except Exception:
            self._sync_player()
        if txt != self._player_time.value:
            self._player_time.value = txt
            try:
                self._player_time.update()
            except Exception:
                pass

    @staticmethod
    def _fmt_time(seconds):
        try:
            s = max(0, int(seconds))
        except Exception:
            return ""
        return f"{s // 60}:{s % 60:02d}"

    def _update_player_box(self):
        info = music_auto.now_playing()
        self.player_box.visible = info is not None
        if not info:
            self._sync_player()
            return
        self._player_title.value = (f"{info['query']} — {info['label']}")
        if info.get("external"):
            self._player_state.value = "External player"
        else:
            self._player_state.value = "Paused" if info["paused"] else "Playing"
        self._player_toggle.icon = (ft.Icons.PLAY_ARROW
                                    if info["paused"] and not info.get("external")
                                    else ft.Icons.PAUSE)
        # up-next queue — tile rows styled like the Commands tab; the list
        # scrolls inside whatever space the sidebar leaves for it
        nxt = music_auto.up_next(limit=14)
        tiles = []
        for i, (t, th) in enumerate(nxt):
            queue_index = music_auto._QUEUE_POS + 1 + i
            if th:
                art = ft.Container(
                    width=30, height=30, border_radius=6, bgcolor=ENTRY,
                    clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
                    content=ft.Image(src=th, fit=ft.BoxFit.COVER,
                                     width=30, height=30))
            else:
                art = ft.Container(
                    width=30, height=30, border_radius=6, bgcolor=ENTRY,
                    alignment=ft.Alignment.CENTER,
                    content=ft.Icon(ft.Icons.MUSIC_NOTE, size=14,
                                    color=MUTED))
            tiles.append(ft.Container(
                ft.Row([
                    art,
                    ft.Text(t, size=11, color=TEXT, max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS, expand=True),
                ], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                ink=True, border_radius=8, padding=ft.Padding.all(6),
                bgcolor=ENTRY, border=ft.Border.all(1, BORDER),
                on_click=lambda e, qi=queue_index: self._play_upnext(qi)))
        remaining = len(music_auto._QUEUE) - music_auto._QUEUE_POS - 1
        if remaining > len(nxt):
            tiles.append(ft.Text(f"+{remaining - len(nxt)} more queued",
                                 size=9, color=MUTED))
        self._upnext_header.visible = bool(nxt)
        self._upnext_box.controls = tiles
        self._sync_player()

    def _player_toggle_click(self):
        info = music_auto.now_playing()
        if info and info["paused"]:
            music_auto.resume_music()
        elif info:
            music_auto.pause_music()
        self._update_player_box()
        self.page.update()

    def _player_stop_click(self):
        music_auto.stop_music()
        self._update_player_box()
        self.page.update()

    def _player_prev(self):
        self.log_activity(music_auto.prev_track())
        self._update_player_box()
        self.page.update()

    def _player_next(self):
        self.log_activity(music_auto.next_track())
        self._update_player_box()
        self.page.update()

    def _player_seek(self, seconds):
        self.log_activity(music_auto.seek(seconds))
        self.page.update()

    def _play_upnext(self, queue_index):
        """Play a specific track from the up-next list."""
        self.log_activity(music_auto.play_queue_item(queue_index))
        self._update_player_box()
        self.page.update()

    def _on_progress_seek(self, e):
        """Tap on the progress pill -> seek to that fraction of the track."""
        info = music_auto.now_playing()
        dur = (info or {}).get("dur")
        pos = getattr(getattr(e, "local_position", None), "x", None)
        if not dur or pos is None or self._track_w <= 0:
            return
        frac = min(1.0, max(0.0, pos / self._track_w))
        self.log_activity(music_auto.seek_to(frac * dur))
        self._update_player_box()
        self.page.update()

    def _music_platform_changed(self):
        """Refresh the app-requirement note under the platform dropdown."""
        key = self._m_platform.value
        if not key or key in ("youtube", "youtube_music"):
            self._m_app_status.value = ("Streams in the background — "
                                        "no app needed.")
            self._m_app_status.color = GREEN
        else:
            hint = music_auto.platform_hint(key)
            if hint:
                self._m_app_status.value = hint
                self._m_app_status.color = "#f59e0b"
            else:
                self._m_app_status.value = "Desktop app found — ready."
                self._m_app_status.color = GREEN
        self.page.update()

    async def _folder_picked(self, folder):
        self._m_folder.value = folder
        self._browse_btn.disabled = False
        self._browse_btn.content = "Browse..."
        self.page.update()


    # ------------------------------------------------------------------
    # Command palette (Ctrl+K)
    # ------------------------------------------------------------------

    def _palette_commands(self):
        cmds = [(label, lambda k=key: self._nav(k))
                for key, label, _icon in NAV_ITEMS]
        cmds += [
            ("Toggle voice", self._on_voice_toggle),
            ("Stop current task", self._on_stop),
        ]
        return cmds

    def _on_key(self, e):
        try:
            if getattr(e, "ctrl", False) and (e.key or "").lower() == "k":
                self._toggle_palette()
        except Exception:
            pass

    def _toggle_palette(self):
        if self._palette is not None:
            try:
                self.page.pop_dialog()
            except Exception:
                pass
            self._palette = None
            return
        results = ft.Column(spacing=2, scroll=ft.ScrollMode.AUTO, height=320)
        field = ft.TextField(
            autofocus=True, dense=True, color=TEXT, bgcolor=ENTRY,
            border_color=BORDER, hint_text="Type a command or search pages...")

        def rebuild(_=None):
            q = (field.value or "").lower()
            rows = [self._palette_row(label, fn)
                    for label, fn in self._palette_commands()
                    if q in label.lower()][:14]
            results.controls = rows or [ft.Text("No matching commands.",
                                                size=12, color=MUTED)]
            try:
                results.update()
            except Exception:
                pass

        field.on_change = rebuild
        dlg = ft.AlertDialog(
            modal=False, bgcolor=PANEL,
            content=ft.Container(
                ft.Column([field, results], spacing=8, width=480),
                padding=8),
            on_dismiss=lambda e: setattr(self, "_palette", None))
        self._palette = dlg
        rebuild()
        self.page.show_dialog(dlg)

    def _palette_row(self, label, fn):
        return ft.ListTile(
            title=ft.Text(label, size=13, color=TEXT), dense=True,
            on_click=lambda e: self._palette_run(fn))

    def _palette_run(self, fn):
        try:
            self.page.pop_dialog()
        except Exception:
            pass
        self._palette = None
        try:
            fn()
        except Exception as ex:
            self.log_activity(f"Palette command failed: {ex}")


def main(page: ft.Page):
    async def _start():
        app = CortexApp(page)
        app._loop = asyncio.get_running_loop()
        page.on_keyboard_event = app._on_key
        # greeting
        name = load_profile().get("name", "")
        app._say(f"Hello{' ' + name if name else ''}! I'm Cortex.\n"
                 "Type a command, or just chat with me.", "bot")
        app._say(f"Running on {llm.describe()}", "sys")
        app._load_chat_history()
        page.update()
        page.run_task(app._player_loop)
        page.run_task(app._monitor_loop)
        try:
            from core import async_tasks as _tasks
            _tasks.attach_loop(asyncio.get_event_loop())
        except Exception:
            pass
        try:
            from core import scheduler
            scheduler.start(handle=handle_command, web=True,
                            on_result=lambda r: app.log_activity(
                                f"Scheduled workflow '{r.get('workflow')}': "
                                f"{'ok' if r.get('ok') else r.get('error')}"))
        except Exception:
            pass
        try:
            from core import events
            events.info("app", "startup",
                        f"view={app._view} llm={llm.describe()}")
        except Exception:
            pass

        # Hardware: first run opens the setup tab; every launch applies the
        # saved preferences (regenerates the Ollama launcher, resolves the
        # backend) in the background so the UI never blocks.
        if not compute_settings.exists():
            app._say("First run — open the Hardware tab to configure GPU "
                     "acceleration, then Save. Your choice is remembered.",
                     "sys")
            app._nav("hardware")

        def _apply_compute():
            try:
                info = app._compute.apply_saved()
                state = ("usable" if info["usable"] else "unavailable")
                rt = (f"{info['runtime']} "
                      f"{'up' if info['runtime_reachable'] else 'offline'}")
                app.log_activity(
                    f"Compute: {info['backend']} ({state}) · {rt}")
            except Exception as e:
                app.log_activity(f"Compute init failed: {e}")
        threading.Thread(target=_apply_compute, daemon=True).start()

    page.run_task(_start)


def run():
    ft.run(main)


if __name__ == "__main__":
    run()
