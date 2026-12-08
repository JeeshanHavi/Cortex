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
from brain.user_profile import load_profile, save_profile, on_profile_updated
from core import intents, runtime
from core.pipeline import handle_command
from tools import music_auto, audio_level
from voice.speak import set_voice_enabled, is_voice_enabled

# ---- minimal black & white dark palette -------------------------------
BG = "#000000"
PANEL = "#0d0d0d"
SIDEBAR = "#080808"
ACCENT = "#e8e8e8"
ACCENT2 = "#7a7a7a"
TEXT = "#fafafa"
MUTED = "#8f8f8f"
ENTRY = "#141414"
BTN = "#1f1f1f"
BORDER = "#2e2e2e"
GREEN = "#4ade80"
ON_ACCENT = "#111111"      # text/icons drawn on the light accent

THEMES = {
    "noir": dict(
        BG="#000000", PANEL="#0d0d0d", SIDEBAR="#080808",
        ACCENT="#e8e8e8", ACCENT2="#7a7a7a",
        TEXT="#fafafa", MUTED="#8f8f8f", ENTRY="#141414",
        BTN="#1f1f1f", BORDER="#2e2e2e", mode="dark"),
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
    ("commands", "Commands", ft.Icons.LIST_ALT),
    ("activity", "Activity", ft.Icons.TERMINAL),
    ("control", "Control", ft.Icons.GAMEPAD),
    ("iot", "IoT", ft.Icons.DEVICES),
    ("web", "Web", ft.Icons.WIFI),
    ("settings", "API Settings", ft.Icons.SETTINGS),
    ("profile", "Profile", ft.Icons.PERSON_OUTLINE),
]


class CortexApp:
    def __init__(self, page: ft.Page):
        self.page = page
        self._loop = None
        self._pending = None      # (box, event) for ask()
        self._busy = False
        self._voice = is_voice_enabled()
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
        nav = ft.Column(spacing=4, width=210)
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
        for key, label, icon in NAV_ITEMS:
            ind = ft.Container(width=3, height=15, border_radius=2,
                               bgcolor=ACCENT, opacity=0,
                               animate_opacity=200)
            btn = ft.TextButton(
                content=ft.Row([ind, ft.Icon(icon, size=18, color=TEXT),
                                ft.Text(label, size=13, color=TEXT)],
                               spacing=10),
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
        page.add(ft.Row([self._sidebar_box, self.body],
                        expand=True, spacing=0))
        self._refresh_look()

    def _nav(self, view, animate=False):
        self._view = view
        for key, btn in self._nav_buttons.items():
            btn.style = ft.ButtonStyle(
                padding=10,
                bgcolor=PANEL if key == view else BTN,
                color=ACCENT if key == view else TEXT)
        builders = {
            "chat": self._view_chat,
            "commands": self._view_commands,
            "activity": self._view_activity,
            "control": self._view_control,
            "iot": self._view_iot,
            "web": self._view_web,
            "settings": self._view_settings,
            "profile": self._view_profile,
        }
        for key, ind in self._nav_indicators.items():
            ind.opacity = 1.0 if key == view else 0.0
            ind.bgcolor = ACCENT
        self.body.content = builders[view]()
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

    def _bubble(self, text, who):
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
        controls += [
            ft.Text(text, color=TEXT, size=13, selectable=True),
            ft.Text("", size=4),
        ]
        body = ft.Column(controls, spacing=0, tight=True)
        return ft.Container(body, bgcolor=BTN, border_radius=12, padding=12)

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

    def _say(self, text, who="bot"):
        self.messages.controls.append(self._bubble(text, who))
        try:
            self.messages.update()
            self.page.run_task(self.messages.scroll_to,
                               offset=-1, duration=200)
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
            try:
                reply = await asyncio.to_thread(self._dispatch, text)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                reply = f"Something went wrong: {e}"
            await self._finish(reply)
        self._task = self.page.run_task(work)

    def _dispatch(self, text):
        self.log_activity(f"> {text}")
        reply = handle_command(text, ask=self.ask)
        self.log_activity(f"< {str(reply)[:300]}")
        return reply

    async def _finish(self, reply):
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
            self._say(str(reply), "bot")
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

        return ft.Column([
            ft.Text("API Settings", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
            ft.Text("Pick a brain: local Ollama/LM Studio or any OpenAI-compatible API.",
                    size=12, color=MUTED),
            ft.Row([self._s_mode, self._s_provider], spacing=12),
            self._s_key, self._s_url, self._s_model, self._s_temp,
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
        self._s_status.value = f"Saved — active: {llm.describe(data)}"
        self.page.update()
        self.log_activity(f"LLM settings saved: {llm.describe(data)}")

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


def main(page: ft.Page):
    async def _start():
        app = CortexApp(page)
        app._loop = asyncio.get_running_loop()
        # greeting
        name = load_profile().get("name", "")
        app._say(f"Hello{' ' + name if name else ''}! I'm Cortex.\n"
                 "Type a command, or just chat with me.", "bot")
        app._say(f"Running on {llm.describe()}", "sys")
        app._load_chat_history()
        page.update()
        page.run_task(app._player_loop)

    page.run_task(_start)


def run():
    ft.run(main)


if __name__ == "__main__":
    run()
