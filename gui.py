"""Cortex GUI — a ChatGPT/Claude-style interface for the assistant.

Features:
  * Chat tab: text commands/messages, animated status orb, typing
    indicator, typewriter replies, speech input (mic) and output (voice).
  * Profile tab: personal details, contacts, preferences, and custom
    commands. Saving "retrains" Cortex — the profile is written to
    user memory (injected into every LLM prompt) and the function index
    is refreshed.

Run with:  python gui.py
"""

import math
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cortex
import paths
from Nervous_sys.user_profile import (
    load_profile, save_profile, on_profile_updated,
)
from Nervous_sys import llm
from Arms.Speak import set_voice_enabled, is_voice_enabled
from gui_themes import DARK, THEMES


def _enable_dpi_awareness():
    """Opt into per-monitor DPI awareness so tkinter renders crisply
    instead of being bitmap-upscaled by Windows display scaling."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        # PROCESS_PER_MONITOR_DPI_AWARE (2); falls back on older Windows
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_enable_dpi_awareness()


class _ActivityProxy:
    """Wraps sys.stdout: mirrors output to the console AND the Activity tab."""

    def __init__(self, gui):
        self.gui = gui
        self._orig = sys.stdout
        self._buf = ""

    def write(self, s):
        self._orig.write(s)
        self._orig.flush()
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self.gui._ui(lambda t=line.strip(): self.gui.log_activity(t))
        return len(s)

    def flush(self):
        self._orig.flush()


class CortexGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Cortex")
        self.root.geometry("1360x860")
        self.root.minsize(1024, 660)
        self.root.attributes("-alpha", 0.0)  # fade-in on launch

        self._theme_name = "dark"
        self._pal = DARK
        self._themed = []          # (widget, role) for theme switching
        self._rounded = []         # rounded-card records for redraw/hover
        self._grids = []           # isometric grid-backdrop canvases
        self._busy = False
        self._pending = None       # (question, event, answer_box) for ask()
        self._typing_after = None
        self._orb_after = None
        self._type_after = None
        self._view_frames = []
        self._nav_btns = {}
        self._status_labels = []
        self._current_view = "chat"

        self._build_ui()
        sys.stdout = _ActivityProxy(self)  # feed prints into the Activity tab
        self._apply_palette()
        self._start_orb()
        self._greet()
        # Apple-style fade-in
        self._animate(lambda a: self.root.attributes("-alpha", a), 0.0, 1.0, 380)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Animation helpers (Apple-style easing)
    # ------------------------------------------------------------------

    @staticmethod
    def _ease_out(t):
        """Ease-out cubic — fast start, gentle settle (Apple-like)."""
        return 1.0 - (1.0 - t) ** 3

    @staticmethod
    def _ease_in_out(t):
        return t * t * (3.0 - 2.0 * t)

    def _animate(self, update, start_val, end_val, duration_ms, ease=None):
        """Tween ``update(value)`` from start_val to end_val (ease-out by default)."""
        ease = ease or self._ease_out
        t0 = time.time() * 1000.0

        def step():
            t = min(1.0, (time.time() * 1000.0 - t0) / duration_ms)
            update(start_val + (end_val - start_val) * ease(t))
            if t < 1.0:
                self.root.after(16, step)

        step()

    def _on_mousewheel(self, e):
        """Route scroll-wheel events to the scrollable under the cursor."""
        w = e.widget
        while w is not None:
            fn = self._wheel_targets.get(w)
            if fn:
                fn(-int(e.delta / 120))
                owner = self._wheel_owners.get(w)
                if owner is not None:
                    self._scroll_pinned[owner] = owner.yview()[1] >= 0.98
                return "break"
            w = getattr(w, "master", None)
        return None

    def _smooth_see_end(self, widget):
        """Animate a Text widget's view to the bottom in pixel space."""
        # Only auto-scroll while pinned to the bottom (user hasn't scrolled up)
        if not self._scroll_pinned.get(widget, True):
            return
        old = self._scroll_jobs.pop(widget, None)
        if old:
            self.root.after_cancel(old)
        # Pixel geometry: content height from bbox("end"), visible height from widget
        bbox = widget.bbox("end")
        if not bbox:
            widget.see("end")
            return
        total = max(bbox[3], 1)
        max_top = max(0, total - widget.winfo_height())
        cur = widget.yview()[0] * total
        dist = max_top - cur
        if dist <= 2:
            widget.see("end")
            self._scroll_pinned[widget] = True
            return
        t0 = time.time() * 1000.0
        applied = [cur]

        def step():
            t = min(1.0, (time.time() * 1000.0 - t0) / 220.0)
            target = cur + dist * self._ease_out(t)
            delta = target - applied[0]
            if delta:
                widget.yview_scroll(int(round(delta)), "pixels")
                applied[0] = target
            if t < 1.0:
                self._scroll_jobs[widget] = self.root.after(16, step)
            else:
                widget.see("end")
                self._scroll_pinned[widget] = True
                self._scroll_jobs.pop(widget, None)

        self._scroll_jobs[widget] = self.root.after(16, step)

    # ------------------------------------------------------------------
    # Rounded cards + hover animation
    # ------------------------------------------------------------------

    @staticmethod
    def _hex_to_rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

    def _lerp_color(self, c1, c2, t):
        a, b = self._hex_to_rgb(c1), self._hex_to_rgb(c2)
        return "#{:02x}{:02x}{:02x}".format(
            *(round(a[i] + (b[i] - a[i]) * t) for i in range(3)))

    def _rounded_box(self, parent, fill=False):
        """Return ``(canvas, inner_frame)`` — a rounded card.

        ``fill=True`` stretches to the parent's cell (grid cards);
        ``fill=False`` auto-sizes its height to the content (list rows).
        """
        canvas = tk.Canvas(parent, highlightthickness=0, bd=0,
                           bg=self._pal["bg"])
        inner = tk.Frame(canvas)
        rec = {"canvas": canvas, "inner": inner, "border_color": None,
               "job": None, "fill": fill}
        self._rounded.append(rec)
        self._themed.append((canvas, "bg"))

        def on_canvas_cfg(e):
            w = max(1, e.width - 20)
            if fill:
                # 4px inset card + 10px padding => symmetric inner margins
                inner.place_configure(x=10, y=10,
                                      width=max(1, e.width - 24),
                                      height=max(1, e.height - 24))
            else:
                inner.place_configure(x=10, y=10, width=w)
            self._draw_rounded(rec)

        def on_inner_cfg(e):
            if not fill:
                canvas.configure(height=e.height + 20)
                self._draw_rounded(rec)

        canvas.bind("<Configure>", on_canvas_cfg)
        inner.bind("<Configure>", on_inner_cfg)
        canvas.bind("<Enter>", lambda e: self._hover_rounded(rec, True))
        canvas.bind("<Leave>", lambda e: self._hover_rounded(rec, False))
        return canvas, inner

    def _draw_rounded(self, rec):
        """(Re)draw a rounded card's fill + border on its canvas."""
        c = rec["canvas"]
        w, h = c.winfo_width(), c.winfo_height()
        if w < 12 or h < 12:
            return
        p = self._pal
        c.delete("card")
        rec["inner"].configure(bg=p["panel"])
        fill, border = p["panel"], rec.get("border_color") or p["separator"]
        # Stretch cards leave a 4px margin so the drop shadow can peek out
        cw, ch = (w - 4, h - 4) if rec["fill"] else (w, h)

        def emit(dx, dy, ww, hh, fcol, bcol):
            """Draw one rounded-rect shape (fill + optional border)."""
            rr = min(10.0, ww / 2 - 1, hh / 2 - 1)
            for a, ex in ((90, 90), (0, 90), (270, 90), (180, 90)):
                x0 = dx + (0 if a in (90, 180) else ww - 2 * rr)
                y0 = dy + (0 if a in (90, 0) else hh - 2 * rr)
                c.create_arc(x0, y0, x0 + 2 * rr, y0 + 2 * rr, start=a,
                             extent=ex, style="pieslice", fill=fcol,
                             outline="", tags="card")
            c.create_rectangle(dx + rr, dy, dx + ww - rr, dy + hh,
                               fill=fcol, outline="", tags="card")
            c.create_rectangle(dx, dy + rr, dx + ww, dy + hh - rr,
                               fill=fcol, outline="", tags="card")
            if bcol:
                for a in (90, 0, 270, 180):
                    x0 = dx + (0 if a in (90, 180) else ww - 2 * rr)
                    y0 = dy + (0 if a in (90, 0) else hh - 2 * rr)
                    c.create_arc(x0, y0, x0 + 2 * rr, y0 + 2 * rr, start=a,
                                 extent=90, style="arc", outline=bcol,
                                 width=1, tags="card")
                c.create_line(dx + rr, dy + 0.5, dx + ww - rr, dy + 0.5,
                              fill=bcol, tags="card")
                c.create_line(dx + ww - 0.5, dy + rr, dx + ww - 0.5,
                              dy + hh - rr, fill=bcol, tags="card")
                c.create_line(dx + rr, dy + hh - 0.5, dx + ww - rr,
                              dy + hh - 0.5, fill=bcol, tags="card")
                c.create_line(dx + 0.5, dy + rr, dx + 0.5, dy + hh - rr,
                              fill=bcol, tags="card")

        if rec["fill"]:
            emit(0, 0, w, h, p["shadow"], None)          # drop shadow
        emit(0, 0, cw, ch, fill, border)                 # card face + border

    def _hover_rounded(self, rec, on):
        """Animate a card's border from separator -> accent (and back)."""
        if rec.get("job"):
            self.root.after_cancel(rec["job"])
        start = rec.get("border_color") or self._pal["separator"]
        end = self._pal["accent"] if on else self._pal["separator"]
        if start == end:
            self._draw_rounded(rec)
            return
        t0 = time.time() * 1000.0

        def step():
            t = min(1.0, (time.time() * 1000.0 - t0) / 140.0)
            rec["border_color"] = self._lerp_color(start, end, t)
            self._draw_rounded(rec)
            if t < 1.0:
                rec["job"] = self.root.after(16, step)
            else:
                rec["border_color"] = end
                rec.pop("job", None)
                self._draw_rounded(rec)

        rec["job"] = self.root.after(16, step)

    def _t(self, widget, role):
        """Register a widget for theme updates and apply current palette."""
        self._themed.append((widget, role))
        self._apply_widget(widget, role)
        if isinstance(widget, tk.Button) and role in ("btn", "accent_btn"):
            widget.bind("<Enter>", lambda e, w=widget, r=role:
                        w.config(bg=self._pal["accent_hover" if r == "accent_btn" else "btn_hover"]))
            widget.bind("<Leave>", lambda e, w=widget, r=role:
                        self._apply_widget(w, r))
            # Press state: darker while held
            widget.bind("<ButtonPress-1>", lambda e, w=widget, r=role:
                        w.config(bg=self._pal.get("accent_press" if r == "accent_btn" else "btn_active",
                                                 self._pal["btn"])))
            widget.bind("<ButtonRelease-1>", lambda e, w=widget, r=role:
                        self._apply_widget(w, r))
        return widget

    def _apply_widget(self, widget, role):
        p = self._pal
        if role == "bg":
            widget.configure(bg=p["bg"])
        elif role == "sidebar":
            widget.configure(bg=p["sidebar"])
        elif role == "panel":
            widget.configure(bg=p["panel"])
        elif role == "entry":
            widget.configure(bg=p["entry"], insertbackground=p["chatfg"],
                             fg=p["chatfg"], highlightthickness=1,
                             highlightbackground=p["muted"],
                             highlightcolor=p["accent"])
        elif role == "btn":
            widget.configure(bg=p["btn"], fg=p["chatfg"],
                             activebackground=p["btn_active"],
                             activeforeground=p["chatfg"],
                             relief="flat", bd=0)
        elif role == "accent_btn":
            widget.configure(bg=p["accent"], fg="#ffffff",
                             activebackground=p["accent_hover"],
                             activeforeground="#ffffff",
                             relief="flat", bd=0)
        elif role == "muted_label":
            widget.configure(bg=p["bg"], fg=p["muted"])
        elif role == "side_hint":
            widget.configure(bg=p["sidebar"], fg=p["muted"])
        elif role == "side_title":
            widget.configure(bg=p["sidebar"], fg=p["accent"])
        elif role == "title":
            widget.configure(bg=p["bg"], fg=p["chatfg"])
        elif role == "listbox":
            widget.configure(bg=p["listbg"], fg=p["chatfg"],
                             selectbackground=p["accent"],
                             selectforeground="#ffffff", relief="flat", bd=0)
        elif role == "text":
            widget.configure(bg=p["bg"], fg=p["chatfg"],
                             insertbackground=p["chatfg"],
                             selectbackground=p["accent_press"],
                             selectforeground="#ffffff")
        elif role == "frame":
            widget.configure(bg=p["panel"], fg=p["accent"])
        elif role == "card_label":
            widget.configure(bg=p["panel"], fg=p["chatfg"])
        elif role == "card_muted":
            widget.configure(bg=p["panel"], fg=p["muted"])
        elif role == "card_accent":
            widget.configure(bg=p["panel"], fg=p["accent"])
        elif role == "separator":
            widget.configure(bg=p["separator"])
        elif role == "check":
            widget.configure(bg=p["panel"], fg=p["chatfg"],
                             selectcolor=p["entry"],
                             activebackground=p["panel"],
                             activeforeground=p["chatfg"])
        elif role == "option":
            widget.configure(bg=p["entry"], fg=p["chatfg"],
                             activebackground=p["entry"],
                             activeforeground=p["chatfg"], relief="flat")
        elif role == "accent_label":
            widget.configure(bg=p["bg"], fg=p["accent"])
        elif role == "vscroll":
            widget.configure(bg=p["btn"], troughcolor=p["bg"],
                             borderwidth=0, relief="flat", width=10,
                             activebackground=p["btn_hover"])
        elif role == "nav":
            widget.configure(bg=p["sidebar"], fg=p["chatfg"],
                             activebackground=p["panel"],
                             activeforeground=p["chatfg"],
                             relief="flat", bd=0)
        elif role == "online":
            widget.configure(bg=p["bg"], fg=p["accent"])

    def _apply_palette(self):
        for widget, role in self._themed:
            try:
                self._apply_widget(widget, role)
            except tk.TclError:
                pass
        p = self._pal
        self.chat_text.tag_configure("who_user", foreground=p["user"],
                                     font=("Segoe UI", 10, "bold"))
        self.chat_text.tag_configure("who_bot", foreground=p["accent"],
                                     font=("Segoe UI", 10, "bold"))
        self.chat_text.tag_configure("user", foreground=p["chatfg"])
        self.chat_text.tag_configure("bot", foreground=p["chatfg"])
        self.chat_text.tag_configure("ask", foreground=p["ask"],
                                     background=p["ask_bg"],
                                     font=("Segoe UI", 10, "italic"))
        self.chat_text.tag_configure("sys", foreground=p["muted"],
                                     font=("Segoe UI", 9, "italic"))
        self.chat_text.tag_configure("error", foreground=p["error"])
        if hasattr(self, "activity_text"):
            self.activity_text.tag_configure("time", foreground=p["muted"])
            self.activity_text.tag_configure("err", foreground=p["error"])
        self.root.configure(bg=p["bg"])
        # Slim themed scrollbar
        style = ttk.Style(self.root)
        style.configure("Vertical.TScrollbar", background=p["btn"],
                        troughcolor=p["bg"], bordercolor=p["bg"],
                        arrowcolor=p["muted"], width=10)
        for g in self._grids:
            self._draw_grid(g)
        for rec in self._rounded:
            self._draw_rounded(rec)
        if hasattr(self, "chat_scroll"):
            self.chat_scroll.config(style="Vertical.TScrollbar")

    def _build_ui(self):
        # ---------- Sidebar ----------
        sidebar = tk.Frame(self.root, width=250)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        self._t(sidebar, "sidebar")

        logo = tk.Label(sidebar, text="C O R T E X", font=("Segoe UI", 17, "bold"))
        logo.pack(pady=(18, 2))
        self._t(logo, "side_title")

        # Animated isometric cuboid-terrain logo (ashPop-inspired)
        self.orb = tk.Canvas(sidebar, width=150, height=124, bg=self._pal["sidebar"],
                             highlightthickness=0)
        self.orb.pack(pady=(4, 2))
        self._themed.append((self.orb, "sidebar"))
        p = self._pal
        self._iso_shadow = self.orb.create_oval(20, 102, 130, 116,
                                                fill=p["shadow"], outline="")
        self._iso_cubes = []
        # Painter's algorithm: draw back rows (small i+j) first so nearer
        # cuboids overlap them correctly as heights animate.
        for i, j, h in sorted(self._ISO_LAYOUT, key=lambda c: (c[0] + c[1], c[0])):
            top = self.orb.create_polygon(0, 0, 1, 1, fill=p["iso_hi"], outline="")
            left = self.orb.create_polygon(0, 0, 1, 1, fill=p["iso_mid"], outline="")
            right = self.orb.create_polygon(0, 0, 1, 1, fill=p["iso_lo"], outline="")
            self._iso_cubes.append(
                {"items": (top, left, right), "i": i, "j": j, "h": h,
                 "red": (i, j) in self._ISO_RED,
                 # Per-cuboid proportions: width, depth, vertical edge
                 "aw": 6.5 + ((i * 11 + j * 5) % 5),
                 "dw": 3.2 + ((i * 7 + j * 13) % 4) * 0.9,
                 "vh": 6.0 + ((i * 3 + j * 17) % 6),
                 "phase": (i * 5 + j * 3) % 7})

        self.status_label = tk.Label(sidebar, text="Ready", font=("Segoe UI", 9))
        self.status_label.pack(pady=(0, 14))
        self._t(self.status_label, "side_hint")

        sep = tk.Frame(sidebar, height=1)
        sep.pack(fill="x", padx=14, pady=(0, 10))
        self._t(sep, "separator")

        nav = tk.Frame(sidebar, bg=self._pal["sidebar"])
        nav.pack(fill="x", padx=14)
        self._themed.append((nav, "sidebar"))

        for label, name in (("Chat", "chat"), ("Commands", "commands"),
                            ("Activity", "activity"), ("Control", "control"),
                            ("API Settings", "settings"), ("Profile", "profile")):
            btn = tk.Button(nav, text=f"   {label}",
                            font=("Segoe UI", 10), cursor="hand2",
                            command=lambda n=name: self._nav_to(n))
            btn.pack(fill="x", pady=3)
            self._t(btn, "nav")
            # Hover: accent text; leave restores active/inactive states
            btn.bind("<Enter>", lambda e, b=btn: b.config(fg=self._pal["accent"]))
            btn.bind("<Leave>", lambda e: self._set_nav_active(self._current_view))
            self._nav_btns[name] = btn
        self.btn_chat = self._nav_btns["chat"]
        self.btn_profile = self._nav_btns["profile"]

        self.btn_new = tk.Button(nav, text="  New Chat", command=self.new_chat,
                                 font=("Segoe UI", 10), cursor="hand2")
        self.btn_new.pack(fill="x", pady=(14, 3))
        self._t(self.btn_new, "btn")

        hint = tk.Label(sidebar,
                        text="Commands: 'play music',\n'set timer', 'visit youtube',\n"
                             "'generate image', 'send email'\n\nAnything else goes\n"
                             "to Cortex or the SPM.",
                        font=("Segoe UI", 8), justify="left", wraplength=210)
        hint.pack(side="bottom", pady=16, padx=14)
        self._t(hint, "side_hint")

        # ---------- Main area ----------
        main = tk.Frame(self.root)
        main.pack(side="right", fill="both", expand=True)
        self._t(main, "bg")

        # Chat view (placed, not packed — enables slide transitions)
        self.chat_frame = tk.Frame(main, bg=self._pal["bg"])
        self._t(self.chat_frame, "bg")
        self._view_frames.append(self.chat_frame)
        self._add_grid_bg(self.chat_frame)

        header = tk.Frame(self.chat_frame, bg=self._pal["bg"])
        header.pack(fill="x", pady=(14, 6), padx=20)
        self._t(header, "bg")
        header_title = tk.Label(header, text="Cortex", font=("Segoe UI", 15, "bold"))
        header_title.pack(side="left")
        self._t(header_title, "title")
        header_sub = tk.Label(header, text="personal AI assistant",
                              font=("Segoe UI", 9, "italic"))
        header_sub.pack(side="left", padx=(10, 0), pady=(4, 0))
        self._t(header_sub, "muted_label")
        self.online_label = tk.Label(header, text="● online",
                                     font=("Segoe UI", 9))
        self.online_label.pack(side="right")
        self._t(self.online_label, "online")

        head_sep = tk.Frame(self.chat_frame, height=1)
        head_sep.pack(fill="x", padx=20, pady=(0, 8))
        self._t(head_sep, "separator")

        # Messages
        msg_wrap = tk.Frame(self.chat_frame, bg=self._pal["bg"])
        msg_wrap.pack(fill="both", expand=True, padx=20)
        self._t(msg_wrap, "bg")

        self.chat_scroll = ttk.Scrollbar(msg_wrap, style="Vertical.TScrollbar")
        self.chat_scroll.pack(side="right", fill="y")
        self.chat_text = tk.Text(msg_wrap, wrap="word", state="disabled",
                                 font=("Segoe UI", 10), padx=12, pady=10,
                                 spacing3=8, cursor="arrow")
        self.chat_text.pack(side="left", fill="both", expand=True)
        self.chat_text.config(yscrollcommand=self.chat_scroll.set)
        self.chat_scroll.config(command=self.chat_text.yview)
        self._t(self.chat_text, "text")

        # Typing indicator
        self.typing_label = tk.Label(self.chat_frame, text="",
                                      font=("Segoe UI", 9, "italic"),
                                      bg=self._pal["bg"], fg=self._pal["muted"])
        self.typing_label.pack(anchor="w", padx=24)
        self._t(self.typing_label, "muted_label")

        # Input row — rounded card matching the control cards
        ib_canvas, input_bar = self._rounded_box(self.chat_frame, fill=False)
        ib_canvas.pack(fill="x", padx=20, pady=(6, 16))

        self.entry = tk.Entry(input_bar, font=("Segoe UI", 11), relief="flat")
        self.entry.pack(side="left", fill="x", expand=True, ipady=9,
                        padx=(14, 8), pady=8)
        self._t(self.entry, "entry")
        self.entry.bind("<Return>", lambda e: self.send())
        self.entry.insert(0, "Type a command or message...")
        self.entry.config(fg=self._pal["muted"])
        self.entry.bind("<FocusIn>", lambda e: (
            self.entry.delete(0, "end"),
            self.entry.config(fg=self._pal["chatfg"]))
            if self.entry.get() == "Type a command or message..." else None)
        self.entry.bind("<FocusOut>", lambda e: (
            self.entry.insert(0, "Type a command or message..."),
            self.entry.config(fg=self._pal["muted"]))
            if not self.entry.get() else None)

        self.mic_btn = tk.Button(input_bar, text="Mic", width=6,
                                 font=("Segoe UI", 10), cursor="hand2",
                                 command=self.listen_speech)
        self.mic_btn.pack(side="left", padx=(0, 6), pady=8)
        self._t(self.mic_btn, "btn")

        self.voice_btn = tk.Button(input_bar, text="Voice: On", width=9,
                                   font=("Segoe UI", 10), cursor="hand2",
                                   command=self.toggle_voice)
        self.voice_btn.pack(side="left", padx=(0, 6), pady=8)
        self._t(self.voice_btn, "btn")

        self.send_btn = tk.Button(input_bar, text="➤", width=4,
                                  font=("Segoe UI", 11, "bold"), cursor="hand2",
                                  command=self.send)
        self.send_btn.pack(side="left", padx=(0, 10), pady=8)
        self._t(self.send_btn, "accent_btn")

        self._refresh_voice_btn()

        # ---------- Other views ----------
        self.profile_frame = tk.Frame(main, bg=self._pal["bg"])
        self._t(self.profile_frame, "bg")
        self._view_frames.append(self.profile_frame)
        self._add_grid_bg(self.profile_frame)
        self._build_profile()

        self.commands_frame = tk.Frame(main, bg=self._pal["bg"])
        self._t(self.commands_frame, "bg")
        self._view_frames.append(self.commands_frame)
        self._add_grid_bg(self.commands_frame)
        self._build_commands()

        self.activity_frame = tk.Frame(main, bg=self._pal["bg"])
        self._t(self.activity_frame, "bg")
        self._view_frames.append(self.activity_frame)
        self._add_grid_bg(self.activity_frame)
        self._build_activity()

        self.control_frame = tk.Frame(main, bg=self._pal["bg"])
        self._t(self.control_frame, "bg")
        self._view_frames.append(self.control_frame)
        self._add_grid_bg(self.control_frame)
        self._build_control()

        self.settings_frame = tk.Frame(main, bg=self._pal["bg"])
        self._t(self.settings_frame, "bg")
        self._view_frames.append(self.settings_frame)
        self._add_grid_bg(self.settings_frame)
        self._build_settings()

        # Start on chat (no opening animation)
        self._show_frame(self.chat_frame, animate=False)
        self._set_nav_active("chat")

        # Mouse-wheel routing: scroll whichever scrollable is under the cursor
        self._scroll_jobs = {}
        self._scroll_pinned = {}   # widget -> True while glued to the bottom
        wheel = lambda w: lambda n: w.yview_scroll(n * 40, "pixels")
        self._wheel_targets = {
            self.chat_text: wheel(self.chat_text),
            self.chat_scroll: wheel(self.chat_text),
            self.activity_text: wheel(self.activity_text),
            self._commands_canvas: lambda n: self._commands_canvas.yview_scroll(n * 5, "units"),
            self._profile_canvas: lambda n: self._profile_canvas.yview_scroll(n * 5, "units"),
            self._settings_canvas: lambda n: self._settings_canvas.yview_scroll(n * 5, "units"),
        }
        self._wheel_owners = {
            self.chat_text: self.chat_text,
            self.chat_scroll: self.chat_text,
            self.activity_text: self.activity_text,
            self._commands_canvas: self._commands_canvas,
            self._profile_canvas: self._profile_canvas,
            self._settings_canvas: self._settings_canvas,
        }
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)

    # ------------------------------------------------------------------
    # Profile tab
    # ------------------------------------------------------------------

    def _build_profile(self):
        wrap = tk.Frame(self.profile_frame, bg=self._pal["bg"])
        wrap.pack(fill="both", expand=True, padx=24, pady=18)
        self._t(wrap, "bg")

        self._profile_canvas = tk.Canvas(wrap, bg=self._pal["bg"], highlightthickness=0)
        canvas = self._profile_canvas
        vsb = tk.Scrollbar(wrap, orient="vertical", command=canvas.yview)
        self._t(vsb, "vscroll")
        inner = tk.Frame(canvas, bg=self._pal["bg"])
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win, width=e.width))
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self._themed += [(canvas, "bg")]

        prof_title = tk.Label(inner, text="User Profile", font=("Segoe UI", 16, "bold"),
                              bg=self._pal["bg"])
        prof_title.pack(anchor="w", pady=(0, 10))
        self._t(prof_title, "title")

        # --- Personal details ---
        sec = tk.LabelFrame(inner, text=" Personal Details ",
                            font=("Segoe UI", 10, "bold"), padx=12, pady=10)
        sec.pack(fill="x", pady=8)
        self._themed.append((sec, "frame"))

        self.p_vars = {}
        fields = [("Name", "name"), ("Email", "email"), ("Phone", "phone"),
                  ("Occupation", "occupation"), ("City", "city")]
        grid = tk.Frame(sec, bg=self._pal["panel"])
        grid.pack(fill="x")
        self._themed.append((grid, "frame"))
        for i, (label, key) in enumerate(fields):
            self._t(tk.Label(grid, text=label, font=("Segoe UI", 9)),
                    "card_muted").grid(row=i // 2, column=(i % 2) * 2,
                                       sticky="w", pady=3)
            var = tk.StringVar()
            e = tk.Entry(grid, textvariable=var, width=28, relief="flat",
                         font=("Segoe UI", 10))
            e.grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="ew",
                   padx=(8, 20), pady=3)
            self._t(e, "entry")
            self.p_vars[key] = var

        self._t(tk.Label(sec, text="About / Notes", font=("Segoe UI", 9)),
                "card_muted").pack(anchor="w", pady=(8, 2))
        self.p_about = tk.Text(sec, height=3, wrap="word", relief="flat",
                               font=("Segoe UI", 10))
        self.p_about.pack(fill="x", pady=(0, 4))
        self._t(self.p_about, "entry")

        # --- Contacts ---
        sec2 = tk.LabelFrame(inner, text=" Contacts ",
                             font=("Segoe UI", 10, "bold"), padx=12, pady=10)
        sec2.pack(fill="x", pady=8)
        self._themed.append((sec2, "frame"))

        cf = tk.Frame(sec2, bg=self._pal["panel"])
        cf.pack(fill="x")
        self._themed.append((cf, "frame"))

        self.c_list = tk.Listbox(cf, height=4, font=("Segoe UI", 9))
        self.c_list.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self._t(self.c_list, "listbox")

        cform = tk.Frame(cf, bg=self._pal["panel"])
        cform.pack(side="left", fill="y")
        self._themed.append((cform, "frame"))
        self.c_vars = {k: tk.StringVar() for k in ("name", "email", "phone")}
        for i, key in enumerate(("name", "email", "phone")):
            self._t(tk.Label(cform, text=key.capitalize(), font=("Segoe UI", 8)),
                    "card_muted").grid(row=i * 2, column=0, sticky="w")
            e = tk.Entry(cform, textvariable=self.c_vars[key], width=18,
                         relief="flat", font=("Segoe UI", 9))
            e.grid(row=i * 2 + 1, column=0, pady=(0, 4))
            self._t(e, "entry")

        btnf = tk.Frame(sec2, bg=self._pal["panel"])
        btnf.pack(fill="x", pady=(6, 0))
        self._themed.append((btnf, "frame"))
        btn_add_c = tk.Button(btnf, text="Add Contact", command=self._add_contact,
                              font=("Segoe UI", 9))
        btn_add_c.pack(side="left", padx=(0, 6))
        self._t(btn_add_c, "btn")
        btn_rem_c = tk.Button(btnf, text="Remove Selected", command=self._remove_contact,
                              font=("Segoe UI", 9))
        btn_rem_c.pack(side="left")
        self._t(btn_rem_c, "btn")

        # --- Preferences ---
        sec3 = tk.LabelFrame(inner, text=" Preferences ",
                             font=("Segoe UI", 10, "bold"), padx=12, pady=10)
        sec3.pack(fill="x", pady=8)
        self._themed.append((sec3, "frame"))
        pf = tk.Frame(sec3, bg=self._pal["panel"])
        pf.pack(fill="x")
        self._themed.append((pf, "frame"))

        self.pref_voice = tk.BooleanVar(value=True)
        voice_cb = tk.Checkbutton(pf, text="Voice output", variable=self.pref_voice,
                                  font=("Segoe UI", 10))
        voice_cb.grid(row=0, column=0, sticky="w", pady=3)
        self._t(voice_cb, "check")

        self.pref_lang = tk.StringVar(value="English")
        self.pref_style = tk.StringVar(value="short")
        self.pref_theme = tk.StringVar(value="dark")

        for col, (label, var, opts) in enumerate([
                ("Language", self.pref_lang, ["English", "Hindi", "Auto"]),
                ("Response style", self.pref_style, ["short", "detailed"]),
                ("Theme", self.pref_theme, ["dark"])]):
            r, c = 0, col * 2 + 1
            plabel = tk.Label(pf, text=label, font=("Segoe UI", 9))
            plabel.grid(row=r, column=c, sticky="w", padx=(10, 4))
            self._t(plabel, "card_muted")
            om = tk.OptionMenu(pf, var, *opts)
            om.config(font=("Segoe UI", 9), relief="flat")
            om.grid(row=r + 1, column=c, sticky="w", padx=(10, 20), pady=3)
            self._t(om, "option")

        # --- Custom commands ---
        sec4 = tk.LabelFrame(inner, text=" Custom Commands (phrase → response) ",
                             font=("Segoe UI", 10, "bold"), padx=12, pady=10)
        sec4.pack(fill="x", pady=8)
        self._themed.append((sec4, "frame"))

        self.cc_list = tk.Listbox(sec4, height=4, font=("Segoe UI", 9))
        self.cc_list.pack(fill="x", pady=(0, 6))
        self._t(self.cc_list, "listbox")

        ccf = tk.Frame(sec4, bg=self._pal["panel"])
        ccf.pack(fill="x")
        self._themed.append((ccf, "frame"))
        self.cc_phrase = tk.Entry(ccf, font=("Segoe UI", 10), relief="flat")
        self.cc_phrase.pack(side="left", fill="x", expand=True, ipady=5,
                            padx=(0, 6))
        self._t(self.cc_phrase, "entry")
        self.cc_response = tk.Entry(ccf, font=("Segoe UI", 10), relief="flat")
        self.cc_response.pack(side="left", fill="x", expand=True, ipady=5,
                              padx=(0, 6))
        self._t(self.cc_response, "entry")
        btn_add_cc = tk.Button(ccf, text="Add", command=self._add_custom,
                               font=("Segoe UI", 9))
        btn_add_cc.pack(side="left", padx=(0, 6))
        self._t(btn_add_cc, "btn")
        btn_rem_cc = tk.Button(ccf, text="Remove", command=self._remove_custom,
                               font=("Segoe UI", 9))
        btn_rem_cc.pack(side="left")
        self._t(btn_rem_cc, "btn")

        # --- Save ---
        savef = tk.Frame(inner, bg=self._pal["bg"])
        savef.pack(fill="x", pady=14)
        self._themed.append((savef, "bg"))
        self.save_btn = tk.Button(savef, text="Save Profile & Retrain",
                                  font=("Segoe UI", 11, "bold"),
                                  command=self.save_profile)
        self.save_btn.pack(side="left")
        self._t(self.save_btn, "accent_btn")
        self.profile_status = tk.Label(savef, text="", font=("Segoe UI", 10))
        self.profile_status.pack(side="left", padx=14)
        self._t(self.profile_status, "muted_label")

    # ------------------------------------------------------------------
    # Commands tab
    # ------------------------------------------------------------------

    # Friendly descriptions for the built-in intents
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
        "music": "Play music from YouTube",
        "send email": "Compose and send an email",
        "set alarm": "Set an audio alarm",
        "set timer": "Set a countdown timer",
        "generate image": "Generate an image (Stable Diffusion)",
        "search images": "Search & download images",
    }
    _EXTRA_COMMANDS = [
        ("what is the time", "Speak the current time"),
        ("what is the date", "Speak the current date"),
        ("play media", "Play/pause media"),
        ("play next track", "Next track"),
        ("system volume up", "Raise volume"),
        ("system volume down 5", "Lower volume by 5 steps"),
        ("increase system brightness", "Raise brightness"),
        ("visit <site>", "Open any website"),
        ("launch <app>", "Open a site or app"),
    ]

    def _scrollable(self, parent):
        """Return (canvas, inner_frame) wired for vertical scrolling."""
        canvas = tk.Canvas(parent, bg=self._pal["bg"], highlightthickness=0)
        vsb = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        self._t(vsb, "vscroll")
        inner = tk.Frame(canvas, bg=self._pal["bg"])
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win, width=e.width))
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        return canvas, inner

    def _build_commands(self):
        wrap = tk.Frame(self.commands_frame, bg=self._pal["bg"])
        wrap.pack(fill="both", expand=True, padx=24, pady=18)
        self._themed.append((wrap, "bg"))

        title = tk.Label(wrap, text="Commands", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w", pady=(0, 4))
        self._t(title, "title")
        sub = tk.Label(wrap, text="Everything Cortex can do — click Run to try it.",
                       font=("Segoe UI", 9, "italic"))
        sub.pack(anchor="w", pady=(0, 10))
        self._t(sub, "muted_label")

        self._commands_canvas, inner = self._scrollable(wrap)
        self._themed += [(self._commands_canvas, "bg")]

        # --- Built-in commands ---
        self._section(inner, "Built-in Commands")
        for tag, desc in self._COMMAND_INFO.items():
            phrases = cortex.intents_data.get(tag, [tag])
            for phrase in phrases[:3]:
                self._command_row(inner, phrase, desc)

        # --- System commands ---
        self._section(inner, "System & Media")
        for phrase, desc in self._EXTRA_COMMANDS:
            self._command_row(inner, phrase, desc)

        # --- Custom commands (profile) ---
        self._section(inner, "Your Custom Commands")
        for c in load_profile().get("custom_commands", []):
            self._command_row(inner, c.get("phrase", ""), c.get("response", ""))

        # --- Generated / learned functions (SPM) ---
        self._section(inner, "Learned Functions (SPM)")
        from Nervous_sys import self_programmer
        gen = self_programmer.load_generated_intents()
        if gen:
            for tag, entry in gen.items():
                for phrase in entry.get("patterns", [])[:2]:
                    self._command_row(inner, phrase,
                                      entry.get("description", "generated function"))
        else:
            self._t(tk.Label(inner, text="None yet — ask Cortex to do something new!",
                             font=("Segoe UI", 9)), "muted_label").pack(anchor="w", pady=4)

    def _section(self, parent, text):
        lbl = tk.Label(parent, text=text.upper(), font=("Segoe UI", 9, "bold"))
        lbl.pack(anchor="w", pady=(14, 4))
        self._t(lbl, "accent_label")

    def _command_row(self, parent, phrase, desc):
        row_canvas, row = self._rounded_box(parent, fill=False)
        row_canvas.pack(fill="x", pady=2)

        ph = tk.Label(row, text=phrase, font=("Segoe UI", 10, "bold"),
                      anchor="w", width=28, cursor="hand2")
        ph.pack(side="left", padx=(10, 6), pady=6)
        self._t(ph, "card_label")
        ph.config(font=("Segoe UI", 10, "bold"))
        ds = tk.Label(row, text=desc, font=("Segoe UI", 9), anchor="w",
                      cursor="hand2")
        ds.pack(side="left", fill="x", expand=True, pady=6)
        self._t(ds, "card_muted")
        run = tk.Button(row, text="Run", font=("Segoe UI", 8, "bold"),
                        command=lambda p=phrase: self._run_command_text(p),
                        cursor="hand2", width=5)
        run.pack(side="right", padx=(6, 10), pady=4)
        self._t(run, "accent_btn")
        # Whole row is clickable, not just the Run button
        for w in (row_canvas, row, ph, ds):
            w.bind("<Button-1>", lambda e, p=phrase: self._run_command_text(p))

    def _run_command_text(self, phrase):
        self.show_chat()
        self.entry.delete(0, "end")
        self.entry.insert(0, phrase)
        self.entry.config(fg=self._pal["chatfg"])
        self.send()

    # ------------------------------------------------------------------
    # Activity tab
    # ------------------------------------------------------------------

    def _build_activity(self):
        wrap = tk.Frame(self.activity_frame, bg=self._pal["bg"])
        wrap.pack(fill="both", expand=True, padx=24, pady=18)
        self._themed.append((wrap, "bg"))

        top = tk.Frame(wrap, bg=self._pal["bg"])
        top.pack(fill="x", pady=(0, 10))
        self._themed.append((top, "bg"))
        t = tk.Label(top, text="Activity", font=("Segoe UI", 16, "bold"))
        t.pack(side="left")
        self._t(t, "title")
        clear = tk.Button(top, text="Clear", font=("Segoe UI", 9),
                          command=self._clear_activity, cursor="hand2")
        clear.pack(side="right")
        self._t(clear, "btn")

        self.activity_text = tk.Text(wrap, wrap="word", state="disabled",
                                     font=("Consolas", 9), padx=10, pady=10)
        self.activity_text.pack(fill="both", expand=True)
        self._t(self.activity_text, "text")
        self.activity_text.tag_configure("time", foreground="#7a8699")
        self.activity_text.tag_configure("err", foreground=self._pal["error"])

    def log_activity(self, text):
        """Append a timestamped line to the Activity tab."""
        try:
            self.activity_text.config(state="normal")
            ts = time.strftime("%H:%M:%S")
            tag = "err" if any(k in text.lower() for k in ("error", "fail", "traceback")) else "time"
            self.activity_text.insert("end", f"[{ts}] ", "time")
            self.activity_text.insert("end", text.rstrip() + "\n")
            # Cap history at ~600 lines
            if int(self.activity_text.index("end-1c").split(".")[0]) > 600:
                self.activity_text.delete("1.0", "200.0")
            self._smooth_see_end(self.activity_text)
            self.activity_text.config(state="disabled")
        except tk.TclError:
            pass

    def _clear_activity(self):
        self.activity_text.config(state="normal")
        self.activity_text.delete("1.0", "end")
        self.activity_text.config(state="disabled")

    # ------------------------------------------------------------------
    # Settings tab (LLM provider / API)
    # ------------------------------------------------------------------

    def _build_settings(self):
        wrap = tk.Frame(self.settings_frame, bg=self._pal["bg"])
        wrap.pack(fill="both", expand=True, padx=24, pady=18)
        self._themed.append((wrap, "bg"))

        title = tk.Label(wrap, text="API Settings", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w", pady=(0, 4))
        self._t(title, "title")
        sub = tk.Label(wrap,
                       text="Choose the backend Cortex uses for chat and the "
                            "self-programming module.",
                       font=("Segoe UI", 9, "italic"))
        sub.pack(anchor="w", pady=(0, 10))
        self._t(sub, "muted_label")

        self._settings_canvas, inner = self._scrollable(wrap)
        self._themed += [(self._settings_canvas, "bg")]

        # --- LLM provider ---
        sec = tk.LabelFrame(inner, text=" LLM Backend ",
                            font=("Segoe UI", 10, "bold"), padx=12, pady=10)
        sec.pack(fill="x", pady=8)
        self._themed.append((sec, "frame"))

        f = tk.Frame(sec, bg=self._pal["panel"])
        f.pack(fill="x")
        self._themed.append((f, "frame"))

        self._s_vars = {}
        rows = [
            ("provider", "Provider", "option"),
            ("model", "Model", "entry"),
            ("api_key", "API key", "entry"),
            ("base_url", "Base URL", "entry"),
            ("temperature", "Temperature", "entry"),
        ]
        for i, (key, label, kind) in enumerate(rows):
            self._t(tk.Label(f, text=label, font=("Segoe UI", 9)),
                    "card_muted").grid(row=i, column=0, sticky="w", pady=4)
            if key == "provider":
                var = tk.StringVar(value="Ollama (local)")
                om = tk.OptionMenu(f, var, *[p["label"] for p in llm.PROVIDERS.values()],
                                   command=lambda _=None: self._settings_provider_changed())
                om.config(font=("Segoe UI", 10), relief="flat")
                om.grid(row=i, column=1, sticky="ew", padx=(10, 20), pady=4)
                self._t(om, "option")
                self._s_menu = om
            else:
                var = tk.StringVar()
                show = "*" if key == "api_key" else ""
                e = tk.Entry(f, textvariable=var, relief="flat",
                             font=("Segoe UI", 10), show=show, width=46)
                e.grid(row=i, column=1, sticky="ew", padx=(10, 20), pady=4, ipady=4)
                self._t(e, "entry")
            self._s_vars[key] = var
        f.columnconfigure(1, weight=1)

        hint = tk.Label(sec,
                        text="Ollama and LM Studio run locally (no API key needed). "
                             "Cloud providers need an API key from their website — "
                             "base URL and model are prefilled with working defaults.",
                        font=("Segoe UI", 8, "italic"), wraplength=560,
                        justify="left")
        hint.pack(anchor="w", pady=(8, 0))
        self._t(hint, "card_muted")

        # --- Actions ---
        btnf = tk.Frame(sec, bg=self._pal["panel"])
        btnf.pack(fill="x", pady=(10, 0))
        self._themed.append((btnf, "frame"))

        save = tk.Button(btnf, text="Save Settings", font=("Segoe UI", 9, "bold"),
                         command=self._save_settings, cursor="hand2")
        save.pack(side="left", padx=(0, 8))
        self._t(save, "accent_btn")

        test = tk.Button(btnf, text="Test Connection", font=("Segoe UI", 9),
                         command=self._test_llm, cursor="hand2")
        test.pack(side="left", padx=(0, 14))
        self._t(test, "btn")

        self.settings_status = tk.Label(btnf, text="", font=("Segoe UI", 9))
        self.settings_status.pack(side="left")
        self._t(self.settings_status, "muted_label")

        self._load_settings_into_form()

    def _provider_key_from_label(self):
        label = self._s_vars["provider"].get()
        for key, p in llm.PROVIDERS.items():
            if p["label"] == label:
                return key
        return "ollama"

    def _settings_provider_changed(self):
        """Swap in the newly selected provider's default base URL/model,
        unless the user typed a custom value."""
        key = self._provider_key_from_label()
        prev = getattr(self, "_s_prev_provider", "ollama")
        self._s_prev_provider = key
        p = llm.PROVIDERS[key]
        old = llm.PROVIDERS.get(prev, llm.PROVIDERS["ollama"])
        for field, default in (("base_url", p["base_url"]),
                               ("model", p["model"])):
            current = self._s_vars[field].get().strip()
            if not current or current == old["base_url" if field == "base_url" else "model"]:
                self._s_vars[field].set(default)

    def _load_settings_into_form(self):
        s = llm.load_settings()
        self._s_vars["provider"].set(llm.PROVIDERS[s["provider"]]["label"])
        self._s_prev_provider = s["provider"]
        self._s_vars["model"].set(s.get("model") or "")
        self._s_vars["api_key"].set(s.get("api_key") or "")
        self._s_vars["base_url"].set(s.get("base_url") or "")
        self._s_vars["temperature"].set(str(s.get("temperature", 0.5)))
        self.settings_status.config(text=f"Active: {llm.describe(s)}")

    def _collect_settings(self):
        try:
            temp = float(self._s_vars["temperature"].get().strip() or 0.5)
        except ValueError:
            temp = 0.5
        return {
            "provider": self._provider_key_from_label(),
            "api_key": self._s_vars["api_key"].get().strip(),
            "base_url": self._s_vars["base_url"].get().strip(),
            "model": self._s_vars["model"].get().strip(),
            "temperature": temp,
        }

    def _save_settings(self):
        data = self._collect_settings()
        llm.save_settings(data)
        self.settings_status.config(text=f"Saved — active: {llm.describe(data)}")
        self.log_activity(f"LLM settings saved: {llm.describe(data)}")

    def _test_llm(self):
        data = self._collect_settings()
        self.settings_status.config(text="Testing connection...")

        def work():
            ok, msg = llm.test_connection(data)
            self._ui(lambda: self.settings_status.config(
                text=("OK — " if ok else "Failed — ") + msg))
            self._ui(lambda: self.log_activity(
                f"LLM test ({llm.describe(data)}): {msg}"))
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # Control tab
    # ------------------------------------------------------------------

    def _build_control(self):
        wrap = tk.Frame(self.control_frame, bg=self._pal["bg"])
        wrap.pack(fill="both", expand=True, padx=24, pady=18)
        self._themed.append((wrap, "bg"))

        title = tk.Label(wrap, text="Control", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w", pady=(0, 12))
        self._t(title, "title")

        grid = tk.Frame(wrap, bg=self._pal["bg"])
        grid.pack(fill="both", expand=True)
        self._themed.append((grid, "bg"))

        # Vision card
        self._card(grid, 0, 0, "Vision", [
            ("Virtual Mouse", self._vm_status, self._vm_start, self._vm_stop),
            ("Object Tracker", self._ot_status, self._ot_start, self._ot_stop),
        ])
        # Voice card
        self._card(grid, 0, 1, "Voice", [
            ("Voice Output", self._voice_status, self._voice_toggle, None),
        ])
        # System card
        self._card(grid, 1, 0, "System", [
            ("Data Folder", "Open DataBase", (self._open_data, "Open"), None),
            ("Generated Functions", "Open folder", (self._open_generated, "Open"), None),
            ("Intent Model", "Retrain (Train.py)", (self._retrain, "Run"), None),
            ("Chat Memory", "Clear ChatData.txt", (self._clear_memory, "Clear"), None),
        ])
        # Status card
        self._card(grid, 1, 1, "Status", [
            ("LLM Backend", self._llm_status, (self._open_settings, "Configure"), None),
            ("SPM Index", self._spm_status, (self._rebuild_index, "Rebuild"), None),
        ])

        self.root.after(1500, self._control_poller)

    def _card(self, parent, row, col, title, items):
        card_canvas, card = self._rounded_box(parent, fill=True)
        card_canvas.grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
        parent.rowconfigure(row, weight=1)
        parent.columnconfigure(col, weight=1)

        title_lbl = tk.Label(card, text=title, font=("Segoe UI", 11, "bold"),
                             anchor="w")
        title_lbl.pack(fill="x", padx=14, pady=(12, 6))
        self._t(title_lbl, "card_accent")

        inner = tk.Frame(card, bg=self._pal["panel"])
        inner.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self._themed.append((inner, "panel"))

        for name, status_fn, action_fn, stop_fn in items:
            line = tk.Frame(inner, bg=self._pal["panel"])
            line.pack(fill="x", pady=5)
            self._themed.append((line, "panel"))
            name_lbl = tk.Label(line, text=name, font=("Segoe UI", 10),
                                anchor="w", width=20)
            name_lbl.pack(side="left")
            self._t(name_lbl, "card_label")
            status_lbl = tk.Label(line, text="—", font=("Segoe UI", 9),
                                  anchor="w", width=16)
            status_lbl.pack(side="left", padx=(4, 8))
            self._t(status_lbl, "card_muted")
            if callable(status_fn):
                status_lbl.config(text=str(status_fn()))
                self._status_labels.append((name, status_lbl, status_fn))
            elif status_fn:
                status_lbl.config(text=str(status_fn))
            if action_fn:
                fn, lbl_text = (action_fn if isinstance(action_fn, tuple)
                                else (action_fn, "Start"))
                btn = tk.Button(line, text=lbl_text, font=("Segoe UI", 8),
                                command=lambda f=fn: self._guarded(f),
                                cursor="hand2")
                btn.pack(side="left", padx=(0, 4))
                self._t(btn, "btn")
            if stop_fn:
                btn = tk.Button(line, text="Stop", font=("Segoe UI", 8),
                                command=lambda f=stop_fn: self._guarded(f),
                                cursor="hand2")
                btn.pack(side="left")
                self._t(btn, "btn")

    # --- Control actions ---
    def _guarded(self, fn):
        try:
            fn()
        except Exception as e:
            self.log_activity(f"Control action failed: {e}")
        self._refresh_control_status()

    def _vm_status(self):
        t = cortex.virtual_mouse_thread
        return "Running" if t and t.is_alive() else "Stopped"

    def _ot_status(self):
        t = cortex.object_tracker_thread
        return "Running" if t and t.is_alive() else "Stopped"

    def _voice_status(self):
        return "On" if is_voice_enabled() else "Off"

    def _spm_status(self):
        try:
            from Nervous_sys import self_programmer
            return f"{len(self_programmer.load_generated_intents())} learned"
        except Exception:
            return "—"

    def _llm_status(self):
        try:
            return llm.describe()
        except Exception:
            return "—"

    def _open_settings(self):
        self.show_settings()

    def _vm_start(self):
        msg = cortex._start_virtual_mouse()
        self.log_activity(f"Virtual mouse: {msg}")

    def _vm_stop(self):
        msg = cortex._stop_virtual_mouse()
        self.log_activity(f"Virtual mouse: {msg}")

    def _ot_start(self):
        msg = cortex._start_object_tracker()
        self.log_activity(f"Object tracker: {msg}")

    def _ot_stop(self):
        msg = cortex._stop_object_tracker()
        self.log_activity(f"Object tracker: {msg}")

    def _voice_toggle(self):
        set_voice_enabled(not is_voice_enabled())
        self.pref_voice.set(is_voice_enabled())
        self._refresh_voice_btn()
        self.log_activity(f"Voice output {'enabled' if is_voice_enabled() else 'disabled'}")

    def _open_data(self):
        os.startfile(str(paths.DATA_DIR))

    def _open_generated(self):
        gen_dir = paths.ROOT / "Function" / "Generated"
        gen_dir.mkdir(exist_ok=True)
        os.startfile(str(gen_dir))

    def _rebuild_index(self):
        from Nervous_sys import self_programmer
        n = len(self_programmer.scan_function_index())
        self.log_activity(f"Function index rebuilt: {n} functions")

    def _retrain(self):
        self.log_activity("Retraining intent model (Nervous_sys/Train.py)...")

        def work():
            try:
                result = subprocess.run(
                    [sys.executable, str(paths.ROOT / "Nervous_sys" / "Train.py")],
                    capture_output=True, text=True, timeout=1800)
                tail = (result.stdout or "")[-400:]
                self._ui(lambda: self.log_activity(f"Training finished.\n{tail}"))
            except Exception as e:
                self._ui(lambda: self.log_activity(f"Training failed: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def _clear_memory(self):
        try:
            paths.CHAT_LOG_PATH.write_text("", encoding="utf-8")
            self.log_activity("Conversation memory cleared (ChatData.txt).")
        except Exception as e:
            self.log_activity(f"Failed to clear memory: {e}")

    def _refresh_control_status(self):
        for name, lbl, fn in getattr(self, "_status_labels", []):
            try:
                lbl.config(text=str(fn()))
            except Exception:
                pass

    def _control_poller(self):
        if self.control_frame.winfo_ismapped():
            self._refresh_control_status()
        self.root.after(2000, self._control_poller)

    # ------------------------------------------------------------------
    # Profile data helpers
    # ------------------------------------------------------------------

    def _load_into_form(self):
        p = load_profile()
        for key, var in self.p_vars.items():
            var.set(p.get(key, ""))
        self.p_about.delete("1.0", "end")
        self.p_about.insert("1.0", p.get("about", ""))

        prefs = p.get("preferences", {})
        self.pref_voice.set(bool(prefs.get("voice", True)))
        self.pref_lang.set(prefs.get("language", "English"))
        self.pref_style.set(prefs.get("response_style", "short"))
        self.pref_theme.set(prefs.get("theme", "dark"))
        set_voice_enabled(self.pref_voice.get())

        self.c_list.delete(0, "end")
        self._contacts = list(p.get("contacts", []))
        for c in self._contacts:
            self.c_list.insert("end",
                               f"{c.get('name','')} — {c.get('email','')} — {c.get('phone','')}")

        self.cc_list.delete(0, "end")
        self._customs = list(p.get("custom_commands", []))
        for c in self._customs:
            self.cc_list.insert("end",
                                f"{c.get('phrase','')}  →  {c.get('response','')}")

    def _add_contact(self):
        c = {k: self.c_vars[k].get().strip() for k in ("name", "email", "phone")}
        if not any(c.values()):
            return
        self._contacts.append(c)
        self.c_list.insert("end",
                           f"{c['name']} — {c['email']} — {c['phone']}")
        for v in self.c_vars.values():
            v.set("")

    def _remove_contact(self):
        sel = self.c_list.curselection()
        if sel:
            del self._contacts[sel[0]]
            self.c_list.delete(sel[0])

    def _add_custom(self):
        phrase = self.cc_phrase.get().strip()
        response = self.cc_response.get().strip()
        if not phrase or not response:
            return
        self._customs.append({"phrase": phrase, "response": response})
        self.cc_list.insert("end", f"{phrase}  →  {response}")
        self.cc_phrase.delete(0, "end")
        self.cc_response.delete(0, "end")

    def _remove_custom(self):
        sel = self.cc_list.curselection()
        if sel:
            del self._customs[sel[0]]
            self.cc_list.delete(sel[0])

    def save_profile(self):
        data = {
            "name": self.p_vars["name"].get().strip(),
            "email": self.p_vars["email"].get().strip(),
            "phone": self.p_vars["phone"].get().strip(),
            "occupation": self.p_vars["occupation"].get().strip(),
            "city": self.p_vars["city"].get().strip(),
            "about": self.p_about.get("1.0", "end-1c").strip(),
            "preferences": {
                "voice": self.pref_voice.get(),
                "language": self.pref_lang.get(),
                "response_style": self.pref_style.get(),
                "theme": self.pref_theme.get(),
            },
            "contacts": self._contacts,
            "custom_commands": self._customs,
        }

        steps = ["Saving profile...", "Updating user memory...",
                 "Refreshing function index...", "Done — Cortex has learned your details."]
        self.profile_status.config(text=steps[0])
        self.save_btn.config(state="disabled")

        def work():
            try:
                save_profile(data)
                on_profile_updated()
                if data["preferences"]["theme"] != self._theme_name:
                    self._ui(lambda: self.set_theme(data["preferences"]["theme"]))
                for i, s in enumerate(steps):
                    self._ui(lambda s=s: self.profile_status.config(text=s))
                    time.sleep(0.35)
            except Exception as e:
                self._ui(lambda: self.profile_status.config(text=f"Error: {e}"))
            finally:
                self._ui(lambda: self.save_btn.config(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # Navigation / theme
    # ------------------------------------------------------------------

    def _show_frame(self, frame, animate=True):
        """Slide ``frame`` into view with an ease-out transition."""
        for f in self._view_frames:
            if f is not frame:
                f.place_forget()
        frame.place(relwidth=1, relheight=1, x=72 if animate else 0)
        if animate:
            self._animate(lambda x: frame.place_configure(x=int(72 * (1 - x))),
                          0.0, 1.0, 320, ease=self._ease_in_out)

    def _nav_to(self, name):
        self._current_view = name
        getattr(self, f"show_{name}")()

    def _set_nav_active(self, active):
        for name, btn in self._nav_btns.items():
            if name == active:
                btn.config(bg=self._pal["panel"], fg=self._pal["accent"])
            else:
                btn.config(bg=self._pal["sidebar"], fg=self._pal["chatfg"])

    def show_chat(self):
        self._show_frame(self.chat_frame)
        self._set_nav_active("chat")

    def show_commands(self):
        self._show_frame(self.commands_frame)
        self._set_nav_active("commands")

    def show_activity(self):
        self._show_frame(self.activity_frame)
        self._set_nav_active("activity")

    def show_control(self):
        self._refresh_control_status()
        self._show_frame(self.control_frame)
        self._set_nav_active("control")

    def show_settings(self):
        self._load_settings_into_form()
        self._show_frame(self.settings_frame)
        self._set_nav_active("settings")

    def show_profile(self):
        self._load_into_form()
        self._show_frame(self.profile_frame)
        self._set_nav_active("profile")

    def set_theme(self, name):
        self._theme_name = name
        self._pal = THEMES.get(name, DARK)
        self._apply_palette()
        # Re-apply nav button states and show the current view without animation
        self._set_nav_active(self._current_view)
        self._show_frame(getattr(self, f"{self._current_view}_frame"),
                         animate=False)

    def _refresh_voice_btn(self):
        state = "On" if is_voice_enabled() else "Off"
        self.voice_btn.config(text=f"Voice: {state}")

    def toggle_voice(self):
        enabled = not is_voice_enabled()
        set_voice_enabled(enabled)
        self.pref_voice.set(enabled)
        self._refresh_voice_btn()

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def _ui(self, fn):
        self.root.after(0, fn)

    def _greet(self):
        name = load_profile().get("name", "")
        greeting = f"Hello{' ' + name if name else ''}! I'm Cortex."
        self.add_bot(greeting + "\nType a command, or just chat with me.")
        self.add_sys("SPM active • voice I/O available • profile-aware")

    def new_chat(self):
        self.chat_text.config(state="normal")
        self.chat_text.delete("1.0", "end")
        self.chat_text.config(state="disabled")
        if hasattr(self, "_scroll_pinned"):
            self._scroll_pinned[self.chat_text] = True
        self._greet()

    def _chat_insert(self, speaker, who_tag, text, tag):
        self.chat_text.config(state="normal")
        self.chat_text.insert("end", f"{speaker}:  ", who_tag)
        self.chat_text.insert("end", text + "\n\n", tag)
        self._smooth_see_end(self.chat_text)
        self.chat_text.config(state="disabled")

    def add_user(self, text):
        self._chat_insert("You", "who_user", text, "user")

    def add_bot(self, text, tag="bot"):
        self._chat_insert("Cortex", "who_bot", text, tag)

    def add_sys(self, text):
        self._chat_insert("", "sys", text, "sys")

    def _typewriter(self, text, tag="bot"):
        """Reveal a bot reply character-by-character."""
        self.chat_text.config(state="normal")
        self.chat_text.insert("end", "Cortex:  ", "who_bot")
        self.chat_text.config(state="disabled")
        chars = list(text) + ["\n\n"]
        state = {"i": 0}

        def step():
            chunk = max(1, len(chars) // 120)
            self.chat_text.config(state="normal")
            self.chat_text.insert("end", "".join(chars[state["i"]:state["i"] + chunk]), tag)
            if state["i"] % (chunk * 6) < chunk:
                self._smooth_see_end(self.chat_text)
            self.chat_text.config(state="disabled")
            state["i"] += chunk
            if state["i"] < len(chars):
                self._type_after = self.root.after(12, step)

        step()

    def _start_typing(self):
        self._stop_typing()
        dots = ["", ".", "..", "..."]
        state = {"i": 0}

        def tick():
            self.typing_label.config(text=f"Cortex is thinking{dots[state['i'] % 4]}")
            state["i"] += 1
            self._typing_after = self.root.after(350, tick)

        tick()

    def _stop_typing(self):
        if self._typing_after:
            self.root.after_cancel(self._typing_after)
            self._typing_after = None
        self.typing_label.config(text="")

    # ------------------------------------------------------------------
    # Isometric grid backdrop + cube-terrain logo
    # ------------------------------------------------------------------

    # (i, j, base_height) — a 5x4 terrain of cuboids like ashPop's bars.
    # _ISO_RED marks the cuboids rendered with the red face palette.
    _ISO_LAYOUT = [
        (0, 0, 3), (1, 0, 6), (2, 0, 4), (3, 0, 7), (4, 0, 5),
        (0, 1, 5), (1, 1, 10), (2, 1, 7), (3, 1, 4), (4, 1, 6),
        (0, 2, 4), (1, 2, 6), (2, 2, 9), (3, 2, 8), (4, 2, 3),
        (0, 3, 6), (1, 3, 5), (2, 3, 7), (3, 3, 4), (4, 3, 8),
    ]
    _ISO_RED = {(1, 0), (3, 1), (0, 3), (2, 2), (4, 1)}

    def _add_grid_bg(self, frame):
        """Lay a faint isometric grid canvas behind a view's content."""
        grid = tk.Canvas(frame, highlightthickness=0, bd=0,
                         bg=self._pal["bg"])
        grid.place(relwidth=1, relheight=1)
        grid.bind("<Configure>", lambda e: self._draw_grid(grid))
        self._grids.append(grid)
        self._themed.append((grid, "bg"))

    def _draw_grid(self, canvas):
        """Draw isometric grid lines (30° diagonals both ways) on a canvas."""
        canvas.delete("grid")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 10 or h < 10:
            return
        color = self._pal["grid"]
        step = 44
        slope = 0.577  # tan(30°)
        # Family A: y = slope*x + c ; Family B: y = -slope*x + c
        c = -h
        while c < w * slope + h:
            canvas.create_line(0, c, w, c + w * slope, fill=color, tags="grid")
            canvas.create_line(0, c + h, w, c + h - w * slope, fill=color, tags="grid")
            c += step
        canvas.create_line(0, h, w, h, fill=color, tags="grid")  # bottom edge anchor

    # ------------------------------------------------------------------
    # Logo animation (isometric cube terrain)
    # ------------------------------------------------------------------

    @staticmethod
    def _iso_cube_points(cx, cy, h, aw, dw, vh):
        """Return (top, left, right) coord lists for an isometric cuboid.

        (cx, cy) is the ground reference; h raises the cuboid upward.
        aw = x semi-axis, dw = depth semi-axis, vh = half vertical edge.
        """
        tx, ty = cx, cy - h
        top = [tx, ty - vh, tx + aw, ty - vh + dw, tx, ty - vh + 2 * dw,
               tx - aw, ty - vh + dw]
        left = [tx - aw, ty - vh + dw, tx, ty - vh + 2 * dw, tx, ty + vh,
                tx - aw, ty + vh - dw]
        right = [tx, ty - vh + 2 * dw, tx + aw, ty - vh + dw,
                 tx + aw, ty + vh - dw, tx, ty + vh]
        return top, left, right

    def _start_orb(self):
        """Animate the isometric cube terrain: heights breathe in a wave
        while face colors pulse. Speeds up while Cortex is busy."""
        state = {"t": 0.0}

        def tick():
            p = self._pal
            busy = self._busy
            state["t"] += 1
            t = state["t"]

            # Gentle global bob + breathing
            bob = 1.4 * math.sin(t / 30.0)
            speed = 0.20 if busy else 0.10
            amp = 3.4 if busy else 2.2

            for cube in self._iso_cubes:
                i, j, base = cube["i"], cube["j"], cube["h"]
                cx = 76 + (i - j) * 8.0
                cy = 80 + (i + j) * 3.9 + bob
                # Traveling height wave across the terrain (clamped so
                # cuboids never sink below the ground plane)
                h = max(0.5, base + amp * math.sin(t * speed + cube["phase"] * 0.9))
                top, left, right = self._iso_cube_points(
                    cx, cy, h, cube["aw"], cube["dw"], cube["vh"])
                top_id, left_id, right_id = cube["items"]
                self.orb.coords(top_id, *top)
                self.orb.coords(left_id, *left)
                self.orb.coords(right_id, *right)
                # Brightness wave: lerp each face toward the highlight color
                w = 0.5 + 0.5 * math.sin(t * speed * 1.4 - cube["phase"])
                glow = min(1.0, w * (1.5 if busy else 1.0))
                if cube["red"]:
                    # Red cubes pulse toward white-hot
                    self.orb.itemconfig(top_id, fill=self._lerp_color(p["iso_red_hi"], "#ffffff", glow * 0.4))
                    self.orb.itemconfig(left_id, fill=self._lerp_color(p["iso_red_mid"], p["iso_red_hi"], glow * 0.4))
                    self.orb.itemconfig(right_id, fill=self._lerp_color(p["iso_red_lo"], p["iso_red_mid"], glow * 0.35))
                else:
                    self.orb.itemconfig(top_id, fill=self._lerp_color(p["iso_hi"], p["accent_hover"], glow * 0.55))
                    self.orb.itemconfig(left_id, fill=self._lerp_color(p["iso_mid"], p["iso_hi"], glow * 0.4))
                    self.orb.itemconfig(right_id, fill=self._lerp_color(p["iso_lo"], p["iso_mid"], glow * 0.35))

            self.orb.itemconfig(self._iso_shadow, fill=p["shadow"])
            self._orb_after = self.root.after(33, tick)

        tick()

    # ------------------------------------------------------------------
    # Command execution
    # ------------------------------------------------------------------

    PLACEHOLDER = "Type a command or message..."

    def send(self):
        text = self.entry.get().strip()
        if not text or text == self.PLACEHOLDER:
            return
        self.entry.delete(0, "end")

        # If Cortex asked a follow-up question, this message is the answer
        if self._pending:
            question, done, box = self._pending
            box["answer"] = text
            done.set()
            self._pending = None
            self.add_user(text)
            return

        if self._busy:
            self.add_sys("Cortex is still working on the previous request.")
            return

        self.add_user(text)
        self._busy = True
        self.status_label.config(text="Thinking...")
        self._start_typing()

        def work():
            try:
                reply = cortex.handle_command(text, ask=self._ask)
            except Exception as e:
                reply = f"Something went wrong: {e}"
            self._ui(lambda: self._finish(reply))

        threading.Thread(target=work, daemon=True).start()

    def _finish(self, reply):
        self._busy = False
        self._stop_typing()
        self.status_label.config(text="Ready")
        if reply == cortex.EXIT:
            self.add_bot("Goodbye! Closing down.")
            self.root.after(800, self.root.destroy)
        elif reply:
            self._typewriter(str(reply))

    def _ask(self, question):
        """Blocking ask() used by commands needing follow-up input.

        Posts the question as a bot message and waits for the user's
        next chat message (up to 5 minutes).
        """
        done = threading.Event()
        box = {}
        self._ui(lambda: self._arm_pending(question, done, box))
        got = done.wait(timeout=300)
        return box.get("answer", "") if got else ""

    def _arm_pending(self, question, done, box):
        self._pending = (question, done, box)
        self.add_bot(question, tag="ask")
        self.entry.focus_set()

    # ------------------------------------------------------------------
    # Speech I/O
    # ------------------------------------------------------------------

    def listen_speech(self):
        self.mic_btn.config(state="disabled", text="...")

        def work():
            try:
                from Arms.Listen import listen
                text = listen() or ""
            except Exception as e:
                text = ""
                self._ui(lambda: self.add_sys(f"Microphone error: {e}"))
            self._ui(lambda: self._mic_done(text))

        threading.Thread(target=work, daemon=True).start()

    def _mic_done(self, text):
        self.mic_btn.config(state="normal", text="Mic")
        if text:
            self.entry.delete(0, "end")
            self.entry.insert(0, text)
            self.entry.config(fg=self._pal["chatfg"])
            self.entry.focus_set()
        else:
            self.add_sys("Didn't catch that — try again.")


if __name__ == "__main__":
    root = tk.Tk()
    app = CortexGUI(root)
    root.mainloop()
