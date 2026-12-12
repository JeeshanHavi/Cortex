"""Accessibility & UI-responsiveness audit layer.

Static audit + runtime guards for the Flet UI. Honest scope: static
checks find *candidate* issues; runtime validation (screen reader,
real GPU load) can't be fully automated — reported as such.

- ``audit_palette()`` — WCAG contrast ratios for the app's actual
  color tokens (computed, not eyeballed).
- ``audit_source()`` — static scan: unlabeled inputs, icon buttons
  without tooltips, unbounded update loops, missing autofocus.
- ``BoundedUpdater`` — min-interval gate so streaming/progress/log
  updates can't exceed a frame budget.
- ``windowed()`` — virtualization helper: render only visible slice
  of long lists.
- ``CancelToken`` — cooperative cancellation for long tasks.
"""
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _lum(hex_color: str) -> float:
    """WCAG relative luminance."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    def f(c):
        return c / 12.92 if c <= 0.03928 else \
            ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = _lum(c1), _lum(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


# app's real palette (from ui/app.py)
PALETTE = {
    "BG": "#0B0D12", "PANEL": "#171C26", "SIDEBAR": "#0F1219",
    "ACCENT": "#8B9CFF", "ACCENT2": "#56C8E8", "TEXT": "#E8ECF3",
    "MUTED": "#8A94A6", "ENTRY": "#11151D", "BTN": "#202735",
    "BORDER": "#272E3A", "GREEN": "#55C99A", "RED": "#F07886",
    "AMBER": "#E7B86A", "ON_ACCENT": "#0B0D12"}


def audit_palette(palette: Optional[Dict[str, str]] = None
                  ) -> List[Dict[str, Any]]:
    """Check text/background pairs against WCAG AA (4.5:1 normal,
    3:1 large)."""
    pal = palette or PALETTE
    pairs = [
        ("TEXT", "BG"), ("TEXT", "PANEL"), ("TEXT", "ENTRY"),
        ("TEXT", "SIDEBAR"),
        ("MUTED", "BG"), ("MUTED", "PANEL"), ("MUTED", "ENTRY"),
        ("ACCENT", "BG"), ("ACCENT", "PANEL"),
        ("ACCENT2", "BG"), ("ACCENT2", "PANEL"),
        ("ON_ACCENT", "ACCENT"), ("ON_ACCENT", "ACCENT2"),
        ("GREEN", "BG"), ("RED", "BG"), ("AMBER", "BG"),
        ("GREEN", "PANEL"), ("RED", "PANEL"), ("AMBER", "PANEL"),
    ]
    findings = []
    for fg, bg in pairs:
        if fg not in pal or bg not in pal:
            continue
        ratio = contrast_ratio(pal[fg], pal[bg])
        ok = ratio >= 4.5
        large_ok = ratio >= 3.0
        findings.append({
            "pair": f"{fg} on {bg}", "ratio": round(ratio, 2),
            "wcag_aa": ok, "wcag_aa_large": large_ok,
            "severity": "ok" if ok else
                        ("warning" if large_ok else "error")})
    return findings


def audit_source(path: Path) -> Dict[str, Any]:
    """Static heuristics on the app source — candidate issues only;
    runtime checks still required."""
    src = Path(path).read_text("utf-8", errors="ignore")
    findings = []
    # TextField without label or hint
    for m in re.finditer(r"ft\.TextField\(([^)]*)\)", src):
        args = m.group(1)
        if "label=" not in args and "hint_text=" not in args \
                and "tooltip" not in args:
            line = src[:m.start()].count("\n") + 1
            findings.append({"kind": "unlabeled_input",
                             "line": line, "severity": "warning"})
    # IconButton without tooltip
    for m in re.finditer(r"ft\.IconButton\(([^)]*)\)", src):
        if "tooltip" not in m.group(1):
            line = src[:m.start()].count("\n") + 1
            findings.append({"kind": "icon_no_tooltip",
                             "line": line, "severity": "info"})
    # page.update inside tight loops / no await sleep nearby
    updates = len(re.findall(r"page\.update\(\)", src))
    sleeps = len(re.findall(r"asyncio\.sleep|time\.sleep", src))
    if updates > 30 and sleeps < updates // 4:
        findings.append({"kind": "frequent_updates",
                         "severity": "warning",
                         "detail": f"{updates} page.update() calls "
                                   f"vs {sleeps} sleeps — check "
                                   f"streaming throttle"})
    # keyboard support
    has_keyboard = "on_keyboard_event" in src or \
        "on_submit" in src or "on_key" in src
    findings.append({"kind": "keyboard_nav",
                     "present": has_keyboard,
                     "severity": "ok" if has_keyboard else "warning"})
    # autofocus
    findings.append({"kind": "autofocus",
                     "present": "autofocus=True" in src,
                     "severity": "info"})
    # scrollable containers for long content
    scrollables = len(re.findall(r"scroll=ft\.ScrollMode", src))
    findings.append({"kind": "scrollable_regions",
                     "count": scrollables,
                     "severity": "ok" if scrollables >= 2
                     else "warning"})
    return {"file": str(path), "findings": findings,
            "n_findings": len(findings),
            "note": "static heuristics — runtime a11y validation "
                    "(screen reader, real load) still required"}


class BoundedUpdater:
    """Min-interval gate — streaming/progress/log updates can't
    exceed the frame budget. Thread-safe."""

    def __init__(self, min_interval_s: float = 0.04):
        self.min_interval = min_interval_s
        self._last = 0.0
        self._lock = threading.Lock()
        self._pending = None
        self.dropped = 0

    def should_update(self, force: bool = False) -> bool:
        with self._lock:
            now = time.time()
            if force or now - self._last >= self.min_interval:
                self._last = now
                return True
            self.dropped += 1
            return False

    def update(self, fn: Callable, force: bool = False) -> bool:
        """Run fn() only if interval elapsed — returns whether it ran."""
        if self.should_update(force):
            try:
                fn()
                return True
            except Exception:
                return False
        return False

    @property
    def drop_rate(self) -> float:
        with self._lock:
            return self.dropped


class CancelToken:
    """Cooperative cancellation for long-running tasks."""

    def __init__(self):
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self, msg: str = "cancelled"):
        if self._cancelled.is_set():
            raise InterruptedError(msg)

    def reset(self):
        self._cancelled.clear()


def windowed(items: List[Any], offset: int, limit: int
             ) -> Tuple[List[Any], Dict[str, Any]]:
    """Virtualization helper — return visible slice + scroll meta."""
    total = len(items)
    offset = max(0, min(offset, total))
    limit = max(1, limit)
    sl = items[offset:offset + limit]
    return sl, {"offset": offset, "limit": limit, "total": total,
                "has_more": offset + limit < total,
                "rendered": len(sl)}


def truncation_plan(text: str, max_chars: int = 50000
                    ) -> Dict[str, Any]:
    """Plan for huge text (long responses/code/diagnostics): head +
    tail kept, middle elided with marker."""
    if len(text) <= max_chars:
        return {"text": text, "truncated": False}
    head = max_chars // 3
    tail = max_chars // 3
    elided = len(text) - head - tail
    return {"text": text[:head] +
            f"\n\n[… {elided} chars elided — use export for full] …\n\n"
            + text[-tail:],
            "truncated": True, "elided_chars": elided,
            "original_len": len(text)}
