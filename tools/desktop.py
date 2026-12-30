"""Full desktop automation: mouse, keyboard, windows, screenshots.

Built on pyautogui (with graceful degradation) plus Win32 ctypes for
window management that pyautogui can't do. Every function returns a
short status string so commands can relay it to the user.
"""

import os
import re
import subprocess
import time


def _pyautogui():
    try:
        import pyautogui
        pyautogui.FAILSAFE = True
        return pyautogui
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Mouse
# ---------------------------------------------------------------------------

def mouse_move(x, y):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    pg.moveTo(int(x), int(y), duration=0.2)
    return f"Mouse moved to ({x}, {y})."


def mouse_click(button="left", clicks=1):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    pg.click(button=button, clicks=int(clicks))
    return f"{button} click x{clicks} done."


def mouse_position():
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    x, y = pg.position()
    return f"Mouse is at ({x}, {y})."


# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------

def type_text(text, interval=0.02):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    pg.write(str(text), interval=interval)
    return f"Typed: {text}"


def press_key(key):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    pg.press(str(key).lower())
    return f"Pressed {key}."


def hotkey(*keys):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    pg.hotkey(*[k.lower() for k in keys])
    return f"Hotkey {'+'.join(keys)} sent."


# ---------------------------------------------------------------------------
# Screen / clipboard
# ---------------------------------------------------------------------------

def screenshot():
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    import paths
    out = paths.DATA_DIR / "images" / "desktop_screenshot.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pg.screenshot(str(out))
    return f"Screenshot saved to {out}"


_CLIPBOARD_TYPES = None


def _clipboard_api():
    """Win32 clipboard API with correct 64-bit handle types (ctypes
    truncates pointers to c_int by default, which breaks handles)."""
    global _CLIPBOARD_TYPES
    if _CLIPBOARD_TYPES is None and os.name == "nt":
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        _CLIPBOARD_TYPES = (user32, kernel32)
    return _CLIPBOARD_TYPES


def get_clipboard():
    api = _clipboard_api()
    if not api:
        return ""
    user32, kernel32 = api
    import ctypes
    if not user32.OpenClipboard(0):
        return ""
    try:
        handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
        if handle:
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return ""
            try:
                return ctypes.wstring_at(ptr)
            finally:
                kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()
    return ""


def set_clipboard(text):
    api = _clipboard_api()
    if not api:
        return "Clipboard set is only supported on Windows."
    user32, kernel32 = api
    import ctypes
    data = str(text).encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
    if not handle:
        return "Clipboard allocation failed."
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        kernel32.GlobalFree(handle)
        return "Clipboard allocation failed."
    ctypes.memmove(ptr, data, len(data))
    kernel32.GlobalUnlock(handle)
    if not user32.OpenClipboard(0):
        kernel32.GlobalFree(handle)
        return "Couldn't open the clipboard."
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT
            kernel32.GlobalFree(handle)
            return "Couldn't set clipboard data."
        handle = None  # ownership moved to the clipboard
    finally:
        user32.CloseClipboard()
    return "Clipboard updated."


# ---------------------------------------------------------------------------
# Windows / apps / system
# ---------------------------------------------------------------------------

def list_windows():
    if os.name != "nt":
        return "Window listing is Windows-only."
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    titles = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.strip():
                    titles.append(buf.value)
        return True

    user32.EnumWindows(cb, 0)
    if not titles:
        return "No visible windows found."
    return "Open windows:\n" + "\n".join(f"- {t}" for t in titles[:30])


def open_app(target):
    """Open an app, file, folder or URL via the shell."""
    target = (target or "").strip()
    if not target:
        return "Open what? Give me an app name, file or URL."
    try:
        os.startfile(target)  # Windows shell: apps, files, URLs
        return f"Opening {target}."
    except OSError:
        # Fall back to searching the Start Menu / PATH
        try:
            subprocess.Popen(["cmd", "/c", "start", "", target],
                             shell=False)
            return f"Opening {target}."
        except Exception as e:
            return f"Couldn't open '{target}': {e}"


def lock_pc():
    if os.name == "nt":
        subprocess.Popen(["rundll32.exe", "user32.dll,LockWorkStation"])
        return "PC locked."
    return "Locking is only supported on Windows."


def _shutdown(flag, seconds=60):
    """Run shutdown.exe; flag is 's' (shutdown) or 'r' (restart)."""
    if os.name != "nt":
        return "Power control is only supported on Windows."
    try:
        subprocess.run(["shutdown", f"/{flag}", "/t", str(int(seconds))],
                       check=True, capture_output=True)
        verb = "Shutting down" if flag == "s" else "Restarting"
        return (f"{verb} in {int(seconds)}s — say 'cancel shutdown' "
                f"or run 'shutdown /a' to abort.")
    except Exception as e:
        return f"Power command failed: {e}"


def shutdown_pc(seconds=60):
    return _shutdown("s", seconds)


def restart_pc(seconds=60):
    return _shutdown("r", seconds)


def cancel_shutdown():
    if os.name != "nt":
        return "Power control is only supported on Windows."
    try:
        subprocess.run(["shutdown", "/a"], check=True, capture_output=True)
        return "Shutdown cancelled."
    except Exception as e:
        return f"Nothing to cancel (or failed): {e}"


def volume_up(steps=1):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    for _ in range(int(steps)):
        pg.press("volumeup")
        time.sleep(0.03)
    return f"Volume up {steps} step(s)."


def volume_down(steps=1):
    pg = _pyautogui()
    if not pg:
        return "Desktop control requires 'pyautogui': pip install pyautogui"
    for _ in range(int(steps)):
        pg.press("volumedown")
        time.sleep(0.03)
    return f"Volume down {steps} step(s)."


# ---------------------------------------------------------------------------
# Natural-language front door used by the command dispatcher
# ---------------------------------------------------------------------------

_KEY_ALIASES = {
    "enter": "enter", "return": "enter", "escape": "esc", "esc": "esc",
    "space": "space", "tab": "tab", "backspace": "backspace",
    "delete": "delete", "up": "up", "down": "down", "left": "left",
    "right": "right", "home": "home", "end": "end", "pageup": "pageup",
    "pagedown": "pagedown", "capslock": "capslock", "win": "win",
    "windows": "win", "command": "win", "ctrl": "ctrl", "control": "ctrl",
    "alt": "alt", "shift": "shift",
}


def run(user_input):
    """Parse a free-form desktop command and execute it."""
    text = user_input.strip().lower()

    m = re.match(r"(?:move|move mouse)\s+(?:to\s+)?(-?\d+)\s*[ ,]+(-?\d+)", text)
    if m:
        return mouse_move(m.group(1), m.group(2))

    if re.search(r"\bclick\b", text):
        button = "right" if "right" in text else "double" if "double" in text else "left"
        clicks = 2 if button == "double" else 1
        btn = "left" if button == "double" else button
        return mouse_click(button=btn, clicks=clicks)

    if re.search(r"\b(?:mouse )?position\b", text):
        return mouse_position()

    m = re.match(r"type\s+[\"']?(.*?)[\"']?$", text)
    if m and m.group(1):
        return type_text(m.group(1))

    m = re.match(r"press\s+(?:the\s+)?([a-z ]+?)(?:\s+key)?$", text)
    if m:
        key = _KEY_ALIASES.get(m.group(1).strip(), m.group(1).strip())
        return press_key(key)

    m = re.match(r"hotkey\s+(.+)", text)
    if m:
        keys = [k.strip() for k in re.split(r"[+\s]+", m.group(1)) if k.strip()]
        return hotkey(*keys)

    m = re.match(r"(?:open|launch|start)\s+app\s+(.+)", text)
    if m:
        return open_app(m.group(1).strip())

    if "screenshot" in text:
        return screenshot()

    if "list windows" in text or "what windows" in text or "open windows" in text:
        return list_windows()

    if "lock" in text and ("pc" in text or "computer" in text or "screen" in text):
        return lock_pc()

    return f"Unrecognized desktop command: '{user_input}'"
