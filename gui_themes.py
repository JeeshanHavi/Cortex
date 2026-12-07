# ---------------------------------------------------------------------------
# Cortex GUI themes — each palette is fully self-contained.
#
# To expose a theme in the Profile tab, add its name to the "Theme" option
# list in gui.py (_build_profile) and map it in CortexGUI.set_theme().
# ---------------------------------------------------------------------------

# Deep-ink dark theme inspired by isometric data-terrain visuals:
# near-black navy surfaces, cyan accent, layered card shadows, iso grid.
DARK = {
    "bg": "#0d1117", "sidebar": "#11161d", "panel": "#161c26",
    "entry": "#121822", "chatfg": "#e6edf3", "muted": "#8b98a9",
    "accent": "#38bdf8", "accent_hover": "#7dd3fc", "accent_press": "#0284c7",
    "user": "#7dd3fc", "user_bg": "#16324a", "ask": "#fbbf24",
    "ask_bg": "#33270f", "error": "#f87171",
    "btn": "#212a38", "btn_active": "#2b3a4d", "btn_hover": "#27344a",
    "listbg": "#10151d", "separator": "#2a3648",
    "shadow": "#080b10", "grid": "#1b2432",
    "iso_hi": "#4cc9f0", "iso_mid": "#1e5f8a", "iso_lo": "#123a56",
    "iso_red_hi": "#f87171", "iso_red_mid": "#dc2626", "iso_red_lo": "#7f1d1d",
}

LIGHT = {
    "bg": "#f5f5f7", "sidebar": "#fafafa", "panel": "#ffffff",
    "entry": "#f2f2f7", "chatfg": "#1d1d1f", "muted": "#86868b",
    "accent": "#007aff", "accent_hover": "#3395ff", "accent_press": "#0062cc",
    "user": "#007aff", "user_bg": "#e8f1ff", "ask": "#ff9500",
    "ask_bg": "#fff4e0", "error": "#ff3b30",
    "btn": "#ececf1", "btn_active": "#e0e0e5", "btn_hover": "#e3e3e8",
    "listbg": "#ffffff", "separator": "#d8d8de",
    "shadow": "#d8d8e0", "grid": "#ececf2",
    "iso_hi": "#0a84ff", "iso_mid": "#5aa9f0", "iso_lo": "#9cc8f5",
    "iso_red_hi": "#ef4444", "iso_red_mid": "#f87171", "iso_red_lo": "#fca5a5",
}

THEMES = {"dark": DARK, "light": LIGHT}
