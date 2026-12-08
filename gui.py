"""Cortex launcher — starts the Flet desktop UI.

    python gui.py            # modern Flet interface
    python -m ui.app         # same thing
    python legacy/tkinter_app.py   # old Tkinter UI (kept for reference)
"""

import sys

if __name__ == "__main__":
    if "--tk" in sys.argv or "legacy" in sys.argv:
        import runpy
        runpy.run_path("legacy/tkinter_app.py", run_name="__main__")
    else:
        from ui.app import run
        run()
