"""Centralized path resolution for Cortex.

All modules should derive filesystem locations from here instead of
hardcoding drive-specific paths, so the project works from any directory.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "DataBase"
DATA_DIR.mkdir(exist_ok=True)

INTENTS_PATH = DATA_DIR / "intents.json"
MODEL_PATH = DATA_DIR / "traindata.pth"
CHAT_LOG_PATH = DATA_DIR / "ChatData.txt"
SCREENSHOT_PATH = DATA_DIR / "images" / "screenshot.png"
TRACKER_OUTPUT_PATH = DATA_DIR / "Test_Graphics" / "output.mp4"
COCO_NAMES_PATH = DATA_DIR / "coco.names"
YOLO_WEIGHTS_PATH = DATA_DIR / "yolov10x.pt"
CHROMEDRIVER_PATH = DATA_DIR / "chromedriver.exe"
