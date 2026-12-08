"""Identify objects/scenes in an image.

Primary: local YOLOv8n detection (fast, offline, private).
Fallback: configured vision LLM (Gemini) via curl — urllib hangs on
this machine's network path, curl works.
"""

import base64
import json
import os
import subprocess
import tempfile

import numpy as np

import paths

_MODEL = None
_WEIGHTS = paths.DATA_DIR / "yolov8n.pt"

GEMINI_PROMPT = (
    "Look at this image. List the main objects you can see with a "
    "brief description of each, then say in one line what the scene "
    "appears to be. Be concise."
)


def _model():
    """Lazily load YOLOv8n; returns model or None."""
    global _MODEL
    if _MODEL is None:
        try:
            from ultralytics import YOLO
            _MODEL = YOLO(str(_WEIGHTS))
        except Exception:
            _MODEL = False
    return _MODEL or None


def _yolo_detect(image_bytes):
    """Return list of (label, confidence) or None on failure."""
    model = _model()
    if model is None:
        return None
    try:
        import cv2
        arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return []
        res = model.predict(img, verbose=False, imgsz=640)[0]
        out = []
        if res.boxes is not None:
            for b in res.boxes:
                conf = float(b.conf[0])
                if conf < 0.35:
                    continue
                label = model.names[int(b.cls[0])]
                out.append((label, conf))
        # dedupe labels, keep best confidence
        best = {}
        for label, conf in out:
            if label not in best or conf > best[label]:
                best[label] = conf
        return sorted(best.items(), key=lambda x: -x[1])
    except Exception:
        return None


def _gemini_describe(image_bytes):
    """Scene description via Gemini OpenAI-compatible endpoint (curl)."""
    try:
        s = json.loads(
            (paths.DATA_DIR / "llm_settings.json").read_text(
                encoding="utf-8"))
    except Exception:
        return None
    key = s.get("api_key") or ""
    if s.get("provider") != "gemini" or not key:
        return None
    base = (s.get("base_url") or "").rstrip("/") or \
        "https://generativelanguage.googleapis.com/v1beta/openai"
    b64 = base64.b64encode(image_bytes).decode()
    payload = json.dumps({
        "model": "gemini-2.0-flash",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": GEMINI_PROMPT},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
        "max_tokens": 400,
    })
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as f:
            f.write(payload)
            tmp = f.name
        out = subprocess.run(
            ["curl", "-s", "--max-time", "60", "-X", "POST",
             base + "/chat/completions",
             "-H", "Content-Type: application/json",
             "-H", f"Authorization: Bearer {key}",
             "-d", f"@{tmp}"],
            capture_output=True, text=True, timeout=70)
        data = json.loads(out.stdout)
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def identify(image_bytes):
    """Return an object/scene description, or None if unavailable."""
    dets = _yolo_detect(image_bytes)
    if dets:
        items = ", ".join(f"{lbl} ({int(c * 100)}%)"
                          for lbl, c in dets[:8])
        return f"I can see: {items}."
    if dets is not None:  # model ran but found nothing
        desc = _gemini_describe(image_bytes)
        return desc or "I couldn't make out any clear objects."
    # YOLO unavailable → try the vision LLM
    return _gemini_describe(image_bytes)
