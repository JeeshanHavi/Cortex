import datetime
import logging
import os
import threading
from collections import defaultdict

import cv2
import numpy as np
import torch
from absl import flags
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLOv10

import paths

flags.DEFINE_string("video", "0", "Path to input video or webcam index (0)")
flags.DEFINE_string("output", str(paths.TRACKER_OUTPUT_PATH), "Path to output video")
flags.DEFINE_float("conf", 0.50, "Confidence threshold")
flags.DEFINE_integer("blur_id", None, "Class ID to apply Gaussian Blur")
flags.DEFINE_integer("class_id", None, "Class ID to track")

FLAGS = flags.FLAGS


def _initialize_video_capture(video_input):
    if video_input.isdigit():
        video_input = int(video_input)
    cap = cv2.VideoCapture(video_input)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video source: {video_input}")
    return cap


def _initialize_model():
    model_path = str(paths.YOLO_WEIGHTS_PATH)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLOv10(model_path).to(device)
    logging.info(f"Using {device} as processing device")
    return model


def _load_class_names():
    classes_path = str(paths.COCO_NAMES_PATH)
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"Class names file not found at {classes_path}")
    with open(classes_path, "r", encoding="utf-8") as f:
        return f.read().strip().split("\n")


def _process_frame(frame, model, tracker):
    results = model(frame, verbose=False)[0]
    detections = []
    for det in results.boxes:
        label, confidence, bbox = det.cls, det.conf, det.xyxy[0]
        x1, y1, x2, y2 = map(int, bbox)
        class_id = int(label)

        if FLAGS.class_id is None:
            if confidence < FLAGS.conf:
                continue
        elif class_id != FLAGS.class_id or confidence < FLAGS.conf:
            continue

        detections.append([[x1, y1, x2 - x1, y2 - y1], confidence, class_id])

    return tracker.update_tracks(detections, frame=frame)


def _draw_tracks(frame, tracks, class_names, colors, class_counters, track_class_mapping):
    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        x1, y1, x2, y2 = map(int, track.to_ltrb())
        class_id = track.get_det_class()
        color = colors[class_id]
        b, g, r = map(int, color)

        if track_id not in track_class_mapping:
            class_counters[class_id] += 1
            track_class_mapping[track_id] = class_counters[class_id]

        text = f"{track_class_mapping[track_id]} - {class_names[class_id]}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (b, g, r), 2)
        cv2.rectangle(frame, (x1 - 1, y1 - 20), (x1 + len(text) * 12, y1), (b, g, r), -1)
        cv2.putText(frame, text, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        if FLAGS.blur_id is not None and class_id == FLAGS.blur_id:
            if 0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]:
                frame[y1:y2, x1:x2] = cv2.GaussianBlur(frame[y1:y2, x1:x2], (99, 99), 3)

    return frame


def object_tracking(stop_event: threading.Event = None):
    """Run YOLOv10 + DeepSORT object tracking.

    Pass a threading.Event as ``stop_event`` to stop remotely, or press
    'q' in the preview window.
    """
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    cap = writer = None
    try:
        cap = _initialize_video_capture(FLAGS.video)
        model = _initialize_model()
        class_names = _load_class_names()

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        paths.TRACKER_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(paths.TRACKER_OUTPUT_PATH), fourcc, fps, (frame_width, frame_height))

        tracker = DeepSort(max_age=20, n_init=3)
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(len(class_names), 3))
        class_counters = defaultdict(int)
        track_class_mapping = {}
        frame_count = 0

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            start = datetime.datetime.now()
            ret, frame = cap.read()
            if not ret:
                break

            tracks = _process_frame(frame, model, tracker)
            frame = _draw_tracks(frame, tracks, class_names, colors, class_counters, track_class_mapping)

            elapsed = (datetime.datetime.now() - start).total_seconds()
            logger.info(f"Time to process frame {frame_count}: {elapsed:.2f} seconds")
            frame_count += 1

            fps_text = f"FPS: {1 / elapsed:.2f}" if elapsed > 0 else "FPS: --"
            cv2.putText(frame, fps_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 8)

            writer.write(frame)
            cv2.imshow("Cortex Object Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        logger.info("Class counts:")
        for class_id, count in class_counters.items():
            logger.info(f"{class_names[class_id]}: {count}")

    except Exception:
        logger.exception("An error occurred during processing")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    object_tracking()
