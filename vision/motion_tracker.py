import cv2
import numpy as np

import paths

EDGES = {
    (0, 1): "m", (0, 2): "c", (1, 3): "m", (2, 4): "c",
    (0, 5): "m", (0, 6): "c", (5, 7): "m", (7, 9): "m",
    (6, 8): "c", (8, 10): "c", (5, 6): "y", (5, 11): "m",
    (6, 12): "c", (11, 12): "y", (11, 13): "m", (13, 15): "m",
    (12, 14): "c", (14, 16): "c",
}


def draw_keypoints(frame, keypoints, confidence_threshold):
    y, x, _ = frame.shape
    shaped = np.squeeze(np.multiply(keypoints, [y, x, 1]))
    for kp in shaped:
        ky, kx, kp_conf = kp
        if kp_conf > confidence_threshold:
            cv2.circle(frame, (int(kx), int(ky)), 4, (0, 255, 0), -1)


def draw_connections(frame, keypoints, edges, confidence_threshold):
    y, x, _ = frame.shape
    shaped = np.squeeze(np.multiply(keypoints, [y, x, 1]))
    for (p1, p2), _color in edges.items():
        y1, x1, c1 = shaped[p1]
        y2, x2, c2 = shaped[p2]
        if (c1 > confidence_threshold) & (c2 > confidence_threshold):
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)


def run_motion_tracker(video_path=None, confidence=0.4):
    """Run MoveNet pose estimation on a video file or webcam (0).

    TensorFlow is imported lazily here — it's a multi-GB dependency that
    must not load unless this feature is actually used.
    """
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(
        model_path=str(paths.DATA_DIR
                       / "lite-model_movenet_singlepose_lightning_3.tflite"))
    interpreter.allocate_tensors()

    video_path = video_path or 0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Unable to open video source: {video_path}")
        return

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            img = tf.image.resize_with_pad(np.expand_dims(frame, axis=0), 192, 192)
            input_image = tf.cast(img, dtype=tf.float32)

            interpreter.set_tensor(input_details[0]["index"], np.array(input_image))
            interpreter.invoke()
            keypoints_with_scores = interpreter.get_tensor(output_details[0]["index"])

            draw_connections(frame, keypoints_with_scores, EDGES, confidence)
            draw_keypoints(frame, keypoints_with_scores, confidence)

            cv2.imshow("Cortex MoveNet Lightning", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_motion_tracker()
