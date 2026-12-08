import time

import cv2
import mediapipe as mp
import pyautogui


def run_eye_tracker():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Unable to open webcam.")
        return

    face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
    screen_width, screen_height = pyautogui.size()
    click_cooldown = 0

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            output = face_mesh.process(rgb_frame)
            landmark_points = output.multi_face_landmarks
            frame_height, frame_width, _ = frame.shape

            if landmark_points:
                landmarks = landmark_points[0].landmark
                for id, landmark in enumerate(landmarks[474:478]):
                    x = int(landmark.x * frame_width)
                    y = int(landmark.y * frame_height)
                    cv2.circle(frame, (x, y), 3, (0, 255, 0))
                    if id == 1:
                        screen_x = int(landmark.x * screen_width)
                        screen_y = int(landmark.y * screen_height)
                        pyautogui.moveTo(screen_x, screen_y)

                left = [landmarks[145], landmarks[159]]
                for landmark in left:
                    x = int(landmark.x * frame_width)
                    y = int(landmark.y * frame_height)
                    cv2.circle(frame, (x, y), 3, (0, 255, 255))

                now = time.time()
                if (left[0].y - left[1].y) < 0.004 and now - click_cooldown > 1:
                    pyautogui.click()
                    print("CLICKED")
                    click_cooldown = now

            cv2.imshow("Cortex Eye Controlled Mouse", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_eye_tracker()
