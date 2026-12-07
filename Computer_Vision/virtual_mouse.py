import time

import paths


def v_mouse(stop_event=None):
    """Run the hand-tracking virtual mouse.

    Pass a threading.Event as ``stop_event`` to stop the loop remotely,
    or press 'q' / ESC in the camera window to quit.
    """
    import cv2
    import numpy as np
    import autopy  # Install using "pip install autopy"
    import pyautogui  # Install using "pip install pyautogui"
    from Computer_Vision import hand_tracker as ht

    width, height = 640, 480
    frame_r = 100
    smoothening = 8
    prev_x, prev_y = 0, 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Unable to open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    detector = ht.handDetector(maxHands=1)
    screen_width, screen_height = autopy.screen.size()
    paths.SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    p_time = 0
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            success, img = cap.read()
            if not success:
                break

            img = detector.findHands(img)
            lmlist, _ = detector.findPosition(img)

            if lmlist:
                x1, y1 = lmlist[8][1:]  # Index finger tip
                fingers = detector.fingersUp()
                cv2.rectangle(img, (frame_r, frame_r),
                              (width - frame_r, height - frame_r), (255, 0, 255), 2)

                # Forefinger up, middle finger down -> move cursor
                if fingers[1] == 1 and fingers[2] == 0:
                    x3_inter = np.interp(x1, (frame_r, width - frame_r), (0, screen_width))
                    y3_inter = np.interp(y1, (frame_r, height - frame_r), (0, screen_height))
                    curr_x = prev_x + (x3_inter - prev_x) / smoothening
                    curr_y = prev_y + (y3_inter - prev_y) / smoothening
                    autopy.mouse.move(screen_width - curr_x, curr_y)
                    cv2.circle(img, (x1, y1), 7, (255, 0, 255), cv2.FILLED)
                    prev_x, prev_y = curr_x, curr_y

                # Middle + ring fingers close -> right click
                if fingers[2] == 1 and fingers[3] == 1:
                    length, img, line_info = detector.findDistance(12, 16, img)
                    if length < 40:
                        cv2.circle(img, (line_info[4], line_info[5]), 15, (0, 255, 0), cv2.FILLED)
                        autopy.mouse.click(autopy.mouse.Button.RIGHT)

                # Forefinger + middle finger close -> left click
                if fingers[1] == 1 and fingers[2] == 1:
                    length, img, line_info = detector.findDistance(8, 12, img)
                    if length < 40:
                        cv2.circle(img, (line_info[4], line_info[5]), 15, (0, 255, 0), cv2.FILLED)
                        autopy.mouse.click()

                # All fingers up -> screenshot
                if fingers == [1, 1, 1, 1, 1]:
                    pyautogui.screenshot(str(paths.SCREENSHOT_PATH))
                    cv2.putText(img, "Screenshot Taken", (200, 100),
                                cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)

            c_time = time.time()
            fps = 1 / (c_time - p_time) if c_time > p_time else 0
            p_time = c_time
            cv2.putText(img, str(int(fps)), (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
            cv2.imshow("Cortex Virtual Mouse", img)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):  # 'q' or ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
