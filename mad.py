import cv2 as c
import pyautogui
import time

face_cascade = c.CascadeClassifier(
    c.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = c.CascadeClassifier(
    c.data.haarcascades + "haarcascade_eye.xml"
)

cam = c.VideoCapture(0)

blink_counter = 0
BLINK_FRAMES = 5
blink_detected = False
last_click_time = 0
CLICK_DELAY = 0.5   # seconds (prevents spam)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = c.cvtColor(frame, c.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)

        if len(eyes) == 0:
            blink_counter += 1
        else:
            blink_counter = 0
            blink_detected = False

        # ---- BLINK CONFIRMED ----
        if blink_counter >= BLINK_FRAMES and not blink_detected:
            current_time = time.time()

            if current_time - last_click_time > CLICK_DELAY:
                pyautogui.click()
                last_click_time = current_time
                blink_detected = True

                c.putText(
                    frame,
                    "CLICK",
                    (x, y - 10),
                    c.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

    c.imshow("Blink Click", frame)

    if c.waitKey(1) & 0xFF == 27:
        break

cam.release()
c.destroyAllWindows()
