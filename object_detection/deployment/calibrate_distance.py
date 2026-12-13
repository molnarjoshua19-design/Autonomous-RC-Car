
import cv2
import time
from ultralytics import YOLO

model = YOLO("best_ncnn_model", task="detect")

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Camera failed to open")

try:
    while True:
        success, frame = cap.read()

        if not success:
            continue

        results = model(
            frame,
            imgsz=320,
            conf=0.5,
            verbose=False
        )[0]

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            width = x2 - x1
            height = y2 - y1
            confidence = float(box.conf[0])

            print(
                f"Width: {width:.1f} px | "
                f"Height: {height:.1f} px | "
                f"Confidence: {confidence:.2f}"
            )

        time.sleep(0.2)

finally:
    cap.release()
