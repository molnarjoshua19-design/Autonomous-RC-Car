
import cv2
import time
from flask import Flask, Response
from ultralytics import YOLO

app = Flask(__name__)

K = 81.632
CAMERA_OFFSET = 0.0508

model = YOLO("best_ncnn_model", task="detect")

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Camera failed to open")


def generate_frames():
    while True:
        start = time.perf_counter()

        success, frame = cap.read()

        if not success:
            continue

        results = model(
            frame,
            imgsz=320,
            conf=0.5,
            verbose=False
        )[0]

        frame_height, frame_width = frame.shape[:2]

        left_boundary = frame_width // 3
        right_boundary = 2 * frame_width // 3

        cv2.line(frame, (left_boundary, 0),
                 (left_boundary, frame_height),
                 (255, 255, 255), 1)

        cv2.line(frame, (right_boundary, 0),
                 (right_boundary, frame_height),
                 (255, 255, 255), 1)

        for box in results.boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            height = float(
                box.xyxy[0][3] - box.xyxy[0][1]
            )

            confidence = float(box.conf[0])

            if height <= 0:
                continue

            distance = K / height - CAMERA_OFFSET

            center_x = (x1 + x2) / 2

            if center_x < left_boundary:
                position = "LEFT"
            elif center_x > right_boundary:
                position = "RIGHT"
            else:
                position = "CENTER"

            clipped = (
                x1 <= 2 or y1 <= 2
                or x2 >= frame_width - 2
                or y2 >= frame_height - 2
            )

            if clipped or distance < 0.5:
                color = (0, 0, 255)
                status = f"CLOSE: {distance:.2f} m"
            elif distance > 2.25:
                color = (0, 165, 255)
                status = f"UNVALIDATED: {distance:.2f} m"
            else:
                color = (0, 255, 0)
                status = f"Est: {distance:.2f} m"

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                color, 2
            )

            cv2.putText(
                frame,
                f"red_cup {confidence:.2f}",
                (x1, max(15, y1 - 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2
            )

            cv2.putText(
                frame,
                f"{status} | {position}",
                (x1, max(30, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2
            )

        fps = 1 / (time.perf_counter() - start)
        inference = results.speed["inference"]

        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Inference: {inference:.1f} ms",
            (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

        success, buffer = cv2.imencode(".jpg", frame)

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.route("/")
def index():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    try:
        app.run(
            host="0.0.0.0",
            port=5000,
            threaded=False
        )
    finally:
        cap.release()
