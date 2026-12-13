import cv2
import time
from flask import Flask, Response
from ultralytics import YOLO

app = Flask(__name__)

model = YOLO("best_ncnn_model", task="detect")

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Camera failed to open")


def generate_frames():
    while True:
        start = time.perf_counter()

        ret, frame = cap.read()

        if not ret:
            break

        results = model.predict(
            frame,
            device="cpu",
            imgsz=320,
            conf=0.5,
            verbose=False
        )

        annotated = results[0].plot()

        fps = 1 / (time.perf_counter() - start)
        inference = results[0].speed["inference"]

        cv2.putText(
            annotated,
            f"FPS: {fps:.1f} | AI: {inference:.0f} ms",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        success, buffer = cv2.imencode(".jpg", annotated)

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
        app.run(host="0.0.0.0", port=5000, threaded=False)
    finally:
        cap.release()