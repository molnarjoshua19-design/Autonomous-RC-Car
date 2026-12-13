
import cv2
import time
from flask import Flask, Response
from ultralytics import YOLO
from avoidance_logic import decide_action
from vehicle_control_final import VehicleControl


app = Flask(__name__)

# Model and camera settings
MODEL_PATH = "best_ncnn_model"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE = 0.50

# Distance calibration
DISTANCE_CONSTANT = 81.632
CAMERA_OFFSET = 0.0508
MIN_DISTANCE = 0.40
MAX_DISTANCE = 1.60
CLIP_MARGIN = 5

# Maximum processing time for a valid command
COMMAND_TIMEOUT = 0.25

# Load model
model = YOLO(MODEL_PATH, task="detect")

# Initialize camera
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Camera failed to open")

# Initialize Pixhawk connection
try:
    vehicle = VehicleControl()
except Exception:
    cap.release()
    raise


def process_frames():

    while True:

        start_time = time.perf_counter()

        success, frame = cap.read()

        if not success:

            vehicle.stop()
            print("COMMAND: STOP - Camera failure")
            break

        height, width = frame.shape[:2]
        annotated = frame.copy()
        obstacles = []

        # Run object detection
        inference_start = time.perf_counter()

        results = model.predict(
            frame,
            imgsz=320,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        # Draw left, center, and right zones
        cv2.line(
            annotated,
            (width // 3, 0),
            (width // 3, height),
            (255, 255, 255),
            1
        )

        cv2.line(
            annotated,
            (2 * width // 3, 0),
            (2 * width // 3, height),
            (255, 255, 255),
            1
        )

        # Process detected objects
        for box in results[0].boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            box_height = float(
                box.xyxy[0][3] - box.xyxy[0][1]
            )

            if box_height <= 0:
                continue

            center_x = (x1 + x2) / 2

            # Estimate distance from front bumper
            distance = (
                DISTANCE_CONSTANT / box_height
            ) - CAMERA_OFFSET

            distance = max(0.0, distance)

            # Determine obstacle position
            if center_x < width / 3:
                position = "LEFT"

            elif center_x > 2 * width / 3:
                position = "RIGHT"

            else:
                position = "CENTER"

            # Check if object is clipped
            clipped = (
                x1 <= CLIP_MARGIN
                or y1 <= CLIP_MARGIN
                or x2 >= width - CLIP_MARGIN
                or y2 >= height - CLIP_MARGIN
            )

            # Store obstacle information
            obstacles.append({
                "distance": distance,
                "position": position,
                "clipped": clipped
            })

            # Determine bounding box color and label
            if clipped:

                color = (0, 0, 255)
                status = "CLIPPED / UNRELIABLE"

            elif distance < MIN_DISTANCE:

                color = (0, 0, 255)
                status = f"CLOSE: {distance:.2f} m"

            elif distance > MAX_DISTANCE:

                color = (0, 255, 255)
                status = f"UNVALIDATED: {distance:.2f} m"

            elif distance <= 0.50:

                color = (0, 0, 255)
                status = f"{distance:.2f} m"

            elif distance <= 1.20:

                color = (0, 255, 255)
                status = f"{distance:.2f} m"

            else:

                color = (0, 255, 0)
                status = f"{distance:.2f} m"

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Draw detection confidence
            cv2.putText(
                annotated,
                f"{class_name} {confidence:.2f}",
                (x1, max(20, y1 - 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            # Draw distance and position
            cv2.putText(
                annotated,
                f"{status} | {position}",
                (x1, max(40, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        # Generate driving command
        action = decide_action(obstacles)

        # Stop for clipped or extremely close objects
        if any(
            obj["clipped"]
            or obj["distance"] < MIN_DISTANCE
            for obj in obstacles
        ):
            action = "STOP"

        # Reject commands from slow processing cycles
        if time.perf_counter() - start_time > COMMAND_TIMEOUT:
            action = "STOP"

        # Reject unknown commands
        if action not in (
            "STRAIGHT",
            "TURN LEFT",
            "TURN RIGHT",
            "STOP"
        ):
            action = "STOP"

        # Send driving command to Pixhawk
        vehicle.drive(action)

        # Determine command color
        if action == "STOP":
            action_color = (0, 0, 255)

        elif action == "STRAIGHT":
            action_color = (0, 255, 0)

        else:
            action_color = (0, 255, 255)

        # Calculate FPS
        elapsed = time.perf_counter() - start_time
        fps = 1 / max(elapsed, 0.000001)

        # Display FPS
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Display inference time
        cv2.putText(
            annotated,
            f"Inference: {inference_ms:.1f} ms",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Display obstacle count
        cv2.putText(
            annotated,
            f"Obstacles: {len(obstacles)}",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Draw command background
        cv2.rectangle(
            annotated,
            (0, height - 45),
            (width, height),
            (0, 0, 0),
            -1
        )

        # Display driving command
        cv2.putText(
            annotated,
            f"COMMAND: {action}",
            (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            action_color,
            2
        )

        # Encode frame for browser streaming
        success, buffer = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not success:
            vehicle.stop()
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


def generate_frames():

    try:

        yield from process_frames()

    except Exception as error:

        print(f"Detection error: {error}")

    finally:

        vehicle.stop()
        print("Detection stream stopped")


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
            threaded=False,
            use_reloader=False
        )

    finally:

        try:
            vehicle.close()

        finally:
            cap.release()
