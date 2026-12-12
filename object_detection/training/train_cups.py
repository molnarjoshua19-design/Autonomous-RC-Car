from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT = Path(__file__).resolve().parent


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Check your virtual environment.")

    print("Using GPU:", torch.cuda.get_device_name(0))

    # Start with the original pretrained YOLO model.
    model = YOLO(str(PROJECT / "yolov8n.pt"))

    # Train using your labeled red-cup images.
    model.train(
        data=str(PROJECT / "data" / "red_cups" / "data.yaml"),
        epochs=50,
        patience=10,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        seed=42,
        project=str(PROJECT / "runs"),
        name="red_cups_first_run",
        plots=True,
    )


if __name__ == "__main__":
    main()