from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT = Path(__file__).resolve().parent


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot access your GPU. "
            "Check that the correct virtual environment is active."
        )

    print("Using GPU:", torch.cuda.get_device_name(0))

    # Download pretrained YOLOv8 nano weights on the first run.
    model = YOLO("yolov8n.pt")

    # Fine-tune the model using your prepared cone dataset.
    model.train(
        data=str(PROJECT / "cones.yaml"),
        epochs=2,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        seed=42,
        project=str(PROJECT / "runs"),
        name="cone_first_run",
        plots=True,
    )


if __name__ == "__main__":
    main()