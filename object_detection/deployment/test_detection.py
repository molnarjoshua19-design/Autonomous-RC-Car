from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict(
    source="camera_test.jpg",
    device="cpu",
    imgsz=640,
    conf=0.5
)

results[0].save(filename="detection_test.jpg")

print("Detection complete")