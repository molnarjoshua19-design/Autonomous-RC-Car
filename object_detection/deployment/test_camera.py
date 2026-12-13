import cv2

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Camera failed to open")
    exit()

for _ in range(10):
    ret, frame = cap.read()

if ret:
    cv2.imwrite("camera_test.jpg", frame)
    print("Image captured successfully")
else:
    print("Failed to capture image")

cap.release()