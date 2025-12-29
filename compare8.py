import cv2
from ultralytics import YOLO

# ================= CONFIG =================
VIDEO_PATH = r"test.mp4"
WEIGHTS = r"runs/detect/octopus_yolov8/weights/best.pt"
IMGSZ = 640
CONF = 0.12

# ================= LOAD MODEL =================
model = YOLO(WEIGHTS)

# ================= VIDEO =================
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), "Cannot open video"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(
        frame,
        imgsz=IMGSZ,
        conf=CONF,
        verbose=False
    )[0]

    # Draw boxes
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"octopus {conf:.2f}",
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("YOLOv8 Inference", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
