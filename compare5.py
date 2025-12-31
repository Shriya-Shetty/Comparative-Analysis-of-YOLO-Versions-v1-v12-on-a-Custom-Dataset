import cv2
import torch
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*autocast.*deprecated.*"
)

# ================= CONFIG =================
VIDEO_PATH = r"test.mp4"
IMGSZ = 224
CONF = 0.05

# ================= LOAD YOLOv5 =================
model = torch.hub.load(
    "yolov5",
    "custom",
    path="yolov5/runs/train/octopus_yolov5/weights/best.pt",
    source="local"
)

model.conf = CONF
model.iou = 0.45

# ================= VIDEO =================
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), "Cannot open video"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (IMGSZ, IMGSZ))

    # Inference
    results = model(frame)

    # Draw detections
    results.render()
    frame = results.ims[0]

    cv2.imshow("YOLOv5 Live Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
