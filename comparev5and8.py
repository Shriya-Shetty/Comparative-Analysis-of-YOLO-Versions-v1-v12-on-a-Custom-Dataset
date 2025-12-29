import cv2
import torch
import warnings
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# ================= CONFIG =================
VIDEO_PATH = r"test.mp4"

YOLOV5_WEIGHTS = r"yolov5/runs/train/octopus_yolov5/weights/best.pt"
YOLOV8_WEIGHTS = r"runs/detect/octopus_yolov8/weights/best.pt"

IMGSZ_V5 = 224
IMGSZ_V8 = 640
CONF = 0.12
DISPLAY_SCALE = 0.6  # shrink so both fit on screen

# ================= UTILS =================
def resize_to_same_height(img, target_h):
    h, w = img.shape[:2]
    scale = target_h / h
    return cv2.resize(img, (int(w * scale), target_h))

def draw_title(img, text, color):
    cv2.putText(
        img,
        text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
        cv2.LINE_AA
    )

# ================= LOAD MODELS =================
print("Loading YOLOv5...")
y5 = torch.hub.load(
    "yolov5",
    "custom",
    path=YOLOV5_WEIGHTS,
    source="local"
)
y5.conf = CONF

print("Loading YOLOv8...")
y8 = YOLO(YOLOV8_WEIGHTS)

# ================= VIDEO =================
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), "Cannot open video"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ---------- YOLOv5 (224) ----------
    f5 = cv2.resize(frame, (IMGSZ_V5, IMGSZ_V5))
    r5 = y5(f5)
    r5.render()
    f5 = r5.ims[0].copy()
    draw_title(f5, "YOLOv5 (224)", (0, 255, 0))

    # ---------- YOLOv8 (640) ----------
    f8 = cv2.resize(frame, (IMGSZ_V8, IMGSZ_V8))
    r8 = y8.predict(
        f8,
        imgsz=IMGSZ_V8,
        conf=CONF,
        verbose=False
    )[0]

    for box in r8.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(f8, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            f8,
            f"{conf:.2f}",
            (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    draw_title(f8, "YOLOv8 (640)", (255, 0, 0))

    # ---------- RESIZE FOR DISPLAY ----------
    f5 = cv2.resize(f5, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    f8 = cv2.resize(f8, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)

    # ---------- FORCE SAME HEIGHT ----------
    target_h = min(f5.shape[0], f8.shape[0])
    f5 = resize_to_same_height(f5, target_h)
    f8 = resize_to_same_height(f8, target_h)

    # ---------- CONCAT ----------
    combined = cv2.hconcat([f5, f8])

    cv2.imshow("YOLOv5 (224)  |  YOLOv8 (640)", combined)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
