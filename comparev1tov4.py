import cv2
import torch
import torch.nn as nn
import yaml
import numpy as np

# ================= CONFIG =================
VIDEO_PATH = r"test.mp4"
DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"

IMG_SIZE = 224
GRID_SIZE = 7
CONF_THRESH = 0.12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= LOAD YAML =================
with open(DATA_YAML, "r") as f:
    data = yaml.safe_load(f)

NUM_CLASSES = data["nc"]
CLASS_NAMES = data["names"]

# ================= MODELS =================

# ---- YOLOv1 ----
yolo_v1 = nn.Sequential(
    nn.Conv2d(3, 64, 7, stride=2, padding=3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 192, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(192, 128, 1),
    nn.ReLU(),
    nn.Conv2d(128, 256, 3, padding=1),
    nn.ReLU(),
    nn.Conv2d(256, 256, 1),
    nn.ReLU(),
    nn.Conv2d(256, 512, 3, padding=1),
    nn.ReLU(),

    nn.AdaptiveAvgPool2d((GRID_SIZE, GRID_SIZE)),
    nn.Conv2d(512, 5 + NUM_CLASSES, 1)
).to(DEVICE)

yolo_v1.load_state_dict(torch.load("yolov1_detector.pth", map_location=DEVICE))
yolo_v1.eval()

# ---- YOLOv2 ----
yolo_v2 = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 128, 3, padding=1),
    nn.ReLU(),

    nn.BatchNorm2d(128),
    nn.Conv2d(128, 256, 3, padding=1),
    nn.ReLU(),

    nn.AdaptiveAvgPool2d((GRID_SIZE, GRID_SIZE)),
    nn.Conv2d(256, 5 + NUM_CLASSES, 1)
).to(DEVICE)

yolo_v2.load_state_dict(torch.load("yolo_v2_detector.pth", map_location=DEVICE))
yolo_v2.eval()

# ---- YOLOv3 ----
yolo_v3 = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 128, 3, padding=1),
    nn.ReLU(),

    nn.Conv2d(128, 256, 3, padding=1),
    nn.ReLU(),

    nn.Conv2d(256, 512, 3, padding=1),
    nn.ReLU(),

    nn.AdaptiveAvgPool2d((GRID_SIZE, GRID_SIZE)),
    nn.Conv2d(512, 5 + NUM_CLASSES, 1)
).to(DEVICE)

yolo_v3.load_state_dict(torch.load("yolo_v3_detector.pth", map_location=DEVICE))
yolo_v3.eval()

# ---- YOLOv4 ----
yolo_v4 = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 128, 3, padding=1),
    nn.ReLU(),

    nn.Conv2d(128, 256, 3, padding=1),
    nn.ReLU(),
    nn.Conv2d(256, 256, 3, padding=1),
    nn.ReLU(),

    nn.AdaptiveAvgPool2d((GRID_SIZE, GRID_SIZE)),
    nn.Conv2d(256, 5 + NUM_CLASSES, 1)
).to(DEVICE)

yolo_v4.load_state_dict(torch.load("yolo_v4_detector.pth", map_location=DEVICE))
yolo_v4.eval()

models = [
    ("YOLOv1", yolo_v1, (0, 255, 0)),
    ("YOLOv2", yolo_v2, (255, 0, 0)),
    ("YOLOv3", yolo_v3, (0, 0, 255)),
    ("YOLOv4", yolo_v4, (255, 255, 0))
]

# ================= HELPER =================
def run_model(frame, model, color, label):
    h, w, _ = frame.shape
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img[:, :, ::-1].copy()
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).float() / 255.0
    img = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = model(img)

    preds = preds.squeeze(0).permute(1, 2, 0)
    cell_w, cell_h = w / GRID_SIZE, h / GRID_SIZE

    for j in range(GRID_SIZE):
        for i in range(GRID_SIZE):
            cell = preds[j, i]
            conf = cell[0].item()
            if conf < CONF_THRESH:
                continue

            x, y, bw, bh = cell[1:5]
            cls = torch.argmax(cell[5:]).item()

            cx = (i + x.item()) * cell_w
            cy = (j + y.item()) * cell_h
            bw, bh = bw.item() * w, bh.item() * h

            x1, y1 = int(cx - bw / 2), int(cy - bh / 2)
            x2, y2 = int(cx + bw / 2), int(cy + bh / 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, CLASS_NAMES[cls], (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return frame

# ================= VIDEO LOOP =================
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), "Video not found"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    outputs = []
    for name, model, color in models:
        outputs.append(run_model(frame.copy(), model, color, name))

    DISPLAY_SCALE = 0.5  # try 0.4 if still large

    # resize each output frame
    outputs = [
        cv2.resize(o, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        for o in outputs
    ]

    top = np.hstack((outputs[0], outputs[1]))
    bottom = np.hstack((outputs[2], outputs[3]))
    grid = np.vstack((top, bottom))

    cv2.imshow("YOLO v1 vs v2 vs v3 vs v4", grid)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
