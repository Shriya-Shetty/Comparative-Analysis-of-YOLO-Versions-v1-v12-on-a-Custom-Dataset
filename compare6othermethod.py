import sys
import os
import torch
import cv2
import numpy as np

# ===================== PATHS =====================
YOLOV6_ROOT = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\YOLOv6"
WEIGHTS = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\YOLOv6\runs\train\exp1\weights\best_ckpt.pt"
VIDEO = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\test.mp4"
# =================================================

sys.path.append(YOLOV6_ROOT)

# ---- PyTorch 2.6 compatibility patch ----
_original_load = torch.load
def patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = patched_torch_load

from yolov6.layers.common import DetectBackend
from yolov6.data.data_augment import letterbox
from yolov6.utils.nms import non_max_suppression

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load model
model = DetectBackend(WEIGHTS, device=device)
stride = model.stride
model.eval()

# Inference params
IMG_SIZE = 640
CONF_THRES = 0.02
IOU_THRES = 0.45

# Open video
cap = cv2.VideoCapture(VIDEO)
assert cap.isOpened(), "Failed to open video"

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(
    "output_octopus.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

# ------------------ RUN ------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    img, ratio, pad = letterbox(frame, IMG_SIZE, stride=stride, auto=False)
    img = img.transpose((2, 0, 1))[::-1]  # BGR → RGB
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0
    img = img.unsqueeze(0)

    with torch.no_grad():
        pred = model(img)

    det = non_max_suppression(pred, CONF_THRES, IOU_THRES)[0]


    if det is not None and len(det):
        det[:, :4] -= torch.tensor(
            [pad[0], pad[1], pad[0], pad[1]],
            device=det.device
        )
        det[:, :4] /= ratio

        for *xyxy, conf, cls in det:
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"octopus {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    out.write(frame)

cap.release()
out.release()
print("Detection complete → output_octopus.mp4")
