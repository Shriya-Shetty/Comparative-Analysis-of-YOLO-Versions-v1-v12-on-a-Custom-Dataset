import sys
import os
import torch
import torch.serialization
import numpy as np
import cv2
import time
from ultralytics import YOLO

# ===================== 1. PATH CONFIGURATION =====================
BASE_DIR = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset"
YOLOV7_ROOT = os.path.join(BASE_DIR, "yolov7")
V6_WEIGHTS = os.path.join(BASE_DIR, "runs", "detect", "octopus_yolov6", "weights", "best.pt")
V7_WEIGHTS = os.path.join(YOLOV7_ROOT, "runs", "train", "octopus_yolov7", "weights", "best.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "test.mp4")

if YOLOV7_ROOT not in sys.path:
    sys.path.insert(0, YOLOV7_ROOT)

# ===================== 2. RECURSION-SAFE PYTORCH PATCH =====================
if not hasattr(torch, '_is_patched_v7'):
    _original_load = torch.serialization.load
    def safe_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    torch.load = safe_load
    torch.serialization.load = safe_load
    torch._is_patched_v7 = True

# ===================== 3. IMPORTS & MODEL LOAD =====================
from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Models
model_v6 = YOLO(V6_WEIGHTS)
model_v7 = attempt_load(V7_WEIGHTS, map_location=device)
model_v7.eval()

# Common Params for both
IMG_SIZE = 224  # Set to 640 for much better accuracy on v7
CONF_V6 = 0.03
CONF_V7 = 0.12

# ===================== 4. VIDEO LOOP =====================
cap = cv2.VideoCapture(VIDEO_PATH)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # --- YOLOv6 (Left) ---
    res_v6 = model_v6(frame, imgsz=IMG_SIZE, conf=CONF_V6, verbose=False)[0]
    img_v6 = res_v6.plot()

    # --- YOLOv7 (Right) ---
    # 1. Preprocess
    img_v7_in = letterbox(frame, IMG_SIZE, stride=32, auto=False)[0]
    img_v7_in = img_v7_in[:, :, ::-1].transpose(2, 0, 1)
    img_v7_in = np.ascontiguousarray(img_v7_in)
    img_v7_in = torch.from_numpy(img_v7_in).to(device).float() / 255.0
    img_v7_in = img_v7_in.unsqueeze(0)

    # 2. Predict
    with torch.no_grad():
        pred_v7 = model_v7(img_v7_in)[0]
    
    # 3. Post-process
    det_v7 = non_max_suppression(pred_v7, CONF_V7, 0.45)[0]
    img_v7 = frame.copy()
    
    if det_v7 is not None and len(det_v7):
        det_v7[:, :4] = scale_coords(img_v7_in.shape[2:], det_v7[:, :4], img_v7.shape).round()
        for *xyxy, conf, cls in det_v7:
            x1, y1, x2, y2 = map(int, xyxy)
            # Match the Green look for consistency
            cv2.rectangle(img_v7, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_v7, f"v7 {conf:.2f}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ===================== 5. SIDE-BY-SIDE =====================
    # Resize to fit screen (e.g., 1280x480 total)
    h_disp, w_disp = 480, 640
    out_v6 = cv2.resize(img_v6, (w_disp, h_disp))
    out_v7 = cv2.resize(img_v7, (w_disp, h_disp))
    
    combined = np.hstack((out_v6, out_v7))
    
    # Header Labels
    cv2.rectangle(combined, (0, 0), (200, 50), (0,0,0), -1)
    cv2.putText(combined, "YOLOv6", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.rectangle(combined, (w_disp, 0), (w_disp+200, 50), (0,0,0), -1)
    cv2.putText(combined, "YOLOv7", (w_disp + 20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Comparison: v6 (Left) vs v7 (Right)", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()