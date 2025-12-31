import cv2
import numpy as np
import time
from ultralytics import YOLO

# ===================== 1. PATH CONFIGURATION =====================
VIDEO_PATH = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\test.mp4"

PATHS = {
    "v9":  r"runs\detect\octopus_yolov9\weights\best.pt",
    "v10": r"runs\detect\octopus_yolov10\weights\best.pt",
    "v11": r"runs\detect\octopus_yolov11\weights\best.pt",
    "v12": r"runs\detect\octopus_yolov12\weights\best.pt"
}

# Version-specific Image Sizes
IMG_SIZES = {
    "v9": 224,
    "v10": 640,
    "v11": 640,
    "v12": 640
}

# Version-specific Confidence Thresholds
# Tune these based on which version is "noisier" or "stricter"
CONF_THRESHOLDS = {
    "v9": 0.30,
    "v10": 0.10,
    "v11": 0.12,
    "v12": 0.12  # v12 (Attention) often benefits from a higher threshold to reduce ghosts
}

# ===================== 2. INITIALIZATION =====================
models = {name: YOLO(path) for name, path in PATHS.items()}
cap = cv2.VideoCapture(VIDEO_PATH)

print("🚀 Running 2x2 Comparison with custom thresholds. Press 'q' to quit.")

# ===================== 3. INFERENCE LOOP =====================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frames_out = []
    
    for name, model in models.items():
        # Retrieve specific parameters for the current model
        current_imgsz = IMG_SIZES.get(name, 640)
        current_conf = CONF_THRESHOLDS.get(name, 0.25)
        
        # Run inference
        results = model(frame, conf=current_conf, imgsz=current_imgsz, verbose=False)[0]
        
        # Annotate
        res_img = results.plot()
        
        # Add Overlay Label with Model Info
        label = f"YOLO{name} | Img:{current_imgsz} | Conf:{current_conf}"
        cv2.putText(res_img, label, (15, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Resize to fit the quadrant
        frames_out.append(cv2.resize(res_img, (640, 360)))

    # ===================== 4. CREATE 2x2 GRID =====================
    top_row = np.hstack((frames_out[0], frames_out[1]))
    btm_row = np.hstack((frames_out[2], frames_out[3]))
    grid = np.vstack((top_row, btm_row))

    cv2.imshow("Octopus Comparison - Custom Settings", grid)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()