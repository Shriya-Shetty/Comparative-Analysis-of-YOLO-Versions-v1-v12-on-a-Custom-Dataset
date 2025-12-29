import torch
import torch.nn as nn
import cv2
from torchvision import transforms
from PIL import Image
import yaml

# ================= SETTINGS =================
MODEL_PATH = "yolov1_detector.pth"
DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"
VIDEO_PATH = "20251228-1746-26.0789302.mp4"   # <-- your video file
IMG_SIZE = 224
GRID_SIZE = 7
CONF_THRESH = 0.12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= LOAD YAML =================
with open(DATA_YAML, "r") as f:
    data = yaml.safe_load(f)

NUM_CLASSES = data["nc"]
CLASS_NAMES = data["names"]

# ================= MODEL (EXACT SAME AS TRAINING) =================
model = nn.Sequential(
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

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# ================= OPEN VIDEO =================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Cannot open video file")

print("Press 'q' to quit")

# ================= VIDEO LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # preprocess frame
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

    # inference
    with torch.no_grad():
        preds = model(img_tensor)

    preds = preds.permute(0, 2, 3, 1)[0]  # (7,7,5+C)

    # decode predictions
    for j in range(GRID_SIZE):
        for i in range(GRID_SIZE):
            cell = preds[j, i]
            obj_conf = cell[0].item()

            if obj_conf < CONF_THRESH:
                continue

            x_cell, y_cell, bw, bh = cell[1:5].tolist()
            class_probs = cell[5:]
            class_id = torch.argmax(class_probs).item()
            class_prob = class_probs[class_id].item()

            final_score = obj_conf * class_prob
            if final_score < CONF_THRESH:
                continue

            # convert to pixel coordinates
            cx = (i + x_cell) / GRID_SIZE * w
            cy = (j + y_cell) / GRID_SIZE * h
            bw *= w
            bh *= h

            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)

            label = f"{CLASS_NAMES[class_id]} {final_score:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("YOLOv1 Video Detection", frame)

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

# ================= CLEANUP =================
cap.release()
cv2.destroyAllWindows()
print("Video finished.")
