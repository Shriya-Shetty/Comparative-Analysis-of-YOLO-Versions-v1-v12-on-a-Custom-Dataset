from ultralytics import YOLO
import os

# ================= CONFIG =================
DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"        # your dataset yaml
MODEL_NAME = "yolov8n.pt"      # base model
EPOCHS = 10
IMGSZ = 640
BATCH = 8

# ================= LOAD MODEL =================
model = YOLO(MODEL_NAME)

# ================= TRAIN =================
results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    project="runs/detect",   # default
    name="octopus_yolov8",   # run name
    exist_ok=True
)

# ================= EXPLICIT best.pt PATH =================
best_pt = os.path.join(results.save_dir, "weights", "best.pt")

print("\n✅ TRAINING COMPLETE")
print("📁 best.pt generated at:")
print(best_pt)
