import subprocess
import os

DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"
BATCH = 8
EPOCHS = 10
IMGSZ = 224

print("Starting YOLOv7 training (no pretrained weights, cache disabled)...")

subprocess.run(
    [
        "python", "train.py",
        "--img", str(IMGSZ),
        "--batch", str(BATCH),
        "--epochs", str(EPOCHS),
        "--data", DATA_YAML,
        "--cfg", "cfg/training/yolov7.yaml",
        "--weights", "",          # train from scratch
        "--name", "octopus_yolov7",
        "--exist-ok"
    ],
    cwd="yolov7",
    check=True
)

print("\nTRAINING FINISHED")
print(
    "best.pt location:",
    os.path.join(
        "yolov7",
        "runs/train/octopus_yolov7/weights/best.pt"
    )
)
