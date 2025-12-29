import subprocess
import os

DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"
BATCH = 8
EPOCHS = 10
IMGSZ = 224

print("Starting YOLOv6 training...")

subprocess.run(
    [
        "python", "tools/train.py",
        "--conf-file", "configs/yolov6s.py",
        "--data-path", DATA_YAML,
        "--batch-size", str(BATCH),
        "--epochs", str(EPOCHS),
        "--img-size", str(IMGSZ),
        "--device", "cpu"   # change to "0" if GPU available
    ],
    cwd="yolov6",
    check=True
)

print("\nTRAINING FINISHED")
print(
    "best_ckpt.pt location:",
    os.path.join(
        "yolov6",
        "runs/train/exp/weights/best_ckpt.pt"
    )
)
