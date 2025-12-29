import os
import subprocess

# ================= COMMON SETTINGS =================
DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"  
BATCH = 8
EPOCHS = 10
IMGSZ = 224

# ================= PATHS =================
YOLOV5_DIR = "yolov5"
YOLOV6_DIR = "yolov6"
YOLOV7_DIR = "yolov7"

# ================= CHECK REPOS =================
def check_repo(path, name, url):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{name} repo not found.\nClone it using:\n{url}"
        )

check_repo(YOLOV5_DIR, "YOLOv5", "git clone https://github.com/ultralytics/yolov5.git")
check_repo(YOLOV6_DIR, "YOLOv6", "git clone https://github.com/meituan/YOLOv6.git")
check_repo(YOLOV7_DIR, "YOLOv7", "git clone https://github.com/WongKinYiu/yolov7.git")

# ==================================================
# YOLOv5 TRAIN
# ==================================================
print("\nTraining YOLOv5")
subprocess.run([
    "python", "train.py",
    "--img", str(IMGSZ),
    "--batch", str(BATCH),
    "--epochs", str(EPOCHS),
    "--data", DATA_YAML,
    "--weights", "yolov5s.pt",
    "--project", "runs/train",
    "--name", "octopus_yolov5",
    "--exist-ok"
], cwd=YOLOV5_DIR, check=True)

print("YOLOv5 best.pt →",
      os.path.join(YOLOV5_DIR, "runs/train/octopus_yolov5/weights/best.pt"))

# ==================================================
# YOLOv6 TRAIN
# ==================================================
print("\nTraining YOLOv6")
subprocess.run([
    "python", "tools/train.py",
    "--img-size", str(IMGSZ),
    "--batch", str(BATCH),
    "--epochs", str(EPOCHS),
    "--data-path", DATA_YAML,
    "--conf-file", "configs/yolov6s.py",
    "--output-dir", "runs/train/octopus_yolov6",
    "--name", "exp"
], cwd=YOLOV6_DIR, check=True)

print("YOLOv6 best_ckpt.pt →",
      os.path.join(YOLOV6_DIR, "runs/train/octopus_yolov6/exp/weights/best_ckpt.pt"))

# ==================================================
# YOLOv7 TRAIN
# ==================================================
print("\nTraining YOLOv7")
subprocess.run([
    "python", "train.py",
    "--img", str(IMGSZ),
    "--batch", str(BATCH),
    "--epochs", str(EPOCHS),
    "--data", DATA_YAML,
    "--cfg", "cfg/training/yolov7.yaml",
    "--weights", "yolov7.pt",
    "--project", "runs/train",
    "--name", "octopus_yolov7",
    "--exist-ok"
], cwd=YOLOV7_DIR, check=True)

print("YOLOv7 best.pt →",
      os.path.join(YOLOV7_DIR, "runs/train/octopus_yolov7/weights/best.pt"))

print("\nALL TRAINING COMPLETED")
