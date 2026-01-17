# Comparative Study of YOLO Object Detection Models (v1–v4) – From Scratch

## 📌 Overview

This project presents a **from-scratch implementation and comparison of YOLO object detection models (YOLOv1, YOLOv2, YOLOv3, and YOLOv4)** using PyTorch.  
Unlike popular YOLO libraries (e.g., Ultralytics), this work focuses on **understanding and implementing the core principles of YOLO manually** for educational and research purposes.

The goal of this project is to **analyze how architectural evolution in YOLO affects detection performance**, using a controlled experimental setup and qualitative video-based evaluation.

---

## 🎯 Objectives

- Implement YOLO-style object detection **without pretrained models**
- Understand **grid-based detection** and YOLO target formulation
- Compare architectural changes across YOLO versions
- Perform **side-by-side video inference comparison**
- Build a foundation suitable for a **research paper**

---

## 🧠 Key Contributions

- Manual implementation of YOLOv1 → YOLOv4 concepts
- Unified dataset, loss function, and training pipeline
- Visual comparison of detection behavior across models
- Educational clarity over production-level optimization

---

## 📂 Project Structure

├── data.yaml # Dataset configuration(created octopus detection dataset)
├── yolov1_detector.pth # Trained YOLOv1 weights
├── yolo_v2_detector.pth # Trained YOLOv2 weights
├── yolo_v3_detector.pth # Trained YOLOv3 weights
├── yolo_v4_detector.pth # Trained YOLOv4 weights
└── README.md

---

## 📊 Dataset Description

The dataset follows the **standard YOLO annotation format**.

### Label Format
<class_id> <x_center> <y_center> <width> <height>

- All values are **normalized (0–1)**
- Coordinates are relative to image dimensions

### data.yaml
```yaml
path: /dataset/root/path
train: train/images
val: val/images
nc: number_of_classes
names: [class1, class2, ...]
🧩 YOLO Detection Principle (Beginner Explanation)
Grid-Based Detection
Each image is divided into a 7×7 grid.

Each grid cell predicts:

[objectness, x, y, w, h, class probabilities]
Where:

objectness → Is an object present?

x, y → Object center inside the grid cell

w, h → Bounding box size

class probabilities → Object class

Only one bounding box per grid cell is predicted (YOLOv1-style).

🏗️ Model Architectures
YOLOv1
Large initial convolution (7×7)

Shallow CNN backbone

Single-scale prediction

Mean Squared Error (MSE) loss

YOLOv2
Batch Normalization

Slightly deeper network

Improved feature stability

YOLOv3
Much deeper backbone

Better spatial feature extraction

YOLOv4
Wider backbone (CSP-inspired)

Improved feature reuse

More stable detections

⚠️ These models are conceptual approximations, not exact Darknet replicas.

🧪 Target Tensor Formation
Each training sample generates a tensor of shape:

[GRID_SIZE, GRID_SIZE, 5 + NUM_CLASSES]
If an object exists in a cell:

Objectness = 1

Bounding box and class index are assigned

Other cells remain zero

📉 Loss Function (YOLO-style)
The loss function consists of three components:

1. Localization Loss
Penalizes bounding box coordinate errors

Computed only for cells containing objects

2. Objectness Loss
Penalizes incorrect confidence predictions

Computed for all grid cells

3. Classification Loss
Penalizes incorrect class predictions

Computed only for object cells

All losses use Mean Squared Error (MSE), following the original YOLOv1 design.

⚙️ Training Configuration
Parameter	Value
Image Size	224 × 224
Grid Size	7 × 7
Batch Size	8
Epochs	10
Optimizer	Adam
Learning Rate	1e-4
Device	CPU / CUDA

All models share identical training settings for fair comparison.

🎥 Video Inference & Evaluation
What Happens During Inference
Video frame is resized and normalized

Each YOLO model predicts detections

Bounding boxes are decoded from grid format

Boxes with confidence below threshold are discarded

Results are drawn on frames

Visualization
Four models run simultaneously

Output displayed in a 2×2 grid

Each model uses a unique color

YOLOv1 | YOLOv2
----------------
YOLOv3 | YOLOv4
This enables direct qualitative comparison.

📈 Observations
YOLOv1 struggles with localization stability

YOLOv2 improves confidence consistency

YOLOv3 detects objects more reliably

YOLOv4 shows the best spatial coherence

Detection quality improves with network depth and width.

⚠️ Limitations
Single bounding box per grid cell

No anchor boxes

No IoU-based loss (CIoU, GIoU)

No Non-Max Suppression (NMS)

No quantitative mAP evaluation

🔮 Future Work
Introduce anchor boxes

Replace MSE with IoU-based loss

Add multi-scale detection heads

Implement NMS

Compute mAP for quantitative analysis

🧠 Key Takeaway
This project demonstrates how YOLO detection works internally by building it step-by-step, making it suitable for learning, experimentation, and academic research, rather than production deployment.

📄 Research Summary (One-Liner)
This work presents an educational yet systematic comparison of YOLO object detection architectures (v1–v4) implemented from scratch, highlighting the impact of backbone depth and width on detection performance under a controlled experimental setup.
