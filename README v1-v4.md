# Comparative Study of YOLO Object Detection Models (v1–v4) — From Scratch

## 📌 Overview

This repository contains a **from-scratch implementation and comparative study of YOLO object detection models (YOLOv1, YOLOv2, YOLOv3, YOLOv4)** using PyTorch.

The focus of this work is **architectural understanding**, not production performance.  
No pretrained models, no external YOLO libraries, and no hidden abstractions are used.

All models share:
- The same dataset
- The same loss function
- The same grid-based detection formulation

Only the **network architecture changes**, enabling a controlled comparison.

---

## 🎯 Objectives

- Understand YOLO’s grid-based detection mechanism
- Implement YOLO-style models manually
- Study the impact of architectural depth, width, and normalization
- Compare YOLO versions via real-time video inference
- Build a foundation suitable for an academic research paper

---

## 📂 Project Structure

```bash
├── train_yolov1.py          # YOLOv1 training
├── train_yolov_versions.py # YOLOv2 / YOLOv3 / YOLOv4 training
├── detect_video.py         # Video inference & comparison
├── data.yaml               # Dataset configuration(octopus dataset for object detection)
├── yolov1_detector.pth
├── yolo_v2_detector.pth
├── yolo_v3_detector.pth
├── yolo_v4_detector.pth
└── README.md
📊 Dataset Description
The dataset follows the YOLO annotation format.

<class_id> <x_center> <y_center> <width> <height>
All values are normalized to [0, 1]

Coordinates are relative to image dimensions

data.yaml provides:

Dataset root path

Number of classes

Class names

🧠 Detection Principle (Beginner Explanation)
YOLO treats object detection as a single regression problem.

Each image is divided into a 7 × 7 grid.

Each grid cell predicts:


[objectness, x, y, w, h, class probabilities]
Objectness → is there an object in this cell?

(x, y) → object center inside the cell

(w, h) → bounding box size

Class probabilities → object category

Only one bounding box per grid cell is predicted.

🏗️ Architectural Specifications (Exact to Code)
⚠️ The following sections describe exactly what is implemented, not the original Darknet YOLO papers.

🧱 Common Architectural Rules (All Models)

Input Shape:
- 3 × 224 × 224 RGB image

Output Shape:
- [Batch, (5 + C), 7, 7]

Detection Type:
- Single-scale
- Single bounding box per grid cell
- Grid-based responsibility assignment

Not Used:
- Anchor boxes
- Multi-scale heads
- Residual connections
- Feature pyramids
🔹 YOLOv1 Architecture (Baseline)

Input: 3 × 224 × 224

Conv2d(3 → 64, kernel=7×7, stride=2, padding=3)
ReLU
MaxPool2d(2×2)

Conv2d(64 → 192, kernel=3×3, padding=1)
ReLU
MaxPool2d(2×2)

Conv2d(192 → 128, kernel=1×1)
ReLU
Conv2d(128 → 256, kernel=3×3, padding=1)
ReLU
Conv2d(256 → 256, kernel=1×1)
ReLU
Conv2d(256 → 512, kernel=3×3, padding=1)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(512 → (5 + C), kernel=1×1)
Design Rationale:

Large initial kernel for global context

1×1 convolutions reduce channel dimensionality

Adaptive pooling forces grid alignment

🔹 YOLOv2 Architecture (BatchNorm Enhanced)

Input: 3 × 224 × 224

Conv2d(3 → 32, kernel=3×3, padding=1)
ReLU
MaxPool2d(2×2)

Conv2d(32 → 64, kernel=3×3, padding=1)
ReLU
MaxPool2d(2×2)

Conv2d(64 → 128, kernel=3×3, padding=1)
ReLU

BatchNorm2d(128)

Conv2d(128 → 256, kernel=3×3, padding=1)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(256 → (5 + C), kernel=1×1)
Key Change:

Batch Normalization improves training stability and gradient flow

🔹 YOLOv3 Architecture (Depth-Oriented)

Input: 3 × 224 × 224

Conv2d(3 → 32, 3×3)
ReLU
MaxPool2d(2×2)

Conv2d(32 → 64, 3×3)
ReLU
MaxPool2d(2×2)

Conv2d(64 → 128, 3×3)
ReLU

Conv2d(128 → 256, 3×3)
ReLU

Conv2d(256 → 512, 3×3)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(512 → (5 + C), kernel=1×1)
Key Change:

Increased depth improves semantic feature extraction

🔹 YOLOv4 Architecture (Width-Oriented)

Input: 3 × 224 × 224

Conv2d(3 → 32, 3×3)
ReLU
MaxPool2d(2×2)

Conv2d(32 → 64, 3×3)
ReLU
MaxPool2d(2×2)

Conv2d(64 → 128, 3×3)
ReLU

Conv2d(128 → 256, 3×3)
ReLU
Conv2d(256 → 256, 3×3)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(256 → (5 + C), kernel=1×1)
Key Change:

Wider backbone allows feature refinement and reuse

📉 Loss Function (Shared Across All Models)

Total Loss =
Localization Loss (x, y, w, h)
+ Objectness Loss
+ Classification Loss

Loss Type:
- Mean Squared Error (MSE)

Computed:
- Localization & classification only where object exists
- Objectness across all grid cells
This follows original YOLOv1 design philosophy.

⚙️ Training Configuration

Image Size:     224 × 224
Grid Size:      7 × 7
Batch Size:     8
Epochs:         10
Optimizer:      Adam
Learning Rate:  1e-4
Device:         CPU / CUDA
All models use identical hyperparameters for fair comparison.

🎥 Video Inference & Evaluation

- Each video frame is processed by all four models
- Bounding boxes are decoded from grid predictions
- Confidence threshold filters weak detections
- Results are drawn in a 2×2 grid layout

Layout:
YOLOv1 | YOLOv2
----------------
YOLOv3 | YOLOv4
This provides qualitative visual comparison.

📈 Observations

YOLOv1 → Weak localization, unstable confidence
YOLOv2 → Improved stability due to BatchNorm
YOLOv3 → Better semantic understanding
YOLOv4 → Most spatially consistent detections
Detection quality improves with architectural capacity.

⚠️ Limitations

- Single bounding box per grid cell
- No anchor boxes
- No IoU-based loss (CIoU/GIoU)
- No Non-Max Suppression (NMS)
- No quantitative mAP evaluation
🔮 Future Work

- Add anchor boxes
- Use IoU-based loss functions
- Implement multi-scale detection heads
- Apply Non-Max Suppression
- Compute mAP for quantitative comparison
🧠 Research Summary

This work presents a controlled, from-scratch comparison of YOLO object detection architectures (v1–v4), isolating the impact of backbone depth, width, and normalization while maintaining a constant detection formulation.