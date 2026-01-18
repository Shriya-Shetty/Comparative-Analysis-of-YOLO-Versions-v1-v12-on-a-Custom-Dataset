# AN EVOLUTIONARY STUDY OF YOLO OBJECT DETECTORS (v1–v12)

------------------------------------------------------------------------------
PROJECT OVERVIEW
------------------------------------------------------------------------------

This project presents a comparative and evolutionary study of the YOLO (You Only
Look Once) family of object detectors from YOLOv1 to YOLOv12.

The work is divided into TWO CLEAR PHASES:

PHASE 1 (FROM SCRATCH IMPLEMENTATION):
- YOLOv1
- YOLOv2
- YOLOv3
- YOLOv4

These models are implemented manually using PyTorch with:
- No pretrained weights
- No anchor boxes
- No external YOLO libraries
- No hidden abstractions

The purpose is to understand the CORE MECHANICS of YOLO.

PHASE 2 (METHODOLOGICAL STUDY):
- YOLOv5 to YOLOv12

These models are NOT reimplemented from scratch.
They are studied using official and Ultralytics-based frameworks to understand
modern architectural trends such as anchor-free detection and attention.

The goal is EDUCATION and RESEARCH, not leaderboard performance.

------------------------------------------------------------------------------
PROJECT DEMONSTRATION (VIDEO)
------------------------------------------------------------------------------

A complete visual walkthrough of this project, including:
- YOLOv1–YOLOv4 from-scratch implementations
- Grid-based prediction explanation
- Training behavior comparison
- Side-by-side video inference results

YouTube Demo:
▶https://youtu.be/B1GLgvHYZvM
------------------------------------------------------------------------------
DATASET DESCRIPTION
------------------------------------------------------------------------------

Dataset Type:
- Custom Octopus Detection Dataset

Number of Images:
- Approximately 500 underwater images

Annotation Format:
- Standard YOLO format

Each annotation line follows:

<class_id> <x_center> <y_center> <width> <height>

All values are normalized between 0 and 1.

Example:
0 0.52 0.41 0.18 0.22

Meaning:
- Object belongs to class 0
- Bounding box center at 52% width, 41% height
- Bounding box width 18%, height 22%


------------------------------------------------------------------------------
CORE YOLO PRINCIPLE (FUNDAMENTAL CONCEPT)
------------------------------------------------------------------------------

YOLO stands for YOU ONLY LOOK ONCE.

Object detection is treated as a SINGLE REGRESSION PROBLEM.

Each image is divided into a GRID.

In this project:
- GRID SIZE = 7 × 7

Each grid cell predicts:

[objectness, x, y, w, h, class probabilities]

objectness:
- Indicates whether an object exists in the grid cell

(x, y):
- Center of the object relative to the grid cell

(w, h):
- Width and height of the bounding box relative to the image

class probabilities:
- One-hot encoded vector indicating object class

Only ONE bounding box is predicted per grid cell.


------------------------------------------------------------------------------
COMMON TRAINING SETTINGS (YOLOv1–YOLOv4)
------------------------------------------------------------------------------

Input Image Size   : 224 × 224
Grid Size          : 7 × 7
Bounding Boxes     : 1 per grid cell
Loss Function      : Mean Squared Error (MSE)
Optimizer          : Adam
Learning Rate      : 1e-4
Batch Size         : 8
Epochs             : 10

IMPORTANT:
All YOLOv1–YOLOv4 models use IDENTICAL:
- Dataset
- Loss function
- Training loop
- Inference logic

ONLY the ARCHITECTURE changes.
This ensures a FAIR COMPARISON.


------------------------------------------------------------------------------
YOLOv1 ARCHITECTURE (BASELINE MODEL)
------------------------------------------------------------------------------

YOLOv1 is the ORIGINAL baseline.

Architecture:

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

Characteristics:
- Large initial receptive field
- No normalization
- Weak localization stability
- High sensitivity to training noise


------------------------------------------------------------------------------
YOLOv2 ARCHITECTURE (NORMALIZATION-FOCUSED)
------------------------------------------------------------------------------

YOLOv2 improves TRAINING STABILITY.

Architecture:

Conv2d(3 → 32, 3×3)
ReLU
MaxPool2d(2)

Conv2d(32 → 64, 3×3)
ReLU
MaxPool2d(2)

Conv2d(64 → 128, 3×3)
ReLU

BatchNorm2d(128)

Conv2d(128 → 256, 3×3)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(256 → (5 + C), 1×1)

Key Improvement:
- Batch Normalization stabilizes gradients
- Faster and smoother convergence


------------------------------------------------------------------------------
YOLOv3 ARCHITECTURE (DEPTH-FOCUSED)
------------------------------------------------------------------------------

YOLOv3 increases REPRESENTATIONAL POWER.

Architecture:

Conv2d(3 → 32, 3×3)
ReLU
MaxPool2d(2)

Conv2d(32 → 64, 3×3)
ReLU
MaxPool2d(2)

Conv2d(64 → 128, 3×3)
ReLU

Conv2d(128 → 256, 3×3)
ReLU

Conv2d(256 → 512, 3×3)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(512 → (5 + C), 1×1)

Key Improvement:
- Deeper feature hierarchy
- Better semantic understanding
- Improved object discrimination


------------------------------------------------------------------------------
YOLOv4 ARCHITECTURE (WIDTH-FOCUSED)
------------------------------------------------------------------------------

YOLOv4 improves FEATURE REUSE.

Architecture:

Conv2d(3 → 32, 3×3)
ReLU
MaxPool2d(2)

Conv2d(32 → 64, 3×3)
ReLU
MaxPool2d(2)

Conv2d(64 → 128, 3×3)
ReLU

Conv2d(128 → 256, 3×3)
ReLU

Conv2d(256 → 256, 3×3)
ReLU

AdaptiveAvgPool2d(7×7)

Conv2d(256 → (5 + C), 1×1)

Key Improvement:
- Wider backbone
- More stable spatial features
- Better bounding box consistency


------------------------------------------------------------------------------
LOSS FUNCTION (USED BY ALL MODELS)
------------------------------------------------------------------------------

Total Loss =
Localization Loss (x, y, w, h)
+ Objectness Loss
+ Classification Loss

Loss Type:
- Mean Squared Error (MSE)

Details:
- Localization and classification losses apply only to object cells
- Objectness loss applies to all grid cells


------------------------------------------------------------------------------
VIDEO INFERENCE AND VISUAL COMPARISON
------------------------------------------------------------------------------

Each video frame is passed through:
- YOLOv1
- YOLOv2
- YOLOv3
- YOLOv4

Bounding boxes are decoded from grid predictions.

Output is displayed in a 2×2 grid:

YOLOv1 | YOLOv2
---------------
YOLOv3 | YOLOv4

This enables QUALITATIVE comparison across versions.


------------------------------------------------------------------------------
YOLOv5–YOLOv12 (METHODOLOGICAL EVOLUTION)
------------------------------------------------------------------------------

YOLOv5–YOLOv12 are studied using official implementations.

Major evolutionary milestones:

YOLOv5:
- CSP backbone
- Anchor-based detection

YOLOv6:
- Industrial deployment optimizations

YOLOv7:
- Re-parameterization and ELAN blocks

YOLOv8:
- Anchor-free detection
- Decoupled heads

YOLOv9:
- Programmable gradient flow

YOLOv10:
- End-to-end detection without NMS

YOLOv11:
- Improved scaling and efficiency

YOLOv12:
- Attention-enhanced and transformer-based modules


------------------------------------------------------------------------------
LIMITATIONS (INTENTIONAL DESIGN CHOICES)
------------------------------------------------------------------------------

- No anchor boxes
- No IoU-based losses
- No Non-Max Suppression
- No quantitative mAP for YOLOv1–YOLOv4

These omissions are deliberate to isolate architectural effects.


------------------------------------------------------------------------------
RESEARCH SUMMARY (ONE LINE)
------------------------------------------------------------------------------

This work presents a controlled evolutionary study of YOLO object detectors from
v1 to v12, combining transparent from-scratch implementations with modern
framework-based analysis to understand architectural progression in single-stage
object detection.


------------------------------------------------------------------------------
END OF README
------------------------------------------------------------------------------
