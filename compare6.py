import sys
import torch
import os

# ===================== EDIT THESE PATHS =====================

# Path to YOLOv6 folder
YOLOV6_ROOT = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\YOLOv6"

# Path to trained weights
WEIGHTS_PATH = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\YOLOv6\runs\train\exp1\weights\best_ckpt.pt"

# Path to input video
VIDEO_PATH = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\test.mp4"

# ===========================================================

# Verify files exist
if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH}")
print(f"Found weights: {WEIGHTS_PATH}")

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"Video file not found: {VIDEO_PATH}")
print(f"Found video: {VIDEO_PATH}")

# Add YOLOv6 to Python path
sys.path.append(YOLOV6_ROOT)

# Import required modules
from yolov6.layers.common import DetectBackend
from yolov6.data.data_augment import letterbox
from yolov6.utils.nms import non_max_suppression
import cv2
import numpy as np

# Patch YOLOv6's checkpoint loading to work with PyTorch 2.6
import yolov6.utils.checkpoint as checkpoint_module
original_load = torch.load

def patched_torch_load(*args, **kwargs):
    # Force weights_only=False for YOLOv6 checkpoints (safe because we trust our own trained model)
    kwargs['weights_only'] = False
    return original_load(*args, **kwargs)

# Temporarily replace torch.load
torch.load = patched_torch_load

# Helper functions
def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    """Rescale coords (xyxy) from img1_shape to img0_shape"""
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]
    coords[:, [1, 3]] -= pad[1]
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords

def clip_coords(boxes, shape):
    """Clip bounding xyxy bounding boxes to image shape (height, width)"""
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])

# Device selection
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load model directly
print("\nLoading YOLOv6 model...")
model = DetectBackend(WEIGHTS_PATH, device=device)
stride = model.stride
print(f"Model loaded with stride: {stride}")

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise ValueError(f"Failed to open video: {VIDEO_PATH}")

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

# Create output directory
output_dir = os.path.join(YOLOV6_ROOT, "runs", "infer", "exp")
os.makedirs(output_dir, exist_ok=True)

# Output video path
output_path = os.path.join(output_dir, "output_video.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

print(f"\nProcessing video...")

frame_count = 0
img_size = 640
conf_thres = 0.12
iou_thres = 0.45

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    if frame_count % 30 == 0:
        print(f"Processing frame {frame_count}/{total_frames}...")
    
    # Preprocess
    img = letterbox(frame, img_size, stride=stride)[0]
    img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device)
    img = img.float()
    img /= 255.0
    if len(img.shape) == 3:
        img = img[None]
    
    # Inference
    with torch.no_grad():
        pred_results = model(img)
    
    # NMS
    det = non_max_suppression(pred_results, conf_thres, iou_thres, None, False, max_det=1000)[0]
    
    # Draw detections
    if len(det):
        # Rescale boxes to original image
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()
        
        # Draw boxes
        for *xyxy, conf, cls in reversed(det):
            x1, y1, x2, y2 = map(int, xyxy)
            label = f'Class {int(cls)} {conf:.2f}'
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Write frame
    out.write(frame)

# Release resources
cap.release()
out.release()

print(f"\nVideo processing completed!")
print(f"Output saved to: {output_path}")
print(f"Processed {frame_count} frames")