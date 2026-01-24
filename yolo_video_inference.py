"""
YOLO Video Inference & Comparison System
Real-time side-by-side comparison with GPU acceleration
"""

import cv2
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import time
import yaml

# ===================== CONFIGURATION =====================
def get_inference_config():
    """Get inference configuration"""
    return {
        'video_path': 'test_video.mp4',
        'output_path': 'comparison_output.mp4',
        'data_yaml': 'octopus_dataset/data.yaml',
        'img_size': 640,
        'grid_size': 7,
        'conf_threshold': 0.5,
        'iou_threshold': 0.45,
        'grid_rows': 3,
        'grid_cols': 4,
        'display_width': 1920,
        'display_height': 1080,
        'use_cuda': torch.cuda.is_available(),
        'fps_average_frames': 30,
        'model_dir': 'trained_models',
        'ultralytics_dir': 'runs/train'
    }

# ===================== MODEL BUILDERS =====================
def build_yolov1(num_classes, grid_size=7):
    """Build YOLOv1 architecture"""
    return nn.Sequential(
        nn.Conv2d(3, 64, 7, stride=2, padding=3),
        nn.BatchNorm2d(64),
        nn.LeakyReLU(0.1),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(64, 192, 3, padding=1),
        nn.BatchNorm2d(192),
        nn.LeakyReLU(0.1),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(192, 128, 1),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.1),
        nn.Conv2d(128, 256, 3, padding=1),
        nn.BatchNorm2d(256),
        nn.LeakyReLU(0.1),
        nn.Conv2d(256, 256, 1),
        nn.BatchNorm2d(256),
        nn.LeakyReLU(0.1),
        nn.Conv2d(256, 512, 3, padding=1),
        nn.BatchNorm2d(512),
        nn.LeakyReLU(0.1),
        
        nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        nn.Conv2d(512, 5 + num_classes, 1)
    )

def build_yolov2(num_classes, grid_size=7):
    """Build YOLOv2 architecture"""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.LeakyReLU(0.1),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.LeakyReLU(0.1),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.1),
        
        nn.Conv2d(128, 256, 3, padding=1),
        nn.BatchNorm2d(256),
        nn.LeakyReLU(0.1),
        
        nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        nn.Conv2d(256, 5 + num_classes, 1)
    )

def build_yolov3(num_classes, grid_size=7):
    """Build YOLOv3 architecture"""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.LeakyReLU(0.1),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.LeakyReLU(0.1),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.1),
        
        nn.Conv2d(128, 256, 3, padding=1),
        nn.BatchNorm2d(256),
        nn.LeakyReLU(0.1),
        
        nn.Conv2d(256, 512, 3, padding=1),
        nn.BatchNorm2d(512),
        nn.LeakyReLU(0.1),
        
        nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        nn.Conv2d(512, 5 + num_classes, 1)
    )

def build_yolov4(num_classes, grid_size=7):
    """Build YOLOv4 architecture"""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.Mish(),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.Mish(),
        nn.MaxPool2d(2, 2),
        
        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.Mish(),
        
        nn.Conv2d(128, 256, 3, padding=1),
        nn.BatchNorm2d(256),
        nn.Mish(),
        
        nn.Conv2d(256, 256, 3, padding=1),
        nn.BatchNorm2d(256),
        nn.Mish(),
        
        nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        nn.Conv2d(256, 5 + num_classes, 1)
    )

# ===================== CUSTOM MODEL INFERENCE =====================
def preprocess_frame(frame, img_size, device):
    """Preprocess frame for custom models"""
    img = cv2.resize(frame, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img = img.astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img.to(device)

def postprocess_predictions(predictions, conf_thresh, grid_size, num_classes):
    """Convert model output to bounding boxes"""
    preds = predictions[0].permute(1, 2, 0).cpu().detach().numpy()
    
    boxes = []
    h, w = preds.shape[:2]
    
    for i in range(h):
        for j in range(w):
            objectness = preds[i, j, 0]
            
            if objectness < conf_thresh:
                continue
            
            x_cell, y_cell, w_box, h_box = preds[i, j, 1:5]
            
            x_center = (j + x_cell) / grid_size
            y_center = (i + y_cell) / grid_size
            
            class_probs = preds[i, j, 5:]
            class_id = np.argmax(class_probs)
            class_conf = class_probs[class_id]
            
            confidence = objectness * class_conf
            
            if confidence < conf_thresh:
                continue
            
            boxes.append({
                'x': x_center,
                'y': y_center,
                'w': w_box,
                'h': h_box,
                'conf': float(confidence),
                'class': int(class_id)
            })
    
    return boxes

def detect_custom_model(model, frame, config):
    """Run detection with custom model"""
    with torch.no_grad():
        img_tensor = preprocess_frame(frame, config['img_size'], 
                                     'cuda' if config['use_cuda'] else 'cpu')
        predictions = model(img_tensor)
        boxes = postprocess_predictions(predictions, config['conf_threshold'], 
                                       config['grid_size'], model[-1].out_channels - 5)
    return boxes

# ===================== ULTRALYTICS INFERENCE =====================
def detect_ultralytics_model(model, frame, conf_thresh):
    """Run detection with Ultralytics model"""
    results = model(frame, conf=conf_thresh, verbose=False)
    
    boxes = []
    if len(results) > 0 and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            h, w = frame.shape[:2]
            
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            width = (x2 - x1) / w
            height = (y2 - y1) / h
            
            boxes.append({
                'x': float(x_center),
                'y': float(y_center),
                'w': float(width),
                'h': float(height),
                'conf': float(box.conf[0].cpu().numpy()),
                'class': int(box.cls[0].cpu().numpy())
            })
    
    return boxes

# ===================== VISUALIZATION =====================
def generate_colors(n):
    """Generate distinct colors for classes"""
    np.random.seed(42)
    colors = []
    for _ in range(n):
        colors.append(tuple(map(int, np.random.randint(50, 255, 3))))
    return colors

def draw_detections(frame, boxes, class_names, colors):
    """Draw bounding boxes on frame"""
    h, w = frame.shape[:2]
    
    for box in boxes:
        x_center = int(box['x'] * w)
        y_center = int(box['y'] * h)
        width = int(box['w'] * w)
        height = int(box['h'] * h)
        
        x1 = x_center - width // 2
        y1 = y_center - height // 2
        x2 = x_center + width // 2
        y2 = y_center + height // 2
        
        class_id = box['class']
        color = colors[class_id % len(colors)]
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        label = f"{class_names[class_id] if class_id < len(class_names) else 'Unknown'}: {box['conf']:.2f}"
        
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
    
    return frame

def create_grid_frame(frames_dict, fps_dict, config):
    """Create grid layout of all model outputs"""
    cell_w = config['display_width'] // config['grid_cols']
    cell_h = config['display_height'] // config['grid_rows']
    
    grid = np.zeros((config['display_height'], config['display_width'], 3), dtype=np.uint8)
    
    versions = list(frames_dict.keys())
    
    for idx, version in enumerate(versions):
        row = idx // config['grid_cols']
        col = idx % config['grid_cols']
        
        frame = frames_dict[version]
        frame_resized = cv2.resize(frame, (cell_w - 4, cell_h - 4))
        
        fps_text = f"{version.upper()} | {fps_dict.get(version, 0):.1f} FPS"
        cv2.putText(frame_resized, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        y1 = row * cell_h + 2
        y2 = y1 + cell_h - 4
        x1 = col * cell_w + 2
        x2 = x1 + cell_w - 4
        
        grid[y1:y2, x1:x2] = frame_resized
        
        cv2.rectangle(grid, (x1-2, y1-2), (x2+2, y2+2), (100, 100, 100), 2)
    
    return grid

# ===================== MODEL LOADING =====================
def load_custom_model(version, model_path, num_classes, grid_size, device):
    """Load custom PyTorch model"""
    model_builders = {
        'v1': build_yolov1,
        'v2': build_yolov2,
        'v3': build_yolov3,
        'v4': build_yolov4
    }
    
    model = model_builders[version](num_classes, grid_size)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    return model

def load_ultralytics_model(model_path, device):
    """Load Ultralytics YOLO model"""
    from ultralytics import YOLO
    model = YOLO(model_path)
    return model

def load_all_models(config):
    """Load all YOLO models"""
    print("\nLoading models...")
    
    with open(config['data_yaml'], 'r') as f:
        data = yaml.safe_load(f)
    
    num_classes = data['nc']
    class_names = data.get('names', [f"class_{i}" for i in range(num_classes)])
    
    device = 'cuda' if config['use_cuda'] else 'cpu'
    models = {}
    
    # Load custom models (v1-v4)
    for version in ['v1', 'v2', 'v3', 'v4']:
        try:
            model_path = f"{config['model_dir']}/yolo{version}_best.pth"
            if Path(model_path).exists():
                models[version] = {
                    'type': 'custom',
                    'model': load_custom_model(version, model_path, num_classes, 
                                              config['grid_size'], device)
                }
                print(f"✓ Loaded YOLO{version}")
        except Exception as e:
            print(f"✗ Failed to load YOLO{version}: {e}")
    
    # Load Ultralytics models (v5-v12)
    ultralytics_models = {
        'v5': 'octopus_yolov5',
        'v6': 'octopus_yolov6',
        'v7': 'octopus_yolov7',
        'v8': 'octopus_yolov8',
        'v9': 'octopus_yolov9',
        'v10': 'octopus_yolov10',
        'v11': 'octopus_yolov11',
        'v12': 'octopus_yolov12'
    }
    
    for version, run_name in ultralytics_models.items():
        try:
            model_path = f"{config['ultralytics_dir']}/{run_name}/weights/best.pt"
            if Path(model_path).exists():
                models[version] = {
                    'type': 'ultralytics',
                    'model': load_ultralytics_model(model_path, device)
                }
                print(f"✓ Loaded YOLO{version}")
        except Exception as e:
            print(f"✗ Failed to load YOLO{version}: {e}")
    
    return models, class_names

# ===================== VIDEO PROCESSING =====================
def process_video(config):
    """Process video and create comparison"""
    print(f"\nProcessing video: {config['video_path']}")
    
    # Load models
    models, class_names = load_all_models(config)
    colors = generate_colors(80)
    
    if not models:
        print("No models loaded! Exiting.")
        return
    
    # Open video
    cap = cv2.VideoCapture(config['video_path'])
    if not cap.isOpened():
        print(f"Cannot open video: {config['video_path']}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {total_frames} frames @ {fps} FPS")
    print(f"Loaded {len(models)} models")
    
    # Setup video writer
    out = None
    if config['output_path']:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(config['output_path'], fourcc, fps,
                            (config['display_width'], config['display_height']))
    
    fps_trackers = {version: [] for version in models.keys()}
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            model_frames = {}
            fps_dict = {}
            
            for version, model_info in models.items():
                start_time = time.time()
                
                # Run detection
                if model_info['type'] == 'custom':
                    boxes = detect_custom_model(model_info['model'], frame, config)
                else:
                    boxes = detect_ultralytics_model(model_info['model'], frame, 
                                                    config['conf_threshold'])
                
                # Draw detections
                output_frame = frame.copy()
                output_frame = draw_detections(output_frame, boxes, class_names, colors)
                
                # Calculate FPS
                elapsed = time.time() - start_time
                current_fps = 1.0 / elapsed if elapsed > 0 else 0
                
                fps_trackers[version].append(current_fps)
                if len(fps_trackers[version]) > config['fps_average_frames']:
                    fps_trackers[version].pop(0)
                
                avg_fps = np.mean(fps_trackers[version])
                
                model_frames[version] = output_frame
                fps_dict[version] = avg_fps
            
            # Create grid
            grid_frame = create_grid_frame(model_frames, fps_dict, config)
            
            # Write to output
            if out:
                out.write(grid_frame)
            
            # Display
            display_scale = 0.7
            display_frame = cv2.resize(grid_frame, 
                (int(config['display_width'] * display_scale),
                 int(config['display_height'] * display_scale)))
            
            cv2.imshow('YOLO Comparison', display_frame)
            
            # Progress
            if frame_count % 30 == 0:
                print(f"Progress: {frame_count}/{total_frames} frames "
                      f"({100*frame_count/total_frames:.1f}%)")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
    
    print(f"\n✓ Processing complete!")
    if config['output_path']:
        print(f"Output saved to: {config['output_path']}")
    
    # Print performance summary
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    for version in sorted(models.keys()):
        avg_fps = np.mean(fps_trackers[version])
        print(f"{version:>4}: {avg_fps:>6.2f} FPS")

# ===================== MAIN =====================
def main():
    """Main function"""
    config = get_inference_config()
    process_video(config)

if __name__ == "__main__":
    main()