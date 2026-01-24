# YOLO v1-v12 Comparison - Quick Start Guide

## 📁 Project Structure

```
AN-EVOLUTIONARY-STUDY-OF-YOLO-OBJECT-DETECTORS-v1-v12/
├── octopus_dataset/          # Standard YOLO format
│   ├── data.yaml
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── annotations/  (optional)
│
├── octopus_v9_dataset/       # Same as octopus_dataset structure
│   ├── data.yaml
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── valid/
│       ├── images/
│       └── labels/
│
├── octopus_v6_dataset/       # Flat structure (images/labels at root)
│   ├── data.yaml
│   ├── images/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── labels/
│       ├── img1.txt
│       └── img2.txt
│
├── yolo_training.py          # Training script (auto-detects structure!)
├── yolo_video_inference.py   # Video comparison
├── yolo_evaluation.py        # Metrics evaluation
├── test_video.mp4            # Your test video
├── trained_models/           # Generated: Custom models (v1-v4)
└── runs/                     # Generated: Ultralytics models (v5-v12)
    └── train/
        ├── octopus_yolov5/
        ├── octopus_yolov6/
        └── ...
```

## 📂 Supported Dataset Formats

The framework **automatically detects** your dataset structure! Supports:

### Format 1: Standard YOLO (octopus_dataset, octopus_v9_dataset)
```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```

### Format 2: Flat Structure (octopus_v6_dataset)
```
dataset/
├── data.yaml
├── images/     # All images at root
└── labels/     # All labels at root
```

### Format 3: With Annotations Folder
```
dataset/
├── data.yaml
├── train/
│   └── images/
└── annotations/  # Labels here
```

**No manual configuration needed!** The script detects which format you have.

## 🚀 Step-by-Step Usage

### Step 1: Prepare Your Data

#### Download Dataset

Download the octopus dataset from [Roboflow](https://app.roboflow.com/shriya-salil-shetty/octopus-helri-nzp2d/1) and extract it to the project root.

Ensure your `data.yaml` uses **relative paths**:

**For octopus_dataset / octopus_v9_dataset:**
```yaml
path: octopus_dataset  # or octopus_v9_dataset
train: train/images
val: valid/images
nc: 1
names: ['octopus']
```

**For octopus_v6_dataset (flat structure):**
```yaml
path: octopus_v6_dataset
train: images  # No 'train/' prefix
val: images    # Uses same folder
nc: 1
names: ['octopus']
```

**The training script will automatically detect your structure!**

### Step 2: Configure Training

Edit paths in `yolo_training.py`:

```python
def get_config():
    return {
        'data_yaml': 'octopus_dataset/data.yaml',  # Point to your dataset
        'img_size': 640,
        'batch_size': 8,
        'epochs': 10,
        'lr': 1e-4,
        'device': 'cuda'  # or 'cpu'
    }
```

### Step 3: Train All Models

```bash
python yolo_training.py
```

**What happens:**
- Trains YOLOv1-v4 (custom PyTorch) → saves to `trained_models/`
- Trains YOLOv5-v12 (Ultralytics) → saves to `runs/train/`
- Takes ~1-2 hours on GPU depending on dataset size

**Expected output:**
```
Dataset: octopus_dataset/data.yaml
✓ Detected structure: train/images + train/labels
  Images: octopus_dataset/train/images
  Labels: octopus_dataset/train/labels
  Classes: 1

Training YOLOv1
Epoch [1/10] | Loss: 123.45
✓ Best model saved: trained_models/yolov1_best.pth

Training YOLOv5
✓ YOLOv5 training complete! Best model: runs/train/octopus_yolov5/weights/best.pt
...
```

### Step 4: Compare on Video

Edit `yolo_video_inference.py`:

```python
def get_inference_config():
    return {
        'video_path': 'test_video.mp4',  # Your video
        'output_path': 'comparison_output.mp4',
        'data_yaml': 'octopus_dataset/data.yaml',
        'use_cuda': True
    }
```

Run:
```bash
python yolo_video_inference.py
```

**Output:**
- Real-time 3×4 grid showing all 12 models
- FPS counter for each model
- Saved video: `comparison_output.mp4`
- Press 'q' to quit

### Step 5: Generate Metrics (Optional)

```bash
python yolo_evaluation.py
```

Generates:
- `evaluation_results/evaluation_results.json`
- `evaluation_results/comparison_plots.png`
- `evaluation_results/pr_curves.png`
- `evaluation_results/report.md`

## 🔧 Key Features

### 1. **Function-Based Design** (No Classes!)
All code uses pure functions for maximum simplicity:
```python
# Load model
model = build_yolov1(num_classes, grid_size)

# Train model
train_model(model, dataloader, config, save_path)

# Detect objects
boxes = detect_custom_model(model, frame, config)
```

### 2. **Relative Paths Throughout**
All paths are relative to project root:
```python
'data_yaml': 'octopus_dataset/data.yaml'
'model_dir': 'trained_models'
'ultralytics_dir': 'runs/train'
```

### 3. **YOLOv12 Support**
Full support for the latest YOLO version:
```python
'v12': 'yolo12n.pt'  # Added in training script
```

### 4. **YAML Files for v6 & v7**
Uses correct model format:
```python
'v6': 'yolov6n.yaml',  # Not .pt file
'v7': 'yolov7.yaml',   # Not .pt file
```

## 🎯 Model Selection Guide

### Speed Priority (Real-time applications)
1. YOLOv10 - NMS-free, fastest
2. YOLOv8 - Excellent speed/accuracy
3. YOLOv5 - Proven performance

### Accuracy Priority (Best detection)
1. YOLOv11/v12 - Latest improvements
2. YOLOv9 - GELAN architecture
3. YOLOv8 - Anchor-free design

### Balanced (Production ready)
1. YOLOv8 - Best all-around
2. YOLOv10 - Fast & accurate
3. YOLOv5 - Stable & reliable

## ⚡ Performance Tips

### For Faster Training:
```python
config = {
    'batch_size': 16,  # Increase if GPU memory allows
    'epochs': 10,      # More epochs = better accuracy
    'img_size': 640,   # Smaller = faster (320, 416, 640)
}
```

### For Better Accuracy:
```python
config = {
    'img_size': 640,   # Larger is better for small objects
    'epochs': 50,      # More training time
    'lr': 1e-4,        # Lower learning rate for fine-tuning
}
```

### For Inference Speed:
```python
config = {
    'conf_threshold': 0.5,  # Higher = fewer detections
    'use_cuda': True,       # Essential for speed
}
```

## 🐛 Common Issues

### Issue: "CUDA out of memory"
**Solution:**
```python
config = {
    'batch_size': 4,  # Reduce batch size
    'img_size': 416,  # Reduce image size
}
```

### Issue: "Model file not found"
**Solution:**
- Ensure models are trained first
- Check paths are relative to project root
- Verify folder structure matches expected layout

### Issue: "Dataset not found"
**Solution:**
```python
# Check data.yaml path is relative
'data_yaml': 'octopus_dataset/data.yaml'  # Not absolute path!

# The script will auto-detect these structures:
# octopus_dataset/train/images + train/labels  ✓
# octopus_v9_dataset/train/images + train/labels  ✓
# octopus_v6_dataset/images + labels  ✓

# If you get "Could not detect dataset structure":
# 1. Check that images/ and labels/ folders exist
# 2. Verify folder names match exactly
# 3. Ensure data.yaml 'path' is correct
```

### Issue: "Slow video processing"
**Solution:**
```python
config = {
    'use_cuda': True,        # Enable GPU
    'grid_rows': 2,          # Fewer models (2×3 grid = 6 models)
    'grid_cols': 3,
    'conf_threshold': 0.6,   # Fewer detections
}
```

## 📊 Understanding Output

### Training Output:
```
Epoch [5/10] | Loss: 45.23
✓ Best model saved: trained_models/yolov1_best.pth
```
- Loss decreasing = model learning ✓
- Loss plateauing = may need more epochs
- Loss increasing = learning rate too high

### Video Inference:
```
v1 : 25.3 FPS
v8 : 42.7 FPS
v11: 38.5 FPS
```
- Higher FPS = faster model
- Lower FPS = more accurate (usually)

### Evaluation Metrics:
```
mAP@0.5: 0.85  → 85% detection accuracy
F1: 0.82       → Balance of precision/recall
FPS: 35.2      → Processing speed
```

## 🎓 Next Steps

1. **Experiment with hyperparameters** in `get_config()`
2. **Try different datasets** (change `data_yaml` path)
3. **Fine-tune specific models** by training only selected versions
4. **Analyze results** using evaluation metrics
5. **Deploy best model** based on your requirements

## 📝 Best Practices

✅ **Do:**
- Use relative paths everywhere
- Train on GPU when possible
- Start with small epochs (10) for testing
- Compare multiple models for your use case
- Save training logs and metrics

❌ **Don't:**
- Use absolute paths (breaks portability)
- Train all models if you only need one
- Use large batch sizes without testing GPU memory
- Forget to validate on separate test set
- Skip hyperparameter tuning

## 📥 Pre-trained Model Downloads

Here are the direct download links for pre-trained YOLO models from Ultralytics:

- YOLOv5n: https://github.com/ultralytics/assets/releases/latest/download/yolov5n.pt
- YOLOv5nu: https://github.com/ultralytics/assets/releases/latest/download/yolov5nu.pt
- YOLOv5s: https://github.com/ultralytics/assets/releases/latest/download/yolov5s.pt
- YOLOv8n: https://github.com/ultralytics/assets/releases/latest/download/yolov8n.pt
- YOLOv9c: https://github.com/ultralytics/assets/releases/latest/download/yolov9c.pt
- YOLOv10n: https://github.com/ultralytics/assets/releases/latest/download/yolov10n.pt
- YOLOv11n: https://github.com/ultralytics/assets/releases/latest/download/yolo11n.pt
- YOLOv12n: https://github.com/ultralytics/assets/releases/latest/download/yolo12n.pt

---

**Need Help?** Check the full README.md for detailed documentation!
