# YOLO v1-v12 Unified Training & Comparison Framework

A production-ready Python framework for training, evaluating, and comparing all YOLO versions (v1 through v12) side-by-side on the same dataset with GPU acceleration.

## 🎯 Features

- **Unified Training Pipeline**: Train all YOLO versions with consistent hyperparameters
- **Custom Implementations**: YOLOv1-v4 built from scratch in PyTorch
- **Ultralytics Integration**: YOLOv5-v12 using official Ultralytics library
- **Real-time Video Comparison**: Side-by-side inference on videos with OpenCV + CUDA
- **Comprehensive Metrics**: mAP, Precision, Recall, F1, FPS benchmarking
- **Professional Visualizations**: Comparison plots, PR curves, performance reports

## 📋 Requirements

```bash
# Core dependencies
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
ultralytics>=8.0.0
numpy>=1.24.0
PyYAML>=6.0
Pillow>=10.0.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0

# Optional: For GPU acceleration
nvidia-cuda-toolkit
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone <your-repo-url>
cd yolo-comparison-framework

# Install dependencies
pip install -r requirements.txt

# For GPU support (CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Dataset Preparation

Your datasets should be in the same repository with these structures:

**Standard format (octopus_dataset, octopus_v9_dataset):**
```
octopus_dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── annotations/  (optional)
```

**Alternative format (octopus_v6_dataset):**
```
octopus_v6_dataset/
├── data.yaml
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── labels/
    ├── image1.txt
    └── image2.txt
```

**data.yaml format:**
```yaml
path: octopus_dataset  # Relative path
train: train/images
val: valid/images
nc: 1  # number of classes
names: ['octopus']  # class names
```

**Label format (YOLO txt):**
```
class_id x_center y_center width height
```
All values normalized to [0, 1].

### 3. Training All Models

```bash
python yolo_training.py
```

This will:
- Train YOLOv1-v4 with custom PyTorch implementations
- Train YOLOv5-v12 using Ultralytics
- Save all models to `trained_models/` and `runs/train/`
- Display training progress and loss curves

**Training Configuration:**
Edit the `get_config()` function in `yolo_training.py`:

```python
def get_config():
    return {
        'data_yaml': 'octopus_dataset/data.yaml',  # Relative path
        'img_size': 640,
        'batch_size': 8,
        'epochs': 10,
        'lr': 1e-4,
        'device': 'cuda'  # or 'cpu'
    }
```

### 4. Video Comparison

```bash
python yolo_video_inference.py
```

**Configuration:**
```python
def get_inference_config():
    return {
        'video_path': 'test_video.mp4',
        'output_path': 'comparison_output.mp4',
        'data_yaml': 'octopus_dataset/data.yaml',
        'img_size': 640,
        'conf_threshold': 0.5,
        'display_width': 1920,
        'display_height': 1080,
        'use_cuda': True  # GPU acceleration
    }
```

**Output:**
- Real-time 3x4 grid display showing all 12 YOLO versions
- FPS counter for each model
- Saved output video with all comparisons
- Press 'q' to quit

### 5. Model Evaluation

```bash
python yolo_evaluation.py
```

Generates:
- `evaluation_results.json` - Detailed metrics
- `comparison_plots.png` - Performance visualizations
- `pr_curves.png` - Precision-Recall curves
- `report.md` - Markdown summary report

## 📊 Model Architecture Details

### YOLOv1-v4 (Custom PyTorch)

| Version | Key Features | Architecture |
|---------|-------------|--------------|
| YOLOv1 | Single-stage detector | 7x7 grid, LeakyReLU, MaxPooling |
| YOLOv2 | Batch Normalization | Anchor boxes, BN layers |
| YOLOv3 | Multi-scale detection | Deeper network, residual connections |
| YOLOv4 | CSP, Mish activation | CSP-Darknet53, Mish, PANet |

### YOLOv5-v12 (Ultralytics)

| Version | Model Name | Key Improvements |
|---------|------------|------------------|
| YOLOv5 | yolov5n.pt | Focus layer, auto-anchor |
| YOLOv6 | yolov6n.yaml | RepVGG, SimOTA (uses YAML) |
| YOLOv7 | yolov7.yaml | E-ELAN, auxiliary head (uses YAML) |
| YOLOv8 | yolov8n.pt | Anchor-free, C2f module |
| YOLOv9 | yolov9c.pt | GELAN, PGI |
| YOLOv10 | yolov10n.pt | NMS-free, dual label |
| YOLOv11 | yolo11n.pt | Latest architecture |
| YOLOv12 | yolo12n.pt | Newest release |

## 🎮 Usage Examples

### Train Specific Versions Only

```python
# Train only v1-v4
python yolo_training.py  # Edit train_custom_models() to select versions

# Train specific Ultralytics models
# Edit the models_config dict in train_ultralytics_models()
```

### Custom Model Loading

```python
# Modify load_all_models() function in yolo_video_inference.py
# to load specific models you want to compare
```

### Real-time Webcam Comparison

```python
# Modify config in yolo_video_inference.py
config = get_inference_config()
config['video_path'] = 0  # Webcam
process_video(config)
```

### Batch Evaluation

```python
# Implement test data loading in yolo_evaluation.py
# Then run evaluation
python yolo_evaluation.py
```

## 📈 Performance Metrics

The framework calculates:

1. **mAP (Mean Average Precision)** @ IoU 0.5
2. **Precision**: TP / (TP + FP)
3. **Recall**: TP / (TP + FN)
4. **F1 Score**: 2 × (Precision × Recall) / (Precision + Recall)
5. **FPS**: Frames per second inference speed
6. **Inference Time**: Average time per frame (ms)

## 🔧 Advanced Configuration

### Custom Loss Function

```python
class YOLOLoss(nn.Module):
    def __init__(self, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
```

### Data Augmentation

```python
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
])
```

### Multi-GPU Training

```python
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
model = model.to('cuda')
```

## 🐛 Troubleshooting

### CUDA Out of Memory
```python
# Reduce batch size
BATCH_SIZE = 4

# Use mixed precision
from torch.cuda.amp import autocast
with autocast():
    predictions = model(images)
```

### Slow Inference
```python
# Enable TensorRT optimization (Ultralytics)
model = YOLO('yolov8n.pt')
model.export(format='engine')  # Export to TensorRT

# Use half precision
model.half()
```

### Model Not Found
```bash
# Download pretrained weights
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

## 📚 Project Structure

```
AN-EVOLUTIONARY-STUDY-OF-YOLO-OBJECT-DETECTORS-v1-v12/
├── yolo_training.py           # Unified training pipeline
├── yolo_video_inference.py    # Video comparison system
├── yolo_evaluation.py         # Metrics and evaluation
├── trained_models/            # Custom model checkpoints
│   ├── yolov1_best.pth
│   ├── yolov2_best.pth
│   └── ...
├── runs/train/                # Ultralytics training runs
│   ├── octopus_yolov5/
│   ├── octopus_yolov8/
│   └── ...
├── evaluation_results/        # Evaluation outputs
│   ├── evaluation_results.json
│   ├── comparison_plots.png
│   └── report.md
└── requirements.txt
```

## 🎯 Best Practices

1. **Dataset Quality**: Ensure consistent labeling and balanced classes
2. **Train/Val Split**: Use 80/20 or 70/30 split
3. **Hyperparameter Tuning**: Start with defaults, then tune
4. **Early Stopping**: Monitor validation loss
5. **Model Selection**: Choose based on speed/accuracy trade-off
6. **GPU Utilization**: Use CUDA for 10-50x speedup
7. **Batch Size**: Maximize based on GPU memory
8. **Data Augmentation**: Essential for small datasets

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## 📝 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLOv5-v11 implementations
- [Joseph Redmon](https://pjreddie.com/) - Original YOLO paper
- [Alexey Bochkovskiy](https://github.com/AlexeyAB) - YOLOv4 darknet

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

**Happy Object Detection! 🎯🚀**