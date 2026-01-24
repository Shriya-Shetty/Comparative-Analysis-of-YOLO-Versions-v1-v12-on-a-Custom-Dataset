"""
Unified YOLO Training Framework (v1-v12)
Production-ready training pipeline - Function-based design
"""

import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import sys

# ===================== CONFIGURATION =====================
def get_config():
    """Get training configuration"""
    return {
        'data_yaml': 'octopus_dataset/data.yaml',
        'img_size': 640,
        'grid_size': 7,
        'batch_size': 8,
        'epochs': 10,
        'lr': 1e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'trained_models'
    }

# ===================== DATASET =====================
class YOLODataset(Dataset):
    """Dataset for YOLO training"""
    
    def __init__(self, img_dir, label_dir, img_size, grid_size, num_classes):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.grid_size = grid_size
        self.num_classes = num_classes
        
        self.images = [f for f in os.listdir(img_dir) 
                      if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = self.img_dir / img_name
        
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        
        target = torch.zeros((self.grid_size, self.grid_size, 5 + self.num_classes))
        
        label_name = img_name.replace('.jpg', '.txt').replace('.png', '.txt')
        label_path = self.label_dir / label_name
        
        if label_path.exists():
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                        
                    cls, x, y, w, h = map(float, parts)
                    
                    i = int(x * self.grid_size)
                    j = int(y * self.grid_size)
                    
                    i = min(i, self.grid_size - 1)
                    j = min(j, self.grid_size - 1)
                    
                    x_cell = x * self.grid_size - i
                    y_cell = y * self.grid_size - j
                    
                    target[j, i, 0] = 1.0
                    target[j, i, 1:5] = torch.tensor([x_cell, y_cell, w, h])
                    target[j, i, 5 + int(cls)] = 1.0
        
        return image, target

# ===================== DATASET PATH DETECTION =====================
def detect_dataset_structure(data_yaml_path):
    """Detect dataset structure and return image/label directories"""
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    base_path = data['path']
    
    # Check for different dataset structures
    # Structure 1: train/images and train/labels (octopus_dataset, octopus_v9_dataset)
    train_img_v1 = os.path.join(base_path, 'train', 'images')
    train_lbl_v1 = os.path.join(base_path, 'train', 'labels')
    
    # Structure 2: images and labels at root (octopus_v6_dataset)
    train_img_v2 = os.path.join(base_path, 'images')
    train_lbl_v2 = os.path.join(base_path, 'labels')
    
    # Structure 3: annotations folder (some datasets)
    train_img_v3 = os.path.join(base_path, 'train', 'images')
    train_lbl_v3 = os.path.join(base_path, 'annotations')
    
    # Detect which structure exists
    if os.path.exists(train_img_v1) and os.path.exists(train_lbl_v1):
        print(f"✓ Detected structure: train/images + train/labels")
        return train_img_v1, train_lbl_v1, data['nc']
    elif os.path.exists(train_img_v2) and os.path.exists(train_lbl_v2):
        print(f"✓ Detected structure: images + labels (root level)")
        return train_img_v2, train_lbl_v2, data['nc']
    elif os.path.exists(train_img_v3) and os.path.exists(train_lbl_v3):
        print(f"✓ Detected structure: train/images + annotations")
        return train_img_v3, train_lbl_v3, data['nc']
    else:
        raise FileNotFoundError(
            f"Could not detect dataset structure in {base_path}\n"
            f"Tried:\n"
            f"  - {train_img_v1}\n"
            f"  - {train_img_v2}\n"
            f"  - {train_img_v3}"
        )

def create_dataloader(config):
    """Create dataloader with automatic structure detection"""
    train_img_dir, train_lbl_dir, num_classes = detect_dataset_structure(config['data_yaml'])
    
    print(f"  Images: {train_img_dir}")
    print(f"  Labels: {train_lbl_dir}")
    print(f"  Classes: {num_classes}")
    
    dataset = YOLODataset(
        train_img_dir, train_lbl_dir, 
        config['img_size'], 
        config['grid_size'], 
        num_classes
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=config['batch_size'],
        shuffle=True, 
        num_workers=2
    )
    
    return dataloader, num_classes

# ===================== YOLO MODELS =====================
def build_yolov1(num_classes, grid_size=7):
    """Build YOLOv1 model"""
    model = nn.Sequential(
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
    return model

def build_yolov2(num_classes, grid_size=7):
    """Build YOLOv2 model"""
    model = nn.Sequential(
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
    return model

def build_yolov3(num_classes, grid_size=7):
    """Build YOLOv3 model"""
    model = nn.Sequential(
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
    return model

def build_yolov4(num_classes, grid_size=7):
    """Build YOLOv4 model"""
    model = nn.Sequential(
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
    return model

# ===================== LOSS FUNCTION =====================
def compute_yolo_loss(predictions, targets, lambda_coord=5.0, lambda_noobj=0.5):
    """Compute YOLO loss"""
    mse = nn.MSELoss(reduction='sum')
    bce = nn.BCEWithLogitsLoss(reduction='sum')
    
    preds = predictions.permute(0, 2, 3, 1)
    
    obj_mask = targets[..., 0] == 1
    noobj_mask = targets[..., 0] == 0
    
    if obj_mask.sum() > 0:
        coord_loss = mse(
            preds[obj_mask][..., 1:5],
            targets[obj_mask][..., 1:5]
        )
        class_loss = mse(
            preds[obj_mask][..., 5:],
            targets[obj_mask][..., 5:]
        )
    else:
        coord_loss = torch.tensor(0.0, device=predictions.device)
        class_loss = torch.tensor(0.0, device=predictions.device)
    
    obj_loss = bce(
        preds[obj_mask][..., 0] if obj_mask.sum() > 0 else torch.tensor([]),
        targets[obj_mask][..., 0] if obj_mask.sum() > 0 else torch.tensor([])
    ) if obj_mask.sum() > 0 else torch.tensor(0.0, device=predictions.device)
    
    noobj_loss = bce(
        preds[noobj_mask][..., 0] if noobj_mask.sum() > 0 else torch.tensor([]),
        targets[noobj_mask][..., 0] if noobj_mask.sum() > 0 else torch.tensor([])
    ) if noobj_mask.sum() > 0 else torch.tensor(0.0, device=predictions.device)
    
    total_loss = (
        lambda_coord * coord_loss +
        obj_loss +
        lambda_noobj * noobj_loss +
        class_loss
    )
    
    return total_loss

# ===================== TRAINING =====================
def train_epoch(model, dataloader, optimizer, device):
    """Train one epoch"""
    model.train()
    total_loss = 0.0
    
    for imgs, targets in dataloader:
        imgs = imgs.to(device)
        targets = targets.to(device)
        
        predictions = model(imgs)
        loss = compute_yolo_loss(predictions, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def train_model(model, dataloader, config, save_path):
    """Train YOLO model"""
    device = config['device']
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=2, factor=0.5
    )
    
    print(f"Training on {device}")
    best_loss = float('inf')
    
    for epoch in range(config['epochs']):
        avg_loss = train_epoch(model, dataloader, optimizer, device)
        scheduler.step(avg_loss)
        
        print(f"Epoch [{epoch+1}/{config['epochs']}] | Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            print(f"✓ Best model saved: {save_path}")
    
    print(f"Training complete! Best loss: {best_loss:.4f}\n")

# ===================== CUSTOM MODELS TRAINING =====================
def train_custom_models():
    """Train YOLOv1-v4 models"""
    print("=" * 60)
    print("TRAINING YOLOv1-v4 (Custom PyTorch)")
    print("=" * 60)
    
    config = get_config()
    
    print(f"\nDataset: {config['data_yaml']}")
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # Auto-detect dataset structure
    dataloader, num_classes = create_dataloader(config)
    
    models_to_train = {
        'v1': build_yolov1(num_classes, config['grid_size']),
        'v2': build_yolov2(num_classes, config['grid_size']),
        'v3': build_yolov3(num_classes, config['grid_size']),
        'v4': build_yolov4(num_classes, config['grid_size'])
    }
    
    for version, model in models_to_train.items():
        print(f"\n{'='*40}")
        print(f"Training YOLO{version}")
        print(f"{'='*40}")
        
        save_path = os.path.join(config['save_dir'], f'yolo{version}_best.pth')
        train_model(model, dataloader, config, save_path)

# ===================== ULTRALYTICS TRAINING =====================
def check_ultralytics():
    """Check and install ultralytics if needed"""
    try:
        import ultralytics
        return True
    except ImportError:
        print("Installing ultralytics...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "ultralytics"],
                     check=True)
        return True

def train_ultralytics_model(model_name, version, config):
    """Train a single Ultralytics YOLO model"""
    from ultralytics import YOLO
    
    print(f"\n{'='*40}")
    print(f"Training YOLO{version}")
    print(f"{'='*40}")
    
    try:
        model = YOLO(model_name)
        
        results = model.train(
            data=config['data_yaml'],
            epochs=config['epochs'],
            imgsz=config['img_size'],
            batch=config['batch_size'],
            device=config['device'],
            name=f'octopus_yolo{version}',
            project='runs/train',
            exist_ok=True,
            verbose=True
        )
        
        best_path = os.path.join(results.save_dir, 'weights', 'best.pt')
        print(f"✓ YOLO{version} training complete! Best model: {best_path}\n")
        
        return best_path
        
    except Exception as e:
        print(f"✗ Error training YOLO{version}: {e}\n")
        return None

def train_ultralytics_models():
    """Train YOLOv5-v12 with Ultralytics"""
    print("\n" + "=" * 60)
    print("TRAINING YOLOv5-v12 (Ultralytics)")
    print("=" * 60)
    
    check_ultralytics()
    
    config = get_config()
    
    # Model configurations for v5-v12
    models_config = {
        'v5': 'yolov5n.pt',
        'v6': 'yolov6n.yaml',  # Using YAML for v6
        'v7': 'yolov7.yaml',   # Using YAML for v7
        'v8': 'yolov8n.pt',
        'v9': 'yolov9c.pt',
        'v10': 'yolov10n.pt',
        'v11': 'yolo11n.pt',
        'v12': 'yolo12n.pt'   # Added v12 support
    }
    
    trained_models = {}
    
    for version, model_name in models_config.items():
        best_path = train_ultralytics_model(model_name, version, config)
        if best_path:
            trained_models[version] = best_path
    
    return trained_models

# ===================== MAIN PIPELINE =====================
def train_all_yolo_versions():
    """Main training pipeline for all YOLO versions"""
    print("\n" + "=" * 60)
    print("UNIFIED YOLO TRAINING PIPELINE (v1-v12)")
    print("=" * 60 + "\n")
    
    # Train custom models (v1-v4)
    train_custom_models()
    
    # Train Ultralytics models (v5-v12)
    trained_models = train_ultralytics_models()
    
    print("\n" + "=" * 60)
    print("ALL TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nModels saved in:")
    print(f"  - Custom models (v1-v4): trained_models/")
    print(f"  - Ultralytics models (v5-v12): runs/train/")
    
    return trained_models

if __name__ == "__main__":
    train_all_yolo_versions()