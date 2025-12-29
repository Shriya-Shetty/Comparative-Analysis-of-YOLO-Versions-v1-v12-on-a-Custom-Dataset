import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

# ================= SETTINGS =================
DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"
IMG_SIZE = 224
GRID_SIZE = 7
BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= LOAD YAML =================
with open(DATA_YAML, "r") as f:
    data = yaml.safe_load(f)

BASE_PATH = data["path"]
NUM_CLASSES = data["nc"]

TRAIN_IMG_DIR = os.path.join(BASE_PATH, "train", "images")
TRAIN_LBL_DIR = os.path.join(BASE_PATH, "train", "labels")

# ================= IMAGE TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# ================= DATA LOADING (NO DATASET CLASS) =================
images = os.listdir(TRAIN_IMG_DIR)

def load_sample(idx):
    img_name = images[idx]
    img_path = os.path.join(TRAIN_IMG_DIR, img_name)
    lbl_path = os.path.join(
        TRAIN_LBL_DIR,
        img_name.replace(".jpg", ".txt").replace(".png", ".txt")
    )

    image = Image.open(img_path).convert("RGB")
    image = transform(image)

    target = torch.zeros((GRID_SIZE, GRID_SIZE, 5 + NUM_CLASSES))

    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for line in f:
                cls, x, y, w, h = map(float, line.split())
                i = int(x * GRID_SIZE)
                j = int(y * GRID_SIZE)

                x_cell = x * GRID_SIZE - i
                y_cell = y * GRID_SIZE - j

                target[j, i, 0] = 1.0
                target[j, i, 1:5] = torch.tensor([x_cell, y_cell, w, h])
                target[j, i, 5 + int(cls)] = 1.0

    return image, target

def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch])
    targets = torch.stack([b[1] for b in batch])
    return imgs, targets

train_data = [load_sample(i) for i in range(len(images))]
train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

# ================= YOLOv1 MODEL (NO CLASS) =================
model = nn.Sequential(
    nn.Conv2d(3, 64, 7, stride=2, padding=3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 192, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(192, 128, 1),
    nn.ReLU(),
    nn.Conv2d(128, 256, 3, padding=1),
    nn.ReLU(),
    nn.Conv2d(256, 256, 1),
    nn.ReLU(),
    nn.Conv2d(256, 512, 3, padding=1),
    nn.ReLU(),

    nn.AdaptiveAvgPool2d((GRID_SIZE, GRID_SIZE)),
    nn.Conv2d(512, 5 + NUM_CLASSES, 1)
).to(DEVICE)

# ================= YOLOv1 LOSS (NO CLASS) =================
mse = nn.MSELoss(reduction="sum")

def yolo_v1_loss(preds, targets):
    preds = preds.permute(0, 2, 3, 1)
    obj_mask = targets[..., 0] == 1

    coord_loss = mse(
        preds[obj_mask][..., 1:5],
        targets[obj_mask][..., 1:5]
    )

    obj_loss = mse(
        preds[..., 0],
        targets[..., 0]
    )

    class_loss = mse(
        preds[obj_mask][..., 5:],
        targets[obj_mask][..., 5:]
    )

    return coord_loss + obj_loss + class_loss

# ================= TRAIN =================
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

for epoch in range(EPOCHS):
    total_loss = 0.0
    model.train()

    for imgs, targets in train_loader:
        imgs = imgs.to(DEVICE)
        targets = targets.to(DEVICE)

        preds = model(imgs)
        loss = yolo_v1_loss(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {total_loss:.2f}")

# ================= SAVE =================
torch.save(model.state_dict(), "yolov1_detector.pth")
print("YOLOv1 model saved successfully.")
