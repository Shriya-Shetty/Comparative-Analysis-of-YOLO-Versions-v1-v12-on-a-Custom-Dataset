from ultralytics import YOLO
import os

# 1. Load the YOLOv9 model (Compact version)
model = YOLO('yolov9c.pt') 

# 2. Start Training
# imgsz=224 makes it faster on CPU, but slightly less accurate for small details
results = model.train(
    data=r"C:\Users\SHRIYA\Downloads\octopus_v9_dataset\data.yaml", 
    epochs=10,        # Number of training loops
    imgsz=224,       # Reduced from 640 for faster CPU processing
    batch=8,         # Number of images processed at once
    device='cpu',    # Using CPU as per your previous logs
    name='octopus_yolov9',
    plots=True       # Generates charts for your comparative analysis
)

# 3. Run Validation
# This evaluates the 'best.pt' model performance
metrics = model.val()

# 4. Success Message
print("--- Training Complete ---")
print(f"Results saved to: {model.trainer.save_dir}")
print("You will find 'best.pt' in the weights subfolder above.")