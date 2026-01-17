from ultralytics import YOLO
import os

# 1. Load the YOLOv7 architecture
# Using 'yolov7.yaml' ensures compatibility with the ultralytics library
model = YOLO('yolov7.yaml') 

# 2. Start Training
try:
    results = model.train(
        data=r"C:\Users\SHRIYA\Downloads\octopus_v6_dataset\data.yaml", 
        epochs=10,        
        imgsz=224,       
        batch=8,         
        device='cpu',    
        name='octopus_yolov7'
    )
    
    # 3. Success Message
    best_path = os.path.join(results.save_dir, 'weights', 'best.pt')
    print(f"\nSUCCESS! YOLOv7 weights saved at: {best_path}")

except Exception as e:
    print(f"\nTraining Failed: {e}")