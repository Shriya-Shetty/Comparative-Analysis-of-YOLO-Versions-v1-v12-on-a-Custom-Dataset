from ultralytics import YOLO
import os

# 1. Use 'yolov6s.yaml' to build the model structure
# This tells Ultralytics to use its internal YOLOv6 architecture
# and avoids the "ModuleNotFoundError"
model = YOLO('yolov6s.yaml') 

# 2. Start Training
try:
    results = model.train(
        data=r"C:\Users\SHRIYA\Downloads\octopus_v6_dataset\data.yaml", 
        epochs=10,        
        imgsz=224,       
        batch=8,         
        device='cpu',    
        name='octopus_yolov6'
    )
    
    # 3. Success Message
    best_path = os.path.join(results.save_dir, 'weights', 'best.pt')
    print(f"\nSUCCESS! Weight location: {best_path}")

except Exception as e:
    print(f"\nError: {e}")