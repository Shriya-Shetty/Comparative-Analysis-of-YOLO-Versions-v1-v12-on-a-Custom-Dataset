import subprocess
import os
import sys

# Set threading environment variables to prevent conflicts
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

# Configuration
YOLOV9_DIR = r"C:\Users\SHRIYA\Comparative-Analysis-of-YOLO-Versions-v1-v12-on-a-Custom-Dataset\yolov9"
DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"
IMG_SIZE = 640
BATCH_SIZE = 2
EPOCHS = 20
MODEL_CFG = "models/detect/yolov9-c.yaml"
WEIGHTS = "yolov9-c.pt"
HYP = "data/hyps/hyp.scratch-high.yaml"
DEVICE = "cpu"
WORKERS = 0
PROJECT_NAME = "octopus_yolov9"

# Print configuration
print("=" * 70)
print("YOLOv9 TRAINING CONFIGURATION")
print("=" * 70)
print(f"Project Directory : {YOLOV9_DIR}")
print(f"Dataset YAML      : {DATA_YAML}")
print(f"Model Config      : {MODEL_CFG}")
print(f"Pretrained Weights: {WEIGHTS}")
print(f"Image Size        : {IMG_SIZE}")
print(f"Batch Size        : {BATCH_SIZE}")
print(f"Epochs            : {EPOCHS}")
print(f"Device            : {DEVICE}")
print(f"Workers           : {WORKERS}")
print(f"Project Name      : {PROJECT_NAME}")
print("=" * 70)

# Verify paths exist
if not os.path.exists(YOLOV9_DIR):
    print(f"\n[ERROR] YOLOv9 directory not found: {YOLOV9_DIR}")
    sys.exit(1)

if not os.path.exists(DATA_YAML):
    print(f"\n[ERROR] Dataset YAML not found: {DATA_YAML}")
    sys.exit(1)

print("\n[INFO] Starting training...")
print("=" * 70)

try:
    # Run training
    subprocess.run(
        [
            "python", "train.py",
            "--img", str(IMG_SIZE),
            "--batch", str(BATCH_SIZE),
            "--epochs", str(EPOCHS),
            "--data", DATA_YAML,
            "--cfg", MODEL_CFG,
            "--weights", WEIGHTS,
            "--hyp", HYP,
            "--device", DEVICE,
            "--workers", str(WORKERS),
            "--name", PROJECT_NAME
        ],
        cwd=YOLOV9_DIR,
        check=True
    )
    
    # Training completed successfully
    print("\n" + "=" * 70)
    print("[SUCCESS] TRAINING COMPLETED!")
    print("=" * 70)
    
    # Define output paths
    results_dir = os.path.join(YOLOV9_DIR, "runs", "train", PROJECT_NAME)
    best_weights = os.path.join(results_dir, "weights", "best.pt")
    last_weights = os.path.join(results_dir, "weights", "last.pt")
    
    # Check and display results
    print("\n[RESULTS]")
    if os.path.exists(best_weights):
        print(f"  Best Weights : {best_weights}")
    else:
        print(f"  Best Weights : Not found")
        
    if os.path.exists(last_weights):
        print(f"  Last Weights : {last_weights}")
    else:
        print(f"  Last Weights : Not found")
        
    print(f"  Results Dir  : {results_dir}")
    
    # Check for results images
    results_png = os.path.join(results_dir, "results.png")
    if os.path.exists(results_png):
        print(f"  Results Plot : {results_png}")
    
    print("=" * 70)
    print("\n[INFO] Training artifacts saved successfully!")
    print("[INFO] You can use the best.pt weights for inference.")
    print("=" * 70)
    
except subprocess.CalledProcessError as e:
    print("\n" + "=" * 70)
    print(f"[ERROR] Training failed with exit code: {e.returncode}")
    print("=" * 70)
    print("\n[TROUBLESHOOTING TIPS]")
    print("1. Check if the data.yaml file is correctly formatted")
    print("2. Verify that all dataset paths exist")
    print("3. Ensure you have enough disk space")
    print("4. Check the error messages above for specific issues")
    print("=" * 70)
    sys.exit(1)
    
except KeyboardInterrupt:
    print("\n" + "=" * 70)
    print("[WARNING] Training interrupted by user (Ctrl+C)")
    print("=" * 70)
    print("\n[INFO] Partial training results may be saved in:")
    print(f"  {os.path.join(YOLOV9_DIR, 'runs', 'train', PROJECT_NAME)}")
    print("=" * 70)
    sys.exit(0)
    
except FileNotFoundError as e:
    print("\n" + "=" * 70)
    print(f"[ERROR] File not found: {e}")
    print("=" * 70)
    print("\n[TROUBLESHOOTING]")
    print("- Ensure Python is installed and in your PATH")
    print("- Verify all file paths are correct")
    print("=" * 70)
    sys.exit(1)
    
except Exception as e:
    print("\n" + "=" * 70)
    print(f"[ERROR] Unexpected error occurred: {type(e).__name__}")
    print("=" * 70)
    print(f"\nError details: {e}")
    print("\n[DEBUG INFO]")
    import traceback
    traceback.print_exc()
    print("=" * 70)
    sys.exit(1)

finally:
    print("\n[INFO] Script execution finished.")