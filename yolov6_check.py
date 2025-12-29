import yaml
import os

DATA_YAML = r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml"

print("="*60)
print("CHECKING DATA.YAML CONFIGURATION")
print("="*60)

if not os.path.exists(DATA_YAML):
    print(f"\nERROR: File not found: {DATA_YAML}")
    exit(1)

print(f"\nReading: {DATA_YAML}\n")

with open(DATA_YAML, 'r') as f:
    data = yaml.safe_load(f)

print("Contents:")
print("-" * 60)
for key, value in data.items():
    print(f"{key}: {value}")

print("\n" + "="*60)
print("VALIDATION")
print("="*60)

# Check required fields
required_fields = ['train', 'val', 'nc', 'names']
missing_fields = []

for field in required_fields:
    if field not in data:
        missing_fields.append(field)
        print(f"MISSING: {field}")
    else:
        print(f"OK: {field}")

if missing_fields:
    print(f"\nERROR: Missing required fields: {missing_fields}")
else:
    print("\nAll required fields present!")

# Check if paths exist
print("\n" + "="*60)
print("PATH VALIDATION")
print("="*60)

base_dir = os.path.dirname(DATA_YAML)

for path_key in ['train', 'val', 'test']:
    if path_key in data:
        path = data[path_key]
        
        # Handle relative paths
        if not os.path.isabs(path):
            full_path = os.path.join(base_dir, path)
        else:
            full_path = path
        
        exists = os.path.exists(full_path)
        status = "EXISTS" if exists else "NOT FOUND"
        print(f"{path_key}: {status}")
        print(f"  Path: {full_path}")
        
        if exists and os.path.isdir(full_path):
            # Count images
            image_exts = ('.jpg', '.jpeg', '.png', '.bmp')
            images = [f for f in os.listdir(full_path) if f.lower().endswith(image_exts)]
            print(f"  Images: {len(images)}")

# Check class names
print("\n" + "="*60)
print("CLASS INFORMATION")
print("="*60)

if 'names' in data and 'nc' in data:
    print(f"Number of classes (nc): {data['nc']}")
    print(f"Class names: {data['names']}")
    
    if len(data['names']) != data['nc']:
        print(f"\nWARNING: nc={data['nc']} but found {len(data['names'])} class names")
    else:
        print("\nClass count matches!")