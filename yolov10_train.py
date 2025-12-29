from ultralytics import YOLO

model = YOLO("yolov10n.pt")

model.train(
    data=r"C:\Users\SHRIYA\Downloads\octopus_dataset\data.yaml",
    epochs=10,
    imgsz=640,
    batch=8,
    device="cpu",
    name="octopus_yolov10"
)
