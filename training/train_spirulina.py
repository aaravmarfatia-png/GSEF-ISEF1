from ultralytics import YOLO

model = YOLO("yolov8n-obb.pt")
model.train(data="training/spirulina_data.yaml", task="obb", epochs=50, patience=15, imgsz=640, batch=8,
            device="mps", workers=2, cache=False, seed=0, deterministic=True,
            project="training", name="spirulina_obb", exist_ok=True, plots=True, verbose=True)
