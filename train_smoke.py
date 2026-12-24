from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # nano

model.train(
    data="data.yaml",
    epochs=2,           # 训练2轮
    imgsz=320,
    batch=4,
    device=0,           # 第0块GPU
    project="runs/smoke",
    name="test",
    workers=0,
    seed=42
)