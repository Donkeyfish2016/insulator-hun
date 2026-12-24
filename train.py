from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")  # small

    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        project="runs/insulator",
        name="yolov8s_640",
        patience=20,        # 20轮早停
        workers=2,
        seed=42,
        exist_ok=True,      # 输出目录存在覆盖
        mosaic=1.0,         # 每张训练图有 100% 概率把 4 张图拼成一张
        scale=0.5,          
        hsv_h=0.015         # 随机轻微改变色调
    )

if __name__ == '__main__':
    main()