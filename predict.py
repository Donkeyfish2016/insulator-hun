from ultralytics import YOLO

def main():
    model = YOLO("runs/detect/runs/insulator/yolov8s_640/weights/best.pt")

    model.predict(
        source="dataset/images/test",
        imgsz=640,
        conf=0.45,          # 置信度门槛
        iou=0.6,            # NMS 去重阈值
        save=True,          # 保存带框可视化图片
        save_txt=True,      # 保存 YOLO 格式预测 txt
        save_conf=True,     # txt 里带置信度
        project="runs/formal",
        name="predict_result",
        exist_ok=True,
        workers=0
    )

if __name__ == '__main__':
    main()