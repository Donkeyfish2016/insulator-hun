import os
import csv

pred_dir = "runs/detect/runs/formal/predict_result/labels"
out_csv = "predictions.csv"

rows = []
# 1. 收集所有标签文件并整理为一张大 csv
for txt in sorted(os.listdir(pred_dir)):
    if not txt.endswith(".txt"):
        continue
    # 图像与标签同名
    image_name = os.path.splitext(txt)[0]
    path = os.path.join(pred_dir, txt)
    # 读取标签文件
    for line in open(path, encoding="utf-8"):
        parts = line.strip().split()
        if len(parts) == 6:
            rows.append([image_name] + parts)

# 2. 写 csv [image, class_id, x_center, y_center, width, height, confidence]
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    w.writerows(rows)

print("预测框总数:", len(rows), "输出:", out_csv)