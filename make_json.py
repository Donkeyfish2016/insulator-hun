import json
import os
from PIL import Image

txt_dir = "runs/detect/runs/formal/predict_result/labels"
test_img_dir = "dataset/images/test"
out_json = "result/predictions.json"

img_ext = ".jpg"

# stem -> (带扩展名的原文件名, 宽, 高)
img_info = {}
for name in os.listdir(test_img_dir):
    if not name.lower().endswith(img_ext):
        continue
    stem = os.path.splitext(name)[0]
    with Image.open(os.path.join(test_img_dir, name)) as im:
        w, h = im.size
    img_info[stem] = (name, w, h)

predictions = []

# 无检测记录不写
for txt_name in sorted(os.listdir(txt_dir)):
    # 1. 基本参数校验
    if not txt_name.endswith(".txt"):
        continue
    stem = os.path.splitext(txt_name)[0]
    if stem not in img_info:
        print("找不到对应原图，跳过:", stem)
        continue

    image_id, img_w, img_h = img_info[stem]
    txt_path = os.path.join(txt_dir, txt_name)

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            # [class_id x_center y_center width height confidence]
            parts = line.strip().split()
            if len(parts) != 6:
                continue

            cid = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])
            score = float(parts[5])

            # 2. 归一化中心点/宽高 -> 原始图像像素 x_min, y_min, x_max, y_max
            x_min = (xc - bw / 2) * img_w
            y_min = (yc - bh / 2) * img_h
            x_max = (xc + bw / 2) * img_w
            y_max = (yc + bh / 2) * img_h

            # 3. 裁剪到图像范围内
            x_min = max(0.0, min(x_min, float(img_w)))
            y_min = max(0.0, min(y_min, float(img_h)))
            x_max = max(0.0, min(x_max, float(img_w)))
            y_max = max(0.0, min(y_max, float(img_h)))

            # 4. 计算框宽高
            w_px = x_max - x_min
            h_px = y_max - y_min
            if w_px <= 0 or h_px <= 0:
                continue

            # 5. 写 json 行
            predictions.append({
                "image_id": image_id,
                "category_id": cid,
                "bbox": [
                    round(x_min, 2),
                    round(y_min, 2),
                    round(w_px, 2),
                    round(h_px, 2)
                ],
                "score": round(score, 4)
            })

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(predictions, f, ensure_ascii=False, indent=2)

print("预测框总数:", len(predictions))
print("已保存:", out_json)