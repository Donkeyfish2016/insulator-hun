import os
import csv
from collections import defaultdict

pred_dir = "runs/detect/runs/formal/predict_result/labels"
test_img_dir = "dataset/images/test"
out_csv = "summary.csv"

# 默认字典 [图名 : 这张图有几个框, 最大置信度, 类别 set]
stats = defaultdict(lambda: {"num": 0, "max_conf": 0.0, "classes": set()})
# 1. 遍历标签文件并收集数据
for txt in os.listdir(pred_dir):
    if not txt.endswith(".txt"):
        continue
    stem = os.path.splitext(txt)[0]
    # 便签文件：[类别id x中心 y中心 宽 高 置信度]
    for line in open(os.path.join(pred_dir, txt), encoding="utf-8"):
        p = line.strip().split()
        if len(p) == 6:
            cid = int(p[0])
            conf = float(p[5])
            stats[stem]["num"] += 1
            stats[stem]["max_conf"] = max(stats[stem]["max_conf"], conf)
            stats[stem]["classes"].add(cid)

# 2. 写汇总情况 csv [image, has_defect, num_boxes, max_confidence, classes]
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image", "has_defect", "num_boxes", "max_confidence", "classes"])
    for name in sorted(os.listdir(test_img_dir)):
        stem = os.path.splitext(name)[0]
        s = stats.get(stem)
        if s and s["num"] > 0:
            # 置信度四位小数，类别分号连接
            w.writerow([stem, 1, s["num"], round(s["max_conf"], 4), ";".join(map(str, sorted(s["classes"])))])
        else:
            w.writerow([stem, 0, 0, 0, ""])