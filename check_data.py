import os
from collections import Counter

root = r".\dataset"
img_dir = os.path.join(root, "images", "train")
lbl_dir = os.path.join(root, "labels", "train")

# 1. 读类别名单 ["pollution-flashover", "broken"]
classes = [l.strip() for l in open(os.path.join(root, "label.txt"), encoding="utf-8") if l.strip()]
print("类别:", list(enumerate(classes)))

# 2. 找出所有训练图片
img_ext = ".jpg"
imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(img_ext)]
print("训练图片数:", len(imgs))

cls_counter = Counter()
missing_lbl = 0     # 有图片但找不到同名 txt
empty_lbl = 0       # txt 存在但里面是空的
bad_lines = 0       # 某行不是 [类别id 中心x 中心y 宽 高]
bad_coord = 0       # 坐标不在合法范围
lbl_files = set(f for f in os.listdir(lbl_dir) if f.endswith(".txt"))

for name in imgs:
    # 1. 检查是否有同名 txt
    stem = os.path.splitext(name)[0]
    lp = os.path.join(lbl_dir, stem + ".txt")
    if not os.path.exists(lp):
        missing_lbl += 1
        continue
    # 2. 检查 txt 是否为空
    lines = [l.strip() for l in open(lp, encoding="utf-8") if l.strip()]
    if not lines:
        empty_lbl += 1
        continue
    for line in lines:
        # 3. 判断格式 = [类别id 中心x 中心y 宽 高]
        p = line.split()
        if len(p) != 5:
            bad_lines += 1
            continue
        # 4. 统计类别和类别框
        cid = int(p[0])
        x, y, w, h = map(float, p[1:])
        cls_counter[cid] += 1
        if cid < 0 or cid >= len(classes):
            bad_lines += 1
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            bad_coord += 1

print("缺标签图片数:", missing_lbl)
print("空标签数:", empty_lbl)
print("格式异常行:", bad_lines)
print("坐标越界行:", bad_coord)
print("类别框数量统计:", dict(cls_counter))

# 3. 检查测试集图片数
test_dir = os.path.join(root, "images", "test")
if os.path.exists(test_dir):
    test_imgs = [f for f in os.listdir(test_dir) if f.lower().endswith(img_ext)]
    print("测试图片数:", len(test_imgs))