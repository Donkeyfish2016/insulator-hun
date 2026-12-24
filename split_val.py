import os
import random
import shutil

root = r".\dataset"
train_img_dir = os.path.join(root, "images", "train")
train_lbl_dir = os.path.join(root, "labels", "train")
val_img_dir = os.path.join(root, "images", "val")
val_lbl_dir = os.path.join(root, "labels", "val")

os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)

img_ext = ".jpg"
imgs = sorted(f for f in os.listdir(train_img_dir) if f.lower().endswith(img_ext))

random.seed(42)
random.shuffle(imgs)

val_ratio = 0.1
n_val = max(1, int(len(imgs) * val_ratio))
val_imgs = imgs[:n_val]     # 取 10% 的图片作为验证集

moved_img = 0       # 搬走了多少张图片
moved_lbl = 0       # 搬走了多少个标签

for name in val_imgs:
    # 1. 移动图片
    stem = os.path.splitext(name)[0]
    src_img = os.path.join(train_img_dir, name)
    dst_img = os.path.join(val_img_dir, name)
    shutil.move(src_img, dst_img)
    moved_img += 1
    # 2. 移动标签
    src_lbl = os.path.join(train_lbl_dir, stem + ".txt")
    dst_lbl = os.path.join(val_lbl_dir, stem + ".txt")
    if os.path.exists(src_lbl):
        shutil.move(src_lbl, dst_lbl)
        moved_lbl += 1

print("训练集剩余图片:", len([f for f in os.listdir(train_img_dir) if f.lower().endswith(img_ext)]))
print("验证集图片:", moved_img)
print("移动标签:", moved_lbl)