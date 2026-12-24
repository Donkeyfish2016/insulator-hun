## HNU 机器学习期末作业-绝缘子缺陷检测

### 概述

针对绝缘子巡检图像进行缺陷目标检测，类别定义如下：

| 类别 ID | 类别名称 | 含义 |
|---|---|---|
| 0 | pollution-flashover | 污闪 |
| 1 | broken | 破损 |

训练与推理的硬件和软件环境如下：

| 项目 | 配置 |
|---|---|
| GPU | RTX 4050 |
| 显存 | 6140 MiB (6 GB) |
| NVIDIA 驱动版本 | 566.26 (能支持到 CUDA 12.7) |
| Python | 3.14.2 |
| 深度学习框架 | PyTorch 2.14.1+cu126 |
| 目标检测框架 | Ultralytics 8.4.254 |

### 数据集

原始训练集：1255 张图像，全部有对应 YOLO 格式标签；

原始测试集：154 张图像，无标签；

类别框数量：`pollution-flashover` 1993 个，`broken` 867 个；

数据体检健康，从训练集随机划出 10% 作为验证集 125 张(种子固定)。

### 训练配置

模型：YOLOv8s(Ultralytics)；

输入尺寸：`imgsz=640`；

训练轮数：100 epochs；

批大小：`batch=8`；

> 另：Windows 下多进程(workers)要通过 `if __name__ == '__main__':`，防止 'RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase.' 的问题，因为 Windows 的子进程是 `spawn` 创建的，会重新执行训练脚本。

### 验证集结果

训练耗时 1.784 小时，GPU 占用在 2G~3G 之间。

训练完成后，在 125 张验证图、299 个框上的指标：

| 类别 | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 125 | 299 | 0.910 | 0.890 | 0.918 | 0.504 |
| pollution-flashover | 73 | 217 | 0.909 | 0.829 | 0.888 | 0.424 |
| broken | 58 | 82 | 0.911 | 0.951 | 0.948 | 0.583 |

混淆矩阵(验证集)：

- 真实 `pollution-flashover` 共 217 个：正确检出 204 个，漏检 13 个；
- 真实 `broken` 共 82 个：正确检出 81 个，漏检 1 个；
- 两类之间未出现互相误判。

F1 曲线显示，置信度阈值约 `0.449` 时平均 F1 达到最高约 `89.8%`。最终测试推理阈值取约 `0.45`，`iou=0.6`。

### 测试集结果

使用 `best.pt` 对 154 张无标签测试图进行推理，输出：

- `predictions.csv`：框级结果，每行一个检测框，[class_id, x_center, y_center, width, height, confidence]；
- `summary.csv`：图像级结果，每行一张图，[has_defect, num_boxes, max_confidence, classes]。

统计结果：

- 测试图总数：154；
- 检出缺陷图像：147；
- 未检出缺陷图像：7；

### 项目结构

```text
Insulator/
├── dataset/                 # 数据集
├── runs/                    # 训练与推理输出
├── check_data.py            # 数据体检
├── split_val.py             # 划分 10% 验证集
├── data.yaml                # YOLO 数据配置
├── train_smoke.py           # 冒烟测试
├── train.py                 # 正式训练
├── predict.py               # 测试集推理
├── make_csv.py              # 生成框级 CSV
└── make_summary_csv.py      # 生成图像级 CSV
```

### 其他

有种啥都没干的美，Ultralytics YOLO 把一切都搞定了...？！强强！？不过我也完全不懂这些就是了。
