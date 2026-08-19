# 服务器运行说明（CPU）

本目录下的 4 个训练脚本已改造为支持命令行参数 + `FORCE_DEVICE` 环境变量强制指定设备（不再自动优先探测
GPU/MPS 导致跑偏)，并新增 `run_all.py` 一键跑完「训练 4 个模型 + benchmark」。所有脚本已在本机 CPU
(Apple M5) 上做过 1 epoch 冒烟测试，YOLOv8n 和 Faster R-CNN 均能正常训练/验证，逻辑无误，可直接搬到服务器。

## 0. 准备

```bash
cd P-GPR-Dataset/Train\$benchmark
python -m venv .venv && source .venv/bin/activate   # 按需
pip install -r requirements.txt
```

修改 `../dataset_grouped/data.yaml` 里的 `path` 字段为服务器上的绝对路径。

RT-DETR 需要 `rtdetr-l.pt`，若服务器无法访问外网，需要提前把该权重放到本目录下（ultralytics 首次调用会自动
从其 release 下载；离线环境请手动下载后放在 `Train$benchmark/rtdetr-l.pt`，或用 `--models` 跳过它）。

## 1. 一键训练 + benchmark

```bash
# 用全部 CPU 核心跑完 4 个模型（YOLOv8n、RT-DETR、Faster R-CNN、RetinaNet），然后跑 benchmark.py
nohup python run_all.py --device cpu --epochs 100 --patience 20 > run_all.out 2>&1 &
```

- 每个模型作为独立子进程跑，某个模型崩了不影响其它模型；日志分别写到 `logs/<model>.log`。
- 已有权重（`runs/<model>/.../best.pt(h)`）默认会被跳过，方便断点续跑；用 `--force` 强制重训。
- 可只跑一部分模型：`--models yolo frcnn`。
- 只跑 benchmark（权重已就绪时）：`--skip-train`。
- 只训练不跑 benchmark：`--skip-benchmark`。
- 限制 CPU 线程数（多任务共享机器时）：`--threads 8`。

单独跑某一个模型（等价于 run_all.py 内部调用）：

```bash
FORCE_DEVICE=cpu python "train_yolo&rtdetr.py" --model_type yolo   --epochs 100 --batch_size 8 --patience 20
FORCE_DEVICE=cpu python "train_yolo&rtdetr.py" --model_type rtdetr --epochs 100 --batch_size 4 --patience 20
FORCE_DEVICE=cpu python train_faster_rcnn.py train --data ../dataset_grouped --epochs 100 --batch_size 2 --out runs/frcnn --patience 20
FORCE_DEVICE=cpu python train_retinanet.py --data ../dataset_grouped --epochs 100 --batch_size 4 --out runs/retinanet --patience 20

FORCE_DEVICE=cpu python benchmark.py
```

## 2. CPU 速度参考（本机 Apple M5, 10 核，1 epoch 实测）

| 模型 | batch | imgsz | 单 epoch 耗时 |
|---|---|---|---|
| YOLOv8n | 4 | 320 | ~5s（imgsz=640 会显著变慢，建议先用小 imgsz 摸底再放大） |
| Faster R-CNN (ResNet50) | 2 | 原图 | ~230s |

Faster R-CNN / RetinaNet 用 ResNet50 骨干网络，CPU 上 100 epoch 可能需要数小时到 1 天以上，建议：
- 先用 `--epochs 3` 冒烟跑通，确认 loss 在下降、`val_mAP` 在打印；
- 正式训练时把 `--patience` 设小一点（如 10-15）,配合 `--epochs 100` 让 early stopping 提前收敛；
- 服务器如果有多核，可以并行跑多个模型（`run_all.py` 目前是顺序跑，若要并行，把 `--models` 拆开
  分别起多个 `nohup ... &` 进程，注意 CPU 核心会被抢占，需要用 `--threads` 分配核心数）。

## 3. 结果

`benchmark.py` 跑完后会在当前目录生成：
- `benchmark_results.csv`（P/R/mAP50/mAP50-95/FPS，4 个模型各一行）
- `ap_iou_curve.png`（不同 IoU 阈值下的 AP 曲线）

benchmark.py 已改造为：某个模型权重不存在时自动跳过（不会报错退出），方便只训练完部分模型时也能看到已有结果。
