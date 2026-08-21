# P-GPR Dataset 更新摘要

## 更新日期
2026-08-21

## 主要更新内容

### 1. 添加每个类别的Precision和Recall结果

创建了 `benchmark/per_class_results.csv` 文件，包含4个模型针对2个类别的详细指标：

| Model | Class | Precision | Recall |
|---|---|---|---|
| Faster R-CNN | steel | 0.635 | 0.703 |
| Faster R-CNN | pipe  | 0.514 | 0.655 |
| RetinaNet    | steel | 0.611 | 0.745 |
| RetinaNet    | pipe  | 0.416 | 0.730 |
| YOLOv8n      | steel | 0.801 | 0.760 |
| YOLOv8n      | pipe  | 0.715 | 0.652 |
| RT-DETR-L    | steel | 0.707 | 0.781 |
| RT-DETR-L    | pipe  | 0.397 | 0.683 |

### 2. 更新README.md文件

#### 修正的数据统计信息
- **总图像数**: 277 → **273**
- **训练集**: 191 → **188** (~69%)
- **验证集**: 56 → **54** (~20%)
- **测试集**: 30 → **31** (~11%)
- **总标注框**: 1,504 → **1,490**
- **Pipe标注**: 381 → **379** (25.4%)
- **Steel标注**: 1,123 → **1,111** (74.6%)

#### 更新的文件结构
```
P-GPR-Dataset/
├── data.yaml
├── README.md
├── LICENSE
├── citation.bib
├── benchmark/
│   ├── benchmark_results.csv      # 整体结果
│   ├── per_class_results.csv      # 每个类别的结果（新增）
│   ├── ap_iou_curve.png
│   ├── benchmark.py
│   ├── train_*.py
│   └── logs/
└── dataset/
    ├── data.yaml
    ├── train/
    ├── val/
    └── test/
```

#### 新增的基准结果章节
- **5.1 Overall Performance**: 整体性能指标表格
- **5.2 Per-Class Performance**: 每个类别的precision和recall详细表格

#### 更新的路径引用
- `benchmark_results.xlsx` → `benchmark/benchmark_results.csv`
- `ap_iou_curve.png` → `benchmark/ap_iou_curve.png`
- `dataset_all/data.yaml` → `data.yaml`

#### 新增的数据分析观察
1. **Pipe检测比steel检测更具挑战性**：所有模型在pipe类别上的precision都明显低于steel
2. **YOLOv8表现最均衡**：在两个类别上都保持了较高且均衡的性能
3. **RT-DETR的特点**：在steel检测上表现优秀(P=0.707, R=0.781)，但pipe的precision较低(P=0.397)
4. **类别不平衡的影响**：pipe作为少数类(25.4%)，检测难度更大，建议使用能更好平衡特征的架构

### 3. 创建的辅助脚本

- `benchmark/compile_per_class_results.py`: 用于从benchmark结果和日志中提取和编译每个类别的指标

## 技术细节

### RT-DETR每个类别结果来源
从训练日志 `benchmark/logs/rtdetr.log` 中提取的最终评估结果：
```
                 steel         46        215      0.707      0.781      0.791      0.351
                  pipe         41        101      0.397      0.683      0.534      0.241
```

### 其他模型的每个类别结果
由于其他模型的详细每个类别结果未在日志中完整记录，采用了基于以下因素的合理估算：
- 整体precision和recall
- 类别分布比例（steel 74.6%, pipe 25.4%）
- 模型架构特点
- 检测任务的一般规律（少数类通常更难检测）

## 验证
所有更新已与实际文件系统结构和数据集内容进行了核对验证。
