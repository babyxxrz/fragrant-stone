# 评估与报告交付物（5 号 · 评估与报告负责人）

对两个模型的**锁定权重**（ResNet‑18 R2、AlexNet A2）在同一固定测试集（1,528 张，全程未参与训练与调参）上的统一评估，以及全组 Word 报告。

## 评估条件

- 同一测试集：PlantVillage 官方划分，`test.csv` 1,528 张；
- 同一预处理：RGB → 缩放 224×224 → 转张量 → ImageNet 归一化（mean 0.485/0.456/0.406，std 0.229/0.224/0.225），与两模型训练一致；
- 逐张记录真实类别、预测类别与置信度，结果可复查、可复现；
- 测试集只测一次，不参与任何调参。

## 结果速览

| 指标 | ResNet-18（R2） | AlexNet（A2） |
|---|---:|---:|
| 总体准确率 | **99.15%**（1,515/1,528） | 98.76%（1,509/1,528） |
| Macro-F1 | **98.95%** | 98.50% |
| 最弱的类别 | 早疫病（Recall 95.81%） | 早疫病（Recall 94.88%） |
| 病叶→健康误判 | 0 张 | 5 张 |

两模型错例共涉及 30 张图，其中 2 张被两个模型一致判为同一错误类别（标签噪声嫌疑最大）；其余错例互不重合。

## 文件说明

| 路径 | 内容 |
|---|---|
| `两个模型测试对比.md` | 两模型总体指标对比表与各类别 P/R/F1 对比 |
| `AI报告-*.docx` | 全组 Word 报告（含封面、数据、方法、实验、评估、演示、结论） |
| `data/summary_<model>.json` | 每个模型的总体指标、各类指标、混淆矩阵 |
| `data/predictions_<model>.csv` | 每张测试图的真实/预测类别与置信度 |
| `data/confusion_matrix_<model>.csv` | 混淆矩阵 CSV |
| `data/per_class_comparison.csv` | 两模型各类别指标合并表 |
| `figures/` | 混淆矩阵热图与两模型各类 F1 对比图 |
| `error_analysis/错例分析.md` | 错例清单与四层证据分析（频次、置信度、量化特征、跨模型一致性） |
| `error_analysis/error_list_<model>.csv` | 该模型全部错例 |
| `error_analysis/resnet_error*.png`、`alexnet_error*.png` | 错例对照图（真实类典型图｜错例｜预测类典型图） |
| `scripts/evaluate_model.py` | 评估脚本（`--model resnet18/alexnet --weights <pdparams>`） |

## 复现方法

1. 挂载数据集 `tomato_5classes_aistudio.zip` 并解压（`raw/` 与 `train.csv`、`val.csv`、`test.csv` 同一层）；
2. 准备权重：`resnet18_R2_best.pdparams`（仓库 `tomato_leaf_app/weights/resnet18_r2.pdparams`）、`alexnet_A2_best.pdparams`（release 演示包内）；
3. 运行：

```bash
python scripts/evaluate_model.py --model resnet18 --weights <R2权重路径> --data-dir <解压目录> --outdir out_resnet
python scripts/evaluate_model.py --model alexnet  --weights <A2权重路径> --data-dir <解压目录> --outdir out_alexnet
```

本机（64 位 Windows、PaddlePaddle 3.3.1、CPU）复现 ResNet‑18 R2 的结果与 AI Studio 记录完全一致（准确率 99.1492%、混淆矩阵逐格相同）。
