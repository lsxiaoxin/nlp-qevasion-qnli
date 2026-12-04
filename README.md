# 自然语言处理：问答回避检测与跨场景迁移

本仓库用于课程实验，包含 QEvasion 回答清晰度分类与 QNLI 跨场景迁移。Lab 1 已完成；Lab 2 将在固定数据划分上继续研究标注数据量对性能的影响。

- [Lab 1：数据、模型、实验结果与复现方法](lab1/README.md)
- Lab 2：后续添加。

## Lab 1 测试结果

| 任务 | 方法 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| QEvasion | 多数类 | 0.6688 | 0.2672 |
| QEvasion | TF-IDF + 逻辑回归 | 0.5227 | 0.3930 |
| QEvasion | MiniLM 句向量 + 逻辑回归 | 0.5292 | 0.4071 |
| QNLI | TF-IDF + 逻辑回归 | 0.5727 | 0.5701 |
| QNLI | MiniLM 句向量 + 逻辑回归 | 0.7240 | 0.7240 |

QNLI 使用分层抽取的 6000 条训练样本，官方验证集按问题分为验证集和测试集。QEvasion 原训练、测试集存在采访来源重合，实验排除重合的训练样本后按采访划分验证集。不同任务的指标不能直接视为相同难度的模型比较。

原模型直接迁移使用探索性标签映射：回答清晰度与 QNLI 蕴含标签并不等价，所得分数不应理解为严格的同标签零样本迁移。

## 数据和引用

数据需按各自来源和许可获取，本仓库不重新发布原始数据、含原文的逐条预测或模型权重。

- [QEvasion 数据集](https://huggingface.co/datasets/ailsntua/QEvasion)
- Thomas 等，EMNLP 2024：[“I Never Said That”: A dataset, taxonomy and baselines on response clarity classification](https://aclanthology.org/2024.findings-emnlp.300/)
- [GLUE / QNLI 数据集](https://huggingface.co/datasets/nyu-mll/glue)
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
