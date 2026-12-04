# Lab 1：问答回避检测与跨场景迁移

本项目采用 QEvasion 和 GLUE/QNLI，输出可供 Lab 2 复用的数据划分、预测及指标。随机种子为 42；默认 QNLI 训练集分层抽取 6000 条以适配 CPU，之后 Lab 2 的 10% / 30% / 100% 应在这 6000 条上抽样，并保持验证集和测试集不变。可用 `--qnli-train-size 0` 使用完整 QNLI 训练集，成本较高。

## 环境和运行

建议 Python 3.10–3.13，联网首次下载数据和模型：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python src\run_lab1.py
.\.venv\Scripts\python src\verify_results.py
.\.venv\Scripts\python src\make_report.py
```

当前机器如没有 venv，可用 `python -m pip install --target .deps -r requirements.txt` 后执行 `python src\run_lab1.py`；脚本会自动加入 `.deps`。`--use-local` 使用项目 `data/` 下已保存的划分；`--skip-embeddings` 只运行传统基线（不满足完整 Lab 1 的预训练模型要求）。初次运行会下载模型；CPU 编码较慢，向量缓存位于 `results/models/`。

## 设计

* QEvasion：以原始 test 作为测试集，排除原始 train 中与测试集 URL 重合的采访，再按采访 URL 分组构造验证集。缺失 URL 的样本按独立组处理，存在潜在来源泄漏；重合和排除数量写入 `results/qe_leakage.json`。
* QNLI：官方测试集未提供标签；以官方 validation 按问题分组切为验证集和最终测试集，避免相同问题出现在两边，样本数量不一定相等。训练样本从官方 train 分层抽取；样本 ID 保存在 `data/`。
* 多数类、TF-IDF unigram 和 unigram+bigram 的参数基于验证集比较，最佳 TF-IDF 才在测试集评估。预训练模型分别编码问题和回答，拼接两向量、差的绝对值和逐元素乘积，训练带类别权重的逻辑回归。长文本最大长度 256，可能截断。
* 直接迁移仅作为探索性代理：原模型将 Clear Reply 映射为 entailment，其余两类映射为 not_entailment。清晰回答与自然语言蕴含并不等价，故结果不能解释为严格的同标签零样本迁移。
* 数据版本及划分记录在 `results/data_metadata.json`，每种模型保存预测概率、评估结果及混淆矩阵。每条数据的 `sample_id` 对应保存的 CSV。所有结果均应来自实际运行，不能把未运行模型标记为完成。

## 输出和上传

`data/` 保存处理后的数据，`results/` 保存统计、图表、评估及预测，`results/models/` 是模型和向量缓存。原数据由 Hugging Face 按各自许可提供，上传 GitHub 前须核对许可；`.gitignore` 默认不上传数据、副本、依赖和模型缓存。代码和实验结果可以用于后续报告，结果预测如含原数据原文也应核对许可，必要时只发布指标和不含原文的预测 ID。
