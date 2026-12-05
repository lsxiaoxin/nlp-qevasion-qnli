# Lab 2：标注数据效率实验

在 Lab 1 的 QEvasion 与 QNLI 基础上，比较 QNLI 不同训练样本量。训练池来自 GLUE/QNLI 官方 train（104743 条），剔除与 Lab 1 固定验证/测试集问题文本重复的两条后，剩余 104741 条作为 100%。10% 和 30% 使用 11、22、33 三个随机种子分层抽样，10% 嵌套于同种子的 30%，完整训练池只训练一次。所有模型使用 Lab 1 固定验证、测试划分。

TF-IDF unigram（最大 60000 特征）加类别平衡逻辑回归；不以测试集调参。报告均值和样本标准差；100% 只有一次，不报告标准差。句向量参考 Lab 1 的 6000 条实验，不与完整训练数据学习曲线混为同一模型。

加强版另做两个对照：在 Lab 1 固定的 6000 条 QNLI 训练池中，让 TF-IDF 与 MiniLM 在完全相同的 600、1800、6000 条训练样本上比较；以及在 6000 条训练数据上比较仅问题、仅候选句与完整文本对。前两种抽样各使用三个种子，完整数据只运行一次。按问题分组对固定模型的测试集进行配对 Bootstrap；区间仅反映测试样本波动，不包含训练抽样或模型选择带来的不确定性。新增分析沿用之前已查看过结果的测试集，应视为探索性结果，而非完全独立的盲测。

## 复现

先按 `../lab1/README.md` 准备依赖、数据和固定划分，然后在仓库根目录运行：

```powershell
python lab2/src/data_efficiency.py
python lab2/src/verify_results.py
python lab2/src/controlled_comparison.py
python lab2/src/uncertainty_analysis.py
python lab2/src/verify_controlled.py
```

如数据和依赖已缓存，可以给 `data_efficiency.py` 添加 `--offline`。配对实验依赖 Lab 1 的 QNLI 句向量缓存，会核验文本、模型版本和长度的哈希；如果缺失，请先完整运行 Lab 1。脚本默认限制数学库线程数为 2，适合 CPU 电脑。`results/` 下保存汇总、每次指标、样本 ID 和预测；仓库只保留代码、汇总指标、图表和配置，默认不发布原始数据及逐条预测。完整数据集与模型由各自的 Hugging Face 页面按许可提供。
