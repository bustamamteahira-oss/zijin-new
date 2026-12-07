# 模型卡（Model Card）：CPU_5BRANCH_MLP_V1

- **模型名称与版本**：`CPU_5BRANCH_MLP_V1`
- **硬件适配**：Intel x86_64 CPU 纯 NumPy 推理与训练，不依赖 NVIDIA CUDA 或 Apple Silicon MPS。
- **网络结构**：1m / 5m / 15m / 30m / 60m 五分支独立编码 + 门控注意力融合层（Gated Timeframe Fusion）+ 3分类输出头（BUY / SELL / WAIT）。
- **概率校准**：在时序验证集（Validation Split）上通过温度缩放（Temperature Scaling）最小化 Brier Score 校准概率；未经校准的原始分数绝不直接展示为胜率。
- **优化目标**：最大化 30 万元独立做T账户扣除全部显性费用、滑点与市场冲击成本后的长期样本外净利润（`NetPnL`）。
