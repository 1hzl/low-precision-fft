# 论文分析：Block Circulant Adapter for Large Language Models

- **arXiv**: 2505.00582v2
- **作者**: Xinyu Ding, Meiqi Wang, Siyu Liao, Zhongfeng Wang
- **机构**: 中山大学
- **关键词**: Parameter-Efficient Fine-Tuning, Block Circulant Matrix, Fourier Transform, LLM
- **分析日期**: 2026-06-01
- **分析工具**: ChatPaper + DeepSeek API

---

## 一、研究背景

大语言模型（LLMs）参数量巨大，全参数微调的计算和存储成本极高。参数高效微调（PEFT）方法如 LoRA（低秩分解）、VeRA 等虽然减少了可训练参数，但参数量仍较大。FourierFT 通过频域稀疏矩阵减少参数量，但依赖 2D FFT，计算开销（FLOPs）仍然很高。

---

## 二、核心方法

本文提出基于**块循环矩阵（Block Circulant Matrix）**的适配器方法：

1. 利用循环矩阵在傅里叶域可对角化的性质，仅需学习频域中的少量参数（即循环矩阵的第一行向量）
2. 通过 1D FFT 重构权重更新矩阵，替代 FourierFT 的 2D FFT
3. 引入稳定训练启发式方法（stable training heuristic）解决循环结构在 LLM 训练中发散的问题
4. 适配器可合并回原模型（mergeable），不增加推理开销

---

## 三、实验结果

| 对比方法 | 本文优势 |
|---|---|
| vs LoRA | 参数量减少 16 倍 |
| vs VeRA | 参数量减少 14 倍 |
| vs FourierFT | 计算量（FLOPs）减少 32 倍 |

在 GLUE 等自然语言理解与生成任务上，保持接近或更优的 Accuracy/F1 性能。

---

## 四、创新点

1. **结构创新**: 首次将块循环矩阵引入 PEFT 适配器设计，利用 1D FFT 高效实现
2. **理论分析**: 系统性研究了循环结构在 LLM 微调中的发散风险，提出启发式解决方案
3. **实用性强**: 适配器可合并回原模型，推理阶段零额外开销

---

## 五、局限与展望

- 缺乏对更大规模模型（如 LLaMA-65B 等）的实验验证
- 稳定训练启发式方法的通用性有待进一步检验
- 可探索与其他 PEFT 方法（如 LoRA 系列）的组合使用
