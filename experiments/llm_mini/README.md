# 迷你 LLM 验证（BCA 式频域适配器 + 低精度 FFT）

> 目的：在"小模型 + 真文本"上验证一句话——**把 FFT 换成 FP16/BF16 后，依赖它的适配器还能不能正常收敛。**

这不是复现 BCA（Block Circulant Adapter）论文，而是一个**可复现的代理实验**：模型是字节级小 GPT，适配器是块循环结构，FFT 用本项目的 `lowp_fft`。

---

## 1. 实验设计

| 项 | 设置 |
|---|---|
| 语料 | 本仓库的 `.md` / `.txt` 文本（约 0.6 MB），按 90/10 切分训练/验证 |
| 模型 | 字节级 GPT：4 层、d=128、4 头、上下文 64、约 0.87M 参数 |
| 适配器 | 每层一个**块循环（block-circulant）**模块：`y = x + ifft(fft(x) · θ).real`，θ 为频域可学习参数（每层 128 个复数） |
| 微调 | 基座先预训练；再在带适配器的模型上微调全部参数（让梯度真正穿过 FFT 回传） |
| 变量 | FFT/IFFT 的实现：`torch.fft`（FP32）vs `lowp_fft`（FP16）vs `lowp_fft`（BF16） |
| 指标 | 训练 loss、验证 loss、梯度范数、是否出现 NaN |

三种精度使用**相同的随机种子、相同的 batch 顺序、相同的基座权重**，唯一变量是 FFT 的实现精度。

### 适配器的数学

块循环矩阵 `C` 的第一行是 `c`，则 `C x = ifft(fft(c) ⊙ fft(x))`。这里直接把频域系数 `θ = fft(c)` 作为可学习参数（`θ = a + ib`，a、b 为实数张量）：

```python
X = fft(x)              # 低精度路径：lowp_fft.fft(x, precision=...)
y = ifft(X * θ).real    # 低精度路径：lowp_fft.ifft(...)
out = x + y
```

这就是"频域适配器"的最小形态：参数量远小于全连接（每层 128 个复数），计算靠 FFT。

---

## 2. 怎么运行

```powershell
# 冒烟（约 20 秒）
python experiments/llm_mini/run_mini_llm.py --quick

# 正式（约 5–10 分钟，需要 CUDA）
python experiments/llm_mini/run_mini_llm.py --retrain --pretrain-steps 800 ^
    --finetune-steps 300 --batch 16 --lr 3e-3 --ft-lr 1e-3
```

输出在 `experiments/llm_mini/results/`：

| 文件 | 内容 |
|---|---|
| `results.json` | 三种精度的训练/验证 loss、梯度统计、是否 NaN |
| `loss_curve.png` | loss 对比图 |
| `base.pt` | 预训练基座（约 3.5 MB） |
| `run.log` | 运行日志 |

---

## 3. 结果（2026-12-16，RTX 5070 Ti，3 个随机种子）

预训练 800 步 → 带适配器微调 300 步，每个种子都重新预训练基座。训练 loss 取末 20 步均值：

| 精度 | 训练 loss（均值±标准差） | 验证 loss | 相对 FP32 的差值 | NaN |
|---|---|---|---|---|
| FP32 | 2.0076 ± 0.0093 | 2.2407 ± 0.0142 | — | 无 |
| FP16 | 2.0087 ± 0.0093 | 2.2416 ± 0.0139 | +0.0011（≈0.05%） | 无 |
| BF16 | 2.0087 ± 0.0093 | 2.2417 ± 0.0141 | +0.0011（≈0.05%） | 无 |

三个种子的 loss 曲线（见 `loss_curve_s0.png`）几乎完全重合；FP16/BF16 与 FP32 的差距（~0.001）比种子间波动（0.009）小一个量级。

**结论**：在这套"小 GPT + 块循环频域适配器"的设置下，前向 FFT 换成 FP16/BF16 后训练正常收敛、无 NaN、无发散，loss 差异在 0.05% 量级。

原始数据：`results_s0.json`、`results_s1.json`、`results_s2.json`（每个都含 300 步的 loss 与梯度范数序列）；曲线图：`loss_curve_s0.png`。

---

## 4. 诚实的边界（写报告/答辩时要说明）

1. **这是代理实验**：小 GPT（0.87M 参数）+ 字节级 + 仓库文本，不是真正的 LLM，也不是 BCA 论文的完整复现。
2. **只有前向是低精度**：本项目的 FP16/BF16 FFT 在反向时走 FP32 `torch.fft`（CUDA stream 兼容问题），所以测的是"前向低精度对训练的影响"。
3. **FP8 未参与**：FP8 路径目前没有 autograd，只能做推理；把它接进训练需要先把 BFP 搬到 torch 张量上。
4. **适配器规模小**：每层 128 个复频域参数；如果用更大的适配器，差异可能被放大，但这不影响"是否发散"的结论。

---

## 5. 与 BCA 的关系

BCA 用块循环矩阵表示权重更新、用 1D FFT 加速；本实验保留了"频域可学习参数 + FFT/IFFT"这一核心，去掉了 LoRA 式的低秩分解与大模型规模。它的作用是回答**本项目的核心问题**：低精度 FFT 在训练中的数值行为是否可接受，而不是复现某个 SOTA 指标。
