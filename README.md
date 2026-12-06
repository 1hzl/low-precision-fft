# Low Precision FFT for PyTorch · 低精度 FFT

> 低精度 FFT 研究项目：面向 LLM 微调的 FP16 / BF16 / FP8 块浮点 FFT 实现  
> Low-precision FFT for LLM fine-tuning with circulant adapters

**GPU**: NVIDIA RTX 5070 Ti (SM_120, 12 GB VRAM, CUDA 13.3)  
**论文参考**: [arXiv 2505.00582](https://arxiv.org/abs/2505.00582) — Block Circulant Adapter for LLMs

> 📖 **先读这两份**：项目整体总结（背景/路线/数据/完成度/问题）→ [`docs/PROJECT-SUMMARY.md`](docs/PROJECT-SUMMARY.md)；  
> 工作区迁移与重建记录 → [`MIGRATION.md`](MIGRATION.md)。

---

## 支持精度 · Supported Precisions

| 精度 Precision | 后端 Backend                      | 存储/元素 | 输出 dtype  | FFT / IFFT | 典型 SQNR (N=1024)     |
| ------------ | ------------------------------- | ----- | --------- | ---------- | -------------------- |
| FP32         | torch.fft (cuFFT)               | 8 B   | complex64 | ✅ / ✅      | 参考基准                 |
| FP16         | cuFFT Xt（GPU）/ AVX2 kernel（CPU） | 4 B   | complex32 | ✅ / ✅      | 56–61 dB（CPU ~70 dB） |
| BF16         | cuFFT Xt                        | 4 B   | complex64 | ✅ / ✅      | 53.1 dB              |
| BFP FP8      | NumPy 块浮点原型                     | 2 B   | complex64 | ✅ / ✅      | 20–22 dB             |

- **FP16 / BF16**：通过 PyTorch C++ 扩展调用 cuFFT Xt 原生半精度接口，支持自动微分
- **CPU 路径（Phase 5）**：`lowp_fft.fft(x.cpu(), precision="fp16")` 走自研 AVX2 kernel（FP16 存储 + FP32 计算，`src/cpu/cpu_fft.cpp`）；无 AVX2 或未编译扩展时自动退回 `torch.fft` + 量化，标量实现始终可用
- **BFP FP8**：自研块浮点 Radix-2 DIT FFT，每级蝶形共享指数，蝶形运算在 float32/float64 精度完成，输出量化回 FP8 尾数；走纯 NumPy 原型，**无需 GPU** 即可运行（GPU 端 `src/cuda/bfp_fft.cu` 目前是独立基准程序，尚未接入 Python API）
- **输出 dtype**：PyTorch 没有 complex-FP8 类型，因此 FP8/BF16 结果以 `complex64` 承载，**数值精度**才是 FP8/BF16；FP16 保留 `complex32`
- **输入**：支持复数张量、`[..., 2]` 实虚交错张量，以及普通实数张量（自动补零虚部，与 `torch.fft` 一致）

*SQNR 以 FP64 参考 FFT 为基准，在 RTX 5070 Ti 上测得*

---

## 安装 · Installation

```bash
pip install -e .
```

**环境要求**：

| 组件           | 版本 / 说明                                           |
| ------------ | ------------------------------------------------- |
| Python       | ≥ 3.10                                            |
| PyTorch      | ≥ 2.0（CUDA 版本）                                    |
| CUDA Toolkit | 13.3                                              |
| C++ 编译器      | Windows: Visual Studio Build Tools（勾选「C++ 桌面开发」）  |
| GPU          | SM_80+（FP16/BF16 cuFFT Xt 需要。无 GPU 可跑 BFP CPU 原型） |

**编译 BFP CUDA kernel（可选，仅供性能基准测试）**：

```bash
build_bfp.bat   # 需 VS Developer Command Prompt + CUDA 13.3
```

---

## 用法 · Usage

```python
import torch
import lowp_fft

x = torch.randn(4, 256, dtype=torch.complex64, device="cuda")   # 支持任意 batch 维

# FP32（默认）— 走 torch.fft
y_fp32 = lowp_fft.fft(x)

# FP16 — cuFFT Xt 原生半精度（返回 complex32）
y_fp16 = lowp_fft.fft(x, precision="fp16")

# BF16 — cuFFT Xt bfloat16（返回 complex64）
y_bf16 = lowp_fft.fft(x, precision="bf16")

# BFP FP8 — 自研块浮点，NumPy 原型（CPU 执行，无需 GPU；长度须为 2 的幂）
y_fp8 = lowp_fft.fft(x, precision="fp8")

# 逆变换同理
x_hat = lowp_fft.ifft(y_fp16, precision="fp16")

# norm / n / dim 与 torch.fft 一致
y = lowp_fft.fft(x, n=512, dim=-1, norm="ortho", precision="fp8")
```

---

## 独立验证 · Reproducibility

想验证本项目的结果？→ 打开 [`docs/VERIFY.md`](docs/VERIFY.md)，按步骤跑。

- CPU 路径（1 分钟，无 GPU）：BFP 算法 + API 契约测试
- GPU 路径（2 分钟，需 CUDA）：全量 175 个测试（169 passed + 4 skipped + 2 xfailed，见 `verification-logs/`）

---

## 项目结构 · Project Structure

```
low-precision-fft/
├── lowp_fft/                    # Python 包
│   ├── __init__.py              # 公开 API：fft(), ifft()
│   ├── _autograd.py             # FP16/BF16 自动微分
│   ├── bfp_fft.py               # BFP FP8 Python/NumPy 原型
│   └── csrc/
│       └── cufft_fp16.cu        # cuFFT Xt PyTorch C++ 扩展
├── src/cuda/                    # 独立 CUDA kernel
│   ├── bfp_fft.cu               # BFP FP8 Radix-2 DIT FFT + IFFT
│   └── bfp_fft.h                # 公开 C API
├── tests/                       # 测试 & 基准
│   ├── test_bfp_fft.py          # BFP 单元/边界测试
│   ├── test_autograd.py         # FP16/BF16 自动微分测试
│   ├── bench_bfp_throughput.py  # 吞吐量对比
│   └── bench_bfp_memory.py      # 内存带宽基准
├── data/                        # 消融实验数据 (CSV)
├── docs/                        # 设计文档、误差分析、验证指南
├── setup.py                     # 包安装
├── build_bfp.bat                # BFP CUDA kernel 编译
└── TODO.md                      # 任务跟踪
```

---

## 消融实验关键发现 · Ablation Findings

| 实验     | 变量                            | 结论                        |
| ------ | ----------------------------- | ------------------------- |
| 尾数位宽   | E4M2 / E4M3 / E4M4 / E5M3     | 每 bit ~6 dB，**E4M3 为甜点**  |
| 指数共享粒度 | per-stage / group-4 / group-8 | **per-stage 已最优**，更细粒度无收益 |

详见 `data/ablation-mantissa-bits.md` 和 `data/ablation-group-size.md`

---

## 参考文献 · References

- [Block Circulant Adapter for LLMs](https://arxiv.org/abs/2505.00582) (arXiv 2505.00582)
- PyTorch `CuFFTPlanCache.h:308-311` — `kHalf → CUDA_C_16F` 类型映射
