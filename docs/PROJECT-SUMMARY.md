# 低精度 FFT 项目总结

> 整理日期：2026-11-25 · 依据：仓库代码（311 个提交，含迁移提交）、《中期检查报告》、《任务书》20261124、`data/` 实验数据，以及迁移到本目录后的实测复现
>
> 配套文档：[迁移记录](../MIGRATION.md) · [独立验证报告](VERIFICATION-REPORT.md) · [验证指南](VERIFY.md) · [设计文档](../DESIGN.md)

---

## 0. 一句话概括

**把 NVIDIA cuFFT 原生支持的 FP16/BF16 半精度 FFT 暴露给 PyTorch（含自动微分），再用自研的块浮点（Block Floating-Point, BFP）算法把 FFT 压到 FP8，最终目的是验证"低精度 FFT 能否支撑 LLM 微调里的频域适配器"。**

精度上已经跑通：FP16 ≈ 60 dB、BF16 ≈ 53 dB、BFP FP8 ≈ 21 dB SQNR；工程上 GPU 侧完整、CPU 侧与场景验证仍空白。

---

## 1. 项目背景

| 项 | 内容 |
|---|---|
| 项目编号 | 20261124 |
| 名称 | 低精度 FFT 实现（Low Precision FFT for PyTorch） |
| 类型 | 中山大学大学生创新训练项目，一年期（2025-12 ~ 2026-12） |
| 负责人 / 成员 / 导师 | 韩志麟 / 詹世显、刘子渊 / 廖思宇 副教授 |
| 经费 | ¥6,000，中期已支出 ¥150（DeepSeek API ¥100 + AutoDL 4 机验证 ¥50） |
| 开发机 | RTX 5070 Ti Laptop（SM_120, 12 GB）、CUDA 13.3、PyTorch 2.11 |
| 开源地址 | <https://github.com/1hzl/low-precision-fft> |

### 1.1 问题从哪来

1. **应用动机**：论文 *Block Circulant Adapter for LLMs*（arXiv 2505.00582，中山大学）用"块循环矩阵 + 1D FFT"做参数高效微调，参数量比 LoRA 少 16×、比 FourierFT 少 32× FLOPs。FFT 是这条路线里最核心、也最频繁的算子——如果它能用半精度甚至 FP8 执行，显存带宽和算力还能再压一截。
2. **框架空白**：`torch.fft` 只支持 FP32/FP64，低精度输入会被**提升**回 FP32；PyTorch PR #180766 虽然尝试支持 f16/bf16 输入，但内部仍提升到 FP32 计算。
3. **库的能力没被用上**：cuFFT 13.3 其实**原生支持** FP16 与 BF16（`cufftXtExec` + `CUDA_C_16F` / `CUDA_C_16BF`），只是 PyTorch 没有把这个能力暴露出来——`CuFFTPlanCache.h:308-311` 里 `kHalf → CUDA_C_16F` 的映射早就存在。
4. **FP8 完全空白**：cuFFT 不支持 FP8，公开文献里也没有可用的 FP8 FFT 实现，属于项目自选的研究点。

---

## 2. 技术路线

```
lowp_fft.fft(x, precision=...)
│
├── None / "fp32" ──→ torch.fft                    基线，complex64
├── "fp16" ──→ lowp_fft/csrc/cufft_fp16.cu
│              └─ cufftXtMakePlanMany + cufftXtExec(CUDA_C_16F)
│                 → complex32 (ComplexHalf)，零拷贝
├── "bf16" ──→ 同一扩展
│              └─ CUDA_C_16BF，输入输出为 [..., N, 2] 的 bf16 实虚交错
└── "fp8"  ──→ lowp_fft/bfp_fft.py（纯 NumPy 块浮点原型，CPU 执行）
               └─ src/cuda/bfp_fft.cu 是独立的 FP8 CUDA kernel，
                  当前只作为基准 exe，**没有**接进 Python API
```

设计原则（见 `DESIGN.md`）：`precision` 是关键字参数，默认 `None` 保持向后兼容；返回 dtype 跟随精度；不支持的组合**自动降级并 warning**，而不是报错。

---

## 3. 关键实现

### 3.1 FP16 / BF16：cuFFT Xt 封装（185 行 CUDA C++）

- **Plan 缓存** `PlanCache<DType>`：模板化的 `unordered_map<string, CachedPlan>` + `std::mutex` 双检锁，key = `n_batch_direction`，上限 64 条，超限全清（避免显存泄漏）。FP16 与 BF16 共用同一套模板，消除了早期两套 90% 重复代码。
- **零拷贝**：`c10::complex<at::Half>` 与 cuFFT 的 half 交错布局在内存上位兼容，直接 `cufftXtExec(plan, input.data_ptr(), output.data_ptr(), dir)`。
- **归一化放在 Python 侧**：kernel 只做未归一化变换，`norm="backward"/"ortho"/"forward"` 由 `_fp16_fft_impl` 用 `1/N`、`1/√N` 换算，因此一种 plan 可服务三种 norm。
- **自动微分** `_autograd.py`：`FFTFP16 / IFFTFP16 / FFTBF16 / IFFTBF16` 四个 `torch.autograd.Function`。反向公式用共轭对称性 `backward(FFT)(g) = conj(FFT(conj(g)))`，但**反向前向全部走 FP32 `torch.fft`**——扩展在 autograd backward 的 CUDA stream 上会报 `CUFFT_EXEC_FAILED(6)`，属于已知未修问题。
- **降级策略**：`n≠None`、`dim≠-1`、非 CUDA、BF16 遇到 pre-Ampere（`sm < 80`，如 V100）→ `warnings.warn` 说明原因后回落到 `torch.fft`。V100 的 BF16 降级是 2026-06-10 专门为跨平台验证补的。

### 3.2 BFP FP8：块浮点自研算法

核心思想：**每个 FFT stage 是一个 Block，块内共享一个整数指数**，蝶形运算本身用 float32/float64 全精度做，只在每个 stage 的输入/输出边界量化一次。

量化次数从"每次乘加一次"降到"每个值每级一次"（`N·log₂N` → `log₂N`），这就是它相对 naive FP8 的全部收益来源。

- `FPFormat(e_bits, m_bits)`：可配置位宽的查表量化器，构造时枚举 `2^(1+e+m)` 个码字，用中点边界 `searchsorted` 做最近邻量化，NaN 码字映射到 0。
- 流程：bit-reversal → 初始量化 → `log₂N` 级 radix-2 DIT 蝶形（全程 float64）→ 每级末尾求共享指数、量化回 FP8 尾数 → 最后反量化输出（IFFT 再除以 N）。
- `group_size` 参数支持更细的指数共享粒度（`None` = 每级一个；4/8 = 每 4/8 个元素一个），用于消融实验。
- CUDA 版（`src/cuda/bfp_fft.cu`，753 行）：`bfp_fft_dit_stage`（反量化 + 蝶形 + `atomicMax` 求块内最大值）、`bfp_requantize`、`bfp_dequant_output`、`bfp_scale_output`，带 `--bench` 模式，编译成独立 `bfp_fft.exe` 供基准与 `tests/test_bfp_cuda.py` 调用。

---

## 4. 实验结果

### 4.1 精度层级（FP64 参考，100 trials，RTX 5070 Ti）

| 精度 | SQNR (dB) | 有效位 | N 增大时的衰减 |
|---|---|---|---|
| FP32 cuFFT | 135 – 138 | ~23 bit | 无 |
| FP16 cuFFT | 56.5 – 61.6 | ~10 bit | 有，N≥4096 加速下降 |
| BF16 cuFFT | 53.0 – 54.5 | ~7 bit | 无（8 位指数保护） |
| **BFP FP8 E4M3** | **20.4 – 23.4** | ~3 bit | 每倍 N 约 0.5 dB |
| naive FP8（逐算子量化） | ~0 | <1 bit | N≥256 直接崩溃 |

> 数据源：`data/sqn-all-summary.md`、`docs/sprint-3.4-final-report.md`、`data/naive-vs-bfp.csv`。
> ⚠️ 2026-12-06 复测修正：BFP 相对 naive FP8 的增益**约 6 dB**（N=1024：14.1 → 20.1 dB），不是早期报告的 20 dB——后者把旋转因子的递推也逐次量化了，属于极端基线。BFP 自身的 20–22 dB 不变。详见 `ISSUES.md` M18。

### 4.2 迁移后实测复现（2026-11-25，N=1024，batch=8，FP64 参考）

| 模式 | 输出 dtype | SQNR (dB) |
|---|---|---|
| fp32 | complex64 | 134.92 |
| fp16 | complex32 | 60.13 |
| bf16 | complex64 | 52.63 |
| fp8 | complex64 | 20.98 |

与文档记录一致（FP16 60 dB / BF16 53 dB / BFP 21 dB）。复现脚本：[`scripts/migration_smoke.py`](../scripts/migration_smoke.py)。

### 4.3 性能现状（要如实看待）

| 路径 | 相对 FP32 | 说明 |
|---|---|---|
| raw cuFFT FP16 vs FP32 | 平均 1.03×，最好 1.31×（N=512），最差 0.68× | `data/benchmark-report.md`；**FP16 并非普遍更快** |
| BFP CUDA kernel v0 vs cuFFT FP16 | 0.01 – 0.15×（慢 7–100×） | 研究级 kernel，无共享内存/warp 优化，且 batch 无加速 |
| BFP Python 原型 | ~0.1–0.25 s / 1024 点（batch 按行串行，batch=8 约 2 s） | 纯 Python 逐元素循环，比 cuFFT 慢 4–5 个数量级，**仅供算法验证** |
| Python API 层（本次实测，batch=8, N=1024） | fp32 11–14 µs；fp16 29–263 µs；bf16 59–447 µs（波动大，随 GPU 频率状态变化） | dtype 转换 + wrapper 开销吃掉全部收益，小尺寸上低精度反而更慢 |
| **CPU AVX2 kernel（Phase 5）** | 单线程 vs MKL 的 `torch.fft`：N=1024 **1.05×**、N=4096 1.6×、N=256 1.5×；batch=8 为 1.2–2.1×（MKL 用满 24 线程） | 自研首版，无多线程/Stockham；精度反而更高（70.6 dB vs cuFFT FP16 的 60 dB） |

⚠️ README / PLAN 里的"FP16 1.4–2.8× 加速"来自 **raw cuFFT 基准**，不是 Python API 的端到端表现，引用时需注明。

### 4.4 消融实验

| 实验 | 结论 |
|---|---|
| 尾数位宽 E4M2 / E4M3 / E4M4 / E5M3 | 15.2 / 21.2 / 27.2 / 21.2 dB → **每 bit ≈ 6 dB，E4M3 是甜点** |
| 指数共享粒度 per-stage / group-4 / group-8 | **per-stage 已最优**，更细粒度无收益（额外开销换不到精度） |

数据：`data/ablation-mantissa-bits.md`、`data/ablation-group-size.md`。

### 4.5 跨平台可复现性

7 台独立机器、8 位验证者、4 代 NVIDIA 架构（Volta / Ampere / Ada / Blackwell）、Windows + Linux、CUDA 12.8–13.3：

- 非 Volta 6 台机器 **94/114 核心测试零差异通过**；
- E4M3 SQNR 跨 7 机极差 **0.02 dB**（21.15–21.17 dB），远小于统计误差 ±0.15 dB → 精度完全由软件定义，**与 GPU 架构无关**；
- 唯一例外是 V100（Volta，无 BF16 硬件），54 项通过、41 项 BF16 测试失败，API 已实现自动降级。

详见 [`docs/VERIFICATION-REPORT.md`](VERIFICATION-REPORT.md) 与 `verification-logs/`。

---

## 5. 仓库盘点

| 目录 / 文件 | 作用 | 规模 |
|---|---|---|
| `lowp_fft/` | Python 包：`__init__.py` API、`_autograd.py`、`bfp_fft.py` 原型、`csrc/cufft_fp16.cu` 扩展 | 4 文件，~950 行 |
| `src/cuda/` | 独立 CUDA 程序：BFP kernel、FP32/FP16 基准、FP8 硬件验证、hello world | 7 文件，~2 240 行 |
| `tests/` | 6 个测试文件（134 个测试函数 → 175 个用例）+ 10 个 benchmark/仿真脚本 | ~6 000 行 Python（含脚本） |
| `data/` | 47 份 CSV 原始数据 + 分析报告（SQNR、吞吐、消融） | ~5 800 行 |
| `docs/` | 验证报告、验证指南、误差模型、策略对比、中期检查报告、sprint 报告、实施计划 | 10 份 |
| `paper-notes/` | 4 篇论文笔记 + 3 份 PDF（BCA 2505.00582、BFP 2605.28451、2209.05433、2104.11471） | ~600 行 |
| `论文分析/` | BCA 论文的 5 轮 ChatPaper 分析（md + docx）——**迁移时从桌面资料并入** | 3 文件 |
| `资料/`、`会议/` | 任务书、立项申报书、经费记录、第一次组会 PPT、参考文献 PDF | — |
| 根目录 | README / DESIGN / PLAN / TODO / ISSUES / REVIEW / PROJECT-RULES / LAPTOP-CHANGES（1 120 行开发日志） | — |

统计口径：26 个 `.py`、7 个 CUDA/C++ 文件、67 个 `.md`、47 个 `.csv`；Git 历史 310 个提交（截至迁移前）。

---

## 6. 对照任务书的完成度

| 任务书条目 | 状态 | 说明 |
|---|---|---|
| 一-1 资料调研与方向确认 | ✅ | cuFFT Xt、PyTorch 扩展机制、BFP 论文调研齐全 |
| 一-2 PyTorch 社区规范研究 | 🟡 ~50% | 2026-11-25 调研上游 half FFT 现状与贡献路径（[`docs/pytorch-community-notes.md`](pytorch-community-notes.md)）；PR 流程未实操 |
| 一-3 多架构测试环境（x86/ARM/RISC-V） | 🟡 ~30% | GPU 侧 7 机就绪；CPU 多架构环境未搭建 |
| 二-1 低精度 FFT 算法建模 | ✅ | 误差模型 + 策略对比 + BFP 模型 |
| 二-2 GPU CUDA 内核开发 | ✅ | cuFFT 封装 + BFP kernel |
| 二-3 **CPU 端 SIMD 多架构适配** | 🟢 ~55% | x86 AVX2 内核已完成并接入 API（`src/cpu/cpu_fft.cpp` + `lowp_fft/cpu.py`），FP16 存储/FP32 计算，SQNR 70.6 dB，单线程 1.05–1.6× MKL；ARM NEON / RVV 未开始 |
| 二-4 PyTorch 接口封装 | ✅ | 统一 API + autograd + 175 项测试 |
| 三-1 性能与精度基准（含 LLM 场景） | 🟡 ~50% | 微基准齐全，LLM 端到端未做 |
| 三-2 代码质量与文档 | 🟡 ~92% | 两轮审查、文档齐全；缺 Usage Guide，CI 已补 CPU 版 |
| 三-3 社区首次 PR | ❌ | 未启动 |
| 四 迭代与结题 | ❌ | 未启动 |

**总体：约 40–45%**（算法与 GPU 工程基本完成，多架构与社区贡献空白）。

---

## 7. 复核发现：文档与代码不一致的地方

以下为本次逐文件复核后与既有文档冲突之处，**以代码/实测为准**。「状态」列是 2026-11-25 的处理结果：

| # | 文档说法 | 实际情况 | 状态 |
|---|---|---|---|
| 1 | 中期报告 §2.3：57 文件、约 13 300 行 | 26 py + 7 CUDA + 67 md + 47 csv，口径不同，行数需重算 | ⬜ 报告为已交付文档，不改 |
| 2 | 中期报告 §2.1 二-2：`src/cuda/lowp_fft_cufft.cpp`（约 800 行） | 实际是 `lowp_fft/csrc/cufft_fp16.cu`（185 行） | ⬜ 同上 |
| 3 | 中期报告 §1.3："CUDA kernel（846 行）" | 实际 `bfp_fft.cu` 为 753 行 | ⬜ 同上 |
| 4 | README / 中期报告："MIT 许可证" | 仓库**没有** `LICENSE` 文件 | ✅ 已补 MIT `LICENSE` |
| 5 | 中期报告 §1.4 / §5："CI 配置（GitHub Actions）" | 仓库**没有** `.github/workflows` | ✅ 已补 CPU CI（2 个 Python 版本矩阵） |
| 6 | README / DESIGN：fp8 返回 `float8_e4m3fn` | 实际返回 `torch.complex128` | ✅ 改为 `complex64`，文档同步 |
| 7 | README 示例：`x = torch.randn(256, complex64)` | fp8 路径只支持 1-D，batch 输入抛 `ValueError` | ✅ 支持任意 batch 形状 |
| 8 | `fft()` docstring："Input tensor (real or complex)" | 纯实数 `[..., N]` 输入会报错 | ✅ 实数输入补零虚部，与 `torch.fft` 对齐 |
| 9 | README / PLAN："FP16 1.4–2.8× 加速" | 那是 raw cuFFT 基准；Python API 端到端没有加速（见 §4.3） | 🟡 摘要已注明，`PLAN.md` 未改 |
| 10 | `ISSUES.md`：M7/M8/M9/M10/M11/M12 标"未解决" | 代码里**均已修复**，只是台账没更新 | ✅ 台账已校正（v3） |
| 11 | `precision="fp16"` 在 CPU 上应可用 | 实测直接抛 `MKL FFT doesn't support tensors of type: Half`（回退把 complex32 喂给 torch.fft） | ✅ 改为 complex64 计算 + complex32 量化，补 5 例 |

`ISSUES.md` 已升级为 v3：状态校正 + 新增 A1–A7（本次修复）与 M15/M16（新发现）。

---

## 8. 真实存在的问题（按优先级）

### P0 — 决定项目成败

1. **CPU SIMD 多架构适配仍待实现**。2026-11-25 已完成资料调研与工具链探针（[`docs/cpu-simd-fft-survey.md`](cpu-simd-fft-survey.md)），路线定为"FP16 存储 + FP32 计算"（本机无 AVX-512-FP16，x86 消费级没有原生 FP16 算术）；AVX2 蝶形 kernel 本身尚未编写，工作量仍然最大。
2. **BFP 只有 Python 原型接入了 API**。`precision="fp8"` 走的是 CPU 上的 NumPy 循环（0.1–0.25 s/次），CUDA kernel 是独立 exe。所谓"FP8 加速"目前无法在真实负载中体现，需要：融合 dequant→butterfly→requant 为单 kernel、支持 batch、接入 Python API。

### P1 — 决定应用价值

3. **LLM 微调场景验证缺失**。21 dB SQNR 的 FFT 放进 BCA 适配器训练，梯度会不会发散、loss 会不会劣化，完全没有实验数据。没有这一步，中期报告里"具备工程实用价值"的判断缺少支撑。
4. **半精度路径的端到端性能不达标**。P16/BF16 的 Python 包装层开销（dtype 转换、`view_as_real`、`torch.is_grad_enabled` 分支）在小尺寸上把 cuFFT 的收益全部吃掉。真正的收益只在大 batch、大 N 的 raw 基准里存在。
5. **autograd 反向前向仍是 FP32**。CUDA stream 兼容问题未解决，导致训练态显存与算力收益进一步缩水。

### P2 — 工程质量

6. ~~**API 行为与文档不符**（第 7 节 6–8 条）：fp8 的 dtype/维度限制、实数输入不支持~~ → **2026-11-25 已修**：fp8 返回 complex64、支持 batch/`n`/`dim`、实数输入与 `torch.fft` 对齐、非 2 的幂提前报错；新增 `tests/test_api_contract.py`（31 例）。仍缺 `rfft/irfft`。
7. **BFP 的幅度/能量偏差（新发现）**：宽带随机信号下，BFP 输出的总能量比理想 FFT 高 6–7%（N=64 实测 1.077，N=256 1.076），而纯音、脉冲信号的幅度精确（ratio = 1.0000）。SQNR 仍为 21 dB，说明这是与信号相关的系统性偏差而非白噪声，来源未定位——共享指数取整方式可疑。对幅度/能量敏感的下游用法需先排查。
8. **仓库卫生（部分已修）**：✅ 已补 `LICENSE`、✅ 已补 CPU CI、✅ `ISSUES.md` 升到 v3；⬜ 2 个 `data/*.md` 仍为 GBK、`verification-logs/README.md` 二次编码乱码、`Makefile` 仍硬编码 `CUDA v13.3`。
9. **测试结构**：105 个测试函数撑起 145 个用例，本次补齐了 API 契约（实数输入 / batch / `n` / `dim` / norm 缩放），但非连续内存、多线程 PlanCache 竞态（2 个 xfail）、`rfft` 仍未覆盖。

---

## 9. 建议的下一步（对齐任务书）

| 阶段 | 内容 | 验收 |
|---|---|---|
| Phase 5（P0） | x86 AVX2 FFT（FP16 存储 / FP32 计算）→ ARM NEON → 可选 RVV；统一 `cpu_fft_fp16` C 接口，编译期宏做指令集分派（设计决定 D1–D7 见 [CPU SIMD 调研](cpu-simd-fft-survey.md)） | `lowp_fft.fft(x.cpu(), precision="fp16")` 可用，SQNR ≥ 55 dB |
| Phase 6（P1） | ① BFP kernel 融合 + batch 化并接入 API；② 基于 BCA 的 LLM 微调端到端验证（N=512/1024/2048/4096） | kernel ≥ 0.3× FP16；loss 曲线与 FP32 偏差在阈值内 |
| Phase 7（P2） | 研读 Contribution Guide、补 Usage Guide / CI、整理首个 PR | PR 提交并有社区反馈 |
| Phase 8 | 结题报告、论文投稿、答辩材料 | 结题验收 |

**投入产出判断**：FP16/BF16 这条线（cuFFT 封装）已经做到"能用且可信"，剩下的价值主要在**跨平台**与**场景验证**；FP8/BFP 这条线学术新意足，但距离"能加速"还有 kernel 融合这一大关，建议按"研究性探索 + 场景证明"定位，而不是按"性能优化"定位。

---

## 10. 关键文件导航

| 想看什么 | 去哪 |
|---|---|
| 项目定位与 API | [`README.md`](../README.md) |
| 技术设计与决策记录 | [`DESIGN.md`](../DESIGN.md) |
| 分阶段计划与缺口 | [`PLAN.md`](../PLAN.md) |
| 问题台账（部分过期） | [`ISSUES.md`](../ISSUES.md) |
| 开发流水账（最详细） | [`LAPTOP-CHANGES.md`](../LAPTOP-CHANGES.md) |
| 独立验证（7 机） | [`docs/VERIFICATION-REPORT.md`](VERIFICATION-REPORT.md) |
| 第三方复现步骤 | [`docs/VERIFY.md`](VERIFY.md) |
| FP8 误差模型 / 方案对比 | [`docs/fp8-fft-error-model.md`](fp8-fft-error-model.md)、[`docs/fp8-strategy-comparison.md`](fp8-strategy-comparison.md) |
| 全部 SQNR 数据 | [`data/sqn-all-summary.md`](../data/sqn-all-summary.md) |
| 论文笔记 | [`paper-notes/`](../paper-notes) |
| 迁移与本机环境 | [`MIGRATION.md`](../MIGRATION.md) |

---

*本文档由代码与实验数据复核整理，凡与旧文档冲突处均已标注；后续修改请以代码与实际测试结果为准。*
