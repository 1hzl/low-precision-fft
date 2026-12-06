低精度FFT实现项目-问题汇总文档

项目基础信息

项目编号：20261124
项目名称：低精度FFT实现
项目负责人：韩志麟
团队成员：韩志麟、詹世显、刘子渊
指导教师：廖思宇
文档创建时间：2026年3月
最后更新：2026-06-05（第二轮逐文件审查 + 需求对齐审查）

---

## 一、审查概述

| 轮次 | 时间 | 范围 | 发现问题 |
|------|------|------|----------|
| 第一轮 | 06-05 13:34 | 自动化扫描（代码量/质量/lint） | 4 |
| 第二轮 | 06-05 14:15 | 逐文件深度审查（14个文件） | 8 |
| 需求对齐 | 06-05 14:30 | 任务书逐条核对 | 6 大缺口 |

---

## 二、问题记录总表

### 🔴 严重（MAJOR）

| 序号 | 分类 | 问题描述 | 状态 | 解决思路 |
|------|------|----------|------|----------|
| M1 | 文档类 | README 精度表 SQNR 值虚高 2-5 倍（FP16标~100dB实际~60dB, BFP标~40dB实际~22dB） | ✅ 已解决 | 用 sprint-3.4-final-report.md 实测数据替换，加数据来源标注 (commit a8154cd) |
| M2 | 技术概念类 | CPU SIMD 多架构适配未启动（`src/cpu/` 空目录）— 任务书核心要求 | 🟢 v1 完成 | 2026-11-25：AVX2 kernel 已实现并接入 API（`src/cpu/cpu_fft.cpp` + `lowp_fft/cpu.py`），SQNR 70.6 dB；ARM NEON / RVV 待做 |
| M3 | 社区规范类 | PyTorch 社区贡献（Initial PR + Discuss 讨论）未启动 | 🟡 调研完成 | 已摸清上游现状与贡献路径（`docs/pytorch-community-notes.md`）：CPU 侧 half FFT 是真空；建议 Phase 5 出数据后先开 issue/Discuss，再决定 PR 形态 |
| M4 | 项目推进类 | LLM 微调场景应用验证未开展（任务书三-1 要求） | 未解决 | 需选型 LLM 微调中 FFT 使用路径，构建测试集 |
| M5 | 社区规范类 | PyTorch 社区规范研究未开展（Contribution Guide / CI/CD / PR 流程） | 未解决 | PR 提交前需完成 |
| M6 | 环境搭建类 | 多架构 CPU 测试环境未搭建（x86_64/ARM64/RISC-V 交叉编译） | 未解决 | 需确认资源，可能需租用 ARM 云实例 |

### 🟡 一般（MINOR）

| 序号 | 分类 | 问题描述 | 状态 | 解决思路 |
|------|------|----------|------|----------|
| M7 | 技术概念类 | `__init__.py` fft() docstring 遗漏 fp8 支持（只写了 fp16/bf16） | ✅ 已解决 | 2026-11-25 复检：docstring 已含 fp8 |
| M8 | 技术概念类 | `_bf16_fft_impl` 使用 `except Exception` 裸捕获 | ✅ 已解决 | 已收窄为 `(TypeError, RuntimeError, ValueError)` |
| M9 | 技术概念类 | `bfp_fft.py` FP8_MIN_SUBNORMAL 定义但未使用（死代码） | ✅ 已解决 | 已删除 |
| M10 | 技术概念类 | `cufft_fp16.cu` BF16 plan cache 与 FP16 90% 代码重复 | ✅ 已解决 | 已改为 `template<cudaDataType> PlanCache` |
| M11 | 技术概念类 | `bfp_fft.cu` bfp_fft_forward/inverse 高度重复（~230行镜像） | ✅ 已解决 | 已提取 `bfp_fft_run()` |
| M12 | 工具使用类 | `setup.py` + `build_ext.py` CUDA_HOME 硬编码 Windows 路径 | ✅ 部分解决 | 两个 Python 构建脚本已改为自动探测；`Makefile` 仍硬编码 v13.3 |
| M13 | 环境搭建类 | 无法在 N2920 运行测试（无 GPU/PyTorch） | 🟡 部分解决 | 新增 GitHub Actions CPU CI（`tests/test_bfp_fft.py` + `tests/test_api_contract.py`） |
| M14 | 项目推进类 | ISSUES.md 长期空白模板，未追踪实际问题 | ✅ 已解决 | 本次更新完成 |

### ⚪ 建议（NIT）

| 序号 | 分类 | 问题描述 | 状态 |
|------|------|----------|------|
| N1 | 工具使用类 | benchmark 脚本使用 print 而非 pytest 框架输出 | 未解决 |
| N2 | 其他问题 | `bfp_fft.py` 蝴蝶运算中隐式类型提升（功能正确但缺注释） | 未解决 |
| N3 | 文档类 | DESIGN.md §2.3 "CPU SIMD" 节为空占位符 | 未解决 |
| N4 | 技术概念类 | _fp16_fft_impl 和 _bf16_fft_impl 中 norm 处理逻辑重复 | 未解决 |

---

## 三、需求对齐进度（任务书对照）

| 任务书阶段 | 任务数 | 已完成 | 进行中 | 未启动 | 完成度 |
|-----------|--------|--------|--------|--------|--------|
| 一、立项与开题 | 3 | 1 | 0 | 2 | 33% |
| 二、模型研发 | 4 | 3 | 0 | 1 | 75% |
| 三、测试与社区 | 3 | 0 | 1 | 2 | 17% |
| 四、迭代与结题 | 3 | 0 | 0 | 3 | 0% |
| **总计** | **13** | **4** | **1** | **8** | **~40%** |

---

## 四、2026-11-25 复检更新

第三轮复检（逐文件核对 + 迁移后实测）结论：

### 已修复

| 序号 | 问题 | 处理 |
|---|---|---|
| A1 | `fp8` 返回 `complex128`，与 README「返回 float8」不符 | 统一返回 `complex64`（PyTorch 无 complex-FP8；与 BF16 路径一致），文档同步 |
| A2 | `fp8` 不支持 batch，二维输入直接抛 `ValueError: Input length … != N` | 改为按行循环，支持任意 batch 形状 |
| A3 | `fp8` 忽略 `n` / `dim` | 支持 `n` 补零/截断、`dim` movedim 变换 |
| A4 | 实数输入 `[..., N]` 直接报错，与 docstring「real or complex」不符 | 实数输入补零虚部提升为 complex64，与 `torch.fft` 对齐 |
| A5 | 非 2 的幂长度报错信息晦涩（来自 BFPFFT 内部） | 提前校验并给出明确提示，推荐改用 fp16/bf16 |
| A6 | 无 LICENSE / 无 CI | 补 MIT `LICENSE`；补 `.github/workflows/ci.yml`（CPU 测试矩阵） |
| A7 | M7–M12 台账未更新 | 见 §二 状态列，6 项中有 5 项代码里早已修复 |
| A8 | **CPU 上 `precision="fp16"` 直接崩溃**：回退路径把 `complex32` 喂给 `torch.fft`，报 `MKL FFT doesn't support tensors of type: Half` | 回退改为"complex64 计算 → 结果量化回 complex32"，并补 5 个 CPU fp16 用例（2026-11-25 社区调研时发现） |

新增 `tests/test_api_contract.py`（36 个用例）与 `tests/test_cpu_fft.py`（24 个用例）覆盖上述契约，测试总数 114 → 175。

### 新发现（未解决）

| 序号 | 分类 | 问题 | 建议 |
|---|---|---|---|
| M15 | 技术概念类 | BFP 原型在宽带随机信号上输出能量比理想 FFT 高约 6–7%（纯音/脉冲信号幅度精确，ratio = 1.0000），来源未定位 | 逐 stage 对比量化前后能量，确认是否为共享指数取整偏差；对幅度敏感的下游用法需先验证 |
| M16 | 技术概念类 | `precision="fp8"` 的 CUDA kernel 仍未接入 API，API 侧走 NumPy 原型（~0.1 s/1024 点） | 融合 dequant→butterfly→requant 单 kernel + batch 化，再接进 `_fp8_fft_impl` |
| M17 | 技术概念类 | `precision="fp8"` 走 NumPy 往返，计算图断开 → 无梯度，只能推理 | 把 BFP 移到 torch 张量上，或给 CUDA kernel 写 autograd |
| M18 | 文档类 | "naive FP8 ≈ 0 dB、BFP 提升 20 dB"的口径过强 | 复测（2026-12-06）：仓库 `tests/sim_fp8_fft_error.py` 的 naive 基线把**旋转因子的递推也逐次量化**，这在合理实现里不会发生。旋转因子保持 FP32 时，naive 在 N=1024 为 14.1 dB，BFP 20.1 dB → **真实增益约 6 dB**，不是 20 dB。BFP 的绝对精度（20–22 dB）不变。已改 `BEGINNER-GUIDE` §3 与 `PROJECT-SUMMARY` §4.1，数据见 `data/naive-vs-bfp.csv` |
| N5 | 文档类 | 缺少 `rfft` / `irfft`（DESIGN 曾列出） | 低精度 rfft 需 cuFFT R2C 计划，工作量独立，暂不列入短期 |
| N6 | 工具使用类 | `data/sqn-fp16-stats.md`、`data/sqn-bf16-stats.md` 为 GBK 编码，`verification-logs/README.md` 二次编码乱码 | 统一转 UTF-8 |
| N7 | 工具使用类 | CPU 扩展的 AVX2 是**构建期**决定（构建机有才编），不是运行期多版本分派；在无 AVX2 机器上构建的包永远只有标量路径 | 后续用 GCC `target` 属性 / MSVC 双 TU 做运行期分派（P3） |
| N8 | 技术概念类 | batch 并行目前每次调用都新建 `std::thread`，开销 ~15 µs/线程，batch=8 时比单线程慢 10×；已默认关闭，靠 `LOWP_FFT_THREADS` 开启 | 需要持久线程池（P2） |

---

*文件版本: v3.1 | 上次更新: 2026-11-25（第三轮复检：API 契约修复 + 社区调研 + CPU fp16 崩溃修复）*
