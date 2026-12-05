# STATUS — low-precision-fft

> 更新: 2026-12-05 | 工作区: `D:\桌面\fft` | 负责人: 韩志麟

## 当前阶段

Phase 5（CPU SIMD）x86 部分完成；Phase 6/7（LLM 验证、社区 PR）未启动。

| 维度 | 状态 |
|---|---|
| GPU FP16 / BF16（cuFFT Xt） | ✅ 完成，含 autograd 与降级 |
| BFP FP8（NumPy 原型） | ✅ 可用，输出复杂 64；CUDA kernel 仍是独立基准程序 |
| **CPU FP16（AVX2）** | ✅ v1 完成并接入 `precision="fp16"`，标量回退可用 |
| CPU ARM NEON / RISC-V RVV | ⬜ 未开始 |
| LLM 微调端到端验证 | ⬜ 未开始 |
| PyTorch 社区 issue | 📝 草稿就绪，待发布（`docs/pytorch-issue-post.txt`） |

## 关键指标（2026-12-05 实测）

| 指标 | 值 |
|---|---|
| 测试 | 175 例：169 passed / 4 skipped / 2 xfailed / 0 failed |
| GPU 精度 | FP16 60.1 dB、BF16 52.6 dB、BFP FP8 21.0 dB（N=1024，FP64 参考） |
| CPU FP16 精度 | **70.6 dB**（FP32 累加，高于 cuFFT FP16 的 56–61 dB） |
| CPU 单线程性能 | vs MKL `torch.fft`：N=1024 **1.05×**、N=4096 1.6×、batch=8 约 2× |
| 仓库 | 8 个新增文档/模块，28 文件 +2508/−115（本次会话） |

## 最近一次会话完成

1. 迁移到 `D:\桌面\fft`（保留 310 次提交历史），合并桌面资料
2. API 契约修复（实数输入、fp8 dtype/batch/n/dim）+ LICENSE + CPU CI
3. CPU SIMD 资料调研（FFTW/PFFFT/muFFT/tcFFT/ACLE/RVV）+ 工具链探针
4. PyTorch 上游调研（#180766 / #201221 / #196375 / #192349）+ 修复 CPU fp16 崩溃
5. Phase 5 v1：AVX2 内核 + API 接入 + 24 个新测试；旋转因子优化后单 FFT 11.8 µs
6. issue 草稿与纯文本可粘贴版

详见 [`docs/PROJECT-SUMMARY.md`](docs/PROJECT-SUMMARY.md)、[`MIGRATION.md`](MIGRATION.md)、[`ISSUES.md`](ISSUES.md)。

## 下一步（建议顺序）

1. 发布 PyTorch issue（材料已齐），拿 maintainer 对"dtype 放行 vs 存储层实现"的表态
2. CPU 性能：持久线程池（ISSUES N8）+ Stockham 免重排，追平 MKL 的 batch 并行
3. Phase 6：BFP kernel 融合 + LLM 微调端到端验证（任务书三-1）
4. Phase 7：ARM NEON（需云实例）/ 首个 PR
