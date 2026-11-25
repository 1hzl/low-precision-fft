# PyTorch 社区调研笔记（低精度 FFT 上游现状）

> 调研日期：2026-11-25 · 目的：搞清 `torch.fft` 现在对 half/bfloat16 支持到什么程度、社区在做什么、我们还能补什么、以及"提 PR"这条路真实门槛有多高。
> 方法：GitHub PR 元数据（`api.github.com`）+ 本机 `torch 2.11.0+cu128` 实测。

---

## 0. 结论先行

1. **CUDA 上 FP16 FFT 已经原生可用**：`torch.fft.fft(fp16_tensor.cuda())` → 返回 `complex32`，走 cuFFT `CUDA_C_16F`。这条路径正是本项目 `precision="fp16"` 封装的东西。
2. **CPU 上 half 全部被拒**：`float16` / `bfloat16` / `complex32` 在 CPU 上分别报 `Unsupported dtype Half` / `Unsupported dtype BFloat16` / `MKL FFT doesn't support tensors of type: Half`。**上游至今没有 CPU 半精度 FFT**——这正好是 Phase 5 要填的空白。
3. **上游的取向是"接受 half dtype、内部提升到 FP32"**，不是原生半精度计算。这与我们定的"FP16 存储 + FP32 计算"同构，方向上不冲突。
4. **PR 门槛很高**：最相关的一条 PR 累计 189 条评论、9 个 commit、8 个文件，最终**关闭未合并**；另一条同日草稿关闭；MPS 那条至今 open（"in progress"）。→ 短期内不现实直接提 PR，应先 issue/Discuss。

---

## 1. 上游相关工作（GitHub 事实）

| PR | 标题 | 状态 | 规模 | 要点 |
|---|---|---|---|---|
| [#180766](https://github.com/pytorch/pytorch/pull/180766) | `[Inductor][FFT] Support f16/bf16 inputs on CUDA/XPU via promotion to float32` | **closed**（未合并，2026-07-06） | +218/−24，8 文件，9 commit，189 评论 | XPU 上把 f16/bf16 提升为 fp32；CUDA 上 bf16 在 SM80+ 走 `CUDA_R_16BF/CUDA_C_16BF`，fp16 走既有 `CUDA_R_16F` 原生路径；**"CPU continues to reject both with 'Unsupported dtype'"**；同时把 complex32 上抛为 complex64 |
| [#180890](https://github.com/pytorch/pytorch/pull/180890) | `[FFT] Support float16/bfloat16 inputs on CUDA/XPU` | closed（草稿，2026-04-21） | +153/−5，5 文件 | 同一作者的早期版本，被 #180766 取代 |
| [#196375](https://github.com/pytorch/pytorch/pull/196375) | `Enable half/bfloat16 FFT on MPS` | **open**（in progress，2026-09 起） | +164/−21，5 文件 | MPS kernel 本来就接受 `kHalf`，但 `promote_type_fft()` 的 `maybe_support_half` 漏了 MPS；bf16 提升为 fp32；顺带暴露了 fp16 多维 FFT 的 `test_python_ref` 容差问题 |

**从 PR 描述里能读出的上游机制**（二手信息，但引用原文）：

- 入口在 `aten/src/ATen/native/SpectralOps/SpectralOps.cpp` 的 `promote_type_fft()`；是否放行 half 由 `maybe_support_half` 这类设备门控决定。
- CUDA 侧的半精度支持在 `aten/src/ATen/native/cuda/CuFFTPlanCache.h` 里把 dtype 映射到 `CUDA_C_16F` / `CUDA_C_16BF`。
- `torch/_refs/fft.py` 的 `_promote_type_fft` 必须同步，否则 `torch.compile` 的分解路径与 eager 不一致。
- dtype 放行后必须同步改 OpInfo 的 `dtypesIfCUDA` / `dtypesIfMPS`，否则 `test_dtypes` 会报"这些 dtype 能跑但没声明"。
- `test/test_spectral_ops.py` 里有专门的 `test_fft_half_and_bfloat16_errors`，以及新增的正向用例。

---

## 2. 本机实测（torch 2.11.0+cu128）

```
torch.float16     (CPU)  -> RuntimeError: Unsupported dtype Half
torch.bfloat16    (CPU)  -> RuntimeError: Unsupported dtype BFloat16
torch.complex32   (CPU)  -> RuntimeError: MKL FFT doesn't support tensors of type: Half
torch.float32     (CPU)  -> OK, out=complex64
torch.complex64   (CPU)  -> OK, out=complex64
torch.float16     (CUDA) -> OK, out=complex32      ← 原生 cuFFT 半精度
```

**对本项目的直接影响**：我们 `precision="fp16"` 的 CPU 回退路径原本直接把 `complex32` 喂给 `torch.fft`，于是**在 CPU 上直接抛 MKL 错误**（不是慢，是崩）。这是本轮调研顺带发现的真实 bug，已修：回退时先算 complex64、再把结果量化回 complex32。

---

## 3. 我们处在什么位置

| 维度 | 上游现状 | 本项目 |
|---|---|---|
| CUDA FP16 FFT | ✅ 原生（torch.fft 直接可用） | 已封装 + autograd |
| CUDA BF16 FFT | SM80+ 原生（PR 在推）；旧卡提升 fp32 | 已封装 + 自动降级 |
| **CPU FP16/BF16 FFT** | ❌ 完全拒绝 | **Phase 5 目标：自研 AVX2 kernel** |
| FP8 FFT | ❌ 无 | 自研 BFP 原型 |
| 统一 `precision=` 参数 | ❌ 无此 API | 已提供 |

也就是说：**GPU 侧的"半精度 FFT"上游已经做了，我们没有独占价值；CPU 侧才是真空。**

---

## 4. 三条路线（社区贡献怎么走）

| 路线 | 内容 | 成本 | 风险 |
|---|---|---|---|
| **A. 只做库** | 不改上游，`lowp_fft` 作为第三方包 | 低 | 任务书"社区贡献"落空 |
| **B. 直接提 PR** | 改 `promote_type_fft` + CPU kernel + refs + OpInfo + 测试 | 高（参考 #180766 的 189 条评论） | 大概率被要求重做架构；CPU kernel 用第三方 SIMD 代码难被接受 |
| **C. 先 issue/Discuss 再决定** | 用 Phase 5 的实测数据开 issue："CPU half FFT 现状与可行实现" | 中 | 需要英文表达与持续跟进 |

**建议：C → B。** 先用 Phase 5 的 kernel 与 SQNR/性能数据开 issue（附最小可复现脚本），拿到 maintainer 的意见，再判断是提"CPU 实现"还是提"API 层 dtype 放行"。

---

## 5. 若要走 B，最小可接受形态

- [ ] `aten/src/ATen/native/SpectralOps/SpectralOps.cpp`：`promote_type_fft()` 放行 CPU half（或走新 kernel）
- [ ] CPU kernel：AVX2/NEON 标量回退齐全，编译期 + 运行期双重分派
- [ ] `torch/_refs/fft.py`：`_promote_type_fft` 同步
- [ ] `test/test_spectral_ops.py`：正向用例 + 精度容差用例（fp16 多维 FFT 的 ref 一致性是已知痛点）
- [ ] OpInfo `dtypesIfCPU` 补 half
- [ ] PR 描述：动机、精度数据（SQNR vs FP64）、性能对比（vs MKL/pocketfft）、兼容性说明
- [ ] CI：至少一个 CPU-only job；**必须包含无 AVX2 的路径**

---

## 6. 观察与风险

1. **上游偏好"提升到 fp32"**，而不是原生半精度计算——我们的"FP16 存储 + FP32 计算"正好吻合，叙事上容易沟通。
2. **精度容差是雷区**：#196375 明确提到 fp16 多维 FFT 的 `test_python_ref` 因为"ref 多做一次舍入"而失败，需要 skip 或给 tolerances。我们提 CPU 版时必须预先准备同类论证。
3. **CPU kernel 的接受度未知**：上游 `torch.fft` CPU 后端是 pocketfft/MKL，插入自研 kernel 需要改 dispatch，评审会非常谨慎。这也是"先 Discuss"的理由。
4. **时间成本**：以 #180766 为参照（4 月开、7 月关、189 评论未合并），PR 周期以月计。项目 2026-12 结题，若要走 PR 路线，**现在就该开 issue**。

---

## 7. 可执行下一步

1. Phase 5 kernel 跑出第一版数据后，写 issue：
   - 标题：`CPU FFT has no half/bfloat16 support (torch.fft raises "Unsupported dtype Half")`
   - 内容：现状复现脚本 + 我们 AVX2 实现的 SQNR/吞吐 + 询问"是否接受 CPU 半精度 FFT 实现"
2. 同步 PyTorch Discuss 发帖，附 issue 链接。
3. 视反馈决定：提 API 层 PR（小）还是 CPU kernel PR（大）。

---

## 8. 链接

- Contribution Guide：<https://docs.pytorch.org/docs/stable/community/contribution_guide.html>
- C++ 扩展文档：<https://docs.pytorch.org/docs/stable/cpp_extension.html>
- PR #180766：<https://github.com/pytorch/pytorch/pull/180766>
- PR #180890：<https://github.com/pytorch/pytorch/pull/180890>
- PR #196375（MPS half/bf16）：<https://github.com/pytorch/pytorch/pull/196375>
- `torch.fft` 文档：<https://docs.pytorch.org/docs/stable/fft.html>

*相关实现调研见 [`docs/cpu-simd-fft-survey.md`](cpu-simd-fft-survey.md)。*
