# CPU SIMD 低精度 FFT — 资料调研（Phase 5 前置）

> 调研日期：2026-11-25 · 目的：为 Phase 5「CPU 端 SIMD 多架构适配」确定技术路线、许可边界与验收口径
> 结论先行：**在 x86 消费级 CPU（无 AVX-512）上，FP16 FFT 只能是"FP16 存储 + FP32 计算"**；原生 FP16 算术要等 AVX-512-FP16（Sapphire Rapids+）或 ARMv8.2 NEON / RVV Zvfh。

---

## 1. 权威来源与关键结论

| 来源 | 类型 | 对本项目的关键信息 |
|---|---|---|
| [FFTW 官网](https://www.fftw.org/) | 官方项目站 | 3.3 起支持 AVX，3.3.1 起支持 ARM NEON；**GPL 许可**（商用需另购） |
| [FFTW3 论文](https://www.fftw.org/fftw-paper-ieee.pdf) | IEEE 论文 | plan + codelet 生成器架构：把变换分解成固定尺寸 codelet，运行期测量选优 |
| [PFFFT](https://github.com/marton78/pffft) / [pffft.h](https://raw.githubusercontent.com/marton78/pffft/master/include/pffft/pffft.h) | 源码 + 头文件 | FFTPACK v4 的 SIMD 移植；N = 2^a·3^b·5^c 且 a≥5；16 字节对齐；4-wide SIMD；变换不归一化；提供"无序输出"用于卷积 |
| [muFFT](https://github.com/Themaister/muFFT) | 源码 + README | **MIT**；Stockham autosort（免显式重排）；radix-2/4/8 蝶形；SSE/AVX 优化；**运行期检测 SIMD**，同一二进制覆盖多档硬件 |
| [tcFFT (arXiv 2104.11471)](https://ar5iv.labs.arxiv.org/html/2104.11471v1) | 论文 | Tensor Core 版半精度 FFT：radix-16 走 Tensor Core、radix-2/4 走 CUDA Core；V100 上比 cuFFT FP16 快 1.29×–3.24×（2D）、1D 平均 1.90× |
| [Bergach 2026 (arXiv 2605.28451)](https://arxiv.org/abs/2605.28451) | 论文 | 块浮点（BFP）半精度 FFT；"限制来自指数范围而非尾数"；FP8 只有 14–20 dB，**FP16 是当前精度下限** |
| [FP8 Formats for Deep Learning (arXiv 2209.05433)](https://arxiv.org/abs/2209.05433) | 标准白皮书 | E4M3：max 448、尾数 3 位（12.5% 相对精度）；E5M2 范围大但精度更差 |
| [BCA (arXiv 2505.00582)](https://arxiv.org/abs/2505.00582) | 论文 | FFT 在 LLM 微调里的使用场景（块循环矩阵 PEFT），本项目的应用动机 |
| [Arm C Language Extensions](https://arm-software.github.io/acle/main/acle.html) | 官方规范 | `__fp16` / `float16_t` / `float16x8_t`；FP16 算术内在函数受 `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` 门控（Armv8.2-A+） |
| [RISC-V RVV Intrinsics](https://github.com/riscv-non-isa/rvv-intrinsic-doc) | 官方规范 | v1.0 已由 Clang 19 / GCC 14 支持；向量长度不可知（VLA）编程模型 |
| [Rust stdarch: `_mm256_cvtph_ps`](https://origin.kernel.org/doc/rustdoc/next/core/arch/x86_64/fn._mm256_cvtph_ps.html) | Intel 语义镜像 | F16C：`__m128i`(8×half) → `__m256`(8×float)；需 `f16c` 目标特性 |
| [Agner Fog 优化手册](https://www.agner.org/optimize/) | 工程参考 | 指令延迟/吞吐表、CPU 分派（CPU dispatching）章节、向量编程章节 |
| [PyTorch C++ 扩展文档](https://docs.pytorch.org/docs/stable/cpp_extension.html) | 官方文档 | `CppExtension` / `CUDAExtension` + `BuildExtension`，`extra_compile_args` 传编译器选项 |

---

## 2. 主题一：x86 上到底有没有"FP16 算术"

这是决定 Phase 5 形态的第一问题。结论按硬件分档：

| 平台 | 原生 FP16 算术 | 可用的转换指令 | 结论 |
|---|---|---|---|
| x86-64 + AVX2（本项目开发机，Raptor Lake-H） | ❌ 没有 | F16C：`_mm256_cvtph_ps` / `_mm256_cvtps_ph` | **FP16 存储 + FP32 计算** |
| x86 + AVX-512-FP16（Sapphire Rapids+） | ✅ `_mm512_add_ph` / `_mm512_fmadd_ph` 等 | F16C 子集 | 可做真 FP16 向量 FFT |
| ARMv8.2-A+ NEON | ✅ `vfmaq_f16` 等（受 `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` 门控） | `vcvt_f32_f16` 等 | 可做真 FP16 向量 FFT |
| RISC-V + Zvfh | ✅（RVV 半精度扩展） | 向量转换 | 远期 |

**本机实测（2026-11-25，MSVC 14.50，`/arch:AVX2`）**：

```
built with: avx2=1 f16c=0 fma=0        ← MSVC 只定义 __AVX2__，不定义 __F16C__/__FMA__
half->float: 1 -2 65504 5.96046e-08 0.333252 -1 0 inf
float->half: 0x3C00 0xC000 0x7BFF 0x0001 0x3555 0xBC00 0x0000 0x7C00   ← 往返完全一致
fma(3*5+7) = 22.0
```

两条可落地的工程结论：

1. `_mm256_cvtph_ps` / `_mm256_cvtps_ph` / `_mm256_fmadd_ps` 在 `/arch:AVX2` 下**可用且正确**（含 ±max、最小 subnormal、inf 边界）。
2. **宏判断不能照抄 GCC 习惯**：MSVC 只给 `__AVX2__`，GCC/Clang 才会给 `__F16C__` / `__FMA__`。分派宏要写成
   `#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))`，并配合运行期 CPU 检查。

这与项目已有的 BFP 思路一致：**BFP 也是"FP8 存储 + float 计算"**。Phase 5 应沿用同一哲学——低精度是存储/带宽优化，不是计算精度优化。

---

## 3. 主题二：SIMD FFT 的三种工程范式

| 范式 | 代表 | 做法 | 取舍 |
|---|---|---|---|
| A. 固定 codelet + plan | FFTW、tcFFT | 预生成 N=2/4/8/16 的 kernel，plan 阶段选组合 | 最快，但工程量最大（FFTW 的 codelet 是代码生成器产物） |
| B. 通用迭代 + 手写 SIMD 内层 | PFFFT、muFFT | radix-2/4/8 蝶形循环，SIMD 只作用于最内层 | 工程可控，性能可达顶尖库的 50–80% |
| C. 直接调库 | 现状（`torch.fft` / MKL / pocketfft） | 不做 | 无自主可控性，任务书要求自研 |

**本项目选 B**：任务书要的是"用 SIMD 内联函数写汇编级优化"，不是复刻 FFTW 的代码生成器。

可复用的具体设计点：

- **数据布局**：AVX2 下复数交错布局（`re,im,re,im...`）反而最省——一条 256-bit 向量 = 4 个复数，配合 `_mm256_moveldup_ps`（复制实部）/`_mm256_movehdup_ps`（复制虚部）/`_mm256_addsub_ps`（交替加减）即可完成复数乘法，无需 shuffle。这是 FFTW SSE codelet 与 PFFFT 的共同做法。
- **免重排**：muFFT 用 Stockham autosort 避免 bit-reversal；PFFFT 干脆提供"无序输出 + 无序卷积"。第一版可以先做 DIT + 显式 bit-reversal（实现简单、易验证），第二版再换 Stockham。
- **对齐与工作区**：PFFFT 要求 16 字节对齐、调用方提供 work buffer、不做内部内存分配（实时安全）。我们也应遵循"不分配/可复用工作区"。
- **归一化**：库层不做归一化（`PFFFT_BACKWARD(FORWARD(x)) = N·x`），缩放交给上层——与本项目 CUDA 扩展现有的 `norm` 处理方式一致。

---

## 4. 主题三：许可边界（直接影响能否复用代码）

| 库 | 许可 | 能否把代码搬进 MIT 项目 |
|---|---|---|
| FFTW | GPLv2+ | ❌ 不能（链接也不行，除非同样 GPL） |
| PFFFT | BSD-like（FFTPACK/UCAR 条款） | ✅ 可以，需保留版权声明 |
| muFFT | MIT | ✅ 可以 |
| pocketfft（NumPy 后端） | BSD-3 | ✅ 可以 |
| cuFFT / MKL | 专有 | 仅可调用，不可复制源码 |

结论：**不引入 FFTW**；可以把 PFFFT/muFFT 当作实现参考（读代码、学结构），自研 kernel 保持 MIT 干净。这一点必须写进 Phase 5 的报告，避免答辩时被问许可问题。

---

## 5. 主题四：低精度 FFT 的精度预期

| 精度 | 理论 SQNR | 本项目实测 | 出处 |
|---|---|---|---|
| FP32 | ~135 dB | 134.9 dB | 本仓库 GPU 实测 |
| FP16 | 10-bit 尾数 ≈ 60 dB | 56.5–61.6 dB | `data/sqn-all-summary.md` |
| BF16 | 7-bit 尾数 ≈ 53 dB | 53.0–54.5 dB | 同上 |
| BFP FP8 E4M3 | 3-bit 尾数 ≈ 21 dB | 20.4–23.4 dB | 同上 |
| 逐算子 FP8 | <1 bit | ≈ 0 dB | `docs/fp8-fft-error-model.md` |

对齐口径：**CPU 版 FP16 的目标是 ≥ 55 dB**（与 GPU cuFFT FP16 同量级），BF16 ≥ 50 dB。这也是 CPU 实现正确性的判据——不是逐 bit 对齐，而是 SQNR 达标。

---

## 6. 对 Phase 5 的设计决定（待评审）

| # | 决定 | 理由 |
|---|---|---|
| D1 | 第一版只做 **complex64 计算 + 可选 FP16 存储**，接口 `fft(x.cpu(), precision="fp16")` | 与硬件能力匹配（§2）；先保证正确性，再加存储压缩 |
| D2 | 算法：迭代 radix-4（N=4^k）/ radix-2 混合，DIT + 显式 bit-reversal | 实现简单、易与 NumPy 对拍；Stockham 留作 v2 |
| D3 | 布局：复数交错 + 8-wide AVX2（4 complex/vector），复数乘法用 `moveldup/movehdup/addsub` | 免 shuffle，是主流库的共同选择（§3） |
| D4 | 分派：编译期 `__AVX2__`（含 MSVC 特例）+ 运行期 `__builtin_cpu_supports("avx2")` / `IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)`；无 AVX2 走标量实现 | 同一二进制覆盖多档硬件（muFFT 做法）；避免在老 CPU 上 illegal instruction |
| D5 | 构建：新建 `CppExtension("lowp_fft._cpu_fft")`，与 CUDA 扩展解耦；无 CUDA 的机器也能装 | CI（Ubuntu runner）与用户 CPU-only 场景都能构建 |
| D6 | 精度验收：FP16 存储路径 SQNR ≥ 55 dB；complex64 路径 ≈ 130 dB（仅差 FFT 舍入） | 对齐 GPU 版口径（§5） |
| D7 | 性能验收：单线程 N=1024 复数 FFT ≤ 2× `torch.fft`（MKL/pocketfft）耗时；先可用后求快 | 自研首个 SIMD 版本不应以"打赢 MKL"为目标 |

---

## 7. 未决问题

1. **MSVC 的 per-file 编译选项**：`setuptools` 的 `extra_compile_args` 是全局的，若要"标量 TU + AVX2 TU"分开编译，需要两个扩展模块或自定义 `build_ext`。倾向：单 TU + 运行期分派，代价是老 CPU 上 AVX2 代码段不可达但仍会被加载（无执行风险）。
2. **CI 上的 AVX2**：GitHub Actions 的 runner 大多支持 AVX2，但不能假定；运行期检查必须可靠，否则 CI 会挂 illegal instruction。**需要一条"强制标量"的测试路径**。
3. **多线程**：FFTW/MKL 默认多线程，自研单线程在 N=4096 以上会明显落后。第一版不并行，benchmark 需注明单线程口径。
4. **非 2 的幂**：PFFFT 支持 2^a·3^b·5^c；第一版可以只支持 2 的幂并回退到 `torch.fft`（带 warning），与现有 fp16 路径的"降级 + warning"策略一致。

---

## 8. Phase 5 v1 实现结果（2026-11-25）

按上述 D1–D4 落地了第一版，代码见 [`src/cpu/cpu_fft.cpp`](../src/cpu/cpu_fft.cpp)（约 290 行）与 [`lowp_fft/cpu.py`](../lowp_fft/cpu.py)。

| 项 | 结果 |
|---|---|
| 算法 | 迭代 radix-2 DIT + 显式 bit-reversal，交错复数布局，n 必须为 2 的幂 |
| 向量化 | AVX2：一次 4 个复数，`moveldup/movehdup + fmaddsub` 做复数乘；`step < 4` 的早期阶段走标量 |
| FP16 | F16C `_mm256_cvtph_ps` / `_mm256_cvtps_ph` 展开/压缩，FFT 全程 float32 |
| 旋转因子 | 按 n 缓存的共享表（互斥锁保护），跨调用复用 |
| 正确性 | float32 相对误差 ≤ 1.7e-7（N=2…4096） |
| 精度 | FP16 存储路径 **SQNR 70.6 dB**（N=1024，FP64 参考）——高于 GPU cuFFT FP16 的 56–61 dB，因为累加在 FP32 |
| 性能 | 单线程 vs MKL `torch.fft`：N=1024 **1.05×**、N=4096 1.6×、N=256 1.5×；batch=8 时 1.25–2.1×（MKL 用满 24 线程）。旋转因子改为每级连续存放后，单 FFT 从 19.9 µs 降到 11.8 µs |
| 接入 | `lowp_fft.fft(x.cpu(), precision="fp16")` 自动走该内核；非 2 的幂/无扩展时降级并 warning |

实现过程中踩到的三个坑（已写进代码注释）：

1. **MSVC 必须加 `/utf-8`**：源码含中文注释，按 GBK(936) 代码页解读时不仅报 C4819，还会触发诡异的语法错误（`pybind11_exec__cpu_fft` 未声明之类）。`/wd4819` 只是静音，不能替代 `/utf-8`。
2. **CPU 上 `complex32` 不支持除法**（`div_cpu` not implemented），归一化必须在 complex64 里做，再量化回 complex32。
3. **每次调用新建 `std::thread` 的代价（~15 µs/线程）远大于单行 FFT 本身**：batch=8 开线程反而慢到 1.3 ms/次。已改成默认单线程、由 `LOWP_FFT_THREADS` 显式开启；真正的并行需要持久线程池（ISSUES N8）。

与设计的偏差：D4 的"同一二进制覆盖多档硬件"目前是**构建期探测**（构建机有 AVX2 才编向量路径）+ **运行期 gate**（运行时无 AVX2 则不调用），而不是 muFFT 那种运行期多版本分派。多版本分派留待后续（见 `ISSUES.md` N7）。

---

## 9. 参考链接汇总

- FFTW：<https://www.fftw.org/> ・论文 <https://www.fftw.org/fftw-paper-ieee.pdf>
- PFFFT：<https://github.com/marton78/pffft> ・<https://raw.githubusercontent.com/marton78/pffft/master/include/pffft/pffft.h>
- muFFT：<https://github.com/Themaister/muFFT>
- tcFFT：<https://ar5iv.labs.arxiv.org/html/2104.11471v1>
- Bergach 2026：<https://arxiv.org/abs/2605.28451>
- FP8 白皮书：<https://arxiv.org/abs/2209.05433>
- BCA：<https://arxiv.org/abs/2505.00582>
- Arm ACLE：<https://arm-software.github.io/acle/main/acle.html>
- RISC-V RVV intrinsics：<https://github.com/riscv-non-isa/rvv-intrinsic-doc>
- F16C 语义：<https://origin.kernel.org/doc/rustdoc/next/core/arch/x86_64/fn._mm256_cvtph_ps.html>
- Agner Fog：<https://www.agner.org/optimize/>
- PyTorch 扩展：<https://docs.pytorch.org/docs/stable/cpp_extension.html>

*本机探针源码：[`src/cpu/avx2_probe.cpp`](../src/cpu/avx2_probe.cpp)（用 `cl /arch:AVX2` 编译运行即可复现 §2 的输出）。*
