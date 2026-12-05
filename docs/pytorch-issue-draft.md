# PyTorch issue 草稿（英文，可直接贴到 GitHub / Discuss）

> 用途：Phase 5 数据齐了之后的社区入口。**先 issue，不要直接 PR**——见 `docs/pytorch-community-notes.md` 的路线 C→B。
> ✅ **可直接粘贴的纯文本**：[`docs/pytorch-issue-post.txt`](pytorch-issue-post.txt)（标题 + 正文，已填好仓库地址）

## 0. 重复检查（2026-12-05，GitHub Search API）

| 结果 | 说明 |
|---|---|
| [#201221](https://github.com/pytorch/pytorch/pull/201221) | **MTIA**：`promote_type_fft` 原本只允许 CUDA/XPU/meta 上有 half，该 PR 把 MTIA 加进 `maybe_support_half`（一行）+ `_refs/fft.py` 同步。**这正是"方案 1"的现成模板**，也是本项目 issue 最好的参照 |
| [#192349](https://github.com/pytorch/pytorch/pull/192349) | malfet 合并："unsupported FFT dtypes 改为 `NotImplementedError`"。CPU 上 half 的报错语义已从 RuntimeError 变成 NotImplementedError（本机 2.11 仍显示 RuntimeError，说明该改动晚于本机版本） |
| [#180766](https://github.com/pytorch/pytorch/pull/180766) / [#196375](https://github.com/pytorch/pytorch/pull/196375) | XPU / MPS 的 half 支持，均已在草稿中引用 |
| 标题含 `fft half cpu` 的 issue | **0 条**——没有重复，可以开新 issue |

结论：issue 里应当明确写"`promote_type_fft` 现在允许 CUDA/XPU/meta/MTIA，唯独 CPU 没有"，并把 #201221 作为最小改动的先例。

---

> 贴之前：确认仓库地址、搜一遍是否已有同名 issue、按需删掉 "Prototype data" 里的细节。

## Issue

**Title**: `torch.fft on CPU rejects float16/bfloat16 — is a CPU half-precision FFT in scope?`

**Body**:

```markdown
## What happens today

`torch.fft.*` accepts `float16` on CUDA (native cuFFT `CUDA_C_16F`, returns `complex32`),
and recent PRs extend half support to XPU (#180766) and MPS (#196375).
On CPU it still raises for every half dtype:

```python
import torch
for dt in (torch.float16, torch.bfloat16, torch.complex32):
    try:
        torch.fft.fft(torch.randn(8, dtype=dt))
    except Exception as e:
        print(dt, "->", type(e).__name__, e)
```

```
torch.float16   -> RuntimeError: Unsupported dtype Half
torch.bfloat16  -> RuntimeError: Unsupported dtype BFloat16
torch.complex32 -> RuntimeError: MKL FFT doesn't support tensors of type: Half
```

(torch 2.11.0+cu128, Windows 11, Python 3.14, CPU FFT via MKL/pocketfft)

This matters for mixed-precision pipelines that currently have to `.float()` before the
transform and cast back — the copy and the extra memory traffic often dominate the FFT
itself for small/medium sizes.

## Question

Two shapes are possible, and I'd like to know which one maintainers would consider:

1. **Dtype gate only** — let `promote_type_fft()` accept half on CPU and promote to
   `complex64`/`float32` internally (analogous to the XPU path in #180766). Small change,
   no new kernels, but the result is full-precision compute with half *input*, so it does
   not reduce memory traffic on the output.
2. **Half-precision storage path** — keep FP16 as the storage format (halved memory
   traffic, `complex32` in/out) while accumulating in FP32.

## Prototype data for option 2

I maintain a small research package (`https://github.com/1hzl/low-precision-fft`) that adds low-precision FFT to PyTorch.
Its CPU backend is a from-scratch AVX2 radix-2 DIT kernel: FP16 storage + F32 accumulate,
F16C for load/store, per-stage twiddle tables.

* Accuracy (N=1024, complex normal input, FP64 reference):
  **70.6 dB SQNR** — higher than cuFFT FP16 (56–61 dB measured on the same signal),
  because the accumulation stays in FP32 instead of half.
* Speed (single thread, vs `torch.fft` on MKL with 24 threads, Windows 11 / Raptor Lake):

  | N | batch | torch.fft (µs) | prototype (µs) | ratio |
  |---|-------|----------------|----------------|-------|
  | 256 | 1 | 5.5 | 8.4 | 1.50× |
  | 1024 | 1 | 11.2 | 11.8 | 1.05× |
  | 4096 | 1 | 17.4 | 28.0 | 1.60× |
  | 4096 | 8 | 120 | 250 | 2.10× |

  So it is in the same ballpark as MKL for a single transform, while moving half the data.

* Correctness: max relative error 1.7e-7 vs `torch.fft` in float32 (N=2…4096).

## Test/API implications (if option 2 is acceptable)

* `aten/src/ATen/native/SpectralOps/SpectralOps.cpp`: extend `promote_type_fft()` /
  `maybe_support_half` to CPU, and wire a CPU kernel behind it.
* `torch/_refs/fft.py`: mirror `_promote_type_fft` (cf. #180766).
* `test/test_spectral_ops.py`: the existing `test_fft_half_and_bfloat16_errors` would need
  to drop CPU from the "expected to fail" list.
* OpInfo: `dtypesIfCPU` for the FFT ops (cf. #196375, where dtypes had to be declared or
  `test_dtypes` fails).
* `test_python_ref` tolerances: as noted in #196375, the ref decomposition rounds once more
  than a fused kernel; for half this needs either a tolerance or a skip. Same issue would
  apply to CPU.

## Offering

Happy to prepare a PR (starting with the dtype gate, then the kernel) if a CPU
half-precision FFT is considered in scope — or to keep it in my package if maintainers
prefer `torch.fft` CPU to stay float32/complex64-only. I can share the kernel, the
benchmark script and the SQNR harness.

Thanks!
```

---

## Discuss 帖（短版）

> **CPU 上的半精度 FFT：值得做吗？**
>
> `torch.fft` 在 CUDA 上原生支持 fp16（返回 complex32），XPU/MPS 的 half 支持也在推进（#180766 / #196375），但 CPU 至今对 float16/bfloat16/complex32 一律 `Unsupported dtype`。
>
> 我用 AVX2 写了个"FP16 存储 + FP32 累加"的 CPU kernel 做原型：SQNR 70.6 dB（比 cuFFT FP16 高约 10 dB，因为累加不走 half），单线程速度与 MKL 同量级（N=1024 约 1.05×，N=4096 约 1.6×），数据量减半。
>
> 问题：CPU 端值得做原生半精度 FFT，还是维持"只接受 fp32/complex64"、让用户自己 cast？如果值得，是先做 dtype 放行（内部提升 fp32），还是直接做存储层实现？欢迎意见 🙏
> <issue 链接>

---

## 发出前的检查清单

- [ ] 把 `https://github.com/1hzl/low-precision-fft` 换成真实地址（`https://github.com/1hzl/low-precision-fft`）
- [ ] 确认 issue 标题不与已有 issue 重复（搜 `fft half cpu`、`Unsupported dtype Half`）
- [ ] 数据可复现：附 `scripts/bench_cpu_fft.py` 的说明或 gist
- [ ] 不承诺时间表（学生项目，避免 maintainer 依赖）
- [ ] 先 issue 观察 1–2 周；无回应再发 Discuss 并 @ 相关 PR 作者（#180766 的 Alokksinha00、#196375 的 zhuker 都是活跃贡献者）
