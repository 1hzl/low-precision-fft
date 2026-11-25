"""Benchmark the Phase 5 CPU FFT kernel against torch.fft (MKL/pocketfft).

Usage:
    python scripts/bench_cpu_fft.py [--n 256 1024 4096] [--batch 1 8] [--reps 200]

Both paths do a single-precision complex 1-D FFT; the native kernel works on
complex32 (FP16 storage) while torch.fft runs on complex64, so the comparison
is "same transform, half the memory traffic".
"""

import argparse
import time
import warnings

import torch

import lowp_fft  # noqa: F401  (ensures the package is importable from repo root)
from lowp_fft import cpu as cpu_backend

warnings.simplefilter("ignore", UserWarning)


def bench(fn, reps: int, warmup: int = 20) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1e6  # microseconds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    if not cpu_backend.available():
        print("native CPU kernel unavailable (extension missing or CPU lacks AVX2)")
        return 1

    print(f"simd_width={cpu_backend.simd_width()}  torch={torch.__version__}  "
          f"threads={torch.get_num_threads()}")
    print(f"{'N':>6} {'batch':>6} {'torch.fft us':>13} {'cpu-ext us':>11} {'ratio':>8}")
    for n in args.n:
        for b in args.batch:
            x = torch.randn(b, n, dtype=torch.complex64)
            xh = x.to(torch.complex32)
            t_ref = bench(lambda: torch.fft.fft(x, dim=-1), args.reps)
            t_ext = bench(
                lambda: cpu_backend.fft_lastdim(xh, n=None, dim=-1, inverse=False),
                args.reps,
            )
            print(f"{n:6d} {b:6d} {t_ref:13.2f} {t_ext:11.2f} {t_ext / t_ref:7.2f}x")

    # 端到端精度：API → FP16 存储路径 vs FP64 参考
    x = torch.randn(8, 1024, dtype=torch.complex64)
    y = lowp_fft.fft(x, precision="fp16")
    ref = torch.fft.fft(x.to(torch.complex128))
    sqnr = float(10 * torch.log10((ref.abs() ** 2).sum()
                                  / ((y.to(torch.complex128) - ref).abs() ** 2).sum()))
    print(f"\nAPI path: dtype={y.dtype}  SQNR={sqnr:.2f} dB (vs FP64)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
