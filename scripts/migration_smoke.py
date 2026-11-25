"""迁移后冒烟测试：验证三种低精度 FFT 路径可用并复现文档中的 SQNR。

运行（必须从项目根目录执行，确保 import 的是本目录的 lowp_fft）：
    python scripts/migration_smoke.py
"""

import time

import torch

import lowp_fft

print("lowp_fft loaded from:", lowp_fft.__file__)
print("torch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0),
      "| sm:", torch.cuda.get_device_capability(0))


def sqnr(x: torch.Tensor, ref: torch.Tensor) -> float:
    """SQNR in dB, x vs FP64 reference."""
    x = x.to(torch.complex128)
    num = (ref.abs() ** 2).sum()
    den = ((x - ref).abs() ** 2).sum()
    return float(10 * torch.log10(num / den))


def bench(fn, reps=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e6  # microseconds


torch.manual_seed(0)
B, N = 8, 1024
x = torch.randn(B, N, dtype=torch.float32, device="cuda")
xc = x.to(torch.complex64)
ref = torch.fft.fft(x.to(torch.float64), dim=-1)  # FP64 reference

print(f"\n{'mode':6s} {'out dtype':22s} {'SQNR dB':>8s} {'us/FFT':>9s}")
for mode in ("fp32", "fp16", "bf16"):
    kw = {} if mode == "fp32" else {"precision": mode}
    y = lowp_fft.fft(xc, **kw)
    us = bench(lambda: lowp_fft.fft(xc, **kw))
    print(f"{mode:6s} {str(y.dtype):22s} {sqnr(y, ref):8.2f} {us:9.2f}")

# BFP FP8 只支持一维输入（batch 维未实现），单独测
x1 = x[0]
ref1 = torch.fft.fft(x1.to(torch.float64))
y8 = lowp_fft.fft(x1.to(torch.complex64), precision="fp8")
us8 = bench(lambda: lowp_fft.fft(x1.to(torch.complex64), precision="fp8"), reps=20)
print(f"{'fp8':6s} {str(y8.dtype):22s} {sqnr(y8, ref1):8.2f} {us8:9.2f}   (1-D only)")

# roundtrip
y16 = lowp_fft.fft(xc, precision="fp16")
back = lowp_fft.ifft(y16, precision="fp16")
print("\nfp16 roundtrip  max|err| =", float((back.real - x).abs().max()),
      " SQNR =", f"{sqnr(back, x.to(torch.float64))} dB")

b8 = lowp_fft.ifft(y8, precision="fp8")
print("fp8  roundtrip  shape =", tuple(b8.shape), " dtype =", b8.dtype,
      " SQNR =", f"{sqnr(b8, x1.to(torch.float64))} dB")
