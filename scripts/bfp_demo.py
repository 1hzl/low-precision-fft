"""块浮点（BFP）FFT 逐步演示：指数怎么选、尾数怎么存。

用法：python scripts/bfp_demo.py
"""

import numpy as np

from lowp_fft.bfp_fft import BFPFFT, FP8_E4M3, compute_shared_exponent

BAR = "=" * 66


def fmt(arr):
    """用小数值也能看清的格式打印复数数组。"""
    parts = []
    for c in np.asarray(arr):
        sign = "+" if c.imag >= 0 else "-"
        parts.append(f"{c.real:.3g}{sign}{abs(c.imag):.3g}j")
    return "[" + ", ".join(parts) + "]"


def show_block(values, label):
    """打印一个块：最大值 → 指数 E → 缩放后 → 量化后再反量化。"""
    v = np.asarray(values, dtype=np.complex128)
    E = compute_shared_exponent(v, fp8_max=448.0)
    scale = 2.0 ** E
    scaled = v / scale
    q = FP8_E4M3.quantize(scaled.real) + 1j * FP8_E4M3.quantize(scaled.imag)
    back = q * scale
    print(f"\n{label}")
    print(f"  原始值        : {fmt(v)}")
    print(f"  最大值 |x|max : {np.max(np.abs(v)):.4g}")
    print(f"  选出的指数 E  : {E}   （缩放系数 2^E = {scale:.4g}）")
    print(f"  除以 2^E 之后 : {fmt(scaled)}   ← 都落进 [-448, 448]")
    print(f"  存成 FP8 尾数 : {fmt(q)}")
    print(f"  乘回 2^E 还原 : {fmt(back)}")
    print(f"  相对误差      : {np.round(np.abs(back - v) / np.maximum(np.abs(v), 1e-12), 4).tolist()}")


print(BAR)
print("一、一个块怎么被'压'进 FP8")
print(BAR)
show_block([400.0, 800.0, 1200.0], "例 A：数值偏大（不缩放会超过 FP8 上限 448）")
show_block([1e-6, 1e-5, 3e-6], "例 B：数值极小（不缩放会全部变成 subnormal）")
show_block([0.5, 1.0, 2.0, -1.5], "例 C：普通大小")

print("\n" + BAR)
print("二、一次完整的 BFP FFT：每一级都有自己的一把'尺子'")
print(BAR)

N = 8
x = np.array([1.0, 0.5, -2.0, 0.25, 3.0, -1.5, 0.75, -0.5], dtype=np.complex128)
bfp = BFPFFT(N)
y = bfp.forward(x.copy())
ref = np.fft.fft(x)

print(f"输入 x = {x.real.tolist()}")
print(f"这是 N={N}，需要 log2(N)={int(np.log2(N))} 级蝶形 + 1 次初始编码")
print(f"每级的共享指数 E = {bfp.exponents}")
print(f"对应的缩放系数 2^E = {[round(2.0**e, 6) for e in bfp.exponents]}")
print(f"\nBFP 输出  = {np.round(y, 3).tolist()}")
print(f"精确输出  = {np.round(ref, 3).tolist()}")
err = np.abs(y - ref).max() / np.abs(ref).max()
print(f"相对误差  = {err:.2e}")

print("\n" + BAR)
print("三、误差从哪来：每级只舍入一次，但级数越多累积越多")
print(BAR)
rng = np.random.default_rng(0)
for n in (8, 32, 128, 1024):
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ref = np.fft.fft(x)
    out = BFPFFT(n).forward(x.copy())
    sqnr = 10 * np.log10((np.abs(ref) ** 2).sum() / (np.abs(out - ref) ** 2).sum())
    print(f"  N={n:5d}  级数={int(np.log2(n)):2d}  每级舍入 1 次  →  SQNR = {sqnr:5.2f} dB")
