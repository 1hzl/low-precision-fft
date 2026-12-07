"""BFP FFT 的一级一级轨迹：看清 ①初始编码 → ②反量化 → ③蝶形 → ④重新量化。

用法：python scripts/bfp_trace.py
"""

import numpy as np

from lowp_fft.bfp_fft import FP8_E4M3, compute_shared_exponent

q = FP8_E4M3.quantize
FP8_MAX = 448.0


def fmt(arr, n=8):
    parts = []
    for c in np.asarray(arr)[:n]:
        sign = "+" if c.imag >= 0 else "-"
        parts.append(f"{c.real:.4g}{sign}{abs(c.imag):.4g}j")
    return "[" + ", ".join(parts) + "]"


def bit_reverse(x):
    N = len(x)
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j].copy(), x[i].copy()
    return x


def trace(x):
    N = len(x)
    x = np.asarray(x, dtype=np.complex128).copy()
    print(f"\n原始输入 x = {fmt(x, N)}   (N={N})")

    # ① 初始编码
    E = compute_shared_exponent(x, fp8_max=FP8_MAX)
    scale = 2.0 ** E
    mant = q(x.real / scale) + 1j * q(x.imag / scale)
    print(f"\n① 初始编码：M={np.max(np.abs(x)):.4g} → E0={E}（2^E={scale:.4g}）")
    print(f"   除以 2^E 后（应在 ±448 内）: {fmt(x / scale, N)}")
    print(f"   存成 FP8 尾数          : {fmt(mant, N)}")
    print(f"   实际内存里只有这些尾数 + 一个整数 E0")

    # 位反转（DIT 的前提）
    x = bit_reverse(x)
    mant = bit_reverse(mant)
    print(f"\n   位反转（DIT 要求）后尾数: {fmt(mant, N)}")

    # ②③④ 逐级
    step = 1
    stage = 0
    while step < N:
        stage += 1
        jump = step << 1
        # ② 反量化
        vals = mant * (2.0 ** E)
        print(f"\n② 第 {stage} 级开始：尾数 × 2^{E}（{2.0**E:.4g}）→ float32")
        print(f"   反量化后: {fmt(vals, N)}")

        # ③ 蝶形（全精度，不中途舍入）
        tb = np.exp(-2j * np.pi / jump)
        for g in range(0, N, jump):
            w = 1.0 + 0.0j
            for k in range(step):
                a, b = g + k, g + k + step
                A, B = vals[a], vals[b]
                vals[a] = A + w * B
                vals[b] = A - w * B
                w = w * tb
        print(f"③ 蝶形结果（32 位精度，没舍入）: {fmt(vals, N)}")

        # ④ 重新量化
        E = compute_shared_exponent(vals, fp8_max=FP8_MAX)
        s = 2.0 ** E
        mant = q(vals.real / s) + 1j * q(vals.imag / s)
        print(f"④ 新 E={E}（2^E={s:.4g}），缩放后最大 {np.max(np.abs(vals))/s:.3f} ≤ 448")
        print(f"   新尾数: {fmt(mant, N)}")
        err = np.max(np.abs(mant * s - vals))
        print(f"   这一步引入的最大误差: {err:.4g}")
        step = jump

    out = mant * (2.0 ** E)
    print(f"\n⑤ 最后反量化: {fmt(out, N)}")
    return out


x = np.array([1.0, 0.5, -2.0, 0.25, 3.0, -1.5, 0.75, -0.5], dtype=np.complex128)
y = trace(x)
ref = np.fft.fft(x)
print(f"   精确答案  : {fmt(ref, len(x))}")
print(f"   最大相对误差: {np.max(np.abs(y - ref)) / np.max(np.abs(ref)):.2e}")
