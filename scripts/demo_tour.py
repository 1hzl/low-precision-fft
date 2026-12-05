"""十分钟看懂这个项目：跑一遍，看到全部成果。

用法（在项目根目录）：
    python scripts/demo_tour.py

它会把四种精度各跑一遍，打印"误差有多大、快不快"，并解释你看到的东西。
不需要看懂代码，跟着输出读就行。
"""

import time
import warnings

import torch

import lowp_fft

warnings.simplefilter("ignore", UserWarning)

BAR = "=" * 72


def sqnr_db(approx, ref):
    """信噪比：越大越准。60 dB ≈ 误差是信号的千分之一。"""
    approx = approx.to(torch.complex128)
    signal = (ref.abs() ** 2).sum()
    noise = ((approx - ref).abs() ** 2).sum()
    return float(10 * torch.log10(signal / noise))


def bench(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return (time.perf_counter() - t0) / reps * 1e6  # 微秒


def main():
    print(BAR)
    print("低精度 FFT 项目 · 十分钟导览")
    print(BAR)

    # ── 0. 环境 ────────────────────────────────────────────────────
    print("\n[0] 这台机器的情况")
    print(f"    PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(f"    GPU: {torch.cuda.get_device_name(0)}  (sm_{cap[0]}{cap[1]})")
    else:
        print("    GPU: 不可用（只看 CPU 部分）")
    try:
        from lowp_fft import cpu as cpu_backend
        print(f"    CPU 内核: {'可用' if cpu_backend.available() else '不可用'}"
              f"（向量宽度 {cpu_backend.simd_width()}）")
    except Exception:
        print("    CPU 内核: 未构建")

    # ── 1. 一个信号，四种精度 ──────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 1024
    torch.manual_seed(0)
    x = torch.randn(n, dtype=torch.complex64, device=device)
    reference = torch.fft.fft(x.to(torch.complex128))  # 双精度"标准答案"

    print(f"\n[1] 同一个 {n} 点信号，用四种精度做 FFT，和标准答案比")
    print(f"    {'精度':6s} {'输出 dtype':22s} {'准确度 SQNR':>12s} {'耗时':>10s}")
    rows = []
    for mode in ("fp32", "fp16", "bf16"):
        kw = {} if mode == "fp32" else {"precision": mode}
        out = lowp_fft.fft(x, **kw)
        us = bench(lambda: lowp_fft.fft(x, **kw))
        rows.append((mode, str(out.dtype), sqnr_db(out, reference), us))
        print(f"    {mode:6s} {str(out.dtype):22s} {rows[-1][2]:9.1f} dB {us:9.1f} us")

    # fp8 走 CPU 上的纯 Python 原型，慢，所以只算一次
    out8 = lowp_fft.fft(x[:256].cpu(), precision="fp8")
    ref8 = torch.fft.fft(x[:256].cpu().to(torch.complex128))
    print(f"    {'fp8':6s} {str(out8.dtype):22s} {sqnr_db(out8, ref8):9.1f} dB "
          f"{'(CPU 原型)':>10s}")

    print("\n    怎么读这张表：")
    print("    · fp32 是「标准答案」，135 dB 左右，误差可以忽略")
    print("    · fp16 60 dB  ≈ 误差是信号的 0.1%，大多数信号处理够用")
    print("    · bf16 53 dB  ≈ 0.2%，但表示范围大，不容易溢出")
    print("    · fp8  21 dB  ≈ 误差 9%，只能做粗分析（这是本项目的创新点，也是局限）")

    # ── 2. 往返变换：fft 再 ifft 能不能还原 ────────────────────────
    print("\n[2] 往返一次：x → FFT → IFFT，看能不能还原")
    for mode in ("fp16", "fp8"):
        y = lowp_fft.fft(x, precision=mode) if mode == "fp16" else \
            lowp_fft.fft(x[:256].cpu(), precision="fp8")
        back = lowp_fft.ifft(y, precision=mode)
        if mode == "fp16":
            err = float((back.real - x.real).abs().max())
            print(f"    {mode}: 最大误差 {err:.4f}（原信号幅度约 3）")
        else:
            src = x[:256].cpu()
            err = float((back - src).abs().max())
            print(f"    {mode}: 最大误差 {err:.4f}（原信号幅度约 3）")

    # ── 3. CPU 路径 ────────────────────────────────────────────────
    print("\n[3] CPU 上也有自己的实现（不用 GPU）")
    xc = torch.randn(4, 512, dtype=torch.complex64)
    try:
        y_cpu = lowp_fft.fft(xc, precision="fp16")
        ref_cpu = torch.fft.fft(xc.to(torch.complex128))
        print(f"    CPU fp16: dtype={y_cpu.dtype}  SQNR={sqnr_db(y_cpu, ref_cpu):.1f} dB")
        print("    有意思的是：CPU 版比 GPU 版还准（70 dB vs 60 dB），")
        print("    因为运算是 32 位、只有存储用 16 位；GPU 的 cuFFT 是 16 位累加。")
    except Exception as exc:  # pragma: no cover
        print(f"    CPU 路径不可用: {exc}")

    # ── 4. 这个项目到底做了什么 ────────────────────────────────────
    print("\n[4] 你刚才看到的四个数字，分别对应四条技术路线")
    print("    fp32  → 直接用 torch.fft（基线，用来对照）")
    print("    fp16  → 调用 NVIDIA cuFFT 的半精度接口（PyTorch 本身不暴露，我们自己封装）")
    print("    bf16  → 同上，另一种半精度格式（范围大、精度低）")
    print("    fp8   → cuFFT 不支持，我们自己写的'块浮点'算法（本项目原创部分）")

    # ── 5. 下一步看什么 ────────────────────────────────────────────
    print("\n[5] 想继续了解，按这个顺序读")
    print("    1) README.md                      —— 项目是干什么的、怎么装")
    print("    2) docs/BEGINNER-GUIDE.md         —— 你正在读的这份之外的概念讲解")
    print("    3) docs/PROJECT-SUMMARY.md        —— 全部成果、数据、问题（最重要）")
    print("    4) DESIGN.md                      —— 为什么这样设计")
    print("    5) STATUS.md                      —— 现在做到哪了")
    print(BAR)


if __name__ == "__main__":
    main()
