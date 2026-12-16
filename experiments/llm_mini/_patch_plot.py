import pathlib

p = pathlib.Path(r"D:\桌面\fft\experiments\llm_mini\run_mini_llm.py")
t = p.read_text(encoding="utf-8")
old_start = t.index("    # 3) 画图（需要 matplotlib）")
old_end = t.index("    print(\"done ->\", OUT)")
new = '''    # 3) 画图（需要 matplotlib）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def smooth(v, k=20):
            v = np.asarray(v, dtype=float)
            if len(v) < k:
                return v
            return np.convolve(v, np.ones(k) / k, mode="valid")

        plt.figure(figsize=(8, 4.2))
        for precision, color in (("fp32", "#1f77b4"), ("fp16", "#2ca02c"), ("bf16", "#ff7f0e")):
            losses = results[precision]["losses"]
            ys = smooth(losses)
            xs = np.arange(len(ys)) + (0 if len(ys) == len(losses) else 20)
            plt.plot(xs, ys, label=precision.upper(), color=color, linewidth=1.6)
        plt.xlabel("fine-tune step")
        plt.ylabel("training loss (moving avg 20)")
        plt.legend()
        plt.title("Low-precision FFT in a circulant adapter: training loss")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, f"loss_curve{tag}.png"), dpi=140)
        plt.close()
    except Exception as exc:
        print("plot skipped:", exc)

'''
t = t[:old_start] + new + t[old_end:]
p.write_text(t, encoding="utf-8")
print("patched plot section")
