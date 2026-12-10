"""蝶形运算最小演示：一个蝶形到底做了什么。

用法：python scripts/butterfly_demo.py
"""

import numpy as np

BAR = "=" * 60


def butterfly(a, b, w, label):
    print(f"\n{label}")
    print(f"  输入  a = {a:.4g}   b = {b:.4g}   w = {w:.4g}")
    t = w * b
    print(f"  ① 乘：t = w·b = {t:.4g}")
    print(f"  ② 加：a + t  = {a + t:.4g}   ← 输出 1")
    print(f"  ③ 减：a − t  = {a - t:.4g}   ← 输出 2")
    return a + t, a - t


print(BAR)
print("一、最简单的蝶形：w = 1（只有加和减）")
print(BAR)
print("\n2 点 DFT 的定义：  X[0] = x0 + x1,   X[1] = x0 − x1")
x = np.array([3.0, 5.0])
print(f"输入 x = {x.tolist()}")
butterfly(x[0], x[1], 1.0, "把 x0、x1 看成一个蝶形的 a、b（w=1）")
print(f"  numpy 的 fft([3,5]) = {np.fft.fft(x).real.tolist()}")

print("\n" + BAR)
print("二、带旋转因子的蝶形：w = −i（要乘一次）")
print(BAR)
a, b, w = 2 + 1j, 4 - 3j, -1j
butterfly(a, b, w, "任意一对复数 + 一个旋转因子")
print("  注意：这就是蝶形的全部——乘一次、加一次、减一次，产出两个输出")

print("\n" + BAR)
print("三、一个蝶形真的只乘一次吗？")
print(BAR)
print("  复数乘法 (p+qi)(c+di) = (pc−qd) + (pd+qc)i  → 4 次实数乘 + 2 次加")
print("  如果分别算 a+w·b 和 a−w·b，就要乘两次；复用 t 只乘一次")

print("\n" + BAR)
print("四、N=4 的完整流程：2 个蝶形拼出 4 个输出")
print(BAR)
x = np.array([1.0, 2.0, 3.0, 4.0])
print(f"输入 x = {x.tolist()}")
A, B = x[0] + x[2], x[0] - x[2]
C, D = x[1] + x[3], x[1] - x[3]
print(f"  第 1 层（w=1，两个 2 点 DFT）：A={A}, B={B}, C={C}, D={D}")
X0, X2 = butterfly(A, C, 1.0, "蝶形 1：A、C 相加相减 → X[0]、X[2]")
X1, X3 = butterfly(B, D, -1j, "蝶形 2：B、D（D 乘 −i）→ X[1]、X[3]")
print(f"\n  拼起来 X = {[complex(v) for v in (X0, X1, X2, X3)]}")
print(f"  numpy   = {[complex(v) for v in np.fft.fft(x)]}")
