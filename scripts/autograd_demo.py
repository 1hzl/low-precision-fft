"""从零看懂 autograd：六个可以跑的小例子。

用法：python scripts/autograd_demo.py
每一步都先给"手算答案"，再让 PyTorch 算，对照着看。
"""

import torch


def title(t):
    print("\n" + "=" * 66)
    print(t)
    print("=" * 66)


title("例 1：一个数的运算  y = 2x, loss = y^2")
x = torch.tensor(3.0, requires_grad=True)
y = 2 * x
loss = y * y
loss.backward()
print("x = 3 → y = 2x = 6 → loss = y² = 36")
print("手算：dloss/dx = dloss/dy × dy/dx = 2y × 2 = 2×6×2 = 24")
print("PyTorch 算的 x.grad =", float(x.grad))
print("→ 梯度就是「x 变一点点，loss 会变多少」")

title("例 2：两个算子串起来，链式法则就是相乘")
x = torch.tensor(3.0, requires_grad=True)
y = 2 * x
z = y * y
z.backward()
print("x →(乘2)→ y →(平方)→ z")
print("手算：dz/dx = dz/dy × dy/dx = (2y) × (2) = 12 × 2 = 24")
print("PyTorch 算的 x.grad =", float(x.grad))

title("例 3：手算 2 点 FFT 的反向")
x = torch.tensor([1.0 + 0j, 3.0 + 0j], requires_grad=True)
y = torch.fft.fft(x)
print("输入 x = [1, 3]")
print("FFT 的定义（N=2）：y0 = x0 + x1，y1 = x0 - x1")
print("所以 y =", [complex(v).real for v in y.tolist()])
loss = (y.abs() ** 2).sum()
print("loss = |4|² + |-2|² = 16 + 4 = 20")
loss.backward()
print("\n手算：loss = (x0+x1)² + (x0-x1)² = 2x0² + 2x1²")
print("      ∂loss/∂x0 = 4x0 = 4      ∂loss/∂x1 = 4x1 = 12")
print("PyTorch 算的 x.grad =", [complex(v).real for v in x.grad.tolist()])

title("例 4：为什么说「FFT 的反向 = 逆变换」")
g = torch.tensor([8.0 + 0j, -4.0 + 0j])
print("loss 对输出的梯度 g = 2y* = [8, -4]")
back = 2 * torch.fft.ifft(g)          # N=2，所以乘 2
print("2 × ifft(g) =", [complex(v).real for v in back.tolist()])
print("正好等于例 3 的 x.grad = [4, 12]")
print("→ 反向不需要新算法，把「正变换」换成「逆变换」再乘 N 就行")

title("例 5：自定义算子不写 backward，图就断了")
class FakeFFT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.fft.fft(x).detach()   # 假装是 C++ kernel，PyTorch 不知道里面干了什么

x = torch.tensor([1.0 + 0j, 3.0 + 0j], requires_grad=True)
y = FakeFFT.apply(x)
print("y.requires_grad =", y.requires_grad, "  y.grad_fn =", y.grad_fn)
try:
    (y.abs() ** 2).sum().backward()
except RuntimeError as exc:
    print("backward 报错：", str(exc)[:72], "...")
print("→ 计算图在这里断了，梯度传不回 x")

title("例 6：把 backward 补上就通了")
class RealFFT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.fft.fft(x)

    @staticmethod
    def backward(ctx, g):
        # conj(FFT(conj(g))) = N × ifft(g)，和例 3、例 4 对得上
        return torch.fft.fft(g.conj()).conj()

x = torch.tensor([1.0 + 0j, 3.0 + 0j], requires_grad=True)
y = RealFFT.apply(x)
(y.abs() ** 2).sum().backward()
print("x.grad =", [complex(v).real for v in x.grad.tolist()])
print("和 torch.fft 自己算的 [4, 12] 一致 → 梯度通了")

print("\n" + "=" * 66)
print("这就是项目 _autograd.py 里 FFTFP16.forward / backward 的全部内容：")
print("  forward  → 调底层 FFT，记下 N")
print("  backward → 用「共轭 + 一次 FFT」把梯度传回去")
print("=" * 66)
