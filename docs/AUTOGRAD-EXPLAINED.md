# autograd 详解：为什么训练必须有 backward

> 对应 [`BEGINNER-GUIDE.md`](BEGINNER-GUIDE.md) 第 2.5 节。
> 本文回答三个问题：训练到底在做什么？自定义算子为什么会"断"？项目是怎么补上的？

---

## 0. 先看这个：大白话版（不懂任何名词也能看）

### 一个比喻：蒙眼调音

想象一台有 100 个旋钮的音响，你**被蒙住眼睛**：

- 你能听到"当前声音离目标差多少"——这个差距就是 **loss**
- 但你不知道每个旋钮是干什么的
- 你需要有人告诉你：**"第 3 个旋钮往右拧一点会明显变好；第 7 个几乎没影响"**

这个"每个旋钮往哪拧、影响多大"，就是 **梯度**；算出它的过程，就是 **反向传播**。

没人告诉你会怎样？你只能瞎拧，永远调不好——这就是"没有 backward 就训不了"。

### 名词对照表

| 名词 | 大白话 | 在本项目里 |
|---|---|---|
| 训练 training | 反复拧旋钮，让结果越来越接近目标 | 用 BCA adapter 微调 LLM |
| 参数 parameter | 可调的旋钮（一堆数字） | adapter 里的权重 |
| 前向 forward | 按当前旋钮位置算一遍结果 | 调 FFT 得到频域结果 |
| 损失 loss | 结果离目标差多少（一个数） | 训练目标函数 |
| 梯度 gradient | 每个旋钮"往哪拧、影响多大" | ∂loss/∂w |
| 反向传播 backprop | 从 loss 倒推每个旋钮的梯度 | `autograd` 干的事 |
| 算子 operator | 流水线上的一道工序 | FFT 就是一道工序 |
| 封装 wrap | 把底层代码包成 Python 能直接调的函数 | `lowp_fft.fft()` 包住 cuFFT |
| **backward** | **这道工序的"反向规则"**：怎么把梯度传回上一层 | `_autograd.py` 里的函数 |
| autograd | PyTorch 的"自动倒推"系统 | `torch.autograd` |
| LLM 微调 fine-tuning | 拿现成大模型，只调一小部分参数适配新任务 | 项目目标场景 |
| adapter | 插进模型里的小模块，参数很少 | BCA |

### 那句话翻译成人话

> 原文：训练神经网络要"反向传播求梯度"。PyTorch 的 torch.fft 自带梯度；项目封装的新算子也必须实现 backward，否则没法放进训练流程。这是"能用于 LLM 微调"的前提。

**人话版**：

1. 训练模型时，系统需要知道**每一步运算该怎么把"敏感度"传回去**（否则调不了参）
2. PyTorch 自带的 FFT 已经写好了这条规则
3. 我们包装的 FFT 是**新的**，规则得自己补
4. 不补，这个 FFT 只能"算结果"（推理），不能"调参数"（训练）
5. 而 LLM 微调恰恰是"调参数"，所以不补就用不上

### 补的是什么（就两个函数）

```python
def forward(...):   # 正常算：拿输入，算出输出
def backward(...):  # 补的规则：拿"输出上的敏感度"，算出"输入上的敏感度"
```

---

## 1. 训练神经网络的四步

```
① 前向：x → (一层层算子) → 预测 ŷ
② 算损失：loss = 距离(ŷ, 真值)
③ 反向：求 loss 对每个参数的梯度 ∂loss/∂w
④ 更新：w ← w - 学习率 × 梯度
```

**②③④ 循环几万次**，模型就慢慢学好了。

关键在第 ③ 步：模型可能有几亿个参数，手推每个参数的导数是不可能的。PyTorch 的 `autograd` 就是干这个的——你只管写前向，它自动帮你算梯度。

---

## 2. autograd 是怎么做到的

前向时，每做一次运算，PyTorch 就在后台记一笔：

```
x ──fft──▶ y ──abs──▶ a ──sum──▶ loss
     ↑          ↑        ↑
   记下来      记下来    记下来
```

形成一个"计算图"。反向时从 `loss` 开始，沿着图倒着走，每一步用**链式法则**把梯度传回去：

```
∂loss/∂x = ∂loss/∂a · ∂a/∂y · ∂y/∂x
                          ↑
                    这一步需要 fft 的导数
```

**每个算子必须告诉 PyTorch 两件事**：前向怎么算、反向怎么把传来的梯度变成输入的梯度。

内置算子（`+`、`matmul`、`torch.fft.fft`）都写好了这条规则；**你自己写的算子如果没写，计算图到这里就断了**。

---

## 3. 断了会怎样

不是报错，而是**更隐蔽的失败**：梯度变成 `None`，参数永远不更新，训练看起来在跑、loss 却不动。

项目里的 fp8 路径就是这样（它走 NumPy 往返，计算图断开）：

```python
x = torch.randn(16, dtype=torch.complex64, device="cuda", requires_grad=True)
y = lowp_fft.fft(x.cpu(), precision="fp8").cuda()
y.abs().pow(2).sum().real.backward()
# RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

**所以 fp8 目前只能做推理/分析，不能参与训练。** 这是必须知道的边界。

---

## 4. 项目是怎么补上的

在 `lowp_fft/_autograd.py` 里，为每种精度写了 `torch.autograd.Function` 子类：

```python
class FFTFP16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(...)      # 记下反向需要的东西（这里只存了 N）
        return _ext.fft_fp16_forward(x) # 调 cuFFT 扩展

    @staticmethod
    def backward(ctx, grad_out):
        ...                             # 把 grad_out 变成对 x 的梯度
        return grad_x
```

然后在 API 里判断：**需要梯度时才走这个类，纯推理就直接调底层函数**（省掉记录计算图的开销）：

```python
if torch.is_grad_enabled():
    result = FFTFP16.apply(contig)     # 训练：带反向
else:
    result = _ext.fft_fp16_forward(contig)  # 推理：更快
```

这就是代码里 `torch.is_grad_enabled()` 分支的来历。

---

## 5. FFT 的导数是什样的

好消息：**FFT 是线性运算**（`FFT(a·x + b·y) = a·FFT(x) + b·FFT(y)`），所以它的导数就是一个固定的线性变换，不需要存中间结果。

坏消息：要用"转置"而不是普通导数。

设 `y = F x`（F 是 DFT 矩阵）。对实数是 `∂y/∂x = F`，反向就是乘 `Fᵀ`。复数要用**共轭转置** `Fᴴ`，而 DFT 矩阵有个漂亮的性质：

```
Fᴴ = N · (未归一化的逆 DFT)
```

翻译成人话：**FFT 的反向就是"逆 FFT 再乘 N"**。所以理论上：

```
grad_x = N × ifft(grad_y)
```

实际实现不用真的乘 N，而是用一个等价技巧（见下节），因为这样可以直接复用同一个 FFT 内核。

---

## 6. 那个"共轭技巧"是什么

PyTorch 对复数的梯度有一套自己的约定（Wirtinger 微积分）。为了不陷进数学，只需要记住结论：

```
FFT 的反向 = conj( FFT( conj(grad) ) )
```

也就是：**先把梯度取共轭 → 做一次正向 FFT → 再取共轭**。为什么对？

```
conj( FFT( conj(g) ) )ₙ = conj( Σₖ conj(gₖ)·e^(-2πikn/N) )
                        = Σₖ gₖ·e^(+2πikn/N)
                        = N × ifft(g)ₙ
```

正好就是上一节要的 `N × ifft(grad)`。**好处是反向只需要"正向 FFT"一个内核**，不用再写一个逆变换实现。

项目里的代码就是这么写的（`_autograd.py`）：

```python
grad = grad_output.to(torch.complex64).conj()
grad = torch.fft.fft(grad, n=ctx._saved_n, norm="backward")
return grad.conj().to(grad_output.dtype)
```

---

## 7. 项目里的三个实现细节（也是三个妥协）

### 7.1 反向用的是 FP32，不是半精度

`_autograd.py` 的注释写得很清楚：扩展在 autograd 的 backward 里调 cuFFT 会撞上 CUDA stream 冲突（错误码 6 / `CUFFT_EXEC_FAILED`），所以**反向统一走 `torch.fft`（FP32）**。

含义：
- 训练时**前向**是半精度，**反向**是全精度
- 好处是梯度准（实测与全精度梯度差 7e-4，属于 FP16 量级）
- 坏处是"训练全程低精度"的收益打了折扣——显存和算力只省了前向那一半

这是诚实要说的点，答辩被问"训练真的省了吗"就这么答。

### 7.2 没有梯度需求时走快路径

`torch.is_grad_enabled()` 为假（推理、`torch.no_grad()`、`eval()`）时，直接调扩展，不构造计算图。这是纯性能优化，不影响结果。

### 7.3 fp8 没有梯度

见第 3 节：NumPy 往返断开了计算图。**目前 fp8 只能推理**，要做训练得把 BFP 算法搬到 torch 张量上，或者给 CUDA kernel 写 autograd。

---

## 8. 怎么验证梯度是对的

标准做法是 **gradcheck**：用数值微分（`(f(x+ε)-f(x-ε))/2ε`）去对解析梯度。

但半精度有个天然问题：ε 太小会被量化噪声淹没，ε 太大又逼近非线性区，所以**半精度下 gradcheck 不可靠**。项目里的处理是：

- 2 个 gradcheck 用例标记为 skip（`FP16 gradcheck non-deterministic`）
- 改用**与 FP32 梯度对比**的方式验证：同样的输入，分别用 `torch.fft` 和 `lowp_fft(..., precision="fp16")` 求梯度，看相对差

实测（本机，N=16）：

```
torch.fft   梯度范数 137.900
lowp fp16   梯度范数 137.869
相对差              7.0e-4     ← FP16 量级，正常
```

这就是 `tests/test_autograd.py` 里 `gradient_vs_fp32` 那类测试的意义。

---

## 9. 一句话总结

> **训练 = 前向 + 反向；反向要求每个算子提供"梯度怎么传回去"的规则。自己写的算子不写 backward，计算图就断在这里，参数永远学不动。项目用 `torch.autograd.Function` 给 FP16/BF16 补上了这条规则（反向用 FP32 保证正确），而 fp8 目前还没有梯度、只能推理。**

---

## 10. 自己动手（30 秒）

```python
import torch, lowp_fft

x = torch.randn(64, dtype=torch.complex64, device="cuda", requires_grad=True)
y = lowp_fft.fft(x, precision="fp16")     # 前向：半精度
y.abs().pow(2).sum().real.backward()      # 反向：自动求梯度
print(x.grad)                             # 有值 → autograd 打通了
```

把 `precision="fp16"` 换成 `"fp8"`，你会看到 `RuntimeError: does not require grad`——那就是"计算图断了"的样子。

---

## 11. 六个可以跑的例子（建议先跑这个）

```powershell
python scripts\autograd_demo.py
```

脚本按"先给手算答案、再让 PyTorch 算"的方式走六步：

| 例子 | 内容 | 结果 |
|---|---|---|
| 1 | `y = 2x, loss = y²`，x=3 | 梯度 24（= 2y × 2） |
| 2 | 两个算子串联 | 链式法则就是"相乘"：12 × 2 = 24 |
| 3 | **手算 2 点 FFT**：`y0=x0+x1, y1=x0-x1`，x=[1,3] | loss=20，梯度 [4, 12] |
| 4 | 把输出梯度 [8, −4] 做一次 `2×ifft` | 得到 [4, 12]，**和例 3 一样** |
| 5 | 自定义算子不写 backward | 报错：`You must implement either the backward or vjp method...` |
| 6 | 补上 `conj(FFT(conj(g)))` | 梯度 [4, 12]，通了 |

例 3 和例 4 是全文的核心：

```
FFT 前向：   x=[1,3]  ──FFT──▶  y=[4,-2]
反向：       g=[8,-4] ──2×ifft──▶ [4,12] = x.grad
```

**也就是说：FFT 的反向 = 把"正变换"换成"逆变换"，再乘 N。** 不需要新算法。

例 5 的报错就是"计算图断了"最直白的样子——项目里 fp8 路径（NumPy 往返）也是同样的下场。
