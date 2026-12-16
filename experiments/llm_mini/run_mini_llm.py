"""迷你 LLM 验证：低精度 FFT 参与"频域适配器"微调时，训练是否稳定。

实验设计（详见 experiments/llm_mini/README.md）：
  1. 用仓库内文本（约 0.6 MB）训练一个字节级小 GPT（4 层、d=128），保存基座；
  2. 冻结基座，在每层加一个 BCA 式"块循环"适配器：y = x + ifft(fft(x) * θ).real；
  3. 分别用 FP32 / FP16 / BF16 的 FFT 训练适配器，比较 loss 曲线、梯度与是否发散。

运行（需要 CUDA）：
    python experiments/llm_mini/run_mini_llm.py --quick     # 冒烟
    python experiments/llm_mini/run_mini_llm.py             # 正式
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lowp_fft

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "results")


# ── 数据 ────────────────────────────────────────────────────────────
def load_corpus():
    files = []
    for p in sorted(os.path.join(dp, f)
                    for dp, _, fs in os.walk(ROOT) for f in fs):
        if ".git" in p or "build" in p or "结题材料" in p:
            continue
        if os.path.splitext(p)[1].lower() in (".md", ".txt"):
            files.append(p)
    chunks = []
    for f in files:
        try:
            chunks.append(open(f, encoding="utf-8", errors="ignore").read())
        except OSError:
            pass
    text = "\n\n".join(chunks)
    data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
    n = int(len(data) * 0.9)
    return data[:n], data[n:]


def get_batch(data, block, batch, device, gen):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen)
    x = np.stack([data[i:i + block] for i in ix])
    y = np.stack([data[i + 1:i + block + 1] for i in ix])
    return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))


# ── 小 GPT（nanoGPT 风格，字节级） ──────────────────────────────────
class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, block, dropout):
        super().__init__()
        assert d % n_head == 0
        self.n_head, self.d = n_head, d
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block, block))
                             .view(1, 1, block, block))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, d, n_head, block, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head, block, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab=256, d=128, n_layer=4, n_head=4, block=64, dropout=0.1):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d, n_head, block, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.adapters = nn.ModuleList([CirculantAdapter(d) for _ in range(n_layer)])

    def forward(self, idx, precision="fp32", use_adapters=False):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        x = self.drop(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if use_adapters:
                x = x + self.adapters[i](x, precision)
        return self.head(self.ln_f(x))


# ── BCA 式块循环适配器（核心：FFT / IFFT 的低精度路径） ──────────────
def _prec_fft(x, precision):
    """x: real (..., N) → complex64。precision ∈ {fp32, fp16, bf16}。"""
    if precision == "fp32":
        return torch.fft.fft(x, dim=-1)
    xc = torch.complex(x, torch.zeros_like(x))
    return lowp_fft.fft(xc, precision=precision).to(torch.complex64)


def _prec_ifft(X, precision):
    """X: complex64 (..., N) → real。"""
    if precision == "fp32":
        return torch.fft.ifft(X, dim=-1).real
    return lowp_fft.ifft(X, precision=precision).to(torch.complex64).real


class CirculantAdapter(nn.Module):
    """y = x + block-circulant(x)，参数在频域（θ = a + ib）。"""

    def __init__(self, d, block_size=16):
        super().__init__()
        self.nb = d // block_size
        self.bs = block_size
        self.theta_r = nn.Parameter(torch.randn(self.nb, self.bs) * 0.02)
        self.theta_i = nn.Parameter(torch.zeros(self.nb, self.bs))

    def forward(self, x, precision="fp32"):
        B, T, D = x.shape
        xb = x.reshape(B * T, self.nb, self.bs)
        X = _prec_fft(xb, precision)
        theta = torch.complex(self.theta_r, self.theta_i)
        y = _prec_ifft(X * theta, precision)
        return y.reshape(B, T, D)


# ── 训练 / 评估 ─────────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def val_loss(model, data, block, batch, device, precision, n_batches=8, seed=1234):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = get_batch(data, block, batch, device, gen)
            logits = model(x, precision=precision, use_adapters=True)
            total += F.cross_entropy(logits.view(-1, 256), y.view(-1)).item()
    model.train()
    return total / n_batches


def run(args):
    os.makedirs(OUT, exist_ok=True)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    train_data, val_data = load_corpus()
    print(f"corpus: train={len(train_data)/1e6:.2f}M val={len(val_data)/1e6:.2f}M bytes")

    block, batch = args.block, args.batch
    tag = args.tag
    base_path = os.path.join(OUT, f"base{tag}.pt")

    # 1) 基座（一次训练，三种精度共用）
    set_seed(args.seed)
    model = GPT(block=block).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M")

    if os.path.exists(base_path) and not args.retrain:
        model.load_state_dict(torch.load(base_path, map_location=device))
        print("loaded base checkpoint")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        gen = torch.Generator().manual_seed(args.seed)
        t0 = time.time()
        for step in range(1, args.pretrain_steps + 1):
            x, y = get_batch(train_data, block, batch, device, gen)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 256), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0 or step == args.pretrain_steps:
                print(f"  [pretrain] step {step:4d}  loss {loss.item():.4f}  "
                      f"({time.time()-t0:.0f}s)")
        torch.save(model.state_dict(), base_path)
        print("saved base checkpoint")

    # 2) 三种精度分别微调适配器
    results = {}
    for precision in ("fp32", "fp16", "bf16"):
        set_seed(args.seed)
        model.load_state_dict(torch.load(base_path, map_location=device))
        # 微调全部参数 + 适配器（让梯度真正穿过低精度 FFT 回传）
        opt = torch.optim.AdamW(model.parameters(), lr=args.ft_lr,
                                weight_decay=0.01)
        gen = torch.Generator().manual_seed(args.seed + 1)
        losses, gnorms = [], []
        t0 = time.time()
        for step in range(1, args.finetune_steps + 1):
            x, y = get_batch(train_data, block, batch, device, gen)
            logits = model(x, precision=precision, use_adapters=True)
            loss = F.cross_entropy(logits.view(-1, 256), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            losses.append(loss.item())
            gnorms.append(gn)
            if step % 50 == 0 or step == args.finetune_steps:
                print(f"  [finetune {precision}] step {step:4d}  loss {loss.item():.4f}  "
                      f"gnorm {gn:.3f}  ({time.time()-t0:.0f}s)")
        vl = val_loss(model, val_data, block, batch, device, precision)
        tail = float(np.mean(losses[-20:]))
        res = {
            "precision": precision,
            "final_train_loss": tail,
            "val_loss": vl,
            "loss_first": losses[0],
            "loss_min": float(min(losses)),
            "gnorm_mean": float(np.mean(gnorms)),
            "any_nan": bool(any(math.isnan(v) for v in losses)),
            "steps": args.finetune_steps,
            "losses": losses,
            "gnorms": gnorms,
        }
        results[precision] = res
        print(f"== {precision}: train {tail:.4f}  val {vl:.4f}  "
              f"min {res['loss_min']:.4f}  nan={res['any_nan']}")

    with open(os.path.join(OUT, f"results{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "results": results}, f, ensure_ascii=False, indent=2)

    # 3) 画图（需要 matplotlib）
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

    print("done ->", OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ft-lr", type=float, default=1e-3)
    ap.add_argument("--pretrain-steps", type=int, default=800)
    ap.add_argument("--finetune-steps", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.quick:
        args.pretrain_steps = 30
        args.finetune_steps = 10
        args.batch = 8
    run(args)


if __name__ == "__main__":
    main()
