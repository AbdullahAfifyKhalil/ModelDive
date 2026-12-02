"""PyTorch reference for ModelDive's training engine (`engine::train`).

Shared by make_train1.py (fixtures) and parity_train1.py (real runs): the same network specs,
the same SplitMix64 data order, the same step loop (accumulation, clipping, warmup schedules)
and the same optimisers (torch.optim SGD / Adam / AdamW, Lion written out as in the paper).
"""
import json, math
import torch
import torch.nn as nn
import torch.nn.functional as F

MASK = (1 << 64) - 1


class Rng:
    def __init__(self, seed):
        self.s = seed & MASK

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, n):
        return self.next() % max(n, 1)

    def permutation(self, n):
        p = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.below(i + 1)
            p[i], p[j] = p[j], p[i]
        return p


def order(seed, epoch, n, shuffle=True):
    if not shuffle:
        return list(range(n))
    return Rng((seed * 1_000_003 + epoch) & MASK).permutation(n)


class Stack(nn.Module):
    """nn.Sequential-like stack from a ModelDive layer spec; parameter names `{i}.weight`."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec["layers"]
        mods = []
        for l in self.spec:
            t = l["type"]
            b = l.get("bias", True)
            if t == "linear":
                m = nn.Linear(l["in"], l["out"], bias=b)
            elif t == "conv2d":
                m = nn.Conv2d(l["in"], l["out"], l.get("k", 3), l.get("stride", 1), l.get("pad", 0), groups=l.get("groups", 1), bias=b)
            elif t == "conv1d":
                m = nn.Conv1d(l["in"], l["out"], l.get("k", 3), l.get("stride", 1), l.get("pad", 0), groups=l.get("groups", 1), bias=b)
            elif t == "layernorm":
                m = nn.LayerNorm(l["dim"])
            elif t == "embedding":
                m = nn.Embedding(l["vocab"], l["dim"])
            elif t == "lstm":
                m = nn.LSTM(l["in"], l["hidden"], batch_first=True)
            elif t == "gru":
                m = nn.GRU(l["in"], l["hidden"], batch_first=True)
            elif t == "rnn":
                m = nn.RNN(l["in"], l["hidden"], batch_first=True)
            else:
                m = nn.Identity()
            mods.append(m)
        self.layers = nn.ModuleList(mods)

    def forward(self, x):
        for l, m in zip(self.spec, self.layers):
            t = l["type"]
            if t in ("linear", "conv2d", "conv1d", "layernorm", "embedding"):
                x = m(x)
            elif t in ("lstm", "gru", "rnn"):
                x = m(x)[0]
            elif t == "relu":
                x = F.relu(x)
            elif t == "gelu":
                x = F.gelu(x)
            elif t == "gelu_tanh":
                x = F.gelu(x, approximate="tanh")
            elif t == "silu":
                x = F.silu(x)
            elif t == "tanh":
                x = torch.tanh(x)
            elif t == "sigmoid":
                x = torch.sigmoid(x)
            elif t == "maxpool":
                x = F.max_pool2d(x, l.get("k", 2), l.get("stride", l.get("k", 2)))
            elif t == "avgpool":
                x = F.avg_pool2d(x, l.get("k", 2), l.get("stride", l.get("k", 2)))
            elif t == "global_avgpool":
                x = x.mean(dim=(2, 3))
            elif t == "flatten":
                x = x.flatten(1)
            elif t == "dropout":
                pass  # parity runs keep dropout off
            elif t == "last":
                x = x[:, -1]
            else:
                raise ValueError(t)
        return x

    def named(self):
        return {k[len("layers."):]: v for k, v in self.state_dict().items()}

    def load_named(self, tensors):
        self.load_state_dict({"layers." + k: v for k, v in tensors.items()}, strict=True)


def decoder(cfg):
    from transformers import LlamaConfig, LlamaForCausalLM
    c = LlamaConfig(vocab_size=cfg["vocab_size"], hidden_size=cfg["hidden_size"], num_hidden_layers=cfg["num_hidden_layers"],
                    num_attention_heads=cfg["num_attention_heads"], num_key_value_heads=cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
                    head_dim=cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]), intermediate_size=cfg["intermediate_size"],
                    max_position_embeddings=cfg.get("max_position_embeddings", 256), rope_theta=cfg.get("rope_theta", 10000.0),
                    rms_norm_eps=cfg.get("rms_norm_eps", 1e-6), tie_word_embeddings=cfg.get("tie_word_embeddings", False),
                    hidden_act=cfg.get("hidden_act", "silu"), attention_bias=False, attn_implementation="eager")
    m = LlamaForCausalLM(c)
    return m


def factor(schedule, step, warmup, total):
    if step < warmup:
        return step / max(1, warmup)
    if schedule == "constant":
        return 1.0
    if schedule == "linear":
        return max(0.0, (total - step) / max(1, total - warmup))
    progress = (step - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                u = (b1 * m + (1 - b1) * p.grad).sign()
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def optimizer(r, params):
    k = r.get("optimizer", "adamw")
    lr = r.get("lr", 1e-3)
    wd = r.get("weight_decay", 0.01 if k == "adamw" else 0.0)
    if k == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=r.get("momentum", 0.0), nesterov=r.get("nesterov", False), weight_decay=wd)
    if k == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(r.get("beta1", 0.9), r.get("beta2", 0.999)), eps=r.get("eps", 1e-8), weight_decay=wd)
    if k == "lion":
        return Lion(params, lr=lr, betas=(r.get("beta1", 0.9), r.get("beta2", 0.99)), weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, betas=(r.get("beta1", 0.9), r.get("beta2", 0.999)), eps=r.get("eps", 1e-8), weight_decay=wd)


def train(model, r, batch_fn, n, on_step=None, on_eval=None):
    """The same loop as `Trainer::run`. batch_fn(idx) -> loss (mean over the batch)."""
    bs, accum, epochs = r.get("batch", 32), r.get("accumulation", 1), r.get("epochs", 1)
    micro = -(-n // bs)
    per_epoch = -(-micro // accum)
    total = per_epoch * epochs
    if r.get("max_steps"):
        total = min(total, r["max_steps"])
    opt = optimizer(r, model.parameters())
    clip = r.get("clip", 1.0)
    step, acc, acc_loss = 0, 0, 0.0
    losses = []
    for epoch in range(epochs):
        o = order(r.get("seed", 0), epoch, n, r.get("shuffle", True))
        for m in range(micro):
            idx = o[m * bs:(m + 1) * bs]
            loss = batch_fn(idx)
            (loss / accum).backward()
            acc_loss += loss.item()
            acc += 1
            if not (acc == accum or m + 1 == micro):
                continue
            lr = r.get("lr", 1e-3) * factor(r.get("schedule", "cosine"), step, r.get("warmup", 0), total)
            for g in opt.param_groups:
                g["lr"] = lr
            if clip and clip > 0:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
            else:
                gn = math.sqrt(sum(float((p.grad.double() ** 2).sum()) for p in model.parameters() if p.grad is not None))
            opt.step()
            opt.zero_grad(set_to_none=False)
            step += 1
            losses.append(acc_loss / acc)
            if on_step:
                on_step(step, acc_loss / acc, lr, gn)
            acc, acc_loss = 0, 0.0
            if on_eval and ((r.get("eval_every", 50) and step % r.get("eval_every", 50) == 0) or step >= total):
                on_eval(step)
            if step >= total:
                return losses
    return losses
