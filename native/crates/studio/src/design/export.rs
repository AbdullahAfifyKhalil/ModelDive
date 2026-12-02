//! Export a design as a complete, ready-to-run PyTorch project: `model.py` (the blocks), `data.py`
//! (the same JSONL/Parquet/CSV/text readers as the app, byte or trained tokeniser), `train.py`
//! (the recipe: AdamW/SGD/Lion, warm-up + cosine, accumulation, bf16 autocast, clipping,
//! checkpoints with resume, eval), `design.json` / `recipe.json`, a SLURM script and a generic
//! cloud job spec, and `repro.json` (seed, config, data hashes, app version). Llama-style
//! language models are saved in Hugging Face layout (`config.json` + `model.safetensors`) so
//! the checkpoint opens back in the app for inspection.

use std::path::Path;

use modeldive_core::{obj, Json};

use super::{evaluate, llama_config, Design, Registry};

const LIB: &str = r#"import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Todo(nn.Module):
    """A block the exporter cannot write yet: fill in its forward (see the design's paper)."""
    def __init__(self, name):
        super().__init__()
        self.name = name

    def forward(self, x):
        raise NotImplementedError(f"block {self.name}: write its forward() in model.py")


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


def rope(x, theta=10000.0):
    b, h, t, d = x.shape
    inv = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device).float() / d)
    f = torch.outer(torch.arange(t, device=x.device).float(), inv)
    cos, sin = torch.cat([f, f], -1).cos().to(x.dtype), torch.cat([f, f], -1).sin().to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Attention(nn.Module):
    def __init__(self, d, heads, kv_heads, head_dim, bias, window, causal, use_rope):
        super().__init__()
        self.h, self.kv, self.hd, self.window, self.causal, self.use_rope = heads, kv_heads, head_dim, window, causal, use_rope
        self.q_proj = nn.Linear(d, heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(d, kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(d, kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(heads * head_dim, d, bias=bias)

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv, self.hd).transpose(1, 2)
        if self.use_rope:
            q, k = rope(q), rope(k)
        k = k.repeat_interleave(self.h // self.kv, 1)
        v = v.repeat_interleave(self.h // self.kv, 1)
        mask = None
        if self.window:
            i = torch.arange(t, device=x.device)
            mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=self.causal and mask is None)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, d, ff, glu, bias):
        super().__init__()
        self.glu = glu
        if glu:
            self.gate_proj = nn.Linear(d, ff, bias=bias)
        self.up_proj = nn.Linear(d, ff, bias=bias)
        self.down_proj = nn.Linear(ff, d, bias=bias)

    def forward(self, x):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x) if self.glu else F.gelu(self.up_proj(x))
        return self.down_proj(h)


class MoE(nn.Module):
    def __init__(self, d, ff, glu, bias, experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(d, experts, bias=False)
        self.experts = nn.ModuleList(MLP(d, ff, glu, bias) for _ in range(experts))

    def forward(self, x):
        w, idx = torch.topk(self.gate(x).softmax(-1), self.top_k, -1)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for e, mlp in enumerate(self.experts):
            sel = (idx == e)
            if sel.any():
                rows = sel.any(-1)
                out[rows] += (w * sel).sum(-1)[rows].unsqueeze(-1) * mlp(x[rows])
        return out


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, kv_heads, head_dim, ff, glu, experts, top_k, window, bias, rms, rope, causal):
        super().__init__()
        norm = (lambda: RMSNorm(d)) if rms else (lambda: nn.LayerNorm(d))
        self.input_layernorm, self.post_attention_layernorm = norm(), norm()
        self.self_attn = Attention(d, heads, kv_heads, int(head_dim), bool(bias), int(window), causal, bool(rope))
        self.mlp = MoE(d, ff, glu, bool(bias), experts, top_k) if experts > 1 else MLP(d, ff, glu, bool(bias))

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class LearnedPositions(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n, d))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        return x + self.weight[: x.shape[1]]


class PatchEmbed(nn.Module):
    def __init__(self, c, patch, dim, tokens, cls):
        super().__init__()
        self.proj = nn.Conv2d(c, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim)) if cls else None
        self.pos = nn.Parameter(torch.zeros(1, tokens, dim))

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.cls is not None:
            x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1)
        return x + self.pos


class BasicBlock(nn.Module):
    def __init__(self, c, out, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out)
        self.c2, self.b2 = nn.Conv2d(out, out, 3, 1, 1, bias=False), nn.BatchNorm2d(out)
        self.skip = nn.Sequential(nn.Conv2d(c, out, 1, stride, bias=False), nn.BatchNorm2d(out)) if stride > 1 or c != out else nn.Identity()

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class RNN(nn.Module):
    def __init__(self, kind, d, hidden):
        super().__init__()
        self.rnn = getattr(nn, kind)(d, hidden, batch_first=True)

    def forward(self, x):
        return self.rnn(x)[0]


class Last(nn.Module):
    def forward(self, x):
        return x[:, -1]


class Pool(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        return x[:, 0] if self.mode == 0 else x.mean(1)


class L2Norm(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1)


class Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(-1, -2)


class ToSequence(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        return x.permute(0, 3, 1, 2).reshape(b, w, c * h)


class Reshape(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(x.shape[0], *self.shape)


class StatsPool(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean(-1), x.std(-1)], -1)


class MelFrontend(nn.Module):
    def __init__(self, mels, hop, win):
        super().__init__()
        self.mels, self.hop, self.win = mels, hop, win

    def forward(self, x):
        import torchaudio
        m = torchaudio.functional.melscale_fbanks(self.win // 2 + 1, 0.0, 8000.0, self.mels, 16000).to(x.device)
        s = torch.stft(x, self.win, self.hop, window=torch.hann_window(self.win, device=x.device), return_complex=True).abs() ** 2
        return torch.log((s.transpose(-1, -2) @ m).transpose(-1, -2).clamp_min(1e-10))[..., : x.shape[-1] // self.hop]
"#;

/// `model.py`: the library above plus the design's `Model`.
pub fn model_py(design: &Design, reg: &Registry) -> String {
    let r = evaluate(design, reg);
    let mut s = String::from("# Written by ModelDive Build → Design. Edit freely.\n");
    s.push_str(LIB);
    if let Some(c) = llama_config(design, reg) {
        let g = |k: &str| c.get(k).map(|v| v.to_compact()).unwrap_or_default();
        s.push_str(&format!(
            r#"

class Model(nn.Module):
    """Llama-style decoder with Hugging Face parameter names (saves as LlamaForCausalLM)."""
    def __init__(self, vocab={vocab}):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, {d})
        self.layers = nn.ModuleList(DecoderLayer({d}, {h}, {kv}, {hd}, {ff}, 1, 1, 1, 0, {bias}, 1, 1, True) for _ in range({l}))
        self.norm = RMSNorm({d})
        self.lm_head = nn.Linear({d}, vocab, bias=False)
        if {tied}:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))

    def hf_state_dict(self):
        sd = {{}}
        for k, v in self.state_dict().items():
            name = ("lm_head.weight" if k == "lm_head.weight" else "model." + k)
            sd[name] = v
        return sd
"#,
            vocab = g("vocab_size"),
            d = g("hidden_size"),
            h = g("num_attention_heads"),
            kv = g("num_key_value_heads"),
            hd = g("head_dim"),
            ff = g("intermediate_size"),
            bias = if c.get("attention_bias").and_then(Json::as_bool) == Some(true) { 1 } else { 0 },
            l = g("num_hidden_layers"),
            tied = if c.get("tie_word_embeddings").and_then(Json::as_bool) == Some(true) { "True" } else { "False" },
        ));
        return s;
    }
    // A language model's vocabulary is an argument (train.py passes its tokenizer's size), and a
    // tied head shares the embedding matrix (the design counts it once).
    let emb = design.blocks.iter().position(|b| b.id == "embedding");
    let vocab = emb.and_then(|i| design.param(i, "vocab", reg)).map(|v| v as i64);
    let head_block = design.blocks.iter().rposition(|b| b.id == "lm_head");
    let tied = head_block.and_then(|i| design.param(i, "tied", reg)).is_some_and(|t| t >= 0.5);
    match vocab {
        Some(v) => s.push_str(&format!("\n\nclass Model(nn.Module):\n    def __init__(self, vocab={v}):\n        super().__init__()\n        self.blocks = nn.Sequential(\n")),
        None => s.push_str("\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.blocks = nn.Sequential(\n"),
    }
    let (mut index, mut emb_at, mut head_at) = (0usize, None, None);
    for (bi, b) in r.blocks.iter().enumerate() {
        // A block whose class is neither torch's nor in the library above becomes a stub (else model.py fails to import).
        let head = b.torch.split('(').next().unwrap_or("");
        let known = head.contains('.') || LIB.contains(&format!("class {head}("));
        let line = if b.torch.is_empty() || !known { format!("Todo('{}')", b.id) } else { b.torch.clone() };
        let shape = format!("{:?} -> {:?}", b.shape_in, b.shape_out);
        let line = match (vocab, b.id.as_str()) {
            (Some(v), "embedding") | (Some(v), "lm_head") => line.replacen(&v.to_string(), "vocab", 1),
            _ => line,
        };
        if Some(bi) == emb {
            emb_at = Some(index);
        }
        if Some(bi) == head_block {
            head_at = Some(index);
        }
        for _ in 0..b.repeat {
            s.push_str(&format!("            {line},  # {} {shape}\n", b.id));
            index += 1;
        }
    }
    s.push_str("        )\n");
    let tied_at = match (tied, emb_at, head_at) {
        (true, Some(e), Some(h)) => {
            s.push_str(&format!("        self.blocks[{h}].weight = self.blocks[{e}].weight  # tied head\n"));
            Some(h)
        }
        _ => None,
    };
    s.push_str("\n    def forward(self, x):\n        return self.blocks(x)\n\n    def hf_state_dict(self):\n        sd = self.state_dict()\n");
    if let Some(h) = tied_at {
        // safetensors refuses shared storage: the tied head is the embedding, saved once.
        s.push_str(&format!("        sd.pop(\"blocks.{h}.weight\", None)\n"));
    }
    s.push_str("        return sd\n");
    s
}

const DATA_PY: &str = r#"# Data for the exported run: the same row formats the app reads.
import json, os, random
import torch


def rows(path, limit=10**9):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        yield {"text": open(path, encoding="utf-8").read()}
    elif ext == ".parquet":
        import pyarrow.parquet as pq
        yield from pq.read_table(path).to_pylist()[:limit]
    elif ext == ".csv":
        import csv
        yield from list(csv.DictReader(open(path, encoding="utf-8")))[:limit]
    else:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                if line.strip():
                    yield json.loads(line)


def text_of(r):
    if "messages" in r:
        return "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in r["messages"])
    if "instruction" in r:
        return f"{r['instruction']}\n{r.get('input', '')}\n{r.get('output', '')}"
    if "prompt" in r and "completion" in r:
        return r["prompt"] + r["completion"]
    for k in ("text", "content", "document"):
        if k in r:
            return r[k]
    return " ".join(str(v) for v in r.values())


class Tok:
    """Bytes, or a tokenizer.json trained in the app (Hugging Face `tokenizers`)."""
    def __init__(self, path=None):
        self.hf = None
        if path:
            from tokenizers import Tokenizer
            self.hf = Tokenizer.from_file(path)

    def encode(self, s):
        return self.hf.encode(s).ids if self.hf else list(s.encode("utf-8"))

    @property
    def vocab(self):
        return self.hf.get_vocab_size() if self.hf else 256


def token_windows(path, seq_len, tok, val_fraction=0.05, seed=0):
    ids = []
    for r in rows(path):
        ids.extend(tok.encode(text_of(r)))
    ids = torch.tensor(ids, dtype=torch.long)
    n = (len(ids) - 1) // seq_len
    x = ids[: n * seq_len].view(n, seq_len)
    y = ids[1 : n * seq_len + 1].view(n, seq_len)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    k = max(1, int(n * val_fraction))
    return (x[perm[k:]], y[perm[k:]]), (x[perm[:k]], y[perm[:k]])


def table(path, label="label", val_fraction=0.1, seed=0):
    rs = list(rows(path))
    feats = [k for k in rs[0] if k != label]
    x = torch.tensor([[float(r[k]) for k in feats] for r in rs])
    y = torch.tensor([int(r[label]) for r in rs])
    random.Random(seed).shuffle(idx := list(range(len(rs))))
    k = max(1, int(len(rs) * val_fraction))
    return (x[idx[k:]], y[idx[k:]]), (x[idx[:k]], y[idx[:k]])
"#;

fn train_py(lm: bool, recipe: &Json) -> String {
    let g = |k: &str| recipe.get(k).map(|v| v.to_compact()).unwrap_or_else(|| "None".into());
    format!(
        r#"# Training for the exported design. Run: python train.py --data DATA [--tokenizer tokenizer.json] [--resume ckpt.pt]
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from model import Model
import data

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--tokenizer", default=None)
p.add_argument("--out", default="run")
p.add_argument("--resume", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
a = p.parse_args()
R = json.load(open("recipe.json"))
torch.manual_seed(R.get("seed", 0))
os.makedirs(a.out, exist_ok=True)
LM = {lm}
if LM:
    tok = data.Tok(a.tokenizer)
    seq = json.load(open("design.json"))["input"][0]
    (xt, yt), (xv, yv) = data.token_windows(a.data, seq, tok, seed=R.get("seed", 0))
    model = Model(vocab=tok.vocab) if "vocab" in Model.__init__.__code__.co_varnames else Model()
else:
    (xt, yt), (xv, yv) = data.table(a.data)
    shape = json.load(open("design.json"))["input"]
    if len(shape) > 1:
        # Table rows are flat features; the design's first block wants its input shape (e.g. [1, 28, 28]).
        xt, xv = xt.view(len(xt), *map(int, shape)), xv.view(len(xv), *map(int, shape))
    model = Model()
model.to(a.device)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
groups = [{{"params": decay, "weight_decay": R.get("weight_decay", 0.0)}}, {{"params": no_decay, "weight_decay": 0.0}}]
opt_name = R.get("optimizer", "adamw")
if opt_name == "sgd":
    opt = torch.optim.SGD(groups, lr=R["lr"], momentum=0.9, nesterov=True)
elif opt_name == "adam8bit" or R.get("optimizer_8bit"):
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(groups, lr=R["lr"])
else:
    opt = torch.optim.AdamW(groups, lr=R["lr"], betas=(0.9, 0.95 if LM else 0.999))
steps, warm, accum, batch = R["steps"], R.get("warmup", 0), R.get("accumulation", 1), R["batch"]
def lr_at(s):
    if s < warm:
        return R["lr"] * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return R["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q))) if R.get("schedule", "cosine") == "cosine" else R["lr"]
start = 0
if a.resume:
    ck = torch.load(a.resume, map_location=a.device)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["step"]
amp = torch.autocast(device_type=a.device.split(":")[0], dtype=torch.bfloat16, enabled=R.get("precision", "bf16") != "fp32" and a.device != "cpu")
def loss_of(x, y):
    with amp:
        out = model(x.to(a.device))
    y = y.to(a.device)
    return F.cross_entropy(out.float().reshape(-1, out.shape[-1]), y.reshape(-1)) if out.dim() > 1 else F.mse_loss(out.float(), y.float())
log = open(os.path.join(a.out, "log.jsonl"), "a")
g = torch.Generator().manual_seed(R.get("seed", 0))
t0 = time.time()
for s in range(start, steps):
    for pg in opt.param_groups:
        pg["lr"] = lr_at(s)
    for _ in range(accum):
        i = torch.randint(0, len(xt), (batch,), generator=g)
        (loss_of(xt[i], yt[i]) / accum).backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), R.get("clip", 1.0) or 1e9)
    opt.step(); opt.zero_grad(set_to_none=True)
    rec = {{"step": s + 1, "loss": loss_of(xt[i], yt[i]).item() if s % 10 == 0 else None, "lr": lr_at(s), "grad_norm": float(gn), "seconds": time.time() - t0}}
    if (s + 1) % R.get("eval_every", 100) == 0 or s + 1 == steps:
        with torch.no_grad():
            rec["val_loss"] = loss_of(xv[:256], yv[:256]).item()
        print(rec, flush=True)
    log.write(json.dumps(rec) + "\n"); log.flush()
    if R.get("checkpoint_every") and (s + 1) % R["checkpoint_every"] == 0:
        torch.save({{"model": model.state_dict(), "opt": opt.state_dict(), "step": s + 1}}, os.path.join(a.out, f"step-{{s + 1:06d}}.pt"))
# Final weights, in Hugging Face layout when the design is Llama-style (opens back in ModelDive).
from safetensors.torch import save_file
save_file({{k: v.contiguous() for k, v in model.hf_state_dict().items() if not (k == "lm_head.weight" and getattr(model, "embed_tokens", None) is not None and model.lm_head.weight is model.embed_tokens.weight)}}, os.path.join(a.out, "model.safetensors"))
if os.path.exists("config.json"):
    cfg = json.load(open("config.json")); cfg["vocab_size"] = tok.vocab if LM else cfg.get("vocab_size")
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
if LM and a.tokenizer:
    import shutil; shutil.copy(a.tokenizer, os.path.join(a.out, "tokenizer.json"))
elif LM and os.path.exists("config.json"):
    # Byte-level ids (data.Tok without a tokenizer): a 256-entry byte-level BPE with no merges, so the
    # run opens in ModelDive and encodes exactly as training did.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    k = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + k); k += 1
    vocab = {{chr(c): b for b, c in zip(bs, cs)}}
    tj = {{"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
          "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}},
          "post_processor": None, "decoder": {{"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}},
          "model": {{"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None, "end_of_word_suffix": None,
                    "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": []}}}}
    json.dump(tj, open(os.path.join(a.out, "tokenizer.json"), "w"))
print("done", steps, "steps; weights in", a.out)
# recipe used: lr={lr} batch={batch} steps={steps}
"#,
        lm = if lm { "True" } else { "False" },
        lr = g("lr"),
        batch = g("batch"),
        steps = g("steps"),
    )
}

/// Writes the project folder; returns the files written.
pub fn write_project(dir: &Path, design: &Design, reg: &Registry, recipe: &Json, dataset: &str) -> Result<Json, String> {
    let r = evaluate(design, reg);
    if !r.ok() {
        return Err(format!("Fix the design first: {}", r.errors[0]));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let lm = design.input.len() == 1 && design.blocks.first().is_some_and(|b| b.id == "embedding");
    let mut files: Vec<(&str, String)> = vec![
        ("model.py", model_py(design, reg)),
        ("data.py", DATA_PY.to_string()),
        ("train.py", train_py(lm, recipe)),
        ("design.json", design.to_json().to_pretty()),
        ("recipe.json", recipe.to_pretty()),
        ("requirements.txt", "torch>=2.2\nsafetensors\ntokenizers\npyarrow\n# optional: bitsandbytes (8-bit optimiser), torchaudio (audio front end)\n".into()),
    ];
    if let Some(c) = llama_config(design, reg) {
        files.push(("config.json", c.to_pretty()));
    }
    let steps = recipe.get("steps").and_then(Json::as_i64).unwrap_or(1000);
    let costs = super::estimate::costs(design, &r, recipe);
    let gb = (costs.get("train_memory_bytes").and_then(Json::as_f64).unwrap_or(0.0) / 1e9).ceil().max(8.0);
    let data_name = Path::new(dataset).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "data.jsonl".into());
    files.push(("job.slurm", format!("#!/bin/bash\n#SBATCH --job-name={name}\n#SBATCH --gres=gpu:1\n#SBATCH --mem={mem}G\n#SBATCH --time=24:00:00\n#SBATCH --output=%x-%j.out\n# Spot/pre-emption: requeue and resume from the latest checkpoint.\n#SBATCH --requeue\nset -e\npip install -r requirements.txt\nLAST=$(ls run/step-*.pt 2>/dev/null | tail -1)\npython train.py --data {data} --out run ${{LAST:+--resume $LAST}}\n", name = design.name, mem = (gb * 1.5).ceil() as i64, data = data_name)));
    files.push(("cloud_job.json", obj! { "name" => design.name.as_str(), "image" => "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime", "command" => format!("pip install -r requirements.txt && python train.py --data {data_name} --out run"),
        "gpu" => if gb > 40.0 { "H100-80GB" } else if gb > 20.0 { "A100-40GB" } else { "L4-24GB" }, "min_gpu_memory_gb" => gb, "steps" => steps, "files" => Json::Array(vec![Json::from("."), Json::from(data_name.as_str())]),
        "note" => "Generic spec: copy the fields into your provider's job form or CLI (RunPod, Lambda, Modal, SageMaker, Vertex)." }.to_pretty()));
    let data_hash = super::data::file_hash(Path::new(dataset)).unwrap_or_default();
    files.push(("repro.json", obj! { "app" => format!("ModelDive {}", env!("CARGO_PKG_VERSION")), "seed" => recipe.get("seed").cloned().unwrap_or(Json::from(0)), "design" => design.to_json(),
        "recipe" => recipe.clone(), "dataset" => dataset, "dataset_fnv1a64" => data_hash.as_str(), "params" => super::num(r.params) }.to_pretty()));
    files.push(("README.md", format!("# {name}\n\nExported from ModelDive (Build → Design). {params:.2}M parameters.\n\n```\npip install -r requirements.txt\npython train.py --data {data}\n```\n\nCluster: `sbatch job.slurm`. Cloud: see `cloud_job.json`. Resume: `--resume run/step-000500.pt`.\n{back}\n", name = design.name, params = r.params / 1e6, data = data_name,
        back = if llama_config(design, reg).is_some() { "\nThe run writes `run/config.json` + `run/model.safetensors` in Hugging Face Llama layout: open the `run` folder in ModelDive to inspect, benchmark and convert it." } else { "" })));
    for (name, body) in &files {
        std::fs::write(dir.join(name), body).map_err(|e| format!("{name}: {e}"))?;
    }
    let todo = r.blocks.iter().filter(|b| b.torch.is_empty() || b.torch.starts_with("Todo(") || { let h = b.torch.split('(').next().unwrap_or(""); !h.contains('.') && !LIB.contains(&format!("class {h}(")) }).map(|b| Json::from(b.id.as_str())).collect::<Vec<_>>();
    Ok(obj! { "folder" => dir.to_string_lossy().to_string(), "files" => Json::Array(files.iter().map(|f| Json::from(f.0)).collect()), "blocks_to_write_by_hand" => Json::Array(todo), "hf_layout" => llama_config(design, reg).is_some() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_projects() {
        let reg = Registry::builtin();
        let dir = std::env::temp_dir().join(format!("md-export-{}", std::process::id()));
        for id in ["tiny_llm", "mnist_cnn", "vit_b16"] {
            let d = reg.template(id).unwrap().design.clone();
            let recipe = super::super::estimate::recipe_defaults(&d);
            let out = write_project(&dir.join(id), &d, &reg, &recipe, "data.jsonl").unwrap();
            assert!(dir.join(id).join("train.py").exists());
            let model = std::fs::read_to_string(dir.join(id).join("model.py")).unwrap();
            match id {
                "tiny_llm" => {
                    assert!(model.contains("self.embed_tokens = nn.Embedding(vocab, 128)"));
                    assert!(dir.join(id).join("config.json").exists());
                }
                "mnist_cnn" => assert!(model.contains("nn.Conv2d(1, 32, 3, stride=1, padding=1, groups=1, dilation=1, bias=True)"), "{model}"),
                _ => assert!(model.contains("PatchEmbed(3, 16, 768, tokens=197, cls=1)"), "{model}"),
            }
            assert_eq!(out.get("hf_layout").and_then(Json::as_bool), Some(id == "tiny_llm"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
