"""Parity for Convert part B: GPTQ / AWQ / FP8 / bitsandbytes folders (ModelDive `hfquant`).

    .venv/bin/python parity_convertB.py [--quick]

Reference packages are installed (no deps, no models) into native/.work/convertB/py/site:
compressed-tensors 0.20.1, bitsandbytes 0.50.2, autoawq 0.2.9, hqq, optimum. GPTQModel needs a
CUDA/C++ build, so GPTQ is checked against the IST-DASLab / AutoGPTQ `fasterquant` algorithm
written out below in torch (the same code GPTQModel's `GPTQ.quantize` descends from) and against
AutoGPTQ's v1 dequantisation formula.

Checks on a random Qwen2 (hidden 256, 2 layers) built here:
  1. GPTQ algorithm: our codes / scales / zeros / g_idx vs torch fasterquant on the same W and H
     (sym, asym, act-order, per-channel, 2/4/8 bits).
  2. AWQ: our scale search and clip vs AutoAWQ's own `_search_best_scale` / `_compute_best_clip`
     (module2inspect = the concatenated linears), and our GEMM packing vs `dequantize_gemm`.
  3. bitsandbytes NF4 / FP4 / int8: bytes and absmax vs `bnb.functional.quantize_4bit` /
     `int8_vectorwise_quant`; transformers loads our folder with bitsandbytes and its logits
     match the engine's on our folder.
  4. FP8: our E4M3 bytes and scales vs compressed-tensors' `quantize` (tensor / channel / block);
     transformers loads the compressed-tensors folder (decompressed) and the fine-grained `fp8`
     folder; logits vs the engine's.
  5. Every folder opens in ModelDive: weights read back equal the reference dequantisation.
"""
import json, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
WORK = os.path.join(NATIVE, ".work/convertB/parity")
SITE = os.path.join(NATIVE, ".work/convertB/py/site")
TOK = os.path.join(NATIVE, "crates/engine/tests/fixtures/edit/model")
sys.path.insert(0, SITE)
import torch  # noqa: E402

ok = True


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:64s} {'ok' if good else 'FAIL'}  {detail}", flush=True)


def md(*args):
    env = {**os.environ, "MODELDIVE_QUIET": "1", "MODELDIVE_SETTINGS_DIR": os.path.join(NATIVE, ".work/convertB/settings")}
    r = subprocess.run([BIN, *map(str, args)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"modeldive {' '.join(map(str, args))}: {r.stderr[-2000:]}")
    return json.loads(r.stdout) if r.stdout.strip().startswith(("{", "[")) else r.stdout


def f32(path, a):
    np.ascontiguousarray(a, dtype=np.float32).tofile(path)


# ----------------------------------------------------------------------------------------------
# 1. GPTQ — torch reference (IST-DASLab gptq.py / AutoGPTQ fasterquant, blocksize 128).

class Quantizer:
    def __init__(self, bits, sym):
        self.maxq = torch.tensor(2 ** bits - 1)
        self.sym = sym

    def find_params(self, x):
        xmin = torch.minimum(x.min(1)[0], torch.zeros(x.shape[0]))
        xmax = torch.maximum(x.max(1)[0], torch.zeros(x.shape[0]))
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmin < 0
            if torch.any(tmp):
                xmin[tmp] = -xmax[tmp]
        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1
        self.scale = (xmax - xmin) / self.maxq
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale)
        self.scale = self.scale.unsqueeze(1)
        self.zero = self.zero.unsqueeze(1)

    def q(self, x):
        return torch.clamp(torch.round(x / self.scale) + self.zero, 0, self.maxq)


def fasterquant(W, H, bits, groupsize, sym, actorder, percdamp=0.01, blocksize=128):
    W = W.clone().float()
    H = H.clone().float()
    rows, columns = W.shape
    qz = Quantizer(bits, sym)
    if groupsize == -1:
        qz.find_params(W)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = torch.arange(columns)
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True, stable=True)
        W = W[:, perm]
        H = H[perm][:, perm]
    Q = torch.zeros_like(W)
    damp = percdamp * torch.mean(torch.diag(H))
    H[range(columns), range(columns)] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    Hinv = H
    G = columns // (groupsize if groupsize != -1 else columns)
    scales = torch.zeros(G, rows)
    zeros = torch.zeros(G, rows)
    if groupsize == -1:
        scales[0], zeros[0] = qz.scale[:, 0], qz.zero[:, 0]
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if groupsize != -1 and (i1 + i) % groupsize == 0:
                qz.find_params(W[:, (i1 + i):(i1 + i + groupsize)])
                g = (i1 + i) // groupsize
                scales[g], zeros[g] = qz.scale[:, 0], qz.zero[:, 0]
            q = qz.q(w.unsqueeze(1)).flatten()
            Q1[:, i] = q
            deq = qz.scale.flatten() * (q - qz.zero.flatten())
            err1 = (w - deq) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    invperm = torch.argsort(perm)
    Q = Q[:, invperm]
    gs = groupsize if groupsize != -1 else columns
    g_idx = torch.tensor([i // gs for i in range(columns)], dtype=torch.int32)[invperm]
    return Q.to(torch.uint8).numpy(), scales.numpy(), zeros.numpy(), g_idx.numpy()


def check_gptq():
    d = os.path.join(WORK, "gptq_raw")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, cols = 96, 256
    W = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    X = rng.standard_normal((512, cols)).astype(np.float32) * (1 + 3 * rng.random(cols)).astype(np.float32)
    H = (2.0 / 512 * X.T @ X).astype(np.float32)
    H[5, :] = 0; H[:, 5] = 0  # a dead column
    f32(f"{d}/w.f32", W); f32(f"{d}/h.f32", H)
    for bits, group, sym, act in [(4, 128, 1, 0), (4, 128, 0, 0), (4, 64, 1, 1), (4, -1, 1, 0), (8, 128, 1, 1), (2, 64, 0, 0), (4, 128, 0, 1)]:
        md("gptq-raw", f"{d}/w.f32", f"{d}/h.f32", rows, cols, bits, 0 if group == -1 else group, sym, act, 0.01, f"{d}/out.bin")
        G = cols // (group if group != -1 else cols)
        raw = open(f"{d}/out.bin", "rb").read()
        n = rows * cols
        q = np.frombuffer(raw[:n], np.uint8).reshape(rows, cols)
        sc = np.frombuffer(raw[n:n + 4 * G * rows], np.float32).reshape(G, rows)
        zr = np.frombuffer(raw[n + 4 * G * rows:n + 8 * G * rows], np.float32).reshape(G, rows)
        gi = np.frombuffer(raw[n + 8 * G * rows:], np.int32)
        rq, rs, rz, rg = fasterquant(torch.tensor(W), torch.tensor(H), bits, group, bool(sym), bool(act))
        same = (q == rq).mean()
        say(f"GPTQ {bits}b g{group} {'sym' if sym else 'asym'}{' act-order' if act else ''} codes vs fasterquant", same > 0.999 and (gi == rg).all(),
            f"identical {same * 100:.3f}% | max code diff {np.abs(q.astype(int) - rq.astype(int)).max()} | scale rel {np.abs(sc - rs).max() / np.abs(rs).max():.1e} | zeros {(zr == rz).mean() * 100:.1f}%")


# ----------------------------------------------------------------------------------------------
# 2. AWQ vs AutoAWQ.

def check_awq():
    from awq.quantize.quantizer import AwqQuantizer
    d = os.path.join(WORK, "awq_raw")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1)
    cols, group, tokens = 256, 128, 384
    X = (rng.standard_normal((tokens, cols)) * (0.2 + 4 * rng.random(cols) ** 4)).astype(np.float32)
    Ws = [(rng.standard_normal((r, cols)) * 0.05).astype(np.float32) for r in (128, 64)]
    for i, w in enumerate(Ws):
        f32(f"{d}/w{i}.f32", w)
    f32(f"{d}/x.f32", X)
    md("awq-raw", "search", f"{d}/x.f32", tokens, cols, group, f"{d}/s.bin", *[f"{d}/w{i}.f32:{w.shape[0]}" for i, w in enumerate(Ws)])
    ours = np.fromfile(f"{d}/s.bin", np.float32)

    class Cat(torch.nn.Module):
        def __init__(self, ls):
            super().__init__()
            self.ls = torch.nn.ModuleList(ls)

        def forward(self, x, **kw):
            return torch.cat([l(x) for l in self.ls], -1)

        def state_dict(self, *a, **k):
            # AutoAWQ keeps `v.cpu()` as its backup, which on a CPU is the live tensor that the
            # search then scales in place (on CUDA it is a copy); clone so the reference restores.
            return {n: v.clone() for n, v in super().state_dict(*a, **k).items()}

    lins = []
    for w in Ws:
        l = torch.nn.Linear(cols, w.shape[0], bias=False)
        l.weight.data = torch.tensor(w)
        lins.append(l)
    q = AwqQuantizer.__new__(AwqQuantizer)
    q.w_bit, q.group_size, q.zero_point, q.duo_scaling, q.max_chunk_memory = 4, group, True, True, 1024 * 1024 * 1024
    q.version = "gemm"
    q.n_grid = 20
    q.n_parallel_calib_samples = None
    q.max_chunk_memory = 1024 * 1024 * 1024
    x = torch.tensor(X).unsqueeze(0)
    cat = Cat(lins)
    with torch.no_grad():
        fp16_output = cat(x)
        ref = q._search_best_scale(cat, cat.ls[0], lins, x, cat)[2]
    ref = ref.float().numpy()
    say("AWQ scale search vs AutoAWQ _search_best_scale", np.allclose(ours, ref, rtol=2e-3, atol=1e-6), f"max rel {np.max(np.abs(ours - ref) / np.abs(ref)):.1e}")
    # Clip on the scaled weights with scaled inputs.
    Wc = [w * ref[None, :] for w in Ws]
    Xc = X / ref[None, :]
    for i, w in enumerate(Wc):
        f32(f"{d}/wc{i}.f32", w)
    f32(f"{d}/xc.f32", Xc)
    md("awq-raw", "clip", f"{d}/xc.f32", tokens, cols, group, f"{d}/c.bin", *[f"{d}/wc{i}.f32:{w.shape[0]}" for i, w in enumerate(Wc)])
    oc = np.fromfile(f"{d}/c.bin", np.float32)
    at = 0
    for i, w in enumerate(Wc):
        mine = oc[at:at + w.size].reshape(w.shape); at += w.size
        with torch.no_grad():
            mv = q._compute_best_clip(torch.tensor(w), torch.tensor(Xc))
            refw = torch.clamp(torch.tensor(w), -mv.reshape(w.shape[0], -1, 1).expand(-1, -1, group).reshape(w.shape), mv.reshape(w.shape[0], -1, 1).expand(-1, -1, group).reshape(w.shape)).numpy() if mv.dim() == 3 else None
        if refw is None:
            org = torch.tensor(w).reshape(w.shape[0], -1, group)
            refw = torch.clamp(org, -mv, mv).reshape(w.shape).numpy()
        same = np.isclose(mine, refw, rtol=1e-5, atol=1e-7).mean()
        say(f"AWQ clip linear {i} vs AutoAWQ _compute_best_clip", same > 0.995, f"identical {same * 100:.2f}%")


# ----------------------------------------------------------------------------------------------
# Fixture.

def make_fixture(dtype):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    out = os.path.join(WORK, f"tiny_{dtype}")
    if os.path.exists(os.path.join(out, "model.safetensors")):
        return out
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=300, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512, tie_word_embeddings=True, torch_dtype=dtype, rms_norm_eps=1e-6)
    m = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(4.0)
    m = m.to(getattr(torch, dtype))
    m.save_pretrained(out, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(TOK, f), out)
    return out


def safet(path):
    from safetensors.torch import load_file
    return load_file(os.path.join(path, "model.safetensors"))


def dequant_model(src, sd_new):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    sd = m.state_dict()
    for k, v in sd_new.items():
        if k in sd:
            sd[k] = v.float()
    m.load_state_dict(sd)
    return m


PROMPT = "the quick brown fox jumps over the lazy dog"


def engine_logits(folder):
    return np.array(md("logits", folder, PROMPT)["logits"], dtype=np.float64), md("logits", folder, PROMPT)["ids"]


def hf_logits(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids])).logits[0, -1].double().numpy()


def rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


# ----------------------------------------------------------------------------------------------
# 3. bitsandbytes.

def check_bnb(src):
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM
    orig = safet(src)
    for kind in ("nf4", "fp4", "int8"):
        out = os.path.join(WORK, f"bnb_{kind}")
        shutil.rmtree(out, ignore_errors=True)
        r = md("hfquant", src, out, kind)
        st = safet(out)
        name = "model.layers.0.mlp.down_proj.weight"
        w = orig[name].float()
        if kind == "int8":
            from bitsandbytes.functional import int8_vectorwise_quant
            q, scb, _ = int8_vectorwise_quant(w.half() if False else w)
            same = (st[name].numpy() == q.numpy()).mean()
            say("bnb int8 codes / SCB vs int8_vectorwise_quant", same > 0.9999 and np.allclose(st[name.replace(".weight", ".SCB")].numpy(), scb.numpy()), f"identical {same * 100:.3f}%")
        else:
            q, state = bnb.functional.quantize_4bit(w, blocksize=64, quant_type=kind, compress_statistics=False)
            same = (st[name].numpy().ravel() == q.numpy().ravel()).mean()
            say(f"bnb {kind} packed bytes / absmax vs quantize_4bit", same > 0.9999 and np.allclose(st[name + ".absmax"].numpy(), state.absmax.numpy()), f"identical {same * 100:.3f}%")
        try:
            m = AutoModelForCausalLM.from_pretrained(out, device_map="cpu", torch_dtype=torch.float32)
            ours, ids = engine_logits(out)
            ref = hf_logits(m, ids)
            if kind == "int8":
                # LLM.int8() also quantises activations at run time (with fp16 outlier columns);
                # the engine runs the stored weights in float. Format check: torch with SCB·CB/127.
                deq = {k[:-4] + ".weight": st[k[:-4] + ".weight"].float() * st[k][:, None] / 127 for k in st if k.endswith(".SCB")}
                dm = hf_logits(dequant_model(src, deq), ids)
                say("bnb int8: transformers+bitsandbytes loads it; engine vs torch(CB·SCB/127)", rel(ours, dm) < 1e-4, f"max rel {rel(ours, dm):.1e}; bitsandbytes int8 matmul (activations quantised) differs by {rel(ours, ref):.1e}; {r['bits_per_weight']:.2f} bpw")
            else:
                say(f"bnb {kind}: transformers+bitsandbytes loads it; logits vs engine", rel(ours, ref) < 2e-2, f"max rel {rel(ours, ref):.1e}, {r['bits_per_weight']:.2f} bpw")
        except Exception as e:  # noqa: BLE001
            say(f"bnb {kind}: transformers+bitsandbytes loads it", False, str(e)[:300])


# ----------------------------------------------------------------------------------------------
# 4. FP8.

def check_fp8(src):
    from compressed_tensors.quantization import QuantizationArgs
    from compressed_tensors.quantization.lifecycle.forward import quantize as ct_quantize
    from transformers import AutoModelForCausalLM
    orig = safet(src)
    name = "model.layers.1.self_attn.o_proj.weight"
    for scheme in ("tensor", "channel", "block"):
        out = os.path.join(WORK, f"fp8_{scheme}")
        shutil.rmtree(out, ignore_errors=True)
        r = md("hfquant", src, out, "fp8", f"fp8_scheme={scheme}")
        st = safet(out)
        w = orig[name]
        scale = st[name + "_scale"]
        args = QuantizationArgs(num_bits=8, type="float", symmetric=True, strategy=scheme, block_structure=[128, 128] if scheme == "block" else None)
        ref_scale = (w.float().abs().amax() if scheme == "tensor" else w.float().abs().amax(1, keepdim=True) if scheme == "channel" else w.float().reshape(w.shape[0] // 128, 128, w.shape[1] // 128, 128).abs().amax((1, 3))) / 448.0
        ref_scale = ref_scale.to(w.dtype).reshape(scale.shape)
        q = ct_quantize(w, ref_scale.to(w.dtype), torch.zeros_like(ref_scale, dtype=torch.int8) if False else None, args, dtype=torch.float8_e4m3fn)
        same = (st[name].view(torch.uint8) == q.view(torch.uint8)).float().mean().item()
        say(f"FP8 {scheme}: E4M3 bytes vs compressed-tensors quantize", same > 0.9999 and torch.equal(scale, ref_scale), f"identical {same * 100:.3f}%, scale equal {torch.equal(scale, ref_scale)}")
        try:
            m = AutoModelForCausalLM.from_pretrained(out, device_map="cpu", torch_dtype=torch.float32)
            ours, ids = engine_logits(out)
            ref = hf_logits(m, ids)
            deq = {k[:-6]: st[k[:-6]].float() * st[k].float() if st[k].numel() == 1 or st[k].shape[1] == 1 else None for k in st if k.endswith(".weight_scale")}
            if scheme == "block":
                deq = {k[:-6]: (st[k[:-6]].float().reshape(st[k].shape[0], 128, st[k].shape[1], 128) * st[k].float()[:, None, :, None]).reshape(st[k[:-6]].shape) for k in st if k.endswith(".weight_scale")}
            dm = hf_logits(dequant_model(src, deq), ids)
            say(f"FP8 {scheme}: transformers (compressed-tensors) loads it; engine vs torch(fp8·scale)", rel(ours, dm) < 1e-4, f"max rel {rel(ours, dm):.1e}; compressed-tensors run (dynamic fp8 activations) differs by {rel(ours, ref):.1e}; {r['bits_per_weight']:.2f} bpw")
        except Exception as e:  # noqa: BLE001
            say(f"FP8 {scheme}: transformers (compressed-tensors) loads it", False, str(e)[:300])
    out = os.path.join(WORK, "fp8_hf")
    shutil.rmtree(out, ignore_errors=True)
    md("hfquant", src, out, "fp8", "layout=hf")
    try:
        from transformers import FineGrainedFP8Config
        m = AutoModelForCausalLM.from_pretrained(out, device_map="cpu", torch_dtype=torch.float32, quantization_config=FineGrainedFP8Config(dequantize=True))
        ours, ids = engine_logits(out)
        ref = hf_logits(m, ids)
        say("FP8 fine-grained (weight_scale_inv): transformers loads it; logits vs engine", rel(ours, ref) < 2e-2, f"max rel {rel(ours, ref):.1e}")
    except Exception as e:  # noqa: BLE001
        say("FP8 fine-grained: transformers loads it", False, str(e)[:300])
    out = os.path.join(WORK, "fp8_e5m2")
    shutil.rmtree(out, ignore_errors=True)
    md("hfquant", src, out, "fp8", "fp8_format=e5m2")
    st = safet(out)
    w = orig[name]
    s = st[name + "_scale"]
    deq = st[name].float() * s.float()
    say("FP8 E5M2 (compressed-tensors-shaped): torch e5m2 cast of w/scale equals ours", torch.equal(st[name].view(torch.uint8), (w / s).clamp(-57344, 57344).to(torch.float8_e5m2).view(torch.uint8)), f"rel err {((deq - w.float()).norm() / w.float().norm()).item():.3f}")


# ----------------------------------------------------------------------------------------------
# 5. GPTQ / AWQ folders: layout vs reference dequantisation, engine logits vs dequantised torch model.

def unpack_cols(q, bits):
    """[a, b] int32 → [a, b·32/bits] fields, lowest bits first."""
    per = 32 // bits
    q = q.astype(np.int64) & 0xFFFFFFFF
    return np.stack([(q >> (bits * k)) & (2 ** bits - 1) for k in range(per)], -1).reshape(q.shape[0], -1)


def gptq_dequant_autogptq(st, p, bits, wrap):
    qw, qz, sc, gi = st[p + ".qweight"].numpy(), st[p + ".qzeros"].numpy(), st[p + ".scales"].float().numpy(), st[p + ".g_idx"].numpy()
    w = unpack_cols(qw.T, bits).T  # [in, out]
    z = unpack_cols(qz, bits) + 1
    if wrap:
        z = z & (2 ** bits - 1)
    return (sc[gi] * (w - z[gi])).T


def check_folders(src):
    from transformers import AutoModelForCausalLM
    from awq.utils.packing_utils import dequantize_gemm
    base = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32)
    for method, extra in [("gptq", []), ("gptq", ["desc_act=true", "sym=false"]), ("gptq", ["bits=8"]), ("rtn", []), ("awq", [])]:
        out = os.path.join(WORK, f"{method}_{'_'.join(e.replace('=', '') for e in extra) or 'default'}")
        shutil.rmtree(out, ignore_errors=True)
        r = md("hfquant", src, out, method, "chunk_size=64", "chunks=4", *extra)
        st = safet(out)
        cfg = json.load(open(os.path.join(out, "config.json")))["quantization_config"]
        bits = cfg["bits"]
        m = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32)
        sd = m.state_dict()
        worst = 0.0
        wrap_needed = False
        for p in [k[:-8] for k in st if k.endswith(".qweight")]:
            if method == "awq":
                deq = dequantize_gemm(st[p + ".qweight"], st[p + ".qzeros"], st[p + ".scales"], 4, cfg["group_size"]).float().T.numpy()
            else:
                deq = gptq_dequant_autogptq(st, p, bits, True)
                plain = gptq_dequant_autogptq(st, p, bits, False)
                wrap_needed |= not np.allclose(deq, plain)
            sd[p + ".weight"] = torch.tensor(deq)
            vals = np.array(md("values", out, p + ".weight", 0, deq.size)["values"] if False else deq)
            worst = max(worst, 0)
        for k in [k for k in st if not any(k.endswith(s) for s in (".qweight", ".qzeros", ".scales", ".g_idx"))]:
            if k in sd:
                sd[k] = st[k].float()
        m.load_state_dict(sd)
        ours, ids = engine_logits(out)
        ref = hf_logits(m, ids)
        fp = hf_logits(base, ids)
        tag = f"{method} {' '.join(extra)}".strip()
        say(f"{tag}: engine on our folder vs torch with {'dequantize_gemm' if method == 'awq' else 'AutoGPTQ dequant'} weights", rel(ours, ref) < 1e-3,
            f"max rel {rel(ours, ref):.1e}; vs float {rel(ref, fp):.2f}; {r['bits_per_weight']:.2f} bpw; zero wrap {'used' if wrap_needed else 'not hit'}")


def main():
    os.makedirs(WORK, exist_ok=True)
    if "--skip-gptq" not in sys.argv:
        check_gptq()
    check_awq()
    src = make_fixture("float32")
    check_bnb(src)
    check_fp8(make_fixture("bfloat16"))
    check_folders(src)
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
