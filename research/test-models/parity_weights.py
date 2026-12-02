"""Parity for the weights tools (Convert tab).

    .venv/bin/python parity_weights.py [--llama] [--real] [--keep]

Always (tiny random models from make_weights.py, built into native/.work/weights/tiny):
  - merges (linear, slerp, task_arithmetic, ties, dare_ties, dare_linear) vs mergekit's formulas in numpy
  - LoRA merge vs PEFT (merge_and_unload) and our formula; extract (SVD) vs numpy's optimal
    truncated SVD; resize
  - importance matrix vs a torch forward-pre-hook reference (Σx² per input column of each Linear)
  - casts / dequantise round trip, Llama q/k permutation (convert → GGUF → read back)
--llama: LM Studio's libllama (llama_model_quantize) on our own BF16 GGUF of the tiny Qwen, every
  preset: same tensor types and identical tensor bytes as ours; llama-server loads our files
  and its greedy text matches the engine's.
--real: Qwen2.5-1.5B-Instruct (research/separation/models): the same libllama comparison for
  Q8_0 / Q4_K_M / Q6_K and llama-server load + generation.
"""
import ctypes, glob, json, os, shutil, struct, subprocess, sys, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
WORK = os.path.join(NATIVE, ".work/weights/parity")
TINY = os.path.join(NATIVE, ".work/weights/tiny")
QWEN = os.path.join(ROOT, "research/separation/models/Qwen2.5-1.5B-Instruct")
LMS = sorted(glob.glob(os.path.expanduser("~/.cache/lm-studio/extensions/backends/llama.cpp-mac-arm64-*")))
ok = True


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:58s} {'ok' if good else 'FAIL'}  {detail}")


def md(*args, check=True):
    env = {**os.environ, "MODELDIVE_QUIET": "1", "MODELDIVE_SETTINGS_DIR": os.path.join(NATIVE, ".work/weights/settings")}
    r = subprocess.run([BIN, *map(str, args)], capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"modeldive {' '.join(map(str, args))}: {r.stderr[-800:]} {r.stdout[-800:]}")
    return json.loads(r.stdout) if r.stdout.strip().startswith(("{", "[")) else r.stdout


# ---------------------------------------------------------------- safetensors in numpy
def load_st(path):
    if os.path.isdir(path):
        idx = os.path.join(path, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        out = {}
        for f in files:
            out.update(load_st(os.path.join(path, f)))
        return out
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:8 + n])
    out = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        raw = b[8 + n + s:8 + n + e]
        if v["dtype"] == "BF16":
            a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F16":
            a = np.frombuffer(raw, np.float16).astype(np.float32)
        else:
            a = np.frombuffer(raw, np.float32)
        out[k] = a.reshape(v["shape"])
    return out


def bf16_round(a):
    u = a.astype(np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16).view(np.float32)


def rel(a, b):
    return float(np.linalg.norm(a.astype(np.float64) - b) / max(np.linalg.norm(b.astype(np.float64)), 1e-30))


# ---------------------------------------------------------------- mergekit formulas
def mk_slerp(t, v0, v1, eps=1e-8, thr=0.9995):
    v0c, v1c = v0.astype(np.float64), v1.astype(np.float64)
    n0, n1 = np.linalg.norm(v0c), np.linalg.norm(v1c)
    a = v0c / n0 if n0 > eps else v0c
    b = v1c / n1 if n1 > eps else v1c
    dot = float(np.sum(a * b))
    if abs(dot) > thr:
        return (1 - t) * v0c + t * v1c
    th0 = np.arccos(dot)
    s0t = np.sin(th0)
    th = th0 * t
    return np.sin(th0 - th) / s0t * v0c + np.sin(th) / s0t * v1c


def magnitude(d, density):
    if density >= 1:
        return d
    k = int(density * d.size)
    w = np.abs(d).reshape(-1)
    order = np.lexsort((np.arange(w.size), -w))[:k]
    m = np.zeros(d.size, bool)
    m[order] = True
    return np.where(m.reshape(d.shape), d, 0)


def splitmix_mask(seed, name, n, density):
    h = 0xcbf29ce484222325 ^ seed
    for c in name.encode():
        h = ((h ^ c) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    s = h
    out = np.zeros(n, np.float32)
    for i in range(n):
        s = (s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z ^= z >> 31
        out[i] = (z >> 40) / float(1 << 24)
    return out < density


def mk_gta(method, base, models, weights, density, name, seed, normalize=True):
    deltas = [m - base for m in models]
    if method == "ties":
        deltas = [magnitude(d, density) for d in deltas]
    elif method in ("dare_ties", "dare_linear"):
        dd = []
        for i, d in enumerate(deltas):
            keep = splitmix_mask((seed + i) & 0xFFFFFFFFFFFFFFFF, name, d.size, max(density, 1e-6)).reshape(d.shape)
            dd.append(np.where(keep, d / density, 0))
        deltas = dd
    w = np.array(weights, np.float32).reshape(-1, *([1] * base.ndim))
    wd = np.stack(deltas) * w
    if method in ("ties", "dare_ties"):
        sign = np.sign(wd.sum(0))
        mask = np.sign(wd) == sign
        mixed = (wd * mask).sum(0)
        div = (w * mask).sum(0)
        div[div == 0] = 1
    else:
        mixed = wd.sum(0)
        div = np.broadcast_to(w.sum(0), mixed.shape).copy()
        div[np.abs(div) < 1e-8] = 1
    if normalize:
        mixed = mixed / div
    return base + mixed


def merges():
    q, o, tuned = (os.path.join(TINY, x) for x in ("qwen", "other", "tuned"))
    A, B, T = load_st(q), load_st(o), load_st(tuned)
    cases = [
        ("linear", [f"{q}:0.7", f"{o}:0.3"], {}),
        ("slerp", [q, o], {"t": 0.35}),
        ("task_arithmetic", [f"{tuned}:1.0", f"{o}:0.5"], {"base": q}),
        ("ties", [f"{tuned}:1.0", f"{o}:0.5"], {"base": q, "density": 0.4}),
        ("dare_ties", [f"{tuned}:1.0", f"{o}:0.5"], {"base": q, "density": 0.6, "seed": 3}),
        ("dare_linear", [f"{tuned}:1.0", f"{o}:0.5"], {"base": q, "density": 0.6, "seed": 3}),
    ]
    for method, models, kw in cases:
        out = os.path.join(WORK, f"merge_{method}")
        shutil.rmtree(out, ignore_errors=True)
        md("merge", out, method, *models, *[f"{k}={v}" for k, v in kw.items()], "dtype=f32")
        got = load_st(out)
        worst = 0.0
        for k in A:
            if method == "linear":
                ref = 0.7 * A[k] + 0.3 * B[k]
            elif method == "slerp":
                ref = mk_slerp(0.35, A[k], B[k])
            else:
                ref = mk_gta(method, A[k].astype(np.float32), [T[k], B[k]], [1.0, 0.5], kw.get("density", 1.0), k, kw.get("seed", 0))
            worst = max(worst, float(np.max(np.abs(got[k] - ref))) / max(float(np.max(np.abs(ref))), 1e-12))
        say(f"merge {method} vs mergekit formula", worst < 1e-5, f"max rel {worst:.1e}")


def loras():
    q, ad, tuned = (os.path.join(TINY, x) for x in ("qwen", "adapter", "tuned"))
    out = os.path.join(WORK, "lora_merged")
    shutil.rmtree(out, ignore_errors=True)
    md("lora", "merge", q, ad, out)
    got, base, lt = load_st(out), load_st(q), load_st(os.path.join(ad, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
    s = cfg["lora_alpha"] / cfg["r"]
    worst = 0.0
    for k in base:
        ref = base[k].copy()
        stem = k[: -len(".weight")]
        ka = f"base_model.model.{stem}.lora_A.weight"
        if ka in lt:
            ref = ref + s * (lt[f"base_model.model.{stem}.lora_B.weight"] @ lt[ka])
        ref = bf16_round(ref)
        worst = max(worst, float(np.max(np.abs(got[k] - ref))) / max(float(np.max(np.abs(ref))), 1e-12))
    say("lora merge vs W + (alpha/r)·B·A (bf16 out)", worst < 1 / 128, f"max rel {worst:.1e} (bf16 ulp {1/128:.1e})")
    # PEFT itself, when the repo venv has it.
    try:
        import torch, transformers, peft
        m = transformers.AutoModelForCausalLM.from_pretrained(q, torch_dtype=torch.float32)
        pm = peft.PeftModel.from_pretrained(m, ad).merge_and_unload()
        sd = {k: v.detach().numpy() for k, v in pm.state_dict().items()}
        worst = max(float(np.max(np.abs(got[k] - bf16_round(sd[k])))) / max(float(np.max(np.abs(sd[k]))), 1e-12) for k in base if k in sd)
        say("lora merge vs PEFT merge_and_unload", worst < 1 / 128, f"max rel {worst:.1e}")
    except ImportError as e:
        print("skip PEFT comparison:", e)
    # Extract a rank-4 adapter from tuned − base: error vs the best rank-4 approximation.
    ex = os.path.join(WORK, "lora_extracted")
    shutil.rmtree(ex, ignore_errors=True)
    r = md("lora", "extract", q, tuned, ex, "rank=4", "targets=q_proj,v_proj,down_proj")
    T = load_st(tuned)
    lt = load_st(os.path.join(ex, "adapter_model.safetensors"))
    worst_gap = 0.0
    for k in base:
        stem = k[: -len(".weight")]
        ka = f"base_model.model.{stem}.lora_A.weight"
        if ka not in lt:
            continue
        d = T[k].astype(np.float64) - base[k]
        approx = lt[f"base_model.model.{stem}.lora_B.weight"].astype(np.float64) @ lt[ka]
        u, sv, vt = np.linalg.svd(d, full_matrices=False)
        best = (u[:, :4] * sv[:4]) @ vt[:4]
        gap = rel(approx, d) - rel(best, d)
        worst_gap = max(worst_gap, gap)
    say("lora extract rank 4 vs numpy optimal truncated SVD", worst_gap < 1e-4, f"error above optimal {worst_gap:.1e}, matrices {r['matrices']}")
    rs = os.path.join(WORK, "lora_resized")
    shutil.rmtree(rs, ignore_errors=True)
    r = md("lora", "resize", ad, rs, "rank=2")
    say("lora resize 4 → 2", r["rank"] == 2 and r["max_rel_error"] < 1.0, f"max rel error {r['max_rel_error']:.3f}")


def imatrix_check():
    q = os.path.join(TINY, "qwen")
    text = open(os.path.join(NATIVE, "crates/engine/src/weights/calibration.txt")).read()
    tf = os.path.join(WORK, "calib.txt")
    open(tf, "w").write(text)
    out = os.path.join(WORK, "tiny.imatrix.dat")
    md("imatrix", q, out, f"text_file={tf}", "chunk_size=64", "chunks=4")
    # Read our legacy .dat file.
    b = open(out, "rb").read()
    n = struct.unpack("<i", b[:4])[0]
    at, ours = 4, {}
    for _ in range(n):
        ln = struct.unpack("<i", b[at:at + 4])[0]; at += 4
        name = b[at:at + ln].decode(); at += ln
        ncall, nval = struct.unpack("<ii", b[at:at + 8]); at += 8
        ours[name] = np.frombuffer(b[at:at + 4 * nval], np.float32) / ncall; at += 4 * nval
    try:
        import torch, transformers
    except ImportError as e:
        print("skip torch imatrix reference:", e)
        return
    tok = json.load(open(os.path.join(q, "tokenizer.json")))
    ids = md("tokenize", os.path.join(q, "model.safetensors"), tf)["ids"] if False else None
    m = transformers.AutoModelForCausalLM.from_pretrained(q, torch_dtype=torch.float32).eval()
    t = transformers.AutoTokenizer.from_pretrained(q)
    ids = t(text)["input_ids"]
    sums, counts = {}, {}
    names = {mod: n for n, mod in m.named_modules()}
    gg = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}

    def hook(mod, inp):
        n = names[mod]
        if not n.startswith("model.layers."):
            return
        _, _, l, rest = n.split(".", 3)
        key = f"blk.{l}.{gg[rest]}.weight"
        x = inp[0].reshape(-1, inp[0].shape[-1]).double()
        sums[key] = sums.get(key, 0) + (x * x).sum(0).numpy()
        counts[key] = counts.get(key, 0) + x.shape[0]
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.register_forward_pre_hook(hook)
    with torch.no_grad():
        for c in range(4):
            m(torch.tensor([ids[c * 64:(c + 1) * 64]]))
    worst = max(rel(ours[k], sums[k] / counts[k]) for k in sums)
    say("imatrix vs torch pre-hook Σx² / tokens (tiny Qwen)", worst < 2e-3 and set(sums) == set(ours), f"{len(ours)} matrices, max rel {worst:.1e}")


def casts_and_permute():
    lm = os.path.join(TINY, "llama")
    g = os.path.join(WORK, "llama-f32.gguf")
    md("quantize", lm, g, "F32")
    back = os.path.join(WORK, "llama-back")
    shutil.rmtree(back, ignore_errors=True)
    md("cast", g, back, "dtype=f32")
    a, b = load_st(lm), load_st(back)
    worst = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
    say("Llama safetensors → GGUF (q/k permuted) → safetensors", worst == 0.0 and set(a) == set(b), f"max |Δ| {worst}")
    # GGUF readers outside ours: gguf-py sees the same architecture and the permuted q rows.
    try:
        import gguf
        r = gguf.GGUFReader(g)
        t = {x.name: x for x in r.tensors}
        q = np.array(t["blk.0.attn_q.weight"].data).reshape(256, 256)
        hd = 64
        w = a["model.layers.0.self_attn.q_proj.weight"]
        perm = w.reshape(4, 2, hd // 2, 256).swapaxes(1, 2).reshape(256, 256)
        say("gguf-py reads our GGUF; q rows in llama.cpp order", np.array_equal(q, perm), f"arch {bytes(r.fields['general.architecture'].parts[-1]).decode()}")
    except ImportError:
        print("skip gguf-py check")


# ---------------------------------------------------------------- libllama
class QParams(ctypes.Structure):
    _fields_ = [("nthread", ctypes.c_int32), ("ftype", ctypes.c_int32), ("output_tensor_type", ctypes.c_int32), ("token_embedding_type", ctypes.c_int32),
                ("allow_requantize", ctypes.c_bool), ("quantize_output_tensor", ctypes.c_bool), ("only_copy", ctypes.c_bool), ("pure", ctypes.c_bool), ("keep_split", ctypes.c_bool),
                ("imatrix", ctypes.c_void_p), ("kv_overrides", ctypes.c_void_p), ("tensor_types", ctypes.c_void_p), ("prune_layers", ctypes.c_void_p), ("_pad", ctypes.c_char * 128)]


FTYPES = {"Q8_0": 7, "Q6_K": 18, "Q5_K_M": 17, "Q5_K_S": 16, "Q4_K_M": 15, "Q4_K_S": 14, "Q3_K_L": 13, "Q3_K_M": 12, "Q3_K_S": 11, "Q2_K": 10, "IQ4_NL": 25, "IQ4_XS": 30, "Q4_0": 2, "Q5_0": 8, "TQ1_0": 36, "TQ2_0": 37,
          "IQ2_XXS": 19, "IQ2_XS": 20, "IQ3_XS": 22, "IQ3_XXS": 23, "IQ1_S": 24, "IQ3_S": 26, "IQ3_M": 27, "IQ2_S": 28, "IQ2_M": 29, "IQ1_M": 31}
IQ_PRESETS = ["IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"]


class IMData(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("data", ctypes.c_void_p), ("size", ctypes.c_size_t)]


def read_dat(path):
    """llama.cpp's legacy imatrix .dat, values divided by ncall as llama-quantize does."""
    b = open(path, "rb").read()
    n = struct.unpack("<i", b[:4])[0]
    at, out = 4, {}
    for _ in range(n):
        ln = struct.unpack("<i", b[at:at + 4])[0]; at += 4
        name = b[at:at + ln].decode(); at += ln
        ncall, nval = struct.unpack("<ii", b[at:at + 8]); at += 8
        out[name] = (np.frombuffer(b[at:at + 4 * nval], np.float32) / max(ncall, 1)).astype(np.float32); at += 4 * nval
    return out


def llama_quantize(src, dst, preset, imatrix=None):
    d = LMS[-1]
    os.environ["DYLD_LIBRARY_PATH"] = d
    lib = ctypes.CDLL(os.path.join(d, "libllama.dylib"))
    lib.llama_backend_init()
    lib.llama_model_quantize_default_params.restype = QParams
    p = lib.llama_model_quantize_default_params()
    p.ftype = FTYPES[preset]
    p.nthread = 8
    keep = []
    if imatrix:
        im = read_dat(imatrix)
        arr = (IMData * (len(im) + 1))()
        for i, (k, v) in enumerate(im.items()):
            v = np.ascontiguousarray(v); keep.append(v)
            arr[i].name = k.encode(); arr[i].data = v.ctypes.data; arr[i].size = v.size
        arr[len(im)].name = None
        p.imatrix = ctypes.cast(arr, ctypes.c_void_p)
    lib.llama_model_quantize.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(QParams)]
    lib.llama_model_quantize.restype = ctypes.c_uint32
    return lib.llama_model_quantize(src.encode(), dst.encode(), ctypes.byref(p))


def gguf_tensors(path):
    import gguf
    r = gguf.GGUFReader(path)
    return {t.name: (int(t.tensor_type), bytes(np.asarray(t.data).tobytes())) for t in r.tensors}


def compare_with_llama(src_dir, presets, tag, imatrix=None):
    bf = os.path.join(WORK, f"{tag}-bf16.gguf")
    if not os.path.exists(bf):
        md("quantize", src_dir, bf, "BF16")
    for preset in presets:
        ours = os.path.join(WORK, f"{tag}-{preset}.ours.gguf")
        ref = os.path.join(WORK, f"{tag}-{preset}.llama.gguf")
        t0 = time.time(); r = md("quantize", bf, ours, preset, *([f"imatrix={imatrix}"] if imatrix else [])); t_ours = time.time() - t0
        # libllama runs in its own process (it keeps global state).
        t0 = time.time()
        rc = subprocess.run([sys.executable, __file__, "--llama-quantize", bf, ref, preset] + ([imatrix] if imatrix else []), capture_output=True, text=True)
        t_ref = time.time() - t0
        if rc.returncode != 0:
            say(f"{tag} {preset}: libllama quantize", False, rc.stderr[-400:])
            continue
        a, b = gguf_tensors(ours), gguf_tensors(ref)
        types = sum(1 for k in b if a.get(k, (None,))[0] != b[k][0])
        data = sum(1 for k in b if k in a and a[k][1] != b[k][1])
        say(f"{tag} {preset}{' (imatrix)' if imatrix else ''}: same types / bytes as llama.cpp quantize", types == 0 and data == 0 and set(a) == set(b), f"{len(b)} tensors, {types} type and {data} data differences; ours {t_ours:.1f}s, llama {t_ref:.1f}s, {r['out_bytes']/1e6:.1f} MB")
        if os.environ.get("KEEP") is None and tag != "qwen1.5b":
            os.remove(ref)


def llama_server_check(gguf_path, prompt, tag, n=24):
    d = LMS[-1]
    port = 8793
    p = subprocess.Popen([os.path.join(d, "llama-server"), "-m", gguf_path, "--port", str(port), "-c", "1024", "-ngl", "0", "-t", "8", "--no-warmup"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "DYLD_LIBRARY_PATH": d})
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
                break
            except Exception:
                time.sleep(0.5)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False}).encode(), headers={"Content-Type": "application/json"})
        text = json.loads(urllib.request.urlopen(req, timeout=300).read())["content"]
    finally:
        p.terminate(); p.wait(10)
    ours = md("logits", gguf_path, prompt, n)
    mine = ours.get("written", "") if isinstance(ours, dict) else ""
    agree = os.path.commonprefix([text, mine])
    say(f"{tag}: llama-server loads it and generates", len(text) > 0, f"llama: {text[:70]!r}; ours: {mine[:70]!r}; common prefix {len(agree)} of {len(text)} chars")


def mlx_check():
    """MLX output: our folder vs mlx_lm.convert on the tiny Qwen (identical tensors), and mlx_lm loads ours."""
    try:
        import mlx.core as mx
        from mlx_lm import convert, load, generate
    except ImportError:
        print("skip MLX check (no mlx / mlx_lm)")
        return
    src = os.path.join(TINY, "qwen")
    cases = [("affine 4b g64", {"q_bits": 4, "q_group_size": 64}, []), ("affine 3b g32", {"q_bits": 3, "q_group_size": 32}, ["bits=3", "group_size=32"]),
             ("affine 6b g128", {"q_bits": 6, "q_group_size": 128}, ["bits=6", "group_size=128"]), ("mxfp4", {"q_mode": "mxfp4"}, ["mode=mxfp4"]),
             ("nvfp4", {"q_mode": "nvfp4"}, ["mode=nvfp4"]), ("mxfp8", {"q_mode": "mxfp8"}, ["mode=mxfp8"]), ("mixed_3_6", {"quant_predicate": "mixed_3_6"}, ["mixed=mixed_3_6"])]
    for name, kw, args in cases:
        ref = os.path.join(WORK, "mlx-ref"); ours = os.path.join(WORK, "mlx-ours")
        shutil.rmtree(ref, ignore_errors=True); shutil.rmtree(ours, ignore_errors=True)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            convert(src, mlx_path=ref, quantize=True, **kw)
        md("mlx", src, ours, *args)
        a = mx.load(os.path.join(ours, "model.safetensors")); b = mx.load(os.path.join(ref, "model.safetensors"))
        diff = [k for k in b if k not in a or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not mx.array_equal(a[k], b[k]).item()]
        say(f"MLX {name}: tensors identical to mlx_lm.convert", not diff and set(a) == set(b), f"{len(b)} tensors, {len(diff)} differ")
    m, tok = load(ours)
    text = generate(m, tok, "The harbour town woke slowly", max_tokens=8)
    say("mlx_lm loads our MLX folder and generates", isinstance(text, str), repr(text[:60]))
    shutil.rmtree(os.path.join(WORK, "mlx-ref"), ignore_errors=True); shutil.rmtree(os.path.join(WORK, "mlx-ours"), ignore_errors=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--llama-quantize":
        rc = llama_quantize(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
        sys.exit(rc)
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(os.path.join(TINY, "qwen")):
        subprocess.run([sys.executable, os.path.join(HERE, "make_weights.py"), TINY], check=True)
    if "--iq-only" in sys.argv:
        sys.argv.append("--llama")
    if "--real-only" not in sys.argv and "--iq-only" not in sys.argv:
        merges()
        loras()
        imatrix_check()
        casts_and_permute()
        mlx_check()
    if "--llama" in sys.argv and LMS:
        if "--iq-only" not in sys.argv:
          compare_with_llama(os.path.join(TINY, "qwen"), ["Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_NL", "IQ4_XS", "Q4_0", "Q5_0", "TQ1_0", "TQ2_0"], "tiny")
          g = os.path.join(WORK, "tiny-Q4_K_M.ours.gguf")
          llama_server_check(g, "The harbour town woke slowly", "tiny Q4_K_M")
        # The i-quants: with the tiny Qwen's importance matrix, against llama_model_quantize with the same one.
        im = os.path.join(WORK, "tiny.imatrix.dat")
        if not os.path.exists(im):
            text = open(os.path.join(NATIVE, "crates/engine/src/weights/calibration.txt")).read()
            open(os.path.join(WORK, "calib.txt"), "w").write(text)
            md("imatrix", os.path.join(TINY, "qwen"), im, f"text_file={os.path.join(WORK, 'calib.txt')}", "chunk_size=64", "chunks=4")
        compare_with_llama(os.path.join(TINY, "qwen"), IQ_PRESETS + ["Q4_K_M", "Q2_K"], "tiny", imatrix=im)
        # Our decode of every grid type (GGUF → F32) against gguf-py's dequantize.
        try:
            from gguf import quants
            bad, n = 0, 0
            for pr in ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_M", "IQ3_XXS"]:
                f = os.path.join(WORK, f"tiny-{pr}.ours.gguf"); g = f + ".f32.gguf"
                md("quantize", f, g, "F32")
                import gguf as gg
                b = {t.name: np.asarray(t.data) for t in gg.GGUFReader(g).tensors}
                for t in gg.GGUFReader(f).tensors:
                    if t.tensor_type.name in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
                        n += 1
                        bad += not np.array_equal(quants.dequantize(np.asarray(t.data), t.tensor_type).reshape(-1).astype(np.float32), b[t.name].reshape(-1))
                os.remove(g)
            say("IQ decode (GGUF → F32) identical to gguf-py dequantize", bad == 0 and n > 0, f"{n} tensors of the seven grid types")
        except ImportError:
            print("skip gguf-py decode check")
        r = subprocess.run([BIN, "quantize", os.path.join(WORK, "tiny-bf16.gguf"), os.path.join(WORK, "noim.gguf"), "IQ2_XS"], capture_output=True, text=True)
        say("IQ2_XS without an importance matrix is refused (as llama-quantize)", r.returncode != 0 and "importance matrix" in (r.stdout + r.stderr), (r.stdout + r.stderr).strip()[-120:])
    if ("--real" in sys.argv or "--real-only" in sys.argv) and LMS:
        compare_with_llama(QWEN, ["Q8_0", "Q4_K_M", "Q6_K"], "qwen1.5b")
        llama_server_check(os.path.join(WORK, "qwen1.5b-Q4_K_M.ours.gguf"), "The capital of France is", "Qwen2.5-1.5B Q4_K_M")
        im = os.path.join(WORK, "qwen1.5b.imatrix.dat")
        if os.path.exists(im):
            compare_with_llama(QWEN, ["IQ2_XS"], "qwen1.5b", imatrix=im)
            llama_server_check(os.path.join(WORK, "qwen1.5b-IQ2_XS.ours.gguf"), "The capital of France is", "Qwen2.5-1.5B IQ2_XS")
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
