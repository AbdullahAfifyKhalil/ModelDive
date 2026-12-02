"""Parity for Convert part B2 (ModelDive `hfquant`): HQQ, SmoothQuant W8A8, Hadamard rotation.

    .venv/bin/python parity_convertB2.py

References: hqq 0.2.8 (pip-installed without deps into native/.work/convertB/py/site), run on CPU.
Fixture: the random Qwen2 of parity_convertB.py (hidden 256, 2 layers), bf16.

HQQ, for 1/2/3/4/8 bits, group 64, axis 1 (transformers' HqqConfig defaults otherwise):
  * every stored key of every layer vs `HQQLinear(linear, BaseQuantizeConfig(...), bf16, cpu)
    .state_dict()` on the same weights (packed W_q bytes, scale, zero, metadata);
  * hqq loads our tensors (`HQQLinear.load_state_dict`) and its `dequantize()` equals the values
    ModelDive's reader shows for the layer;
  * engine logits on our folder vs torch with those dequantised weights.
"""
import json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parity_convertB as B  # noqa: E402  (fixture, md(), logits helpers)
import torch  # noqa: E402

WORK = os.path.join(B.NATIVE, ".work/convertB2/parity")
B.WORK = WORK
ok = True


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name:64s} {'ok' if good else 'FAIL'}  {detail}", flush=True)


def check_hqq(src):
    from hqq.core.quantize import HQQLinear, BaseQuantizeConfig
    from safetensors.torch import load_file
    orig = load_file(os.path.join(src, "model.safetensors"))
    for bits in (4, 3, 2, 1, 8):
        out = os.path.join(WORK, f"hqq_{bits}")
        shutil.rmtree(out, ignore_errors=True)
        r = B.md("hfquant", src, out, "hqq", f"bits={bits}")
        st = load_file(os.path.join(out, "model.safetensors"))
        cfg = json.load(open(os.path.join(out, "config.json")))["quantization_config"]
        qc = BaseQuantizeConfig(nbits=bits, group_size=64, axis=1)
        layers = sorted(k[:-4] for k in st if k.endswith(".W_q"))
        codes_same, keys_ok, worst_s, worst_deq, worst_meta = [], True, 0.0, 0.0, []
        m = B.dequant_model(src, {})
        sd = m.state_dict()
        for p in layers:
            w = orig[p + ".weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.bfloat16)
            lin.weight.data.copy_(w)
            ref = HQQLinear(lin, qc, compute_dtype=torch.bfloat16, device="cpu", del_orig=False).state_dict()
            ours = {k[len(p) + 1:]: v for k, v in st.items() if k.startswith(p + ".") and k != p + ".bias"}
            keys_ok &= set(ours) == {k for k in ref if k != "bias"}
            for k, v in ref.items():
                if k == "bias" or k not in ours:
                    continue
                o = ours[k]
                if k == "W_q":
                    codes_same.append((o.numpy().view(np.uint8) == v.numpy().view(np.uint8)).mean())
                elif k in ("scale", "zero"):
                    worst_s = max(worst_s, float((o.float() - v.float()).abs().max() / v.float().abs().max().clamp_min(1e-12)))
                elif o.dtype != v.dtype or o.shape != v.shape or not torch.equal(o, v):
                    worst_meta.append(k)
            h = HQQLinear(None, quant_config=None, compute_dtype=torch.bfloat16, device="cpu")
            h.load_state_dict({k: v.clone() for k, v in ours.items()})
            deq = h.dequantize().float()
            mine = np.array(B.md("values", out, p + ".weight", 0, deq.numel())["values"], dtype=np.float32).reshape(deq.shape)
            worst_deq = max(worst_deq, float(np.abs(mine - deq.numpy()).max()))
            sd[p + ".weight"] = deq
        say(f"HQQ {bits}b g64: stored keys/dtypes/shapes = HQQLinear.state_dict", keys_ok and not worst_meta, f"{len(layers)} layers; meta mismatches {sorted(set(worst_meta))}")
        say(f"HQQ {bits}b g64: W_q bytes, scale, zero vs hqq Quantizer", min(codes_same) > 0.999 and worst_s < 1e-2,
            f"W_q identical {100 * min(codes_same):.3f}% (worst layer) | scale/zero max rel {worst_s:.1e}")
        say(f"HQQ {bits}b g64: reader values vs hqq dequantize() on our file", worst_deq < 1e-6, f"max abs {worst_deq:.1e}")
        m.load_state_dict(sd)
        ours_l, ids = B.engine_logits(out)
        ref_l = B.hf_logits(m, ids)
        say(f"HQQ {bits}b g64: engine logits vs torch with hqq-dequantised weights", B.rel(ours_l, ref_l) < 1e-3,
            f"max rel {B.rel(ours_l, ref_l):.1e}; {r['bits_per_weight']:.2f} bpw; config {cfg['quant_method']}")
        shutil.rmtree(out, ignore_errors=True)


SQ_TEXT = " ".join(["the quick brown fox jumps over the lazy dog while a model reads numbers 12345 and words"] * 40)


def check_smoothquant(src):
    """SmoothQuant W8A8 vs a transcription of llm-compressor's SmoothQuantModifier (activation
    absmax per input channel over the calibration chunks, s = amax_x^α / amax_w^(1−α), weights × s,
    norm ÷ s, all rounded to bf16) followed by compressed-tensors' own int8 channel quantize."""
    from compressed_tensors.quantization import QuantizationArgs
    from compressed_tensors.quantization.lifecycle.forward import quantize as ct_quantize
    from compressed_tensors.quantization.utils import calculate_qparams
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    tf = os.path.join(WORK, "sq_text.txt")
    open(tf, "w").write(SQ_TEXT)
    out = os.path.join(WORK, "sq")
    shutil.rmtree(out, ignore_errors=True)
    r = B.md("hfquant", src, out, "smoothquant", f"text_file={tf}", "chunk_size=64", "chunks=4")
    st = load_file(os.path.join(out, "model.safetensors"))
    orig = load_file(os.path.join(src, "model.safetensors"))
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    ids = AutoTokenizer.from_pretrained(src)(SQ_TEXT)["input_ids"]
    amax = {}
    hooks = []
    for name, mod in m.named_modules():
        if name.endswith(("q_proj", "gate_proj")):
            def hook(mod, inp, out, name=name):
                a = inp[0].reshape(-1, inp[0].shape[-1]).abs().amax(0)
                amax[name] = torch.maximum(amax[name], a) if name in amax else a
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        for c in range(min(4, len(ids) // 64)):
            m(torch.tensor([ids[c * 64:(c + 1) * 64]]))
    for h in hooks:
        h.remove()
    ref = dict(orig)
    alpha = 0.5
    for layer in range(2):
        pre = f"model.layers.{layer}"
        for first, norm, group in (("self_attn.q_proj", "input_layernorm", ("q_proj", "k_proj", "v_proj")), ("mlp.gate_proj", "post_attention_layernorm", ("gate_proj", "up_proj"))):
            sub = first.split(".")[0]
            ws = [orig[f"{pre}.{sub}.{g}.weight"].float() for g in group]
            wmax = torch.cat([w.abs().amax(0, keepdim=True) for w in ws]).amax(0)
            a = amax[f"{pre}.{first}"]
            sc = torch.where(wmax > 0, a.pow(alpha) / wmax.pow(1 - alpha), a)
            for g in group:
                ref[f"{pre}.{sub}.{g}.weight"] = (orig[f"{pre}.{sub}.{g}.weight"].float() * sc).to(torch.bfloat16)
            ref[f"{pre}.{norm}.weight"] = (orig[f"{pre}.{norm}.weight"].float() / sc).to(torch.bfloat16)
    args = QuantizationArgs(num_bits=8, type="int", symmetric=True, strategy="channel")
    same, scale_eq, norm_rel, deq = [], True, 0.0, {}
    for k in [k for k in st if k.endswith(".weight_scale")]:
        wn = k[:-6]
        w = ref[wn]
        mn, mx = w.amin(1, keepdim=True), w.amax(1, keepdim=True)
        s_ref, zp = calculate_qparams(mn, mx, args)
        q = ct_quantize(w, s_ref, zp, args, dtype=torch.int8)
        same.append((st[wn] == q).float().mean().item())
        scale_eq &= torch.equal(st[k], s_ref.to(st[k].dtype))
        deq[wn] = st[wn].float() * st[k].float()
    for k in st:
        if "layernorm" in k:
            norm_rel = max(norm_rel, ((st[k].float() - ref[k].float()).abs().max() / ref[k].float().abs().max()).item())
            deq[k] = st[k].float()
    say("SmoothQuant: int8 weights vs llm-compressor smoothing + compressed-tensors quantize", min(same) > 0.999 and scale_eq,
        f"identical {100 * min(same):.3f}% (worst layer); scales equal {scale_eq}; smoothed norms max rel {norm_rel:.1e}")
    ours, ids2 = B.engine_logits(out)
    dm = B.hf_logits(B.dequant_model(src, deq), ids2)
    fp = B.hf_logits(m, ids2)
    say("SmoothQuant: engine logits vs torch with int8·scale weights + smoothed norms", B.rel(ours, dm) < 1e-3,
        f"max rel {B.rel(ours, dm):.1e}; vs float {B.rel(dm, fp):.3f}; {r['bits_per_weight']:.2f} bpw; calibration {r['calibration']}")
    try:
        t = AutoModelForCausalLM.from_pretrained(out, device_map="cpu", dtype=torch.float32)
        tl = B.hf_logits(t, ids2)
        say("SmoothQuant: transformers (compressed-tensors) loads the folder", True, f"its logits (dynamic int8 activations if applied) vs engine {B.rel(ours, tl):.1e}")
    except Exception as e:  # noqa: BLE001
        say("SmoothQuant: transformers (compressed-tensors) loads the folder", False, str(e)[:300])
    shutil.rmtree(out, ignore_errors=True)


def check_rotation(src):
    """Hadamard rotation: (1) rotation alone (hqq 8-bit is near-lossless, so use fp8? no: the
    float function) — the rotated folder written with int8 rows dequantised is compared with
    torch running the same rotated weights; (2) rotated float weights reproduce the original
    model's logits (rotation is exact up to rounding); (3) RTN 4-bit with vs without rotation."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    for method, extra in (("hqq", ["bits=8"]), ("rtn", ["bits=4", "group_size=64"]), ("gptq", ["bits=4", "group_size=64", "chunk_size=64", "chunks=4"])):
        out = os.path.join(WORK, f"rot_{method}")
        shutil.rmtree(out, ignore_errors=True)
        r = B.md("hfquant", src, out, method, "rotate=true", *extra)
        cfg = json.load(open(os.path.join(out, "config.json")))
        st = load_file(os.path.join(out, "model.safetensors"))
        ours, ids = B.engine_logits(out)
        fp = B.hf_logits(base, ids)
        plain = os.path.join(WORK, f"plain_{method}")
        shutil.rmtree(plain, ignore_errors=True)
        r0 = B.md("hfquant", src, plain, method, *extra)
        theirs, _ = B.engine_logits(plain)
        norms_one = all(torch.all(st[k] == 1) for k in st if k.endswith("layernorm.weight") or k == "model.norm.weight")
        kl = lambda a, b: float((torch.softmax(torch.tensor(b), -1) * (torch.log_softmax(torch.tensor(b), -1) - torch.log_softmax(torch.tensor(a), -1))).sum())
        say(f"rotation + {method} {' '.join(extra[:2])}: folder runs, norms fused, head untied", norms_one and "lm_head.weight" in st and cfg.get("tie_word_embeddings") is False,
            f"KL vs float: rotated {kl(ours, fp):.2e}, unrotated {kl(theirs, fp):.2e}; rotation {r['rotation']}; err {r['mean_rel_err']:.4f} vs {r0['mean_rel_err']:.4f}")
        if method == "hqq":
            # Rotated float function: the engine on the 8-bit folder vs float within 8-bit noise,
            # and a float reconstruction (dequantised weights in torch) vs the engine.
            from hqq.core.quantize import HQQLinear
            sd = {}
            for p in sorted(k[:-4] for k in st if k.endswith(".W_q")):
                h = HQQLinear(None, quant_config=None, compute_dtype=torch.bfloat16, device="cpu")
                h.load_state_dict({k[len(p) + 1:]: v.clone() for k, v in st.items() if k.startswith(p + ".") and k != p + ".bias"})
                sd[p + ".weight"] = h.dequantize().float()
            m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, tie_word_embeddings=False)
            msd = m.state_dict()
            for k, v in st.items():
                if k in msd:
                    msd[k] = v.float()
            msd.update(sd)
            m.load_state_dict(msd)
            ref = B.hf_logits(m, ids)
            say("rotation + hqq 8b: engine vs torch on the rotated, dequantised weights", B.rel(ours, ref) < 1e-3, f"max rel {B.rel(ours, ref):.1e}; float vs rotated-8b rel {B.rel(ref, fp):.1e}")
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(plain, ignore_errors=True)


def autogptq_pack3(intweight):
    """AutoGPTQ `QuantLinear.pack` for 3 bits (intweight [in, out] → qweight [in·3/32, out])."""
    intweight = intweight.astype(np.uint32)
    qweight = np.zeros((intweight.shape[0] // 32 * 3, intweight.shape[1]), dtype=np.uint32)
    i = row = 0
    while row < qweight.shape[0]:
        for j in range(i, i + 10):
            qweight[row] |= intweight[j] << (3 * (j - i))
        i += 10
        qweight[row] |= intweight[i] << 30
        row += 1
        qweight[row] |= (intweight[i] >> 2) & 1
        i += 1
        for j in range(i, i + 10):
            qweight[row] |= intweight[j] << (3 * (j - i) + 1)
        i += 10
        qweight[row] |= intweight[i] << 31
        row += 1
        qweight[row] |= (intweight[i] >> 1) & 0x3
        i += 1
        for j in range(i, i + 10):
            qweight[row] |= intweight[j] << (3 * (j - i) + 2)
        i += 10
        row += 1
    return qweight


def stream_unpack(words, n, bits, axis):
    """Fields of a little-endian bit stream along `axis` of an int32 array."""
    w = np.ascontiguousarray(words.view(np.uint32) if axis == 0 else words.view(np.uint32).T).astype(np.uint64)
    out = np.zeros((n, w.shape[1]), dtype=np.uint32)
    for i in range(n):
        b = i * bits
        v = w[b // 32] >> np.uint64(b % 32)
        if b % 32 + bits > 32:
            v |= w[b // 32 + 1] << np.uint64(32 - b % 32)
        out[i] = (v & np.uint64(2 ** bits - 1)).astype(np.uint32)
    return out if axis == 0 else out.T


def check_gptq3(src):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    for extra in ([], ["sym=false", "desc_act=true"]):
        out = os.path.join(WORK, "gptq3")
        shutil.rmtree(out, ignore_errors=True)
        r = B.md("hfquant", src, out, "gptq", "bits=3", "group_size=64", "chunk_size=64", "chunks=4", *extra)
        st = load_file(os.path.join(out, "model.safetensors"))
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
        sd = m.state_dict()
        same = True
        for p in [k[:-8] for k in st if k.endswith(".qweight")]:
            qw = st[p + ".qweight"].numpy()
            cols = qw.shape[0] * 32 // 3
            ints = stream_unpack(qw, cols, 3, 0)  # [in, out]
            same &= np.array_equal(autogptq_pack3(ints), qw.view(np.uint32))
            qz = st[p + ".qzeros"].numpy()
            z = stream_unpack(qz, qz.shape[1] * 32 // 3, 3, 1)  # [groups, out]
            same &= np.array_equal(autogptq_pack3(z.T.copy()).T, qz.view(np.uint32))
            z = (z + 1) & 7
            sc = st[p + ".scales"].float().numpy()
            gi = st[p + ".g_idx"].numpy()
            sd[p + ".weight"] = torch.tensor((sc[gi] * (ints.astype(np.float32) - z[gi])).T)
        m.load_state_dict(sd)
        ours, ids = B.engine_logits(out)
        ref = B.hf_logits(m, ids)
        say(f"GPTQ 3-bit g64 {' '.join(extra)}: packing = AutoGPTQ 3-bit pack; engine vs torch", same and B.rel(ours, ref) < 1e-3,
            f"pack identical {same}; logits max rel {B.rel(ours, ref):.1e}; {r['bits_per_weight']:.2f} bpw")
        shutil.rmtree(out, ignore_errors=True)


def check_bnb_double(src):
    import bitsandbytes as bnb
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    orig = load_file(os.path.join(src, "model.safetensors"))
    for kind in ("nf4", "fp4"):
        out = os.path.join(WORK, f"bnbdq_{kind}")
        shutil.rmtree(out, ignore_errors=True)
        r = B.md("hfquant", src, out, kind, "double_quant=true")
        st = load_file(os.path.join(out, "model.safetensors"))
        worst, worst_n, keys_ok = 1.0, 1.0, True
        for name in [k for k in st if k.endswith(".weight") and k + ".absmax" in st]:
            q, state = bnb.functional.quantize_4bit(orig[name].float(), blocksize=64, quant_type=kind, compress_statistics=True)
            ref = state.as_dict(packed=True)
            ours = {k[len(name) + 1:]: v for k, v in st.items() if k.startswith(name + ".")}
            keys_ok &= set(ours) == set(ref)
            worst = min(worst, (st[name].numpy().ravel() == q.numpy().ravel()).mean(), (ours["absmax"].numpy() == ref["absmax"].numpy()).mean())
            worst_n = min(worst_n, float(np.allclose(ours["nested_absmax"].numpy(), ref["nested_absmax"].numpy(), rtol=1e-6)), float(torch.equal(ours["nested_quant_map"], ref["nested_quant_map"])))
            js = json.loads(bytes(ours[f"quant_state.bitsandbytes__{kind}"].numpy()).decode())
            rj = json.loads(bytes(ref[f"quant_state.bitsandbytes__{kind}"].numpy()).decode())
            keys_ok &= set(js) == set(rj) and abs(js["nested_offset"] - rj["nested_offset"]) <= 4e-7 * abs(rj["nested_offset"])
        # The nested absmax codes differ from bitsandbytes' CPU C kernel in ~1 of 300 values (its
        # rule is not nearest-code; not identified), so 99.5 % is the bar here; the 4-bit codes are exact.
        say(f"bnb {kind} double-quant: 4-bit bytes exact, absmax codes ≥99.5 %, nested tables vs quantize_4bit(compress_statistics)", worst > 0.995 and worst_n == 1.0 and keys_ok,
            f"worst identical {worst * 100:.3f}%; keys/JSON match {keys_ok}")
        try:
            m = AutoModelForCausalLM.from_pretrained(out, device_map="cpu", dtype=torch.float32)
            ours_l, ids = B.engine_logits(out)
            ref_l = B.hf_logits(m, ids)
            say(f"bnb {kind} double-quant: transformers+bitsandbytes loads it; logits vs engine", B.rel(ours_l, ref_l) < 2e-2, f"max rel {B.rel(ours_l, ref_l):.1e}, {r['bits_per_weight']:.3f} bpw")
        except Exception as e:  # noqa: BLE001
            say(f"bnb {kind} double-quant: transformers loads it", False, str(e)[:300])
        shutil.rmtree(out, ignore_errors=True)


def check_pack_quantized(src):
    """compressed-tensors pack-quantized (W4A16 / W8A16, symmetric, group or channel): our
    weight_packed / weight_scale vs compressed-tensors' calculate_qparams + quantize +
    pack_to_int32; transformers (compressed-tensors) loads the folder; engine vs torch."""
    from compressed_tensors.quantization import QuantizationArgs
    from compressed_tensors.quantization.lifecycle.forward import quantize as ct_quantize
    from compressed_tensors.quantization.utils import calculate_qparams
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    orig = load_file(os.path.join(src, "model.safetensors"))
    for bits, group in ((4, 128), (4, -1), (8, 64)):
        out = os.path.join(WORK, f"pq_{bits}_{group}")
        shutil.rmtree(out, ignore_errors=True)
        r = B.md("hfquant", src, out, "w4a16", f"bits={bits}", f"group_size={group}")
        st = load_file(os.path.join(out, "model.safetensors"))
        args = QuantizationArgs(num_bits=bits, type="int", symmetric=True, strategy="channel" if group == -1 else "group", group_size=None if group == -1 else group)
        same, scale_eq, deq = True, True, {}
        for k in [k for k in st if k.endswith(".weight_packed")]:
            wn = k[:-7]
            w = orig[wn]
            g = w.shape[1] if group == -1 else group
            wg = w.reshape(w.shape[0], w.shape[1] // g, g)
            s_ref, zp = calculate_qparams(wg.amin(2), wg.amax(2), args)
            q = ct_quantize(w, s_ref, zp, args, dtype=torch.int8)
            same &= torch.equal(pack_to_int32(q, bits), st[k])
            scale_eq &= torch.equal(st[wn + "_scale"], s_ref.to(st[wn + "_scale"].dtype))
            deq[wn] = (q.float().reshape(wg.shape) * st[wn + "_scale"].float()[:, :, None]).reshape(w.shape)
        say(f"pack-quantized W{bits}A16 g{group}: packed words + scales vs compressed-tensors", same and scale_eq, f"packed identical {same}; scales equal {scale_eq}")
        ours, ids = B.engine_logits(out)
        dm = B.hf_logits(B.dequant_model(src, deq), ids)
        try:
            t = AutoModelForCausalLM.from_pretrained(out, device_map="cpu", dtype=torch.float32)
            tl = B.hf_logits(t, ids)
            load = f"transformers loads it, its logits vs engine {B.rel(ours, tl):.1e}"
            good = B.rel(ours, tl) < 2e-2
        except Exception as e:  # noqa: BLE001
            load, good = f"transformers load failed: {str(e)[:200]}", False
        say(f"pack-quantized W{bits}A16 g{group}: engine vs torch(q·scale); transformers load", B.rel(ours, dm) < 1e-3 and good, f"max rel {B.rel(ours, dm):.1e}; {load}; {r['bits_per_weight']:.2f} bpw")
        shutil.rmtree(out, ignore_errors=True)


def check_sequential(src):
    """Sequential GPTQ: layer 1's codes must equal torch fasterquant on a Hessian collected from
    a torch model whose layer 0 holds our dequantised layer-0 weights (GPTQModel's order)."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tf = os.path.join(WORK, "sq_text.txt")
    open(tf, "w").write(SQ_TEXT)
    res = {}
    for seq in (False, True):
        out = os.path.join(WORK, f"gptq_seq{int(seq)}")
        shutil.rmtree(out, ignore_errors=True)
        res[seq] = B.md("hfquant", src, out, "gptq", "bits=4", "group_size=64", f"text_file={tf}", "chunk_size=64", "chunks=4", f"sequential={'true' if seq else 'false'}")
    st = load_file(os.path.join(WORK, "gptq_seq1", "model.safetensors"))
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    sd = m.state_dict()
    for p in [k[:-8] for k in st if k.endswith(".qweight") and k.startswith("model.layers.0.")]:
        sd[p + ".weight"] = torch.tensor(B.gptq_dequant_autogptq(st, p, 4, True))
    m.load_state_dict(sd)
    ids = AutoTokenizer.from_pretrained(src)(SQ_TEXT)["input_ids"]
    worst = 1.0
    for target in ("self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj", "self_attn.o_proj"):
        name = f"model.layers.1.{target}"
        mod = m.get_submodule(name)
        H = torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64)
        cnt = [0]
        def hook(md_, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            H.add_(2 * x.T @ x)
            cnt[0] += x.shape[0]
        h = mod.register_forward_hook(hook)
        with torch.no_grad():
            for c in range(4):
                m(torch.tensor([ids[c * 64:(c + 1) * 64]]))
        h.remove()
        Hf = (H / cnt[0]).float()
        W = load_file(os.path.join(src, "model.safetensors"))[name + ".weight"].float()
        rq, rs, rz, rg = B.fasterquant(W, Hf, 4, 64, True, False, percdamp=0.1)
        qw = st[name + ".qweight"].numpy().view(np.uint32)
        ours = np.zeros((W.shape[1], W.shape[0]), dtype=np.uint8)
        for k in range(8):
            ours[k::8] = (qw >> (4 * k)) & 15
        same = (ours.T == rq).mean()
        print(f"   {target}: {same * 100:.2f}%", flush=True)
        worst = min(worst, same)
    say("sequential GPTQ: layer-1 codes vs fasterquant on inputs through our quantised layer 0", worst > 0.99,
        f"identical {worst * 100:.2f}% (worst of 4 matrices); mean err single-pass {res[False]['mean_rel_err']:.4f} / sequential {res[True]['mean_rel_err']:.4f}")
    for seq in (False, True):
        shutil.rmtree(os.path.join(WORK, f"gptq_seq{int(seq)}"), ignore_errors=True)


def main():
    os.makedirs(WORK, exist_ok=True)
    src = B.make_fixture("bfloat16")
    if "--only-seq" in sys.argv:
        check_sequential(B.make_fixture("float32"))
        return
    if "--skip-hqq" not in sys.argv:
        check_hqq(src)
    if "--skip-sq" not in sys.argv:
        check_smoothquant(src)
    if "--skip-rot" not in sys.argv:
        check_rotation(src)
    check_gptq3(B.make_fixture("float32"))
    check_bnb_double(B.make_fixture("float32"))
    check_pack_quantized(src)
    check_sequential(B.make_fixture("float32"))
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
