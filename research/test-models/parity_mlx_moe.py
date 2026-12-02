"""MLX output for mixture-of-experts models vs mlx_lm.convert (convert part A3).

    python3 parity_mlx_moe.py      # needs mlx + mlx_lm (and torch/transformers for the Qwen3-MoE fixture)

Fixtures: Mixtral and Qwen2-MoE from make_arch_fixtures.py (native/.work/convert4/arch/fixtures,
built if missing) plus a tiny Qwen3-MoE made here (its mlx-lm quant_predicate keeps mlp.gate at
8 bits, group 64). For each: our `modeldive mlx` folder must hold exactly mlx_lm.convert's tensors
(experts stacked into switch_mlp SwitchLinear weights, then quantised), bit for bit, and the same
config "quantization" block; mlx_lm loads ours and generates.
"""
import contextlib, io, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.abspath(os.path.join(HERE, "../../native"))
BIN = os.path.join(NATIVE, "target/release/modeldive")
W = os.environ.get("MD_ARCH_WORK", os.path.join(NATIVE, ".work/convert4/arch"))
FIX = os.path.join(W, "fixtures")
ok = True


def say(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{name}: {'ok' if good else 'FAIL'}  {detail}", flush=True)


def qwen3moe(d):
    if os.path.isdir(d):
        return
    import torch, transformers
    src = os.path.join(FIX, "qwen2moe")
    os.makedirs(d)
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), d)
    v = json.load(open(os.path.join(src, "config.json")))["vocab_size"]
    cfg = transformers.Qwen3MoeConfig(vocab_size=v, hidden_size=64, intermediate_size=128, moe_intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=16, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, max_position_embeddings=512)
    m = transformers.Qwen3MoeForCausalLM(cfg)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    m.to(torch.bfloat16).save_pretrained(d, safe_serialization=True)
    c = json.load(open(os.path.join(d, "config.json")))  # mlx-lm 0.32 reads rope_theta at the top level
    c.setdefault("rope_theta", (c.get("rope_parameters") or {}).get("rope_theta", 10000.0))
    c.setdefault("num_experts", c.get("num_local_experts"))  # transformers 5 renamed it
    json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=1)


def gguf_tokenizer(env):
    """MLX from a GGUF: tokenizer.json rebuilt from the GGUF's vocabulary encodes like the original."""
    from tokenizers import Tokenizer
    from mlx_lm import load, generate
    tiny = os.path.join(NATIVE, ".work/weights/tiny/qwen")
    d = os.path.join(W, "gguf-only"); out = os.path.join(W, "mlx-from-gguf")
    shutil.rmtree(d, ignore_errors=True); shutil.rmtree(out, ignore_errors=True); os.makedirs(d)
    g = os.path.join(d, "tiny.gguf")
    subprocess.run([BIN, "quantize", tiny, g, "BF16"], env=env, capture_output=True, check=True)
    r = subprocess.run([BIN, "mlx", g, out], env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(os.path.join(out, "tokenizer.json")):
        say("MLX from GGUF: tokenizer.json rebuilt", False, r.stderr[-300:]); return
    a = Tokenizer.from_file(os.path.join(out, "tokenizer.json")); b = Tokenizer.from_file(os.path.join(tiny, "tokenizer.json"))
    calib = open(os.path.join(NATIVE, "crates/engine/src/weights/calibration.txt")).read()
    texts = [calib, "Hello  world!\n\n  tabs\tand 1234567 numbers, don't <|im_start|>user\nhi<|im_end|>", "ünïcödé 中文 🙂"]
    bad = [t[:30] for t in texts if a.encode(t).ids != b.encode(t).ids]
    say("MLX from GGUF: rebuilt tokenizer.json encodes like the original", not bad, f"{len(texts)} texts, {sum(len(b.encode(t).ids) for t in texts)} tokens; differ {bad}")
    m, tok = load(out)
    text = generate(m, tok, "The harbour town", max_tokens=8)
    say("MLX from GGUF: mlx_lm loads it and generates", isinstance(text, str), repr(text[:40]))
    shutil.rmtree(d, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)


def main():
    import mlx.core as mx
    from mlx_lm import convert, load, generate
    if not os.path.isdir(os.path.join(FIX, "qwen2moe")):
        subprocess.run([sys.executable, os.path.join(HERE, "make_arch_fixtures.py"), FIX], check=True)
    qwen3moe(os.path.join(FIX, "qwen3moe"))
    env = {**os.environ, "MODELDIVE_SETTINGS_DIR": os.path.join(W, "settings")}
    cases = [("affine 4b g64", {"q_bits": 4, "q_group_size": 64}, []), ("affine 3b g32", {"q_bits": 3, "q_group_size": 32}, ["bits=3", "group_size=32"]),
             ("mixed_3_6", {"quant_predicate": "mixed_3_6"}, ["mixed=mixed_3_6"]), ("mxfp4", {"q_mode": "mxfp4", "q_group_size": 32}, ["mode=mxfp4", "group_size=32"])]
    for m in ["mixtral", "qwen2moe", "qwen3moe"]:
        src = os.path.join(FIX, m)
        for name, kw, args in cases:
            ref = os.path.join(W, "mlx-ref"); ours = os.path.join(W, "mlx-ours")
            shutil.rmtree(ref, ignore_errors=True); shutil.rmtree(ours, ignore_errors=True)
            with contextlib.redirect_stdout(io.StringIO()):
                convert(src, mlx_path=ref, quantize=True, **kw)
            r = subprocess.run([BIN, "mlx", src, ours, *args], env=env, capture_output=True, text=True)
            if r.returncode != 0:
                say(f"{m} MLX {name}", False, r.stderr[-300:]); continue
            a = mx.load(os.path.join(ours, "model.safetensors")); b = mx.load(os.path.join(ref, "model.safetensors"))
            diff = [k for k in b if k not in a or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not mx.array_equal(a[k], b[k]).item()]
            extra = sorted(set(a) - set(b))
            say(f"{m} MLX {name}: tensors identical to mlx_lm.convert", not diff and not extra, f"{len(b)} tensors, {len(diff)} differ {diff[:3]} extra {extra[:3]}")
            qa = json.load(open(os.path.join(ours, "config.json"))).get("quantization"); qb = json.load(open(os.path.join(ref, "config.json"))).get("quantization")
            # mlx-lm 0.32.0 writes some mixed-recipe entries as {"group_size": None, "mode": "affine"}
            # (its predicate dicts are filled in place by nn.quantize); None means the default.
            norm = lambda q: {k: ({kk: (q.get("group_size") if kk == "group_size" and vv is None else vv) for kk, vv in v.items() if kk != "mode"} if isinstance(v, dict) else v) for k, v in (q or {}).items()}
            qa, qb = norm(qa), norm(qb)
            say(f"{m} MLX {name}: same config quantization block", qa == qb, "" if qa == qb else f"ours {json.dumps(qa)[:200]} ref {json.dumps(qb)[:200]}")
            if name == "affine 4b g64":
                mm, tok = load(ours)
                text = generate(mm, tok, "The harbour town", max_tokens=8)
                say(f"{m}: mlx_lm loads our MLX folder and generates", isinstance(text, str), repr(text[:40]))
                p = subprocess.run([BIN, "mlx", src, ours + "-plan", "plan=1"], env=env, capture_output=True, text=True)
                say(f"{m}: plan lists stacked experts with From / Why", "switch_mlp" in p.stdout and '"why"' in p.stdout and '"from"' in p.stdout, "")
    shutil.rmtree(os.path.join(W, "mlx-ref"), ignore_errors=True); shutil.rmtree(os.path.join(W, "mlx-ours"), ignore_errors=True)
    gguf_tokenizer(env)
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
