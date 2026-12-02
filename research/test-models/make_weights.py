"""Tiny models for the weights tools (Convert tab), with numpy only.

    python3 make_weights.py OUT_DIR

Writes:
  qwen/        a random Qwen2 (bf16, tied embeddings, byte-level BPE tokenizer, chat template)
  llama/       a random Llama (f32, untied head) — checks llama.cpp's q/k row permutation
  tuned/       qwen + a rank-4 change in every q_proj/v_proj/down_proj (+ a little noise)
  other/       a second random qwen (merging)
  adapter/     a PEFT LoRA adapter for qwen (r=4, alpha=8)
"""
import json, os, struct, sys
import numpy as np

H, I, L, NH, NKV, V = 256, 512, 4, 4, 2, 300


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


def tokenizer(folder, n_vocab):
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: i for i, b in enumerate(range(256))}
    merges = []
    pairs = [("Ġ", "t"), ("h", "e"), ("Ġt", "he"), ("i", "n"), ("a", "n"), ("e", "r"), ("o", "n"), ("Ġ", "a"), ("r", "e"), ("a", "t"), ("e", "n"), ("Ġ", "s"), ("o", "r"), ("e", "s"), ("Ġ", "w"), ("i", "s"), ("Ġ", "o"), ("i", "t"), ("a", "l"), ("Ġ", "c")]
    for a, b in pairs:
        if a + b not in vocab and len(vocab) < n_vocab - 4:
            vocab[a + b] = len(vocab)
            merges.append(f"{a} {b}")
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    added = []
    for s in specials:
        added.append({"id": len(vocab), "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True})
        vocab[s] = len(vocab)
    tok = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False, "vocab": {k: v for k, v in vocab.items() if k not in specials}, "merges": merges},
    }
    json.dump(tok, open(os.path.join(folder, "tokenizer.json"), "w"), ensure_ascii=False)
    tc = {"add_bos_token": False, "bos_token": None, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
          "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"}
    json.dump(tc, open(os.path.join(folder, "tokenizer_config.json"), "w"))
    return len(vocab)


def bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r


def save_st(path, tensors, dtype="BF16"):
    header, blobs, at = {}, [], 0
    for name, a in tensors.items():
        if dtype == "BF16":
            b = bf16(a).tobytes(); code = "BF16"
        else:
            b = a.astype(np.float32).tobytes(); code = "F32"
        header[name] = {"dtype": code, "shape": list(a.shape), "data_offsets": [at, at + len(b)]}
        blobs.append(b); at += len(b)
    header["__metadata__"] = {"format": "pt"}
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for b in blobs:
            f.write(b)


def as_bf16_f32(a):
    return (bf16(a).astype(np.uint32) << 16).view(np.float32)


def model(rng, arch="qwen2", tied=True):
    hd = H // NH
    t = {"model.embed_tokens.weight": rng.standard_normal((V, H)) * 0.05}
    for i in range(L):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = 1 + rng.standard_normal(H) * 0.05
        t[p + "post_attention_layernorm.weight"] = 1 + rng.standard_normal(H) * 0.05
        t[p + "self_attn.q_proj.weight"] = rng.standard_normal((NH * hd, H)) / np.sqrt(H)
        t[p + "self_attn.k_proj.weight"] = rng.standard_normal((NKV * hd, H)) / np.sqrt(H)
        t[p + "self_attn.v_proj.weight"] = rng.standard_normal((NKV * hd, H)) / np.sqrt(H)
        t[p + "self_attn.o_proj.weight"] = rng.standard_normal((H, NH * hd)) / np.sqrt(H)
        if arch == "qwen2":
            t[p + "self_attn.q_proj.bias"] = rng.standard_normal(NH * hd) * 0.02
            t[p + "self_attn.k_proj.bias"] = rng.standard_normal(NKV * hd) * 0.02
            t[p + "self_attn.v_proj.bias"] = rng.standard_normal(NKV * hd) * 0.02
        t[p + "mlp.gate_proj.weight"] = rng.standard_normal((I, H)) / np.sqrt(H)
        t[p + "mlp.up_proj.weight"] = rng.standard_normal((I, H)) / np.sqrt(H)
        t[p + "mlp.down_proj.weight"] = rng.standard_normal((H, I)) / np.sqrt(I)
    t["model.norm.weight"] = 1 + rng.standard_normal(H) * 0.05
    if not tied:
        t["lm_head.weight"] = rng.standard_normal((V, H)) * 0.05
    return {k: v.astype(np.float32) for k, v in t.items()}


def config(arch, tied):
    c = {"architectures": ["Qwen2ForCausalLM" if arch == "qwen2" else "LlamaForCausalLM"], "model_type": arch,
         "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L, "num_attention_heads": NH,
         "num_key_value_heads": NKV, "vocab_size": V, "max_position_embeddings": 2048, "rms_norm_eps": 1e-6,
         "rope_theta": 10000.0, "tie_word_embeddings": tied, "hidden_act": "silu", "bos_token_id": V - 3, "eos_token_id": V - 1,
         "torch_dtype": "bfloat16"}
    return c


def write(folder, t, arch, tied, dtype="BF16"):
    os.makedirs(folder, exist_ok=True)
    save_st(os.path.join(folder, "model.safetensors"), t, dtype)
    json.dump(config(arch, tied), open(os.path.join(folder, "config.json"), "w"), indent=1)
    tokenizer(folder, V)


def main():
    out = sys.argv[1]
    rng = np.random.default_rng(7)
    q = model(rng, "qwen2", True)
    q = {k: as_bf16_f32(v) for k, v in q.items()}
    write(os.path.join(out, "qwen"), q, "qwen2", True)
    write(os.path.join(out, "llama"), model(np.random.default_rng(8), "llama", False), "llama", False, "F32")
    other = {k: as_bf16_f32(v) for k, v in model(np.random.default_rng(9), "qwen2", True).items()}
    write(os.path.join(out, "other"), other, "qwen2", True)
    # A fine-tune: rank-4 changes plus small noise in q, v, down.
    r2 = np.random.default_rng(10)
    tuned = dict(q)
    for k in list(q):
        if any(s in k for s in ("q_proj.weight", "v_proj.weight", "down_proj.weight")):
            o, i = q[k].shape
            d = (r2.standard_normal((o, 4)) @ r2.standard_normal((4, i))) * 0.01 + r2.standard_normal((o, i)) * 1e-4
            tuned[k] = as_bf16_f32(q[k] + d)
    write(os.path.join(out, "tuned"), tuned, "qwen2", True)
    # A PEFT adapter.
    ad = os.path.join(out, "adapter"); os.makedirs(ad, exist_ok=True)
    r3 = np.random.default_rng(11)
    lt = {}
    for k in q:
        if k.endswith(("q_proj.weight", "v_proj.weight", "o_proj.weight", "down_proj.weight")):
            o, i = q[k].shape
            stem = k[: -len(".weight")]
            lt[f"base_model.model.{stem}.lora_A.weight"] = r3.standard_normal((4, i)).astype(np.float32) * 0.05
            lt[f"base_model.model.{stem}.lora_B.weight"] = r3.standard_normal((o, 4)).astype(np.float32) * 0.05
    save_st(os.path.join(ad, "adapter_model.safetensors"), lt, "F32")
    json.dump({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj", "o_proj", "down_proj"], "fan_in_fan_out": False, "use_rslora": False, "task_type": "CAUSAL_LM"}, open(os.path.join(ad, "adapter_config.json"), "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
