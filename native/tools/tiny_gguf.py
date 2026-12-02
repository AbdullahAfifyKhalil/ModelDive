"""Turn the tiny Hugging Face test models into GGUF files the way llama.cpp's converter does, then
check that the engine gives the same logits on both.

    .venv/bin/python native/tools/tiny_gguf.py TINY_DIR OUT_DIR

Follows convert_hf_to_gguf.py's conventions: tensor names, q/k rows reordered for llama-style
rotary, Gemma norms stored as 1 + w, experts stacked. Nothing is downloaded.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import gguf
from safetensors.numpy import load_file

ARCH = {"llama": "llama", "mistral": "llama", "granite": "granite", "qwen2": "qwen2", "qwen3": "qwen3", "qwen3_moe": "qwen3moe",
        "mixtral": "llama", "gemma": "gemma", "gemma2": "gemma2", "gemma3": "gemma3", "olmoe": "olmoe",
        "granite": "granite", "starcoder2": "starcoder2", "phi3": "phi3", "stablelm": "stablelm"}
PART = {"input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down", "mlp.gate": "ffn_gate_inp", "block_sparse_moe.gate": "ffn_gate_inp",
        "post_feedforward_layernorm": "post_ffw_norm", "self_attn.qkv_proj": "attn_qkv", "mlp.gate_up_proj": "ffn_up"}


def permute(w, heads):
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def convert(src: Path, out: Path, qtype):
    cfg = json.loads((src / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    mt = cfg["model_type"].replace("_text", "")
    arch = ARCH[mt]
    gemma = mt.startswith("gemma")
    t = {}
    for f in sorted(src.glob("*.safetensors")):
        t.update(load_file(f))
    w = gguf.GGUFWriter(str(out), arch)
    heads, kv = cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    hd = cfg.get("head_dim") or cfg["hidden_size"] // heads
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg.get("intermediate_size", 0))
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_context_length(cfg.get("max_position_embeddings", 2048))
    w.add_layer_norm_rms_eps(cfg.get("rms_norm_eps", 1e-6))
    rp = cfg.get("rope_parameters") or {}
    if isinstance(rp, dict) and "full_attention" in rp:
        rp = rp["full_attention"]
    w.add_rope_freq_base(rp.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    if cfg.get("num_experts") or cfg.get("num_local_experts"):
        w.add_expert_count(cfg.get("num_experts") or cfg["num_local_experts"])
        w.add_expert_used_count(cfg["num_experts_per_tok"])
        if cfg.get("moe_intermediate_size"):
            w.add_expert_feed_forward_length(cfg["moe_intermediate_size"])
    if cfg.get("sliding_window") and gemma:
        w.add_sliding_window(cfg["sliding_window"])
    if "norm_topk_prob" in cfg:
        w.add_bool(f"{arch}.expert_weights_norm", bool(cfg["norm_topk_prob"]))
    if gemma and cfg.get("query_pre_attn_scalar") and cfg["query_pre_attn_scalar"] != hd:
        w.add_float32(f"{arch}.attention.scale", cfg["query_pre_attn_scalar"] ** -0.5)
    if mt == "granite":
        for k, g in (("embedding_multiplier", "embedding_scale"), ("residual_multiplier", "residual_scale"), ("attention_multiplier", "attention.scale"), ("logits_scaling", "logit_scale")):
            w.add_float32(f"{arch}.{g}", cfg[k])
    for k in ("attn_logit_softcapping", "final_logit_softcapping"):
        if cfg.get(k):
            w.add_float32(f"{arch}.{k}", cfg[k])
    experts = {}

    def put(name, a):
        a = np.ascontiguousarray(a.astype(np.float32))
        kind = qtype if a.ndim >= 2 and a.shape[-1] % 32 == 0 and "token_embd" not in name else gguf.GGMLQuantizationType.F32
        if kind in (gguf.GGMLQuantizationType.F32,):
            w.add_tensor(name, a)
        elif kind == gguf.GGMLQuantizationType.F16:
            w.add_tensor(name, a.astype(np.float16))
        else:
            w.add_tensor(name, gguf.quants.quantize(a, kind), raw_dtype=kind)

    for name, a in t.items():
        a = a.astype(np.float32)
        norm = name.endswith("norm.weight")
        if gemma and norm:
            a = a + 1
        name = name.replace("model.language_model.", "model.")
        if name == "model.embed_tokens.weight":
            put("token_embd.weight", a); continue
        if name == "model.norm.weight":
            put("output_norm.weight", a); continue
        if name == "lm_head.weight":
            put("output.weight", a); continue
        if not name.startswith("model.layers."):
            continue
        rest = name[len("model.layers."):]
        layer, rest = rest.split(".", 1)
        stem, kind = rest.rsplit(".", 1)
        if ".experts." in stem:
            e, proj = stem.split(".experts.")[1].split(".", 1)
            experts.setdefault((layer, proj), {})[int(e)] = a
            continue
        if stem == "post_attention_layernorm":
            g = "post_attention_norm" if gemma and mt != "gemma" else "ffn_norm"
        elif stem == "pre_feedforward_layernorm":
            g = "ffn_norm"
        else:
            g = PART.get(stem)
        if g is None:
            print("  skipped", name); continue
        if arch in ("llama", "granite") and g in ("attn_q", "attn_k") and kind == "weight":
            a = permute(a, heads if g == "attn_q" else kv)
        put(f"blk.{layer}.{g}.{kind}", a)
    for (layer, proj), d in experts.items():
        g = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps", "w1": "ffn_gate_exps", "w3": "ffn_up_exps", "w2": "ffn_down_exps"}[proj]
        put(f"blk.{layer}.{g}.weight", np.stack([d[i] for i in sorted(d)]))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def logits(path):
    r = subprocess.run(["native/target/release/modeldive", "run-ids", str(path), "1,5,9,13,2,7", "3,11"], capture_output=True, text=True)
    if r.returncode:
        return r.stderr.strip()
    return np.array(json.loads(r.stdout)["logits"], dtype=np.float64)


tiny, outdir = Path(sys.argv[1]), Path(sys.argv[2])
outdir.mkdir(exist_ok=True)
names = sys.argv[3:] or ["llama", "mistral", "qwen2", "qwen3", "qwen3_moe", "mixtral", "gemma", "gemma2", "gemma3", "granite"]
Q = gguf.GGMLQuantizationType
for n in names:
    ref = logits(tiny / n)
    for q in (Q.F32, Q.F16, Q.Q8_0, Q.Q4_0):
        out = outdir / f"{n}-{q.name}.gguf"
        try:
            convert(tiny / n, out, q)
        except Exception as e:
            print(f"{n:10s} {q.name:5s} convert failed: {e}"); continue
        got = logits(out)
        if isinstance(got, str) or isinstance(ref, str):
            print(f"{n:10s} {q.name:5s} ERROR {got if isinstance(got, str) else ref}"); continue
        diff = np.abs(got - ref).max()
        top = (got.reshape(-1, got.size // 8).argmax(-1) == ref.reshape(-1, ref.size // 8).argmax(-1)).mean()
        print(f"{n:10s} {q.name:5s} max diff {diff:.2e}  same top token {top:.0%}")
