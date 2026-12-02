"""Fixtures for ModelDive's model editing (engine::edit): a tiny Qwen2 (f32), reference edits
implemented here in torch from the standard formulas, and the logits transformers gives for each
edited model.

    .venv/bin/python research/test-models/make_edit.py

Writes native/crates/engine/tests/fixtures/edit/: model/ (tiny Qwen2 + byte BPE tokenizer),
cases.json (recipes), expected.safetensors (logits per case, ROME / MEMIT update formulas).
`cargo test -p modeldive-engine --test edit` compares; `parity_edit.py` compares every edited
tensor (≤1e-5) through the CLI.
"""
import json, os, sys
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_weights import tokenizer  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "../.."))
OUT = os.path.join(ROOT, "native/crates/engine/tests/fixtures/edit")
torch.manual_seed(0)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)

V, H, I, L, NH, NKV = 300, 32, 48, 4, 4, 2
HD = H // NH
SEQS = [[5, 17, 42, 99, 200, 3], [10, 11, 12, 250, 7, 8]]
TOWARDS = ["the cat sat on the mat and it was happy", "a good warm day in the sun"]
AWAY = ["the war is over and the rain is cold", "a bad and sad night alone"]


def tiny():
    cfg = Qwen2Config(vocab_size=V, hidden_size=H, intermediate_size=I, num_hidden_layers=L, num_attention_heads=NH, num_key_value_heads=NKV,
                      max_position_embeddings=256, rope_theta=10000.0, rms_norm_eps=1e-6, tie_word_embeddings=True, bos_token_id=297, eos_token_id=299,
                      attn_implementation="eager", torch_dtype="float32")
    m = Qwen2ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1.0 + torch.randn_like(p) * 0.1)
            elif n.endswith("bias"):
                p.copy_(torch.randn_like(p) * 0.05)
            else:
                p.copy_(torch.randn_like(p) * 0.08)
    return m


def state_dict(m):
    sd = {k: v.detach().clone().contiguous() for k, v in m.state_dict().items()}
    if m.config.tie_word_embeddings:
        sd.pop("lm_head.weight", None)
    return sd


# ---- reference edits ---------------------------------------------------------------------------

def ref_remove(sd, cfg, drop):
    out, k = {}, 0
    mp = {}
    for l in range(cfg["num_hidden_layers"]):
        if l not in drop:
            mp[l] = k
            k += 1
    for n, t in sd.items():
        if n.startswith("model.layers."):
            l = int(n.split(".")[2])
            if l in mp:
                out[n.replace(f"model.layers.{l}.", f"model.layers.{mp[l]}.", 1)] = t
        else:
            out[n] = t
    cfg = dict(cfg, num_hidden_layers=k)
    if "max_window_layers" in cfg:
        cfg["max_window_layers"] = sum(1 for l in range(min(cfg["max_window_layers"], L)) if l in mp)
    if "layer_types" in cfg and isinstance(cfg["layer_types"], list):
        cfg["layer_types"] = [t for i, t in enumerate(cfg["layer_types"]) if i in mp]
    return out, cfg


def top(scores, k):
    idx = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:k]
    return sorted(idx)


def magnitude_heads(sd, l):
    o = sd[f"model.layers.{l}.self_attn.o_proj.weight"].double()
    q = sd[f"model.layers.{l}.self_attn.q_proj.weight"].double()
    return [float(o[:, h * HD:(h + 1) * HD].norm() * q[h * HD:(h + 1) * HD].norm()) for h in range(NH)]


def magnitude_neurons(sd, l):
    d = sd[f"model.layers.{l}.mlp.down_proj.weight"].double()
    u = sd[f"model.layers.{l}.mlp.up_proj.weight"].double()
    return [float(x) for x in d.norm(dim=0) * u.norm(dim=1)]


def ref_keep_heads(sd, cfg, keep):
    sd = dict(sd)
    per_group, g = keep // NKV, NH // NKV
    for l in range(L):
        s = magnitude_heads(sd, l)
        kept = []
        for grp in range(NKV):
            kept += [grp * g + j for j in top(s[grp * g:(grp + 1) * g], per_group)]
        rows = [h * HD + i for h in kept for i in range(HD)]
        for t in ["q_proj.weight", "q_proj.bias"]:
            sd[f"model.layers.{l}.self_attn.{t}"] = sd[f"model.layers.{l}.self_attn.{t}"][rows].contiguous()
        sd[f"model.layers.{l}.self_attn.o_proj.weight"] = sd[f"model.layers.{l}.self_attn.o_proj.weight"][:, rows].contiguous()
    return sd, dict(cfg, num_attention_heads=per_group * NKV, head_dim=HD)


def ref_keep_neurons(sd, cfg, keep):
    sd = dict(sd)
    for l in range(L):
        k = top(magnitude_neurons(sd, l), keep)
        for t in ["gate_proj", "up_proj"]:
            sd[f"model.layers.{l}.mlp.{t}.weight"] = sd[f"model.layers.{l}.mlp.{t}.weight"][k].contiguous()
        sd[f"model.layers.{l}.mlp.down_proj.weight"] = sd[f"model.layers.{l}.mlp.down_proj.weight"][:, k].contiguous()
    return sd, dict(cfg, intermediate_size=keep)


def ref_zero_heads(sd, cfg, heads):
    sd = dict(sd)
    for l, h in heads:
        w = sd[f"model.layers.{l}.self_attn.o_proj.weight"].clone()
        w[:, h * HD:(h + 1) * HD] = 0
        sd[f"model.layers.{l}.self_attn.o_proj.weight"] = w
    return sd, cfg


def ref_replace(sd, cfg, layer, donor_sd, from_layer):
    sd = dict(sd)
    for n, t in donor_sd.items():
        p = f"model.layers.{from_layer}."
        if n.startswith(p):
            sd[f"model.layers.{layer}." + n[len(p):]] = t.clone()
    return sd, cfg


def hidden_last(m, tok, texts, state):
    acc = None
    for t in texts:
        ids = tok(t)["input_ids"]
        with torch.no_grad():
            hs = m(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
        v = hs[state][0, -1].double()
        acc = v if acc is None else acc + v
    return acc / len(texts)


def ref_bias(sd, cfg, layer, vec):
    sd = dict(sd)
    sd[f"model.layers.{layer}.mlp.down_proj.bias"] = vec.float().clone()
    return sd, cfg


def ref_as_llama(sd, cfg):
    sd = dict(sd)
    sizes = {"self_attn.q_proj": NH * HD, "self_attn.k_proj": NKV * HD, "self_attn.v_proj": NKV * HD, "self_attn.o_proj": H, "mlp.gate_proj": I, "mlp.up_proj": I, "mlp.down_proj": H}
    for l in range(cfg["num_hidden_layers"]):
        for t, n in sizes.items():
            k = f"model.layers.{l}.{t}.bias"
            if k not in sd:
                sd[k] = torch.zeros(n)
    cfg = dict(cfg, model_type="llama", architectures=["LlamaForCausalLM"], attention_bias=True, mlp_bias=True, head_dim=HD)
    for k in ["use_sliding_window", "sliding_window", "max_window_layers"]:
        cfg.pop(k, None)
    return sd, cfg


def ref_dir_scale(sd, cfg, d, scale, layers, embed, keep_norm):
    """Orthogonalisation (scale 0) and its generalisation: W ← (I + (s−1) r rᵀ) W on the output side
    of every residual write; E ← E (I + (s−1) r rᵀ) on embedding rows; optionally each column / row
    rescaled to its original norm."""
    sd = dict(sd)
    r = (d / d.norm()).double()
    P = torch.eye(H, dtype=torch.float64) + (scale - 1.0) * torch.outer(r, r)
    for l in layers:
        for t in ["self_attn.o_proj.weight", "mlp.down_proj.weight", "self_attn.o_proj.bias", "mlp.down_proj.bias"]:
            k = f"model.layers.{l}.{t}"
            if k not in sd:
                continue
            w = sd[k].double()
            if w.dim() == 1:
                y = P @ w
            else:
                y = P @ w
                if keep_norm:
                    y = y * (w.norm(dim=0) / y.norm(dim=0).clamp_min(1e-300))[None, :]
            sd[k] = y.float()
    if embed:
        if cfg.get("tie_word_embeddings", True):
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
            cfg = dict(cfg, tie_word_embeddings=False)
        e = sd["model.embed_tokens.weight"].double()
        y = e @ P.T
        if keep_norm:
            y = y * (e.norm(dim=1) / y.norm(dim=1).clamp_min(1e-300))[:, None]
        sd["model.embed_tokens.weight"] = y.float()
    return sd, cfg


def build(sd, cfg):
    if cfg.get("model_type") == "llama":
        c = LlamaConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type")})
        m = LlamaForCausalLM(c)
    else:
        c = Qwen2Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type")})
        m = Qwen2ForCausalLM(c)
    c._attn_implementation = "eager"
    m = m.float().eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    if cfg.get("tie_word_embeddings", True):
        m.tie_weights()
    return m


def logits(m, steer=None):
    out = []
    hooks = []
    if steer is not None:
        layer, vec = steer
        hooks.append(m.model.layers[layer].register_forward_hook(lambda mod, inp, o: (o[0] + vec.float(),) + tuple(o[1:]) if isinstance(o, tuple) else o + vec.float()))
    with torch.no_grad():
        for s in SEQS:
            out.append(m(input_ids=torch.tensor([s])).logits[0].float())
    for h in hooks:
        h.remove()
    return torch.stack(out)


def save_model(folder, sd, cfg):
    os.makedirs(folder, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    json.dump(cfg, open(os.path.join(folder, "config.json"), "w"), indent=1)


def base_config():
    return {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
            "num_attention_heads": NH, "num_key_value_heads": NKV, "vocab_size": V, "max_position_embeddings": 256, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "tie_word_embeddings": True, "hidden_act": "silu", "bos_token_id": 297, "eos_token_id": 299, "torch_dtype": "float32"}


def reference(case, sd, cfg, m, tok, model_dir):
    """The torch-edited (state dict, config, runtime steer) for a case's recipe."""
    steer = None
    for e in case["edits"]:
        k = e["kind"]
        if k == "remove_layers":
            pass
        elif k == "prune_heads" and e.get("mode") == "zero":
            sd, cfg = ref_zero_heads(sd, cfg, e["list"])
        elif k == "prune_heads":
            sd, cfg = ref_keep_heads(sd, cfg, e["keep"])
        elif k == "prune_neurons":
            sd, cfg = ref_keep_neurons(sd, cfg, e["keep"])
        elif k == "replace_layer":
            sd, cfg = ref_replace(sd, cfg, e["layer"], state_dict(m), e["from_layer"])
        elif k == "steer":
            v = (hidden_last(m, tok, e["towards"], e["layer"] + 1) - hidden_last(m, tok, e["away"], e["layer"] + 1)) * e["strength"]
            if e.get("llama_compatible"):
                sd, cfg = ref_as_llama(sd, cfg)
            sd, cfg = ref_bias(sd, cfg, e["layer"], v)
            steer = (e["layer"], v)
        elif k == "direction":
            s = e["state"]
            d = hidden_last(m, tok, [x for i, x in enumerate(e["a"]) if not (len(e["a"]) >= 4 and i % 4 == 3)], s) - hidden_last(m, tok, [x for i, x in enumerate(e["b"]) if not (len(e["b"]) >= 4 and i % 4 == 3)], s)
            if e["op"] == "add":
                layer = max(s - 1, 0)
                sd, cfg = ref_bias(sd, cfg, layer, d * e["value"])
                steer = (layer, d * e["value"])
            else:
                sd, cfg = ref_dir_scale(sd, cfg, d, e["value"], e.get("layers", list(range(L))), e.get("embed", True), e.get("keep_norm", False))
    drops = [l for e in case["edits"] if e["kind"] == "remove_layers" for l in e["layers"]]
    if drops:
        sd, cfg = ref_remove(sd, cfg, drops)
    return sd, cfg, steer


CASES = [
    {"name": "remove", "edits": [{"kind": "remove_layers", "layers": [1, 2]}]},
    {"name": "keep_heads", "edits": [{"kind": "prune_heads", "by": "magnitude", "keep": 2}]},
    {"name": "keep_neurons", "edits": [{"kind": "prune_neurons", "by": "magnitude", "keep": 32}]},
    {"name": "zero_heads", "edits": [{"kind": "prune_heads", "mode": "zero", "list": [[0, 1], [2, 3]]}]},
    {"name": "replace", "edits": [{"kind": "replace_layer", "layer": 1, "from": "@model", "from_layer": 2}]},
    {"name": "steer_bias", "edits": [{"kind": "steer", "layer": 1, "towards": TOWARDS, "away": AWAY, "strength": 3.0}]},
    {"name": "steer_llama", "edits": [{"kind": "steer", "layer": 2, "towards": TOWARDS, "away": AWAY, "strength": 2.0, "llama_compatible": True}]},
    {"name": "ablate", "edits": [{"kind": "direction", "a": TOWARDS * 2, "b": AWAY * 2, "state": 2, "op": "scale", "value": 0.0}]},
    {"name": "amplify_norm", "edits": [{"kind": "direction", "a": TOWARDS * 2, "b": AWAY * 2, "state": 3, "op": "scale", "value": 2.0, "keep_norm": True}]},
    {"name": "add_dir", "edits": [{"kind": "direction", "a": TOWARDS * 2, "b": AWAY * 2, "state": 2, "op": "add", "value": 1.5}]},
    {"name": "combo", "edits": [{"kind": "prune_neurons", "by": "magnitude", "keep": 40}, {"kind": "direction", "a": TOWARDS * 2, "b": AWAY * 2, "state": 1, "op": "scale", "value": 0.0, "layers": [0, 1, 2], "embed": False}, {"kind": "remove_layers", "layers": [3]}]},
]


def main():
    os.makedirs(OUT, exist_ok=True)
    mdir = os.path.join(OUT, "model")
    m = tiny()
    sd0 = state_dict(m)
    cfg0 = base_config()
    save_model(mdir, sd0, cfg0)
    tokenizer(mdir, V)
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(mdir, "tokenizer.json"))
    m = build(sd0, cfg0)
    out = {"base": logits(m)}
    refs = {}
    for c in CASES:
        sd, cfg, steer = reference(c, dict(sd0), dict(cfg0), m, tok, mdir)
        if steer is not None and cfg.get("model_type") == "qwen2":
            # transformers' Qwen2 has no down_proj bias: the engine-only bake equals runtime steering.
            plain = {k: v for k, v in sd.items() if not k.endswith("mlp.down_proj.bias")}
            out[c["name"]] = logits(build(plain, cfg), steer)
        else:
            out[c["name"]] = logits(build(sd, cfg))
        if steer is not None:
            # The baked model must equal runtime steering of the original.
            rt = logits(m, steer)
            assert (rt - out[c["name"]]).abs().max() < 1e-4, c["name"]
        refs[c["name"]] = (sd, cfg)
    # ROME / MEMIT closed forms on fixed inputs.
    g = torch.Generator().manual_seed(1)
    n_s, m_ = 40, I
    K = torch.randn(n_s, m_, generator=g, dtype=torch.float64)
    k = torch.randn(m_, generator=g, dtype=torch.float64)
    resid = torch.randn(H, generator=g, dtype=torch.float64)
    ridge = 1e-2
    C = K.T @ K / n_s + ridge * (K.pow(2).sum() / n_s / m_) * torch.eye(m_, dtype=torch.float64)
    ck = torch.linalg.solve(C, k)
    rome_dw = torch.outer(resid, ck / (ck @ k))
    keys = torch.randn(2, m_, generator=g, dtype=torch.float64)
    R = torch.randn(2, H, generator=g, dtype=torch.float64)
    lam = 3.0
    M = lam * C + keys.T @ keys
    memit_dw = R.T @ torch.linalg.solve(M, keys.T).T
    out.update({"rome_K": K, "rome_k": k, "rome_resid": resid, "rome_dw": rome_dw, "memit_keys": keys, "memit_R": R, "memit_dw": memit_dw})
    save_file({k: v.float().contiguous() for k, v in out.items()}, os.path.join(OUT, "expected.safetensors"))
    json.dump({"cases": CASES, "seqs": SEQS, "ridge": ridge, "lambda": lam}, open(os.path.join(OUT, "cases.json"), "w"), indent=1)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    print(f"wrote {OUT} ({total / 1024:.0f} KB)")
    return refs


if __name__ == "__main__":
    main()
