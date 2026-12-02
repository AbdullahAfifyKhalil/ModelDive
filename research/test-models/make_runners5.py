"""Attention-free language models (round five): tiny random-weight Mamba, Mamba-2 and RWKV.

    .venv/bin/python research/test-models/make_runners5.py      (repo-root .venv; needs `rwkv`, `gguf`)

Variants:
  mamba_hf      transformers MambaForCausalLM (safetensors)
  mamba_orig    the same weights in the original state-spaces layout (pytorch_model.bin,
                backbone.embedding, d_model/n_layer config)
  mamba_gguf    the same weights as llama.cpp writes them (arch "mamba", ssm_* names, A = -exp(A_log))
  mamba2_hf     transformers Mamba2ForCausalLM (SSD, groups, gated RMS norm)
  rwkv4_hf      transformers RwkvForCausalLM (v4)
  rwkv4_pth     the same weights in the original BlinkDL .pth layout, reference = `rwkv` package
  rwkv5_pth     v5.2 "World" (matrix-valued state per head, gate, ln_x), reference = `rwkv` package
  rwkv6_pth     v6 (data-dependent decay and token shift through LoRA-style mixers)
  rwkv7_pth     v7 "Goose" (generalised delta rule, v_first), reference = `rwkv` package RWKV_x070

expected.json per folder: `prompt` ids, `full` logits for every prompt position (one forward),
`steps` logits when the same prompt is fed one token at a time through the recurrent state,
`greedy` 6 ids continued greedily from the prompt. Output:
native/crates/engine/tests/fixtures/runners5/<name>/ (each < 500 KB). Also `world_tok/`: texts and
the ids the `rwkv` package's World tokenizer gives (the vocabulary is read from the package by
parity_runners5.py; the cargo test uses a cut-down vocabulary written here).
"""
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("RWKV_JIT_ON", "0")
os.environ.setdefault("RWKV_CUDA_ON", "0")
if "rwkv7" in sys.argv[1:]:
    os.environ["RWKV_V7_ON"] = "1"  # the package swaps its classes at import, so v7 runs in its own process

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners5")
VOCAB = 96
PROMPT = [3, 17, 42, 5, 88, 23, 9, 61, 30, 2]


def fresh(name):
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def save(d, prompt, full, steps, greedy, extra=None):
    e = {"prompt": prompt, "full": np.asarray(full, dtype=np.float64).round(6).tolist(), "steps": np.asarray(steps, dtype=np.float64).round(6).tolist(), "greedy": greedy}
    if extra:
        e.update(extra)
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump(e, f)


def randomize(model, std=0.3):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.rand_like(p) * 3 + 0.5))
            elif "norm" in name and name.endswith("weight") or name.endswith("ln_out.weight") or ".ln" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "time_mix" in name:
                p.copy_(torch.rand_like(p))
            else:
                p.copy_(std * torch.randn_like(p))
    model.eval()


def hf_case(model):
    ids = torch.tensor([PROMPT])
    with torch.no_grad():
        full = model(ids).logits[0].numpy()
        steps = []
        out = model(ids[:, :1], use_cache=True)
        steps.append(out.logits[0, -1].numpy())
        cache = out
        for i in range(1, len(PROMPT)):
            kw = {"use_cache": True}
            if hasattr(cache, "cache_params"):
                kw["cache_params"] = cache.cache_params
                kw["cache_position"] = torch.tensor([i])
            elif hasattr(cache, "state"):
                kw["state"] = cache.state
            out = model(ids[:, i:i + 1], **kw)
            steps.append(out.logits[0, -1].numpy())
            cache = out
        g = model.generate(ids, max_new_tokens=6, do_sample=False)[0, len(PROMPT):].tolist()
    return full, np.stack(steps), g


def mamba():
    from transformers import MambaConfig, MambaForCausalLM
    from safetensors.torch import save_file
    cfg = MambaConfig(vocab_size=VOCAB, hidden_size=32, state_size=8, num_hidden_layers=2, expand=2, conv_kernel=4, time_step_rank=4, tie_word_embeddings=True, use_cache=True)
    m = MambaForCausalLM(cfg)
    randomize(m)
    full, steps, g = hf_case(m)
    d = fresh("mamba_hf")
    m.save_pretrained(d, safe_serialization=True)
    save(d, PROMPT, full, steps, g)
    # The original state-spaces layout: same tensors, other names and config.
    sd = {k.replace("backbone.embeddings.", "backbone.embedding."): v.clone() for k, v in m.state_dict().items()}
    d2 = fresh("mamba_orig")
    torch.save(sd, os.path.join(d2, "pytorch_model.bin"))
    with open(os.path.join(d2, "config.json"), "w") as f:
        json.dump({"d_model": 32, "n_layer": 2, "vocab_size": VOCAB, "ssm_cfg": {"d_state": 8}, "rms_norm": True, "residual_in_fp32": True, "fused_add_norm": True, "pad_vocab_size_multiple": 8}, f)
    save(d2, PROMPT, full, steps, g)
    # llama.cpp's GGUF layout.
    import gguf
    d3 = fresh("mamba_gguf")
    w = gguf.GGUFWriter(os.path.join(d3, "model.gguf"), "mamba")
    w.add_context_length(1 << 20)
    w.add_embedding_length(32)
    w.add_block_count(2)
    w.add_ssm_conv_kernel(4)
    w.add_ssm_inner_size(64)
    w.add_ssm_state_size(8)
    w.add_ssm_time_step_rank(4)
    w.add_layer_norm_rms_eps(1e-5)
    names = {"in_proj.weight": "ssm_in.weight", "conv1d.weight": "ssm_conv1d.weight", "conv1d.bias": "ssm_conv1d.bias", "x_proj.weight": "ssm_x.weight", "dt_proj.weight": "ssm_dt.weight", "dt_proj.bias": "ssm_dt.bias", "D": "ssm_d", "out_proj.weight": "ssm_out.weight"}
    for k, v in m.state_dict().items():
        a = v.float().numpy()
        if k == "backbone.embeddings.weight":
            w.add_tensor("token_embd.weight", a)
        elif k == "backbone.norm_f.weight":
            w.add_tensor("output_norm.weight", a)
        elif k.startswith("backbone.layers."):
            layer, rest = k[len("backbone.layers."):].split(".", 1)
            if rest == "norm.weight":
                w.add_tensor(f"blk.{layer}.attn_norm.weight", a)
            elif rest == "mixer.A_log":
                w.add_tensor(f"blk.{layer}.ssm_a", -np.exp(a))
            elif rest.startswith("mixer."):
                part = rest[len("mixer."):]
                if part == "conv1d.weight":
                    a = a.squeeze(1)
                w.add_tensor(f"blk.{layer}.{names[part]}", a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    save(d3, PROMPT, full, steps, g)


def mamba2():
    from transformers import Mamba2Config, Mamba2ForCausalLM
    cfg = Mamba2Config(vocab_size=VOCAB, hidden_size=32, num_heads=8, head_dim=8, state_size=16, n_groups=2, num_hidden_layers=2, expand=2, conv_kernel=4, chunk_size=4, tie_word_embeddings=False, use_cache=True)
    m = Mamba2ForCausalLM(cfg)
    randomize(m)
    with torch.no_grad():
        for l in m.backbone.layers:
            l.mixer.dt_bias.copy_(torch.randn_like(l.mixer.dt_bias) * 0.5 - 1.0)
    full, steps, g = hf_case(m)
    d = fresh("mamba2_hf")
    m.save_pretrained(d, safe_serialization=True)
    save(d, PROMPT, full, steps, g)


def rwkv4():
    from transformers import RwkvConfig, RwkvForCausalLM
    cfg = RwkvConfig(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=2, attention_hidden_size=32, intermediate_size=64, context_length=64, rescale_every=0, tie_word_embeddings=False)
    m = RwkvForCausalLM(cfg)
    randomize(m)
    full, steps, g = hf_case(m)
    d = fresh("rwkv4_hf")
    m.save_pretrained(d, safe_serialization=True)
    save(d, PROMPT, full, steps, g)
    # The BlinkDL layout of the same weights.
    ren = {"attention.time_mix_key": "att.time_mix_k", "attention.time_mix_value": "att.time_mix_v", "attention.time_mix_receptance": "att.time_mix_r", "attention.": "att.",
           "feed_forward.time_mix_key": "ffn.time_mix_k", "feed_forward.time_mix_receptance": "ffn.time_mix_r", "feed_forward.": "ffn.", "pre_ln": "ln0"}
    sd = {}
    for k, v in m.state_dict().items():
        k2 = k.replace("rwkv.embeddings.", "emb.").replace("rwkv.", "")
        for a, b in ren.items():
            if a in k2:
                k2 = k2.replace(a, b)
                break
        sd[k2] = v.clone()
    d2 = fresh("rwkv4_pth")
    p = os.path.join(d2, "model.pth")
    torch.save(sd, p)
    ref_full, ref_steps, ref_g = rwkv_ref(p)
    print("rwkv4 pth vs hf", np.abs(ref_full - full).max())
    save(d2, PROMPT, ref_full, ref_steps, ref_g)


def rnd(*shape, std=0.3):
    return std * torch.randn(*shape)


def orig_common(C, F, layers, sd):
    sd["emb.weight"] = rnd(VOCAB, C, std=0.5)
    sd["blocks.0.ln0.weight"] = 1 + rnd(C, std=0.1)
    sd["blocks.0.ln0.bias"] = rnd(C, std=0.1)
    for i in range(layers):
        b = f"blocks.{i}."
        for n in ["ln1", "ln2"]:
            sd[b + n + ".weight"] = 1 + rnd(C, std=0.1)
            sd[b + n + ".bias"] = rnd(C, std=0.1)
        sd[b + "ffn.key.weight"] = rnd(F, C)
        sd[b + "ffn.receptance.weight"] = rnd(C, C)
        sd[b + "ffn.value.weight"] = rnd(C, F)
    sd["ln_out.weight"] = 1 + rnd(C, std=0.1)
    sd["ln_out.bias"] = rnd(C, std=0.1)
    sd["head.weight"] = rnd(VOCAB, C)


def rwkv5():
    torch.manual_seed(5)
    C, H, F, L = 32, 4, 64, 2
    N = C // H
    sd = {}
    orig_common(C, F, L, sd)
    for i in range(L):
        a = f"blocks.{i}.att."
        for n in ["time_mix_k", "time_mix_v", "time_mix_r", "time_mix_g"]:
            sd[a + n] = torch.rand(1, 1, C)
        sd[a + "time_decay"] = rnd(H, N, std=1.0) - 0.5
        sd[a + "time_faaaa"] = rnd(H, N, std=0.5)
        for n in ["receptance", "key", "value", "gate", "output"]:
            sd[a + n + ".weight"] = rnd(C, C)
        sd[a + "ln_x.weight"] = 1 + rnd(C, std=0.1)
        sd[a + "ln_x.bias"] = rnd(C, std=0.1)
        sd[f"blocks.{i}.ffn.time_mix_k"] = torch.rand(1, 1, C)
        sd[f"blocks.{i}.ffn.time_mix_r"] = torch.rand(1, 1, C)
    write_pth("rwkv5_pth", sd)


def rwkv6():
    torch.manual_seed(6)
    C, H, F, L, DM, DD = 32, 4, 64, 2, 4, 8
    N = C // H
    sd = {}
    orig_common(C, F, L, sd)
    for i in range(L):
        a = f"blocks.{i}.att."
        for n in ["time_maa_x", "time_maa_w", "time_maa_k", "time_maa_v", "time_maa_r", "time_maa_g"]:
            sd[a + n] = torch.rand(1, 1, C)
        sd[a + "time_maa_w1"] = rnd(C, DM * 5)
        sd[a + "time_maa_w2"] = rnd(5, DM, C)
        sd[a + "time_decay"] = rnd(1, 1, C, std=1.0) - 0.5
        sd[a + "time_decay_w1"] = rnd(C, DD)
        sd[a + "time_decay_w2"] = rnd(DD, C)
        sd[a + "time_faaaa"] = rnd(H, N, std=0.5)
        for n in ["receptance", "key", "value", "gate", "output"]:
            sd[a + n + ".weight"] = rnd(C, C)
        sd[a + "ln_x.weight"] = 1 + rnd(C, std=0.1)
        sd[a + "ln_x.bias"] = rnd(C, std=0.1)
        sd[f"blocks.{i}.ffn.time_maa_k"] = torch.rand(1, 1, C)
        sd[f"blocks.{i}.ffn.time_maa_r"] = torch.rand(1, 1, C)
    write_pth("rwkv6_pth", sd)


def rwkv7():
    torch.manual_seed(7)
    C, H, F, L, D = 32, 4, 64, 3, 8
    N = C // H
    sd = {}
    orig_common(C, F, L, sd)
    for i in range(L):
        a = f"blocks.{i}.att."
        for n in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"]:
            sd[a + n] = torch.rand(1, 1, C)
        for n in ["w", "a", "v"]:
            sd[a + n + "0"] = rnd(1, 1, C, std=0.5)
            sd[a + n + "1"] = rnd(C, D)
            sd[a + n + "2"] = rnd(D, C)
        sd[a + "g1"] = rnd(C, D)
        sd[a + "g2"] = rnd(D, C)
        sd[a + "k_k"] = 0.5 + torch.rand(1, 1, C)
        sd[a + "k_a"] = torch.rand(1, 1, C)
        sd[a + "r_k"] = rnd(H, N)
        for n in ["receptance", "key", "value", "output"]:
            sd[a + n + ".weight"] = rnd(C, C)
        sd[a + "ln_x.weight"] = 1 + rnd(C, std=0.1)
        sd[a + "ln_x.bias"] = rnd(C, std=0.1)
        f = f"blocks.{i}.ffn."
        sd[f + "x_k"] = torch.rand(1, 1, C)
        del sd[f + "receptance.weight"]
    write_pth("rwkv7_pth", sd, v7=True)


def write_pth(name, sd, v7=False):
    d = fresh(name)
    p = os.path.join(d, "model.pth")
    torch.save(sd, p)
    full, steps, g = rwkv_ref(p, v7)
    save(d, PROMPT, full, steps, g)


def rwkv_ref(path, v7=False):
    """Full-prompt logits, one-token-at-a-time logits and a greedy continuation from the `rwkv` package."""
    import rwkv.model as rm
    if v7:
        model = rm.RWKV_x070(path[:-4], "cpu fp32")
    else:
        model = rm.RWKV(path, "cpu fp32")
    with torch.no_grad():
        full, _ = model.forward(PROMPT, None, full_output=True)
        state = None
        steps = []
        for t in PROMPT:
            out, state = model.forward([t], state)
            steps.append(out.float().numpy().copy())
        g = []
        out, state = model.forward(PROMPT, None)
        for _ in range(6):
            nxt = int(torch.argmax(out))
            g.append(nxt)
            out, state = model.forward([nxt], state)
    return full.float().numpy(), np.stack(steps), g


def world_tok():
    """Ids from the rwkv package's World tokenizer for awkward texts; a cut-down vocabulary for cargo test."""
    from rwkv.rwkv_tokenizer import TRIE_TOKENIZER
    import rwkv
    vocab = os.path.join(os.path.dirname(rwkv.__file__), "rwkv_vocab_v20230424.txt")
    tok = TRIE_TOKENIZER(vocab)
    texts = ["Hello world", "The quick brown fox jumps over the lazy dog.", "  spaces\tand\nnewlines  ", "مرحبا بالعالم", "日本語のテキスト", "emoji 🙂 and ½ ∑", "def f(x):\n    return x**2"]
    d = fresh("world_tok")
    lines = open(vocab, encoding="utf-8").read().splitlines()
    cases = [{"text": t, "ids": tok.encode(t)} for t in texts]
    used = {i for c in cases for i in c["ids"]}
    # Keep every single-byte token, the ids the texts use and their prefixes (the trie needs no more).
    keep = [l for l in lines if int(l.split(" ", 1)[0]) <= 256 or int(l.split(" ", 1)[0]) in used]
    with open(os.path.join(d, "rwkv_vocab_v20230424.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(keep) + "\n")
    # With a cut-down vocabulary the longest match may differ: record ids from the cut-down trie too.
    small = TRIE_TOKENIZER(os.path.join(d, "rwkv_vocab_v20230424.txt"))
    for c in cases:
        c["ids_small"] = small.encode(c["text"])
        assert small.decode(c["ids_small"]) == c["text"]
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump(cases, f, ensure_ascii=False)


if __name__ == "__main__":
    if not sys.argv[1:]:
        for group in (["mamba", "mamba2", "rwkv4", "rwkv5", "rwkv6", "world_tok"], ["rwkv7"]):
            subprocess.run([sys.executable, __file__] + group, check=True)
        sys.exit(0)
    which = sys.argv[1:]
    for w in which:
        globals()[w]()
        print("done", w)
