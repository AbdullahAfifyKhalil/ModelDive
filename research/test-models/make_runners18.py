"""Fixtures for runners round 18.

    native/.work/runners17/venv/bin/python research/test-models/make_runners18.py [enc] [rec]

enc: tiny random NomicBERT (embedder + MLM) and JinaBERT v2 (embedder) folders, and both as
     llama.cpp GGUF files (`nomic-bert`, `jina-bert-v2`), with expected outputs from the plain
     torch ports in runners18_ref/nomic_jina.py.
rec: tiny random recommenders (runners18_ref/recsys.py) on every load path, see `rec()`.
Everything lands in native/crates/engine/tests/fixtures/runners18 (kept < 500 KB).
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "runners18_ref"))
# Everything is written to the scratch folder; the in-repo fixtures are a subset (`subset()`).
OUT = os.path.join(ROOT, "..", "..", "native", ".work", "runners18", "fixtures")
REPO = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners18")
# Per recommender: the state dict plus one other load path, so that the repo keeps every path once.
ALT = {"mf": "model_ts.pt", "two_tower": "model.onnx", "neumf": "model_full.pt", "wide_deep": "model_full.pt", "deepfm": "model.onnx",
       "dcnv2": "model_ts.pt", "sasrec": "model.onnx", "bert4rec": "model_full.pt"}


def r6(v):
    return [float("%.6g" % x) for x in v]


def folder_of(name):
    f = os.path.join(OUT, name)
    shutil.rmtree(f, ignore_errors=True)
    os.makedirs(f)
    return f


def sentence_modules(folder):
    json.dump([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
               {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
               {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}], open(os.path.join(folder, "modules.json"), "w"))
    os.makedirs(os.path.join(folder, "1_Pooling"), exist_ok=True)
    json.dump({"pooling_mode_mean_tokens": True}, open(os.path.join(folder, "1_Pooling", "config.json"), "w"))
    os.makedirs(os.path.join(folder, "2_Normalize"), exist_ok=True)


def enc():
    import torch
    from safetensors.torch import save_file
    from make_runners2 import SENTS, wordpiece
    import nomic_jina as R
    wp = wordpiece()
    V = wp.vocab_size
    nomic_cfg = {"model_type": "nomic_bert", "vocab_size": V, "n_embd": 16, "n_head": 4, "n_layer": 2, "n_inner": 24, "rotary_emb_fraction": 1.0, "rotary_emb_base": 1000,
                 "rotary_emb_interleaved": False, "activation_function": "swiglu", "layer_norm_epsilon": 1e-12, "type_vocab_size": 2, "max_trained_positions": 2048,
                 "prenorm": False, "qkv_proj_bias": False, "mlp_fc1_bias": False, "mlp_fc2_bias": False, "architectures": ["NomicBertModel"]}
    jina_cfg = {"model_type": "bert", "vocab_size": V, "hidden_size": 16, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 24, "layer_norm_eps": 1e-12,
                "position_embedding_type": "alibi", "feed_forward_type": "geglu", "hidden_act": "gelu", "type_vocab_size": 2, "max_position_embeddings": 8192,
                "architectures": ["JinaBertForMaskedLM"], "emb_pooler": "mean"}
    jobs = [("nomic_embed", R.NomicBertModel, nomic_cfg, "embed", 1),
            ("nomic_mlm", R.NomicBertForMaskedLM, dict(nomic_cfg, architectures=["NomicBertForPreTraining"], qkv_proj_bias=True, mlp_fc1_bias=True, mlp_fc2_bias=True, rotary_emb_fraction=0.5), "mlm", 2),
            ("jina_embed", R.JinaBertModel, jina_cfg, "embed", 3),
            ("jina_reglu", R.JinaBertModel, dict(jina_cfg, feed_forward_type="reglu", num_attention_heads=6, hidden_size=24), "embed", 4)]
    models = {}
    for name, cls, cfg, task, seed in jobs:
        torch.manual_seed(seed)
        m = cls(cfg).eval()
        for p in m.parameters():  # larger than the default init so that differences show
            if p.dim() == 1 and p.shape[0] == cfg.get("n_embd", cfg.get("hidden_size")):
                continue
            torch.nn.init.normal_(p, std=0.2)
        f = folder_of(name)
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(f, "model.safetensors"))
        json.dump(cfg, open(os.path.join(f, "config.json"), "w"), indent=1)
        wp.save_pretrained(f)
        for junk in ["special_tokens_map.json", "vocab.txt"]:
            if os.path.exists(os.path.join(f, junk)):
                os.remove(os.path.join(f, junk))
        if task == "embed":
            sentence_modules(f)
        rows = []
        for s in SENTS:
            s = s.replace("[MASK]", wp.mask_token)
            e = wp(s, return_tensors="pt")
            with torch.no_grad():
                out = m(e["input_ids"], e["token_type_ids"])
            row = {"text": s, "ids": e["input_ids"][0].tolist()}
            if task == "embed":
                row["pooled"] = r6(torch.nn.functional.normalize(out[0].mean(0), dim=0).tolist())
            else:
                row["logits"] = r6(out[0].flatten().tolist())
            rows.append(row)
        json.dump({"task": task, "rows": rows}, open(os.path.join(f, "expected.json"), "w"), ensure_ascii=False)
        models[name] = (m, cfg)
    gguf_files(wp, models, SENTS)


def gguf_files(wp, models, SENTS, out=None, context=2048):
    """The embedders as llama.cpp's convert script writes them (F32)."""
    import numpy as np
    import gguf
    out = out or OUT
    for name, arch in [("nomic_embed", "nomic-bert"), ("jina_embed", "jina-bert-v2")]:
        if name not in models:
            continue
        m, c = models[name]
        f = os.path.join(out, f"gguf_{name}")
        shutil.rmtree(f, ignore_errors=True)
        os.makedirs(f)
        w = gguf.GGUFWriter(os.path.join(f, "model.gguf"), arch)
        hidden = c.get("n_embd", c.get("hidden_size"))
        w.add_name("tiny-" + arch)
        w.add_context_length(context)
        w.add_embedding_length(hidden)
        w.add_feed_forward_length(c.get("n_inner", c.get("intermediate_size")))
        w.add_block_count(c.get("n_layer", c.get("num_hidden_layers")))
        w.add_head_count(c.get("n_head", c.get("num_attention_heads")))
        w.add_layer_norm_eps(1e-12)
        w.add_causal_attention(False)
        w.add_pooling_type(gguf.PoolingType.MEAN)
        if arch == "nomic-bert":
            w.add_rope_freq_base(c["rotary_emb_base"])
        vocab = sorted(wp.get_vocab().items(), key=lambda kv: kv[1])
        w.add_tokenizer_model("bert")
        w.add_token_list([t[2:] if t.startswith("##") else ("▁" + t if not (t.startswith("[") and t.endswith("]")) else t) for t, _ in vocab])
        w.add_token_types([3 if t.startswith("[") and t.endswith("]") else 1 for t, _ in vocab])
        for key, value in [("unknown", wp.unk_token_id), ("seperator", wp.sep_token_id), ("padding", wp.pad_token_id), ("cls", wp.cls_token_id), ("mask", wp.mask_token_id)]:
            w.add_uint32(f"tokenizer.ggml.{key}_token_id", value)
        sd = {k: v.numpy().astype(np.float32) for k, v in m.state_dict().items()}
        top = {"embeddings.word_embeddings": "token_embd", "embeddings.token_type_embeddings": "token_types", "emb_ln": "token_embd_norm", "embeddings.LayerNorm": "token_embd_norm"}
        if arch == "nomic-bert":
            layer = {"attn.Wqkv": "attn_qkv", "attn.out_proj": "attn_output", "norm1": "attn_output_norm", "mlp.fc11": "ffn_up", "mlp.fc12": "ffn_gate", "mlp.fc2": "ffn_down", "norm2": "layer_output_norm"}
            lp = "encoder.layers."
        else:
            layer = {"attention.self.query": "attn_q", "attention.self.key": "attn_k", "attention.self.value": "attn_v", "attention.output.dense": "attn_output",
                     "attention.output.LayerNorm": "attn_output_norm", "mlp.wo": "ffn_down", "mlp.layernorm": "layer_output_norm"}
            lp = "encoder.layer."
            inter = c["intermediate_size"]
            for k in [k for k in sd if k.endswith("mlp.gated_layers.weight")]:
                l = k[len(lp):].split(".")[0]
                g = sd.pop(k)
                sd[f"{lp}{l}.mlp.gated_layers_w.weight"], sd[f"{lp}{l}.mlp.gated_layers_v.weight"] = g[:inter], g[inter:]
            layer.update({"mlp.gated_layers_w": "ffn_gate", "mlp.gated_layers_v": "ffn_up"})
        for k, t in sd.items():
            base, suffix = k.rsplit(".", 1)
            if base in top:
                gg = top[base]
            else:
                l, rest = base[len(lp):].split(".", 1)
                gg = f"blk.{l}.{layer[rest]}"
            w.add_tensor(f"{gg}.{suffix}", t)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        shutil.copy(os.path.join(out, name, "expected.json"), os.path.join(f, "expected.json"))
        print(f, os.path.getsize(os.path.join(f, "model.gguf")), "bytes")


def subset():
    shutil.rmtree(REPO, ignore_errors=True)
    os.makedirs(REPO)
    for name in sorted(os.listdir(OUT)):
        src, dst = os.path.join(OUT, name), os.path.join(REPO, name)
        if not name.startswith("rec_"):
            if name not in ("nomic_mlm", "jina_reglu"):  # the scratch set keeps these
                shutil.copytree(src, dst)
            continue
        os.makedirs(dst)
        exp = json.load(open(os.path.join(src, "expected.json")))
        keep = ["model.pt"] + [p for p in [ALT[name[4:]]] if p in exp["paths"]]
        for f in keep + ["rec.json", "data.json"]:
            shutil.copy(os.path.join(src, f), dst)
        exp["paths"] = keep
        json.dump(exp, open(os.path.join(dst, "expected.json"), "w"))
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(REPO) for f in fs)
    print("in-repo fixtures:", size, "bytes")


def main():
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1:] or ["enc", "rec"]
    if "enc" in what:
        enc()
    if "rec" in what:
        import make_runners18_rec
        make_runners18_rec.rec(OUT)
    subset()


if __name__ == "__main__":
    sys.exit(main())
