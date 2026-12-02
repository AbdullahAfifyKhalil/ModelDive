"""Real-checkpoint references for runners round 18 (encoders).

    native/.work/runners17/venv/bin/python research/test-models/real_runners18.py

jina-embeddings-v2-small-en (fetched into native/.work/runners18/real/jina-small, 65 MB):
mean-pooled embeddings of 24 texts from the plain torch port in runners18_ref/nomic_jina.py
(ported by reading the published modeling_bert.py; the downloaded remote code itself is not
executed).
Also writes the checkpoint as a llama.cpp `jina-bert-v2` GGUF (jina-small-gguf/model.gguf, F32)
with the same expected rows, so the GGUF path is checked on real weights.
"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runners18_ref"))
WORK = os.path.join(HERE, "../../native/.work/runners18")
JINA = os.path.join(WORK, "real", "jina-small")

TEXTS = ["The cat sits outside.", "A man is playing guitar.", "I love pasta.", "Do you like pizza?",
         "The new movie is awesome.", "The new movie is so great.", "How is the weather today?", "What is the capital of France?",
         "Paris is the capital and most populous city of France.", "Machine learning models read text and turn it into vectors.",
         "Sentence embeddings place similar meanings close together.", "A quick brown fox jumps over the lazy dog.",
         "Résumé, café and naïve keep their accents?", "Numbers like 3.14159 and 2,718 are tokenised too.",
         "search_query: what is ALiBi", "search_document: ALiBi adds a linear bias to attention scores.",
         "Football is a popular sport around the world.", "The stock market fell sharply on Monday.",
         "She sells sea shells by the sea shore.", "Photosynthesis converts light into chemical energy.",
         "A long sentence " + "that keeps going " * 30 + "until it ends.", "Short.", "e-mail me at someone@example.com", "C'est la vie, mon ami."]


def main():
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    import nomic_jina as R
    cfg = json.load(open(os.path.join(JINA, "config.json")))
    sd = load_file(os.path.join(JINA, "model.safetensors"))
    m = R.JinaBertModel(cfg).eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing, missing
    tok = Tokenizer.from_file(os.path.join(JINA, "tokenizer.json"))
    rows = []
    for t in TEXTS:
        e = tok.encode(t)
        ids = torch.tensor([e.ids])
        with torch.no_grad():
            h = m(ids, torch.tensor([e.type_ids]))[0]
        rows.append({"text": t, "ids": e.ids, "pooled": [float("%.7g" % x) for x in h.mean(0).tolist()]})
    json.dump({"task": "embed", "rows": rows}, open(os.path.join(JINA, "preds.json"), "w"), ensure_ascii=False)
    print("wrote", len(rows), "rows")
    # The same weights as a llama.cpp jina-bert-v2 GGUF (mean pooling, no normalisation in the
    # reference, so the expected rows are normalised to match what a GGUF embedder outputs).
    import math
    sys.path.insert(0, HERE)
    import make_runners18 as M

    class Wp:  # what gguf_files needs from a tokenizer
        def __init__(self, t):
            self.v = t.get_vocab()
            self.unk_token_id, self.sep_token_id, self.pad_token_id, self.cls_token_id, self.mask_token_id = (self.v[x] for x in ["[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]"])

        def get_vocab(self):
            return self.v
    tmp = os.path.join(WORK, "real")
    os.makedirs(os.path.join(tmp, "jina_embed"), exist_ok=True)
    norm = [dict(r, pooled=[x / math.sqrt(sum(y * y for y in r["pooled"])) for x in r["pooled"]]) for r in rows]
    json.dump({"task": "embed", "rows": norm}, open(os.path.join(tmp, "jina_embed", "expected.json"), "w"), ensure_ascii=False)
    M.gguf_files(Wp(tok), {"jina_embed": (m, cfg)}, None, out=tmp, context=8192)


def nomic():
    """nomic-embed-text-v1.5 Q8_0 GGUF (nomic-ai's own conversion, 146 MB): the weights
    dequantised with gguf-py into the torch port, the WordPiece vocabulary from the file into a
    `tokenizers` BERT tokenizer; mean pooled + normalised as the GGUF's pooling type says."""
    import numpy as np
    import torch
    import gguf
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    import nomic_jina as R
    folder = os.path.join(WORK, "real", "nomic-gguf")
    path = os.path.join(folder, "model.gguf")
    if not os.path.exists(path):
        print("skip nomic (no model.gguf)")
        return
    r = gguf.GGUFReader(path)
    f = lambda k: r.fields[k].parts[r.fields[k].data[0]]
    toks = [bytes(r.fields["tokenizer.ggml.tokens"].parts[i]).decode() for i in r.fields["tokenizer.ggml.tokens"].data]
    types = [int(r.fields["tokenizer.ggml.token_type"].parts[i][0]) for i in r.fields["tokenizer.ggml.token_type"].data]
    vocab = {}
    for i, (t, ty) in enumerate(zip(toks, types)):
        vocab[t if ty == 3 else (t[1:] if t.startswith("\u2581") else "##" + t)] = i
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    e, L = int(f("nomic-bert.embedding_length")[0]), int(f("nomic-bert.block_count")[0])
    cfg = {"vocab_size": len(toks), "n_embd": e, "n_head": int(f("nomic-bert.attention.head_count")[0]), "n_layer": L, "n_inner": int(f("nomic-bert.feed_forward_length")[0]),
           "rotary_emb_fraction": 1.0, "rotary_emb_base": float(f("nomic-bert.rope.freq_base")[0]), "activation_function": "swiglu", "layer_norm_epsilon": float(f("nomic-bert.attention.layer_norm_epsilon")[0]),
           "qkv_proj_bias": False, "mlp_fc1_bias": False, "mlp_fc2_bias": False}
    names = {"token_embd": "embeddings.word_embeddings", "token_types": "embeddings.token_type_embeddings", "token_embd_norm": "emb_ln"}
    layer = {"attn_qkv": "attn.Wqkv", "attn_output": "attn.out_proj", "attn_output_norm": "norm1", "ffn_up": "mlp.fc11", "ffn_gate": "mlp.fc12", "ffn_down": "mlp.fc2", "layer_output_norm": "norm2"}
    sd = {}
    for t in r.tensors:
        base, suffix = t.name.rsplit(".", 1)
        if base.startswith("blk."):
            _, l, part = base.split(".", 2)
            hf = f"encoder.layers.{l}.{layer[part]}"
        else:
            hf = names[base]
        w = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape([int(x) for x in reversed(t.shape)])
        sd[f"{hf}.{suffix}"] = torch.tensor(w)
    m = R.NomicBertModel(cfg).eval()
    missing, _ = m.load_state_dict(sd, strict=False)
    assert not missing, missing
    rows = []
    for text in TEXTS[:12]:
        enc = tok.encode(text)
        with torch.no_grad():
            h = m(torch.tensor([enc.ids]))[0]
        rows.append({"text": text, "ids": enc.ids, "pooled": [float("%.7g" % x) for x in torch.nn.functional.normalize(h.mean(0), dim=0).tolist()]})
    json.dump({"task": "embed", "rows": rows}, open(os.path.join(folder, "expected.json"), "w"), ensure_ascii=False)
    print("nomic: wrote", len(rows), "rows")
    # The same dequantised weights as a transformers-style folder (f32 safetensors + nomic_bert
    # config + tokenizer.json), so the safetensors path is checked on real weights too.
    from safetensors.torch import save_file
    hf = os.path.join(WORK, "real", "nomic-f32")
    os.makedirs(hf, exist_ok=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(hf, "model.safetensors"))
    json.dump(dict(cfg, model_type="nomic_bert", architectures=["NomicBertModel"], max_trained_positions=2048), open(os.path.join(hf, "config.json"), "w"))
    tok.save(os.path.join(hf, "tokenizer.json"))
    json.dump({"tokenizer_class": "BertTokenizer", "unk_token": "[UNK]", "cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]", "mask_token": "[MASK]"}, open(os.path.join(hf, "tokenizer_config.json"), "w"))
    import make_runners18 as M
    M.sentence_modules(hf)
    shutil.copy(os.path.join(folder, "expected.json"), os.path.join(hf, "expected.json"))


if __name__ == "__main__":
    if "nomic" not in sys.argv[1:]:
        main()
    nomic()
