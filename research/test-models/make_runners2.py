"""Encoder runner round two: tokenizer pipelines and the newer encoder architectures.

    .venv/bin/python research/test-models/make_runners2.py [tok] [models]

tok:    tokenizers trained here on a multilingual corpus (WordPiece / Unigram with many
        normaliser and pre-tokeniser pipelines, a SentencePiece-trained Unigram with the
        Precompiled normaliser, and an spm.model-only folder); expected ids from `tokenizers`
        (or the slow transformers tokenizer for the spm-only folder) on MULTI below.
models: tiny random DeBERTa-v2/v3, MPNet, BERT relative_key / relative_key_query, ModernBERT
        (MLM, classifier, mean pooling), and a GGUF BERT written with gguf-py from a tiny BERT.

Output: native/crates/engine/tests/fixtures/runners2/<name>/ (each < 500 KB).
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners2")

MULTI = [
    "Café naïve résumé, déjà vu! Ångström — Œuvre über straße.",
    "مرحبا بالعالم، كيف حالك؟ هذا اختبارٌ للتشكيل.",
    "我爱自然语言处理。今天天气很好！",
    "日本語のテキストです。カタカナ、ｶﾀｶﾅ、ひらがな。",
    "안녕하세요 세계! 한국어 문장입니다.",
    "नमस्ते दुनिया। यह हिंदी वाक्य है।",
    "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่าง",
    "Emoji 🙂👍🏽 and family 👨‍👩‍👧 with ZWJ, ﬁ ligature ① ½ ™",
    "mixed: Hello مرحبا 你好 こんにちは 123 4567 $9.99 (test) [x] e-mail@example.com",
    "  extra   spaces\tand\ttabs\nnew lines  ",
    "Ｆｕｌｌｗｉｄｔｈ ＡＢＣ １２３ and ``quotes'' «guillemets»",
]
CORPUS = MULTI * 3 + [
    "the cat sat on the mat .", "a dog ran in the park !", "Paris is the capital of France .",
    "the quick brown fox jumps over the lazy dog", "I love this movie , it is great .",
    "machine learning models read text", "Ich liebe dich und die Straße", "el niño come manzanas",
    "Москва — столица России.", "Ελληνικά γράμματα", "שלום עולם", "Xin chào thế giới",
] * 10


def save_tok(name, tok, extra_files=None, slow=None):
    folder = os.path.join(OUT, name)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    rows = []
    for s in MULTI:
        if slow is not None:
            ids = slow(s)
            pair = slow(s, "second text")
        else:
            ids = tok.encode(s).ids
            pair = tok.encode(s, "second text").ids
        rows.append({"text": s, "ids": ids, "pair": "second text", "pair_ids": pair})
    if tok is not None:
        tok.save(os.path.join(folder, "tokenizer.json"))
    for src, dst in (extra_files or {}).items():
        shutil.copy(src, os.path.join(folder, dst))
    json.dump({"task": "tokenize", "rows": rows}, open(os.path.join(folder, "expected.json"), "w"), ensure_ascii=False)
    print(name, sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder)), "bytes")


def toks():
    from tokenizers import Tokenizer, Regex, models, normalizers as N, pre_tokenizers as P, processors, trainers
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

    def bert_post(tok):
        cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
        tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])

    def wp(name, normalizer, pre, size=600):
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.normalizer = normalizer
        tok.pre_tokenizer = pre
        tok.train_from_iterator(CORPUS, trainers.WordPieceTrainer(vocab_size=size, special_tokens=specials))
        bert_post(tok)
        save_tok(name, tok)

    def uni(name, normalizer, pre, byte_fallback=False, size=500):
        tok = Tokenizer(models.Unigram())
        tok.normalizer = normalizer
        tok.pre_tokenizer = pre
        tok.train_from_iterator(CORPUS, trainers.UnigramTrainer(vocab_size=size, special_tokens=["<pad>", "<unk>", "<s>", "</s>", "<mask>"], unk_token="<unk>", byte_fallback=byte_fallback))
        tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>", special_tokens=[("<s>", tok.token_to_id("<s>")), ("</s>", tok.token_to_id("</s>"))])
        save_tok(name, tok)

    wp("tok_wp_uncased", N.BertNormalizer(lowercase=True), P.BertPreTokenizer())
    wp("tok_wp_cased", N.BertNormalizer(lowercase=False, strip_accents=False), P.BertPreTokenizer())
    wp("tok_wp_seq", N.Sequence([N.NFD(), N.Lowercase(), N.StripAccents()]), P.Sequence([P.Whitespace(), P.Digits(individual_digits=True)]))
    uni("tok_uni_metaspace", N.Sequence([N.NFKC(), N.Replace(Regex(" {2,}"), " ")]), P.Metaspace(replacement="▁", prepend_scheme="always"))
    uni("tok_uni_first", N.Sequence([N.Replace("``", '"'), N.Replace("''", '"'), N.NFKD(), N.StripAccents(), N.Lowercase(), N.Strip()]),
        P.Sequence([P.WhitespaceSplit(), P.Punctuation(), P.Digits(individual_digits=False), P.Metaspace(prepend_scheme="first")]))
    uni("tok_uni_bytes", N.Sequence([N.NFC(), N.Prepend("▁"), N.Replace(" ", "▁")]), P.Split(Regex(r"\p{N}"), behavior="isolated"), byte_fallback=True, size=400)
    # SentencePiece-trained unigram (nmt_nfkc), converted the way transformers converts XLM-R / ALBERT.
    import sentencepiece as spm
    import transformers as T
    tmp = tempfile.mkdtemp(dir=os.path.join(ROOT, "..", "..", "native", ".work", "runners2"))
    corpus = os.path.join(tmp, "corpus.txt")
    open(corpus, "w").write("\n".join(CORPUS))
    spm.SentencePieceTrainer.train(input=corpus, model_prefix=os.path.join(tmp, "sp"), vocab_size=400, model_type="unigram",
                                   character_coverage=1.0, pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=["[MASK]", "[CLS]", "[SEP]"], hard_vocab_limit=False)
    model = os.path.join(tmp, "sp.model")
    alb = os.path.join(tmp, "albert")
    os.makedirs(alb, exist_ok=True)
    shutil.copy(model, os.path.join(alb, "spiece.model"))
    json.dump({"tokenizer_class": "AlbertTokenizer", "do_lower_case": True, "keep_accents": False, "unk_token": "<unk>", "cls_token": "[CLS]",
               "sep_token": "[SEP]", "pad_token": "<pad>", "mask_token": "[MASK]"}, open(os.path.join(alb, "tokenizer_config.json"), "w"))
    fast = T.AutoTokenizer.from_pretrained(alb)
    save_tok("tok_spm_precompiled", fast.backend_tokenizer)
    sp = spm.SentencePieceProcessor(model_file=model)
    cls, sep = sp.piece_to_id("[CLS]"), sp.piece_to_id("[SEP]")
    save_tok("tok_spm_only", None, {model: "spm.model"}, slow=lambda a, b=None: [cls] + sp.encode(a) + [sep] + ((sp.encode(b) + [sep]) if b else []))
    json.dump({"cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]", "pad_token": "<pad>", "do_lower_case": False},
              open(os.path.join(OUT, "tok_spm_only", "tokenizer_config.json"), "w"))


# ---------------------------------------------------------------- tiny models

SENTS = ["the cat sat on the [MASK] .", "I love this movie , it is great .", "John Smith works at Google in London .", "Café naïve, déjà vu!"]


def wordpiece():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    import transformers as T
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    english = [s for s in CORPUS if s.isascii()] + ["naïve café résumé", "Café naïve, déjà vu!"]
    tok.train_from_iterator(english, trainers.WordPieceTrainer(vocab_size=180, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    return T.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def save_model(name, model, tok, task, hidden=False):
    import torch
    folder = os.path.join(OUT, name)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    model.eval()
    model.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    for junk in ["special_tokens_map.json", "vocab.txt"]:
        p = os.path.join(folder, junk)
        if os.path.exists(p):
            os.remove(p)
    rows = []
    for s in SENTS:
        s = s.replace("[MASK]", tok.mask_token)
        enc = tok(s, return_tensors="pt")
        enc.pop("token_type_ids", None) if "modernbert" in name else None
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True, output_attentions=True)
        row = {"text": s, "ids": enc["input_ids"][0].tolist()}
        if task == "embed":
            h = out.last_hidden_state[0]
            row["pooled"] = torch.nn.functional.normalize(h.mean(0), dim=0).tolist()
        else:
            row["logits"] = out.logits[0].flatten().tolist()
        if "modernbert" not in name:  # ModernBERT's hidden_states stop before the final norm
            row["last_hidden"] = out.hidden_states[-1][0].flatten().tolist()
        if out.attentions is not None and out.attentions[0] is not None:
            row["attention0"] = out.attentions[0][0].flatten().tolist()
        for k, v in list(row.items()):
            if k not in ("text", "ids"):
                row[k] = [float("%.6g" % x) for x in v]
        rows.append(row)
    if task == "embed":
        json.dump([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                   {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                   {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}], open(os.path.join(folder, "modules.json"), "w"))
        os.makedirs(os.path.join(folder, "1_Pooling"), exist_ok=True)
        json.dump({"pooling_mode_mean_tokens": True}, open(os.path.join(folder, "1_Pooling", "config.json"), "w"))
        os.makedirs(os.path.join(folder, "2_Normalize"), exist_ok=True)
    json.dump({"task": task, "rows": rows}, open(os.path.join(folder, "expected.json"), "w"), ensure_ascii=False)
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(folder) for f in fs)
    print(name, size, "bytes")
    return folder


def tiny_models():
    import torch
    import transformers as T
    torch.manual_seed(0)
    wp = wordpiece()
    V = wp.vocab_size
    labels = {"id2label": {0: "NEGATIVE", 1: "POSITIVE"}, "label2id": {"NEGATIVE": 0, "POSITIVE": 1}}
    base = dict(vocab_size=V, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=64)
    # BERT with relative position embeddings: transformers 5 dropped them, so the reference is
    # transformers 4's BertSelfAttention formula, written out here in torch.
    for kind in ["relative_key", "relative_key_query"]:
        relative_bert(f"bert_{kind}", kind, wp, base)
    # DeBERTa-v3 style: relative attention, log buckets, shared keys, no absolute positions.
    v3 = dict(base, relative_attention=True, position_buckets=16, max_relative_positions=-1, pos_att_type=["p2c", "c2p"], position_biased_input=False,
              norm_rel_ebd="layer_norm", share_att_key=True, hidden_act="gelu", type_vocab_size=0, layer_norm_eps=1e-7)
    save_model("deberta_v3_mlm", T.DebertaV2ForMaskedLM(T.DebertaV2Config(**v3)), wp, "mlm")
    save_model("deberta_v3_cls", T.DebertaV2ForSequenceClassification(T.DebertaV2Config(**v3, **labels)), wp, "classify")
    # DeBERTa-v2 style: unshared position projections, absolute positions too, a conv layer, embedding projection.
    v2 = dict(base, relative_attention=True, position_buckets=-1, max_relative_positions=24, pos_att_type=["c2p", "p2c"], position_biased_input=True,
              norm_rel_ebd="none", share_att_key=False, conv_kernel_size=3, conv_act="gelu", embedding_size=16, type_vocab_size=2, hidden_act="gelu")
    save_model("deberta_v2_mlm", T.DebertaV2ForMaskedLM(T.DebertaV2Config(**v2)), wp, "mlm")
    # MPNet.
    save_model("mpnet_mlm", T.MPNetForMaskedLM(T.MPNetConfig(**dict(base, max_position_embeddings=66), pad_token_id=0)), wp, "mlm")
    save_model("mpnet_embed", T.MPNetModel(T.MPNetConfig(**dict(base, max_position_embeddings=66), pad_token_id=0), add_pooling_layer=False), wp, "embed")
    # ModernBERT: RoPE, local/global layers (window 4 so local layers really are local), GeGLU.
    mb = dict(vocab_size=V, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=48, max_position_embeddings=64,
              global_attn_every_n_layers=2, local_attention=4, global_rope_theta=160000.0, local_rope_theta=10000.0, pad_token_id=0,
              bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3, attn_implementation="eager")
    save_model("modernbert_mlm", T.ModernBertForMaskedLM(T.ModernBertConfig(**mb)), wp, "mlm")
    save_model("modernbert_cls", T.ModernBertForSequenceClassification(T.ModernBertConfig(**mb, classifier_pooling="mean", **labels)), wp, "classify")
    gguf_bert(wp)


def relative_bert(name, kind, wp, base):
    import torch
    import transformers as T
    torch.manual_seed(2)
    cfg = T.BertConfig(**base)
    model = T.BertForMaskedLM(cfg).eval()
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    hd, H, L, maxp = 8, 4, 2, base["max_position_embeddings"]
    for l in range(L):
        sd[f"bert.encoder.layer.{l}.attention.self.distance_embedding.weight"] = torch.randn(2 * maxp - 1, hd) * 0.3
    folder = os.path.join(OUT, name)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in sd.items() if k != "cls.predictions.decoder.weight"}, os.path.join(folder, "model.safetensors"))
    c = cfg.to_dict()
    c.update(position_embedding_type=kind, architectures=["BertForMaskedLM"], model_type="bert")
    json.dump(c, open(os.path.join(folder, "config.json"), "w"))
    wp.save_pretrained(folder)
    for junk in ["special_tokens_map.json", "vocab.txt"]:
        if os.path.exists(os.path.join(folder, junk)):
            os.remove(os.path.join(folder, junk))
    g = lambda k: sd[k]
    ln = lambda x, p: torch.nn.functional.layer_norm(x, (32,), g(p + ".weight"), g(p + ".bias"), cfg.layer_norm_eps)
    lin = lambda x, p: x @ g(p + ".weight").T + g(p + ".bias")
    rows = []
    for s in SENTS:
        s = s.replace("[MASK]", wp.mask_token)
        ids = wp(s)["input_ids"]
        n = len(ids)
        x = g("bert.embeddings.word_embeddings.weight")[ids] + g("bert.embeddings.token_type_embeddings.weight")[0]
        x = ln(x, "bert.embeddings.LayerNorm")
        att0 = None
        for l in range(L):
            b = f"bert.encoder.layer.{l}."
            q, k, v = [lin(x, b + "attention.self." + t).view(n, H, hd).transpose(0, 1) for t in ["query", "key", "value"]]
            scores = q @ k.transpose(-1, -2)
            dist = torch.arange(n)[:, None] - torch.arange(n)[None, :]
            E = g(b + "attention.self.distance_embedding.weight")[dist + maxp - 1]
            scores = scores + torch.einsum("bld,lrd->blr", q, E)
            if kind == "relative_key_query":
                scores = scores + torch.einsum("brd,lrd->blr", k, E)
            p = torch.softmax(scores / hd ** 0.5, -1)
            att0 = p if att0 is None else att0
            ctx = (p @ v).transpose(0, 1).reshape(n, 32)
            x = ln(lin(ctx, b + "attention.output.dense") + x, b + "attention.output.LayerNorm")
            x = ln(lin(torch.nn.functional.gelu(lin(x, b + "intermediate.dense")), b + "output.dense") + x, b + "output.LayerNorm")
        t = ln(torch.nn.functional.gelu(lin(x, "cls.predictions.transform.dense")), "cls.predictions.transform.LayerNorm")
        logits = t @ g("bert.embeddings.word_embeddings.weight").T + g("cls.predictions.bias")
        f = lambda v: [float("%.6g" % z) for z in v.flatten().tolist()]
        rows.append({"text": s, "ids": ids, "logits": f(logits), "last_hidden": f(x), "attention0": f(att0)})
    json.dump({"task": "mlm", "rows": rows}, open(os.path.join(folder, "expected.json"), "w"), ensure_ascii=False)
    print(name, sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder)), "bytes")


def gguf_bert(wp):
    """A tiny BERT sentence encoder as llama.cpp's convert script would write it (F32 + Q8_0)."""
    import numpy as np
    import torch
    import transformers as T
    import gguf
    torch.manual_seed(1)
    cfg = T.BertConfig(vocab_size=wp.vocab_size, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, max_position_embeddings=64)
    model = T.BertModel(cfg, add_pooling_layer=False).eval()
    for quant in ["f32", "q8_0"]:
        name = f"gguf_bert_{quant}"
        folder = os.path.join(OUT, name)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        w = gguf.GGUFWriter(os.path.join(folder, "model.gguf"), "bert")
        w.add_name("tiny-bert")
        w.add_context_length(64)
        w.add_embedding_length(64)
        w.add_feed_forward_length(128)
        w.add_block_count(2)
        w.add_head_count(4)
        w.add_layer_norm_eps(cfg.layer_norm_eps)
        w.add_causal_attention(False)
        w.add_pooling_type(gguf.PoolingType.MEAN)
        vocab = sorted(wp.get_vocab().items(), key=lambda kv: kv[1])
        w.add_tokenizer_model("bert")
        # llama.cpp stores WordPiece tokens with "▁" marking word starts and no "##".
        toks = [t[2:] if t.startswith("##") else ("▁" + t if not (t.startswith("[") and t.endswith("]")) else t) for t, _ in vocab]
        w.add_token_list(toks)
        w.add_token_types([3 if t.startswith("[") and t.endswith("]") else 1 for t, _ in vocab])
        for key, value in [("unknown", wp.unk_token_id), ("seperator", wp.sep_token_id), ("padding", wp.pad_token_id), ("cls", wp.cls_token_id), ("mask", wp.mask_token_id)]:
            w.add_uint32(f"tokenizer.ggml.{key}_token_id", value)
        sd = {k: v.numpy() for k, v in model.state_dict().items()}
        names = {"embeddings.word_embeddings.weight": "token_embd.weight", "embeddings.position_embeddings.weight": "position_embd.weight",
                 "embeddings.token_type_embeddings.weight": "token_types.weight", "embeddings.LayerNorm.weight": "token_embd_norm.weight",
                 "embeddings.LayerNorm.bias": "token_embd_norm.bias"}
        for l in range(2):
            b = f"encoder.layer.{l}."
            for hf, gg in [("attention.self.query", "attn_q"), ("attention.self.key", "attn_k"), ("attention.self.value", "attn_v"), ("attention.output.dense", "attn_output"),
                           ("attention.output.LayerNorm", "attn_output_norm"), ("intermediate.dense", "ffn_up"), ("output.dense", "ffn_down"), ("output.LayerNorm", "layer_output_norm")]:
                for s in ["weight", "bias"]:
                    names[b + hf + "." + s] = f"blk.{l}.{gg}.{s}"
        for hf, gg in names.items():
            t = sd[hf].astype(np.float32)
            if quant == "q8_0" and t.ndim == 2 and t.shape[1] % 32 == 0 and "embd" not in gg and "types" not in gg:
                w.add_tensor(gg, gguf.quants.quantize(t, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                if quant == "q8_0":
                    sd[hf] = gguf.quants.dequantize(gguf.quants.quantize(t, gguf.GGMLQuantizationType.Q8_0), gguf.GGMLQuantizationType.Q8_0)
            else:
                w.add_tensor(gg, t)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        # Reference: the same (dequantised) weights in transformers, mean pooled + normalised.
        ref = T.BertModel(cfg, add_pooling_layer=False).eval()
        ref.load_state_dict({k: torch.tensor(v) for k, v in sd.items()}, strict=False)
        rows = []
        for s in SENTS:
            s = s.replace("[MASK]", wp.mask_token)
            enc = wp(s, return_tensors="pt")
            with torch.no_grad():
                h = ref(**enc).last_hidden_state[0]
            rows.append({"text": s, "ids": enc["input_ids"][0].tolist(), "pooled": [float("%.7g" % x) for x in torch.nn.functional.normalize(h.mean(0), dim=0).tolist()]})
        json.dump({"task": "embed", "rows": rows}, open(os.path.join(folder, "expected.json"), "w"), ensure_ascii=False)
        print(name, os.path.getsize(os.path.join(folder, "model.gguf")), "bytes")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "..", "..", "native", ".work", "runners2"), exist_ok=True)
    what = sys.argv[1:] or ["tok", "models"]
    if "tok" in what:
        toks()
    if "models" in what:
        tiny_models()


if __name__ == "__main__":
    sys.exit(main())
