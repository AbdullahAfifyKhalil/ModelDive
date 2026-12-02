"""Vision-transformer runners (round four): tiny random-weight image classifiers and encoders.

    .venv/bin/python research/test-models/make_runners4.py      (repo-root .venv; needs timm)

Variants: transformers ViT (classifier, and ViTModel with pooler), DeiT with teacher (two heads
averaged), DINOv2 (classifier on class + mean patch tokens, layer scale), DINOv2 with SwiGLU
(as in the giant model), DINOv2 with registers, BEiT (relative position bias per layer, layer
scale, mean pooling), timm vit_* (class token, registers + layer scale + avg pool) and timm
deit distilled.

expected.json per folder: for two inputs — the native resolution and an interpolated one
(another patch grid) — the pixel tensor fed in (3 × H × W), the last hidden state, the pooled
output and the logits from transformers / timm. Also a preprocessing case: a small picture (PPM,
so no decoder differs) and the processor's pixel tensor.

Contrastive models (`clip` argument, or everything with no argument): transformers CLIP (quick
GELU + argmax pooling; GELU + eos_token_id pooling), CLIPVisionModelWithProjection, SigLIP
(MAP head, sigmoid bias), SiglipVisionModel, open_clip CLIP (in_proj_weight layout, transposed
projections), timm vit_*_clip (norm_pre, quick GELU), vit_*_siglip (attention pool) and a timm
ViT with qk_norm. Tokenizers are cut down from the real ones (CLIP BPE: the byte symbols and the
first 600 merges; SigLIP: a 300-piece SentencePiece model trained here, converted to
tokenizer.json, with the reference from the SentencePiece-backed SiglipTokenizer).
expected.json: image cases (pixels → embeds/pooled), text cases (ids → embeds/pooled), the
logits_per_image matrix, and token ids for a set of awkward texts.

Output: native/crates/engine/tests/fixtures/runners4/<name>/ (each < 500 KB).
"""
import json
import os
import shutil

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners4")
LABELS = {0: "cat", 1: "dog", 2: "bird", 3: "fish", 4: "frog"}


def randomize(model, std=0.2):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layer_scale" in name or "lambda" in name or ".gamma" in name or name.endswith("ls1.gamma"):
                p.copy_(0.5 + 0.5 * torch.rand_like(p))
            elif p.dim() == 1 and ("norm" in name or "layernorm" in name) and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(std * torch.randn_like(p))
    model.eval()


def picture(w, h, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(x * 255 / max(w - 1, 1)), (y * 255 / max(h - 1, 1)), 128 + 60 * np.sin(x / 3.0 + y / 5.0)], -1)
    img = img + rng.normal(0, 20, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_ppm(path, arr):
    h, w, _ = arr.shape
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(arr.tobytes())


def r(t, digits=6):
    return [round(float(v), digits) for v in t.detach().reshape(-1).tolist()]


def run_hf(model, pixels):
    with torch.no_grad():
        kw = {} if type(model).__name__.startswith("Dinov2") else {"interpolate_pos_encoding": True}
        out = model(pixel_values=pixels, output_hidden_states=True, **kw)
        base = getattr(model, model.base_model_prefix, model) if hasattr(model, "base_model_prefix") else model
        if base is model or not hasattr(out, "logits"):
            last = out.last_hidden_state
            pooled = getattr(out, "pooler_output", None)
            logits = None
        else:
            b = base(pixel_values=pixels, **kw)
            last = b.last_hidden_state
            pooled = getattr(b, "pooler_output", None)
            logits = out.logits
    return last, pooled, logits


def run_timm(model, pixels):
    with torch.no_grad():
        feats = model.forward_features(pixels)
        pooled = model.forward_head(feats, pre_logits=True)
        logits = model.forward_head(feats)
    return feats, pooled, logits


def save(name, model, sizes, kind="hf", preprocessor=None, timm_cfg=None):
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    if kind == "hf":
        model.save_pretrained(d)
    else:
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, "model.safetensors"))
        json.dump(timm_cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    if preprocessor is not None:
        preprocessor[0].save_pretrained(d)
    cases = []
    for i, (h, w) in enumerate(sizes):
        torch.manual_seed(10 + i)
        px = torch.randn(1, 3, h, w)
        last, pooled, logits = run_hf(model, px) if kind == "hf" else run_timm(model, px)
        cases.append({"height": h, "width": w, "pixels": r(px, 5), "hidden": r(last[0]), "pooled": r(pooled[0]) if pooled is not None else None,
                      "logits": r(logits[0]) if logits is not None else None})
    # Preprocessing on a small picture.
    prep = None
    img = picture(45, 37, 3)
    write_ppm(os.path.join(d, "picture.ppm"), img)
    if preprocessor is not None:
        from PIL import Image
        pil, fast = preprocessor
        pv = pil(Image.fromarray(img), return_tensors="pt")["pixel_values"][0]
        pf = fast(Image.fromarray(img), return_tensors="pt")["pixel_values"][0]
        prep = {"shape": list(pv.shape), "values": r(pv, 5), "fast": r(pf, 5)}
    elif timm_cfg is not None:
        import timm.data
        from PIL import Image
        cfg = timm.data.resolve_data_config({}, model=model)
        t = timm.data.create_transform(**cfg)
        pv = t(Image.fromarray(img))
        prep = {"shape": list(pv.shape), "values": r(pv, 5)}
    json.dump({"cases": cases, "prep": prep}, open(os.path.join(d, "expected.json"), "w"))
    size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
    print(f"{name}: {size // 1024} KB")
    assert size < 500_000, name


def main():
    import transformers as T
    common = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8, num_labels=5, id2label=LABELS, label2id={v: k for k, v in LABELS.items()})
    native, other = (32, 32), (48, 40)
    # transformers 5 has two backends: Pillow (the reference here: "...Pil") and torchvision
    # (the default); the second is stored as "fast" to report how far it is.
    def both(name, **kw):
        return getattr(T, name + "Pil")(**kw), getattr(T, name)(**kw)
    vit_proc = both("ViTImageProcessor", size={"height": 32, "width": 32}, resample=2)
    deit_proc = both("DeiTImageProcessor", size={"height": 40, "width": 40}, crop_size={"height": 32, "width": 32}, resample=3)
    bit_proc = both("BitImageProcessor", size={"shortest_edge": 36}, crop_size={"height": 32, "width": 32}, resample=3, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
    beit_proc = both("BeitImageProcessor", size={"height": 32, "width": 32}, do_center_crop=False, resample=2)

    m = T.ViTForImageClassification(T.ViTConfig(intermediate_size=64, **common)); randomize(m); save("vit", m, [native, other], preprocessor=vit_proc)
    m = T.ViTModel(T.ViTConfig(intermediate_size=64, **common), add_pooling_layer=True); randomize(m); save("vit_model", m, [native, other], preprocessor=vit_proc)
    m = T.DeiTForImageClassificationWithTeacher(T.DeiTConfig(intermediate_size=64, **common)); randomize(m); save("deit", m, [native, other], preprocessor=deit_proc)
    m = T.Dinov2ForImageClassification(T.Dinov2Config(mlp_ratio=2, layerscale_value=0.5, **common)); randomize(m); save("dinov2", m, [native, other], preprocessor=bit_proc)
    m = T.Dinov2Model(T.Dinov2Config(mlp_ratio=4, use_swiglu_ffn=True, **common)); randomize(m); save("dinov2_swiglu", m, [native, other], preprocessor=bit_proc)
    m = T.Dinov2WithRegistersForImageClassification(T.Dinov2WithRegistersConfig(mlp_ratio=2, num_register_tokens=4, **common)); randomize(m); save("dinov2_reg", m, [native, other], preprocessor=bit_proc)
    m = T.BeitForImageClassification(T.BeitConfig(intermediate_size=64, use_relative_position_bias=True, use_mean_pooling=True, layer_scale_init_value=0.1, **common)); randomize(m); save("beit", m, [native, other], preprocessor=beit_proc)

    import timm
    for name, arch, kw in [
        ("timm_vit", "vit_tiny_patch16_224", dict(embed_dim=32, depth=2, num_heads=4)),
        ("timm_vit_reg", "vit_small_patch16_224", dict(embed_dim=32, depth=2, num_heads=2, reg_tokens=2, init_values=0.5, global_pool="avg", fc_norm=True, no_embed_class=True)),
        ("timm_deit", "deit_tiny_distilled_patch16_224", dict(embed_dim=32, depth=2, num_heads=4)),
    ]:
        m = timm.create_model(arch, pretrained=False, num_classes=5, img_size=32, patch_size=8, dynamic_img_size=True, **kw)
        randomize(m)
        cfg = dict(m.pretrained_cfg)
        cfg["input_size"] = [3, 32, 32]
        cfg["crop_pct"] = 0.8
        for k in ("url", "hf_hub_id", "tag", "license"):
            cfg.pop(k, None)
        m.pretrained_cfg = cfg
        timm_cfg = {"architecture": arch, "num_classes": 5, "num_features": 32, "global_pool": kw.get("global_pool", "token"), "model_args": {"num_heads": kw["num_heads"]},
                    "pretrained_cfg": cfg, "label_names": [LABELS[i] for i in range(5)]}
        save(name, m, [native, other], kind="timm", timm_cfg=timm_cfg)


TEXTS = ["a photo of a cat", "A  DOG's   toy!", "  spaces  around  ", "Tabs\tand\nnewlines", "Café crème brûlée", "مرحبا بالعالم", "日本語のテキスト",
         "Привет, мир!", "emoji 🐱 #tag @user", "numbers 12345 3.14", "it's they're I'm", "<|startoftext|> odd <|endoftext|>", "x" * 3 + " long " * 40]
REAL_TOK = os.path.join(ROOT, "..", "..", "native", ".work", "runners4", "models")


def tiny_clip_tokenizer(d, merges=600):
    """The real CLIP tokenizer.json cut to the byte symbols and the first merges."""
    src = json.load(open(os.path.join(REAL_TOK, "tinyclip-8m", "tokenizer.json")))
    vocab = src["model"]["vocab"]
    inv = {i: t for t, i in vocab.items()}
    keep = {inv[i]: i for i in range(512 + merges)}
    start, end = 512 + merges, 513 + merges
    keep["<|startoftext|>"], keep["<|endoftext|>"] = start, end
    src["model"]["vocab"] = keep
    src["model"]["merges"] = src["model"]["merges"][:merges]
    for a in src["added_tokens"]:
        a["id"] = start if a["content"] == "<|startoftext|>" else end
    src["post_processor"]["cls"] = ["<|startoftext|>", start]
    src["post_processor"]["sep"] = ["<|endoftext|>", end]
    json.dump(src, open(os.path.join(d, "tokenizer.json"), "w"), ensure_ascii=False)
    json.dump({"tokenizer_class": "CLIPTokenizer", "model_max_length": 77, "bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>"},
              open(os.path.join(d, "tokenizer_config.json"), "w"))
    import transformers as T
    return T.AutoTokenizer.from_pretrained(d), end + 1, start, end


def tiny_siglip_tokenizer(d):
    """A 300-piece SentencePiece model, as SiglipTokenizer (reference) and tokenizer.json (ours)."""
    import io
    import sentencepiece as spm
    import transformers as T
    corpus = ("a photo of a cat. a photo of a dog. the quick brown fox jumps over the lazy dog. pictures of birds, fish and frogs. "
              "café crème naïve façade. hello world, this is a test caption about images and texts. ") * 40
    words = "photo picture image cat dog bird fish frog house tree river mountain city street car train plane boat apple orange banana flower garden table chair window door book phone camera".split()
    rng = np.random.default_rng(1)
    lines = corpus.split(". ") + [" ".join(rng.choice(words, 6)) for _ in range(400)] + TEXTS
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(lines), model_writer=buf, vocab_size=300, hard_vocab_limit=False, model_type="unigram", normalization_rule_name="identity",
                                   pad_id=0, eos_id=1, unk_id=2, bos_id=-1, pad_piece="<pad>", eos_piece="</s>", unk_piece="<unk>", byte_fallback=False, character_coverage=1.0)
    path = os.path.join(d, "spiece.model")
    open(path, "wb").write(buf.getvalue())
    ref = T.SiglipTokenizer(vocab_file=path, model_max_length=64)
    sp = spm.SentencePieceProcessor(model_file=path)
    real = json.load(open(os.path.join(REAL_TOK, "siglip-tok", "tokenizer.json")))
    norm = [n for n in real["normalizer"]["normalizers"] if n["type"] != "Precompiled"]
    pieces = [[sp.id_to_piece(i), sp.get_score(i)] for i in range(sp.get_piece_size())]
    tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": real["added_tokens"], "normalizer": {"type": "Sequence", "normalizers": norm},
          "pre_tokenizer": real["pre_tokenizer"], "post_processor": real["post_processor"], "decoder": real["decoder"],
          "model": {"type": "Unigram", "unk_id": 2, "vocab": pieces, "byte_fallback": False}}
    json.dump(tj, open(os.path.join(d, "tokenizer.json"), "w"), ensure_ascii=False)
    json.dump({"tokenizer_class": "SiglipTokenizer", "model_max_length": 64, "eos_token": "</s>", "pad_token": "</s>", "unk_token": "<unk>", "do_lower_case": True},
              open(os.path.join(d, "tokenizer_config.json"), "w"))
    os.remove(path)

    class Fast:
        """The converted tokenizer.json run by `tokenizers` after SiglipTokenizer's canonicalisation
        (the SentencePiece-backed class itself is compared on the real google/siglip tokenizer)."""
        def __init__(self):
            from tokenizers import Tokenizer
            self.t = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))

        def fast_ids(self, texts):
            out = []
            for t in texts:
                ids = self.t.encode(ref.canonicalize_text(t)).ids[:64]
                if len(ids) == 64:
                    ids[-1] = 1
                out.append(ids + [1] * (64 - len(ids)))
            return out
    return Fast(), 300


def contrast_save(name, d, run_image, run_text, tok, sizes, siglip, extra=None, pad=None):
    """Image and text cases, logits, token ids."""
    cases, embeds_i = [], []
    for i, (h, w) in enumerate(sizes):
        torch.manual_seed(20 + i)
        px = torch.randn(1, 3, h, w)
        emb, pooled, hidden = run_image(px)
        embeds_i.append(emb[0])
        cases.append({"height": h, "width": w, "pixels": r(px, 5), "embeds": r(emb[0]), "pooled": r(pooled[0]), "hidden": r(hidden[0]) if hidden is not None else None})
    texts, embeds_t, tok_cases = [], [], None
    if run_text is not None:
        kw = dict(padding="max_length", max_length=64, truncation=True) if siglip else dict(truncation=True, max_length=77)
        ids_all = tok(TEXTS, **kw)["input_ids"] if not callable(getattr(tok, "fast_ids", None)) else tok.fast_ids(TEXTS)
        tok_cases = [{"text": t, "ids": ids} for t, ids in zip(TEXTS, ids_all)]
        for t in TEXTS[:3]:
            ids = (tok([t], **kw)["input_ids"] if not callable(getattr(tok, "fast_ids", None)) else tok.fast_ids([t]))[0]
            emb, pooled = run_text(torch.tensor([ids]))
            embeds_t.append(emb[0])
            texts.append({"text": t, "ids": ids, "embeds": r(emb[0]), "pooled": r(pooled[0])})
    logits = None
    if embeds_t and extra is not None:
        I = torch.nn.functional.normalize(torch.stack(embeds_i), dim=-1)
        Tt = torch.nn.functional.normalize(torch.stack(embeds_t), dim=-1)
        logits = r(I @ Tt.T * extra["scale"] + extra.get("bias", 0.0))
    json.dump({"images": cases, "texts": texts, "logits_per_image": logits, "tokens": tok_cases, "siglip": siglip}, open(os.path.join(d, "expected.json"), "w"), ensure_ascii=False)
    size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
    print(f"{name}: {size // 1024} KB")
    assert size < 500_000, name


def fresh(name):
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def clip_models():
    import transformers as T
    torch.set_grad_enabled(False)
    vis = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8)
    sizes = [(32, 32), (48, 40)]
    # transformers CLIP: quick GELU, argmax pooling (eos_token_id 2 as in old configs) / GELU, eos id pooling.
    for name, act, eos_mode in [("clip", "quick_gelu", "argmax"), ("clip_eos", "gelu", "eos")]:
        d = fresh(name)
        tok, vocab, start, end = tiny_clip_tokenizer(d)
        txt = dict(hidden_size=24, intermediate_size=48, num_hidden_layers=2, num_attention_heads=3, vocab_size=vocab, max_position_embeddings=77, hidden_act=act,
                   bos_token_id=start, eos_token_id=2 if eos_mode == "argmax" else end, pad_token_id=end)
        m = T.CLIPModel(T.CLIPConfig(text_config=txt, vision_config=dict(vis, hidden_act=act), projection_dim=16, logit_scale_init_value=2.0))
        randomize(m)
        with torch.no_grad():
            m.logit_scale.fill_(2.3)
        m.save_pretrained(d)
        T.CLIPImageProcessorPil(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(d)

        def img(px, m=m):
            o = m.vision_model(pixel_values=px, interpolate_pos_encoding=True)
            return m.visual_projection(o.pooler_output), o.pooler_output, o.last_hidden_state

        def text(ids, m=m):
            o = m.text_model(input_ids=ids)
            return m.text_projection(o.pooler_output), o.pooler_output
        contrast_save(name, d, img, text, tok, sizes, False, {"scale": float(m.logit_scale.exp())})
    # The image tower alone, with its projection.
    d = fresh("clip_vision")
    m = T.CLIPVisionModelWithProjection(T.CLIPVisionConfig(**vis, projection_dim=16))
    randomize(m)
    m.save_pretrained(d)

    def img(px, m=m):
        o = m(pixel_values=px, interpolate_pos_encoding=True, output_hidden_states=True)
        base = m.vision_model(pixel_values=px, interpolate_pos_encoding=True)
        return o.image_embeds, base.pooler_output, base.last_hidden_state
    contrast_save("clip_vision", d, img, None, None, sizes, False)
    # SigLIP: no class token, MAP head, last-token text pooling, sigmoid with bias.
    d = fresh("siglip")
    tok, vocab = tiny_siglip_tokenizer(d)
    m = T.SiglipModel(T.SiglipConfig(text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=vocab, max_position_embeddings=64, pad_token_id=1, eos_token_id=1),
                                     vision_config=dict(vis)))
    randomize(m)
    with torch.no_grad():
        m.logit_scale.fill_(2.0)
        m.logit_bias.fill_(-3.0)
    m.save_pretrained(d)
    T.SiglipImageProcessorPil(size={"height": 32, "width": 32}).save_pretrained(d)

    def img(px, m=m):
        o = m.vision_model(pixel_values=px, interpolate_pos_encoding=True)
        return o.pooler_output, o.pooler_output, o.last_hidden_state

    def text(ids, m=m):
        o = m.text_model(input_ids=ids)
        return o.pooler_output, o.pooler_output
    contrast_save("siglip", d, img, text, tok, sizes, True, {"scale": float(m.logit_scale.exp()), "bias": float(m.logit_bias)})
    d = fresh("siglip_vision")
    m = T.SiglipVisionModel(T.SiglipVisionConfig(**vis))
    randomize(m)
    m.save_pretrained(d)

    def img(px, m=m):
        o = m(pixel_values=px, interpolate_pos_encoding=True)
        return o.pooler_output, o.pooler_output, o.last_hidden_state
    contrast_save("siglip_vision", d, img, None, None, sizes, False)
    # open_clip: its own layout and config.
    import open_clip
    d = fresh("open_clip")
    tok, vocab, start, end = tiny_clip_tokenizer(d)
    os.remove(os.path.join(d, "tokenizer_config.json"))
    mc = {"embed_dim": 16, "quick_gelu": True, "vision_cfg": {"image_size": 32, "layers": 2, "width": 32, "patch_size": 8, "head_width": 8},
          "text_cfg": {"context_length": 77, "vocab_size": vocab, "width": 24, "heads": 3, "layers": 2}}
    m = open_clip.CLIP(embed_dim=16, vision_cfg=mc["vision_cfg"], text_cfg=mc["text_cfg"], quick_gelu=True).eval()
    randomize(m)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in m.state_dict().items() if k != "attn_mask"}, os.path.join(d, "open_clip_model.safetensors"))
    json.dump({"model_cfg": mc, "preprocess_cfg": {"mean": [0.48145466, 0.4578275, 0.40821073], "std": [0.26862954, 0.26130258, 0.27577711]}}, open(os.path.join(d, "open_clip_config.json"), "w"))

    def img(px, m=m):
        v = m.visual
        x = v.conv1(px).reshape(1, v.conv1.out_channels, -1).permute(0, 2, 1)
        x = torch.cat([v.class_embedding.view(1, 1, -1).expand(1, -1, -1), x], 1) + v.positional_embedding
        x = v.ln_pre(x)
        x = v.transformer(x)
        x = v.ln_post(x)
        pooled = x[:, 0]
        return pooled @ v.proj, pooled, x

    def text(ids, m=m):
        pad = torch.zeros(1, 77, dtype=torch.long)
        pad[0, :ids.shape[1]] = ids[0]
        e = m.encode_text(pad)
        x = m.token_embedding(pad) + m.positional_embedding
        x = m.transformer(x, attn_mask=m.attn_mask)
        x = m.ln_final(x)
        return e, x[torch.arange(1), pad.argmax(-1)]
    contrast_save("open_clip", d, img, text, tok, [(32, 32)], False, {"scale": float(m.logit_scale.exp())})
    # timm image towers in the CLIP / SigLIP styles, and qk_norm.
    import timm
    for name, arch, kw in [
        ("timm_clip", "vit_base_patch16_clip_224", dict(embed_dim=32, depth=2, num_heads=4, pre_norm=True, act_layer="quick_gelu")),
        ("timm_siglip", "vit_base_patch16_siglip_224", dict(embed_dim=32, depth=2, num_heads=4, class_token=False, global_pool="map")),
        ("timm_qknorm", "vit_small_patch16_224", dict(embed_dim=32, depth=2, num_heads=4, qk_norm=True)),
    ]:
        d = fresh(name)
        m = timm.create_model(arch, pretrained=False, num_classes=0, img_size=32, patch_size=8, dynamic_img_size=True, **{k: v for k, v in kw.items()})
        randomize(m)
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(d, "model.safetensors"))
        cfg = dict(m.pretrained_cfg)
        for k in ("url", "hf_hub_id", "tag", "license"):
            cfg.pop(k, None)
        cfg["input_size"] = [3, 32, 32]
        args = {"num_heads": kw["num_heads"]} if name != "timm_qknorm" else {}
        args.update({k: v for k, v in kw.items() if k in ("act_layer", "global_pool")})
        json.dump({"architecture": arch, "num_classes": 0, "global_pool": kw.get("global_pool", "token"), "model_args": args, "pretrained_cfg": cfg}, open(os.path.join(d, "config.json"), "w"), indent=1)

        def img(px, m=m):
            f = m.forward_features(px)
            p = m.forward_head(f, pre_logits=True)
            return p, p, f
        contrast_save(name, d, img, None, None, sizes, False)


OUT12 = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners12")


def backbone_models():
    """Hierarchical backbones (round twelve): Swin, Swin-v2, ConvNeXt, ConvNeXt-V2, ResNet in
    transformers and timm layouts → fixtures/runners12/<name>. `hidden` is the final feature map
    cell-major (H·W × C): transformers Swin's last_hidden_state, ConvNeXt/ResNet's map before
    pooling, timm's forward_features. The second size pads (transformers Swin) or rolls before
    padding (timm Swin) at some stage."""
    import transformers as T
    import timm
    from safetensors.torch import save_file
    labels = {0: "cat", 1: "dog", 2: "bird", 3: "fish", 4: "frog"}
    lab = dict(num_labels=5, id2label=labels, label2id={v: k for k, v in labels.items()})

    def cells(t):
        t = t.detach()
        if t.dim() == 4 and t.shape[1] != t.shape[3] and not hasattr(t, "_nhwc"):
            return t
        return t

    def hf_run(m, px):
        with torch.no_grad():
            out = m(pixel_values=px, output_hidden_states=True)
            base = getattr(m, m.base_model_prefix)
            b = base(pixel_values=px)
        last = b.last_hidden_state
        if last.dim() == 4:
            last = last.permute(0, 2, 3, 1)
        return last.reshape(-1), b.pooler_output.reshape(-1), out.logits.reshape(-1)

    def timm_run(m, px, nhwc):
        with torch.no_grad():
            f = m.forward_features(px)
            pooled = m.forward_head(f, pre_logits=True)
            logits = m.forward_head(f)
        if not nhwc:
            f = f.permute(0, 2, 3, 1)
        return f.reshape(-1), pooled.reshape(-1), logits.reshape(-1)

    def write(name, cases, prep=None):
        d = os.path.join(OUT12, name)
        img = picture(45, 37, 3)
        write_ppm(os.path.join(d, "picture.ppm"), img)
        json.dump({"cases": cases, "prep": prep}, open(os.path.join(d, "expected.json"), "w"))
        size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
        print(f"{name}: {size // 1024} KB")
        assert size < 500_000, name

    def case(i, h, w, run):
        torch.manual_seed(10 + i)
        px = torch.randn(1, 3, h, w)
        last, pooled, logits = run(px)
        return {"height": h, "width": w, "pixels": r(px, 5), "hidden": r(last), "pooled": r(pooled), "logits": r(logits)}

    def hf(name, m, sizes, proc=None):
        d = os.path.join(OUT12, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        randomize(m)
        m.save_pretrained(d)
        prep = None
        if proc is not None:
            from PIL import Image
            proc.save_pretrained(d)
            img = picture(45, 37, 3)
            pv = proc(Image.fromarray(img), return_tensors="pt")["pixel_values"][0]
            prep = {"shape": list(pv.shape), "values": r(pv, 5)}
        # A fresh copy per size: transformers' Swin keeps a clamped window/shift once a stage's
        # grid was no larger than the window.
        import copy
        fresh = copy.deepcopy(m)
        write(name, [case(i, h, w, lambda px: hf_run(copy.deepcopy(fresh), px)) for i, (h, w) in enumerate(sizes)], prep)

    def tm(name, arch, sizes, nhwc, **kw):
        d = os.path.join(OUT12, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        m = timm.create_model(arch, pretrained=False, num_classes=5, **kw)
        randomize(m)
        sd = {k: v.contiguous() for k, v in m.state_dict().items() if "relative_position_index" not in k and "attn_mask" not in k and "relative_coords_table" not in k}
        save_file(sd, os.path.join(d, "model.safetensors"))
        cfg = dict(m.pretrained_cfg)
        for k in ("url", "hf_hub_id", "tag", "license"):
            cfg.pop(k, None)
        cfg["input_size"] = [3, sizes[0][0], sizes[0][1]]
        args = {k: v for k, v in kw.items() if k in ("window_size",)}
        json.dump({"architecture": arch, "num_classes": 5, "model_args": args, "pretrained_cfg": cfg, "label_names": [labels[i] for i in range(5)]}, open(os.path.join(d, "config.json"), "w"), indent=1)
        cases = []
        for i, (h, w) in enumerate(sizes):
            mm = m
            if "img_size" in kw and (h, w) != tuple(sizes[0]):
                mm = timm.create_model(arch, pretrained=False, num_classes=5, **dict(kw, img_size=(h, w)))
                mm.load_state_dict(m.state_dict(), strict=False)
                mm.eval()
            cases.append(case(i, h, w, lambda px, mm=mm: timm_run(mm, px, nhwc)))
        write(name, cases)

    swin = dict(image_size=32, patch_size=2, embed_dim=8, depths=[2, 2], num_heads=[2, 4], window_size=4, mlp_ratio=2.0, **lab)
    hf("swin", T.SwinForImageClassification(T.SwinConfig(**swin)), [(32, 32), (44, 36)], T.ViTImageProcessorPil(size={"height": 32, "width": 32}, resample=3))
    hf("swinv2", T.Swinv2ForImageClassification(T.Swinv2Config(**swin)), [(32, 32), (44, 36)])
    hf("swinv2_pretrained_window", T.Swinv2ForImageClassification(T.Swinv2Config(pretrained_window_sizes=[3, 3], **swin)), [(32, 32)])
    hf("swin_3stages", T.SwinForImageClassification(T.SwinConfig(**dict(swin, depths=[2, 2, 2], num_heads=[1, 2, 2]))), [(32, 32), (48, 40)])
    cn = dict(num_stages=3, hidden_sizes=[8, 16, 16], depths=[1, 2, 1], **lab)
    hf("convnext", T.ConvNextForImageClassification(T.ConvNextConfig(layer_scale_init_value=0.5, **cn)), [(32, 32), (44, 36)], T.ConvNextImageProcessorPil(size={"shortest_edge": 32}, crop_pct=0.875, resample=3))
    hf("convnextv2", T.ConvNextV2ForImageClassification(T.ConvNextV2Config(**cn)), [(32, 32), (44, 36)])
    rn = dict(embedding_size=8, hidden_sizes=[8, 16, 16], depths=[1, 2, 1], **lab)
    hf("resnet", T.ResNetForImageClassification(T.ResNetConfig(layer_type="basic", **rn)), [(64, 64), (72, 56)], T.ConvNextImageProcessorPil(size={"shortest_edge": 64}, crop_pct=0.875, resample=2))
    hf("resnet_bottleneck", T.ResNetForImageClassification(T.ResNetConfig(layer_type="bottleneck", downsample_in_bottleneck=True, downsample_in_first_stage=True, **rn)), [(64, 64), (72, 56)])
    tm("timm_swin", "swin_tiny_patch4_window7_224", [(32, 32), (48, 40)], True, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4, img_size=(32, 32), mlp_ratio=2.0)
    tm("timm_swinv2", "swinv2_tiny_window8_256", [(32, 32), (48, 40)], True, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4, img_size=(32, 32), mlp_ratio=2.0)
    tm("timm_convnext", "convnext_atto", [(32, 32), (44, 36)], False, dims=(8, 16, 16, 16), depths=(1, 1, 1, 1), ls_init_value=0.5)
    tm("timm_convnextv2", "convnextv2_atto", [(32, 32), (44, 36)], False, dims=(8, 16, 16, 16), depths=(1, 1, 1, 1))
    tm("timm_resnet", "resnet18", [(64, 64), (72, 56)], False, layers=(1, 1, 1, 1), channels=(8, 16, 16, 16), stem_width=8)
    tm("timm_resnet50", "resnet50", [(64, 64)], False, layers=(1, 1, 1, 1), channels=(8, 16, 16, 16), stem_width=8)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["backbones"]:
        backbone_models()
    elif sys.argv[1:] == ["clip"]:
        clip_models()
    else:
        main()
        clip_models()
