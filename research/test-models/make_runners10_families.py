"""Round eleven fixtures (imported by make_runners10.py): tiny random-weight LLaVA (llava-hf
layout + the original LLaVA-1.5 layout), LLaVA-NeXT, Qwen2-VL, Qwen2.5-VL and PaliGemma.

Each `reference_*` returns, per case, the prompt, token ids, the processor's pixel values, the
connector output (what replaces the image tokens: for PaliGemma the projector output, which
transformers puts in unscaled), logits at every position and a greedy continuation.
"""
import json
import os
import shutil

import numpy as np
import torch
from PIL import Image

LLAVA_TEMPLATE = ("{% for message in messages %}{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}"
                  "{% for item in message['content'] %}{% if item['type'] == 'image' %}<image>\n{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}{% endfor %}"
                  "{% if message['role'] == 'user' %} {% else %}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}ASSISTANT:{% endif %}")
QWEN_TEMPLATE = ("{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
                 "<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}"
                 "{% for content in message['content'] %}{% if content['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
                 "{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
CORPUS = ["USER: What is in this picture? ASSISTANT: A red square and a blue circle.",
          "Describe the image. The picture shows a cat on a mat.", "How many colours are there? Three.", "caption en", "answer en what is this"] * 20


def tokenizer(folder, special, bos, eos, pad, unk, add_bos, extra_cfg=None):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=330, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(CORPUS, tr)
    if add_bos:
        tok.post_processor = processors.TemplateProcessing(single=f"{bos} $A", pair=f"{bos} $A {bos} $B", special_tokens=[(bos, tok.token_to_id(bos))])
    tok.save(os.path.join(folder, "tokenizer.json"))
    added = {str(tok.token_to_id(t)): {"content": t, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True} for t in special}
    cfg = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": bos, "eos_token": eos, "pad_token": pad, "unk_token": unk, "add_bos_token": add_bos,
           "add_prefix_space": False, "model_max_length": 8192, "added_tokens_decoder": added}
    cfg.update(extra_cfg or {})
    json.dump(cfg, open(os.path.join(folder, "tokenizer_config.json"), "w"), indent=1)
    return tok.get_vocab_size(), {t: tok.token_to_id(t) for t in special}


def randomize(model, scale=0.2):
    torch.manual_seed(0)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n and n.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "ln_q" in n and n.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(scale * torch.randn_like(p))


def llama_text(vocab, ids, bos, eos, pad, **kw):
    d = dict(model_type="llama", vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
             rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=2048, tie_word_embeddings=False, bos_token_id=ids[bos], eos_token_id=ids[eos], pad_token_id=ids[pad])
    d.update(kw)
    return d


CLIP_VISION = dict(model_type="clip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, image_size=16, patch_size=4,
                   hidden_act="quick_gelu", layer_norm_eps=1e-5, projection_dim=32)


def clip_pp(cls="CLIPImageProcessor", size=16, **kw):
    d = {"image_processor_type": cls, "do_resize": True, "size": {"shortest_edge": size}, "resample": 3, "do_center_crop": True, "crop_size": {"height": size, "width": size},
         "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073],
         "image_std": [0.26862954, 0.26130258, 0.27577711], "do_convert_rgb": True}
    d.update(kw)
    return d


def dump(folder, name, obj):
    json.dump(obj, open(os.path.join(folder, name), "w"), indent=1)


# ------------------------------------------------------------------------------------------ builds

def build_llava(folder, next_=False):
    from transformers import LlavaConfig, LlavaForConditionalGeneration, LlavaNextConfig, LlavaNextForConditionalGeneration
    special = ["<unk>", "<s>", "</s>", "<image>", "<pad>"]
    vocab, ids = tokenizer(folder, special, "<s>", "</s>", "<pad>", "<unk>", True, {"image_token": "<image>", "extra_special_tokens": {"image_token": "<image>"}})
    common = dict(vision_config=CLIP_VISION, text_config=llama_text(vocab, ids, "<s>", "</s>", "<pad>"), image_token_index=ids["<image>"], vision_feature_layer=-2,
                  vision_feature_select_strategy="default", projector_hidden_act="gelu", tie_word_embeddings=False)
    if next_:
        pin = [[16, 32], [32, 16], [32, 32], [48, 16]]
        cfg = LlavaNextConfig(image_grid_pinpoints=pin, image_seq_length=16, **common)
        model = LlavaNextForConditionalGeneration(cfg).eval()
        pp = clip_pp("LlavaNextImageProcessor", image_grid_pinpoints=pin, do_pad=True)
    else:
        cfg = LlavaConfig(image_seq_length=16, **common)
        model = LlavaForConditionalGeneration(cfg).eval()
        pp = clip_pp("LlavaImageProcessor", do_pad=True)
    randomize(model)
    model.half().save_pretrained(folder, safe_serialization=True)
    dump(folder, "preprocessor_config.json", pp | {"processor_class": "LlavaNextProcessor" if next_ else "LlavaProcessor"})
    dump(folder, "processor_config.json", {"patch_size": 4, "vision_feature_select_strategy": "default", "num_additional_image_tokens": 1, "image_token": "<image>",
                                            "processor_class": "LlavaNextProcessor" if next_ else "LlavaProcessor"})
    dump(folder, "chat_template.json", {"chat_template": LLAVA_TEMPLATE})
    dump(folder, "generation_config.json", {"bos_token_id": ids["<s>"], "eos_token_id": ids["</s>"], "pad_token_id": ids["<pad>"]})


def build_llava_orig(folder, src):
    """The llava fixture in the original LLaVA-1.5 layout: LlavaLlamaForCausalLM config, tower in clip/."""
    from safetensors.numpy import load_file, save_file
    w = load_file(os.path.join(src, "model.safetensors"))
    cfg = json.load(open(os.path.join(src, "config.json")))
    tc = cfg["text_config"]
    lm, tower = {}, {}
    for k, v in w.items():
        k = k[len("model."):] if k.startswith("model.") else k  # transformers 5 (model.language_model...) or 4 (language_model.model...)
        if k.startswith("language_model.model."):
            lm["model." + k[len("language_model.model."):]] = v
        elif k.startswith("language_model.lm_head.") or k.startswith("lm_head."):
            lm["lm_head.weight"] = v
        elif k.startswith("language_model."):
            lm["model." + k[len("language_model."):]] = v
        elif k.startswith("multi_modal_projector.linear_1."):
            lm["model.mm_projector.0." + k.rsplit(".", 1)[1]] = v
        elif k.startswith("multi_modal_projector.linear_2."):
            lm["model.mm_projector.2." + k.rsplit(".", 1)[1]] = v
        elif k.startswith("vision_tower."):
            t = k[len("vision_tower."):]
            tower[t if t.startswith("vision_model.") else "vision_model." + t] = v
    save_file(lm, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    os.makedirs(os.path.join(folder, "clip"))
    save_file(tower, os.path.join(folder, "clip", "model.safetensors"), metadata={"format": "pt"})
    dump(os.path.join(folder, "clip"), "config.json", {"architectures": ["CLIPVisionModel"], **CLIP_VISION})
    dump(os.path.join(folder, "clip"), "preprocessor_config.json", clip_pp())
    orig = {k: tc[k] for k in ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "rms_norm_eps",
                               "max_position_embeddings", "bos_token_id", "eos_token_id", "pad_token_id"]}
    orig.update({"architectures": ["LlavaLlamaForCausalLM"], "model_type": "llava_llama", "rope_theta": 10000.0, "tie_word_embeddings": False, "hidden_act": "silu",
                 "mm_vision_tower": "clip", "mm_projector_type": "mlp2x_gelu", "mm_vision_select_layer": -2, "mm_vision_select_feature": "patch",
                 "mm_hidden_size": CLIP_VISION["hidden_size"], "image_aspect_ratio": "pad", "mm_use_im_start_end": False, "mm_use_im_patch_token": False})
    dump(folder, "config.json", orig)
    for f in ["tokenizer.json", "tokenizer_config.json", "generation_config.json"]:
        shutil.copy(os.path.join(src, f), os.path.join(folder, f))


def build_qwen(folder, v25=False):
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    vocab, ids = tokenizer(folder, special, None, "<|im_end|>", "<|endoftext|>", None, False)
    # transformers' Qwen tokenizer config: no bos token
    tc = json.load(open(os.path.join(folder, "tokenizer_config.json")))
    tc.pop("bos_token")
    tc.pop("unk_token")
    tc["tokenizer_class"] = "Qwen2Tokenizer"
    dump(folder, "tokenizer_config.json", tc)
    text = dict(vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
                max_position_embeddings=2048, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
                bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"], tie_word_embeddings=False)
    tokens = dict(image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"], vision_end_token_id=ids["<|vision_end|>"])
    if v25:
        vision = dict(depth=3, hidden_size=32, hidden_act="silu", intermediate_size=48, num_heads=2, patch_size=4, spatial_merge_size=2, temporal_patch_size=2,
                      window_size=16, out_hidden_size=64, fullatt_block_indexes=[1], tokens_per_second=2)
        model = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(text_config=text, vision_config=vision, tie_word_embeddings=False, **tokens)).eval()
    else:
        vision = dict(depth=2, embed_dim=32, hidden_size=64, hidden_act="quick_gelu", mlp_ratio=2, num_heads=2, patch_size=4, spatial_merge_size=2, temporal_patch_size=2)
        model = Qwen2VLForConditionalGeneration(Qwen2VLConfig(text_config=text, vision_config=vision, tie_word_embeddings=False, **tokens)).eval()
    randomize(model)
    model.half().save_pretrained(folder, safe_serialization=True)
    dump(folder, "preprocessor_config.json", {"image_processor_type": "Qwen2VLImageProcessor", "do_resize": True, "resample": 3, "do_rescale": True, "rescale_factor": 1 / 255,
                                               "do_normalize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
                                               "do_convert_rgb": True, "min_pixels": 16 * 16, "max_pixels": 48 * 48, "patch_size": 4, "temporal_patch_size": 2, "merge_size": 2,
                                               "processor_class": "Qwen2_5_VLProcessor" if v25 else "Qwen2VLProcessor"})
    dump(folder, "chat_template.json", {"chat_template": QWEN_TEMPLATE})
    dump(folder, "generation_config.json", {"bos_token_id": ids["<|endoftext|>"], "eos_token_id": [ids["<|im_end|>"], ids["<|endoftext|>"]], "pad_token_id": ids["<|endoftext|>"]})


def build_paligemma(folder):
    from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration
    special = ["<pad>", "<eos>", "<bos>", "<unk>", "<image>"]
    vocab, ids = tokenizer(folder, special, "<bos>", "<eos>", "<pad>", "<unk>", True, {"image_token": "<image>", "extra_special_tokens": {"image_token": "<image>"}})
    vision = dict(model_type="siglip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=16, patch_size=4,
                  hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6, vision_use_head=False, projection_dim=64)
    text = dict(model_type="gemma", vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, head_dim=16,
                rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=2048, hidden_activation="gelu_pytorch_tanh",
                bos_token_id=ids["<bos>"], eos_token_id=ids["<eos>"], pad_token_id=ids["<pad>"])
    cfg = PaliGemmaConfig(vision_config=vision, text_config=text, image_token_index=ids["<image>"], projection_dim=64, hidden_size=64, vocab_size=vocab)
    model = PaliGemmaForConditionalGeneration(cfg).eval()
    randomize(model, 0.15)  # Gemma's tied, √d-scaled embeddings give large logits at 0.2
    model.half().save_pretrained(folder, safe_serialization=True)
    dump(folder, "preprocessor_config.json", {"image_processor_type": "SiglipImageProcessor", "do_resize": True, "size": {"height": 16, "width": 16}, "resample": 3,
                                               "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                                               "do_convert_rgb": None, "image_seq_length": 16, "processor_class": "PaliGemmaProcessor"})
    dump(folder, "generation_config.json", {"bos_token_id": ids["<bos>"], "eos_token_id": ids["<eos>"], "pad_token_id": ids["<pad>"]})


# --------------------------------------------------------------------------------------- reference

def processor(folder, family):
    """The family's processor with the Pillow image-processor backend (our reference)."""
    import transformers
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(folder)
    cls = json.load(open(os.path.join(folder, "preprocessor_config.json"))).get("image_processor_type", "").replace("Fast", "")
    pil = getattr(transformers, cls + "Pil", None) if cls else None
    if pil is None:
        pil = getattr(transformers, {"llava": "LlavaImageProcessorPil", "llava_next": "LlavaNextImageProcessorPil", "qwen2_vl": "Qwen2VLImageProcessorPil",
                                     "qwen2_5_vl": "Qwen2VLImageProcessorPil", "paligemma": "SiglipImageProcessorPil"}[family])
    ip = pil.from_pretrained(folder)
    if family == "paligemma":
        ip.image_seq_length = proc.image_processor.image_seq_length
    proc.image_processor = ip
    return proc


def model_class(family):
    import transformers as t
    return {"llava": t.LlavaForConditionalGeneration, "llava_next": t.LlavaNextForConditionalGeneration, "qwen2_vl": t.Qwen2VLForConditionalGeneration,
            "qwen2_5_vl": t.Qwen2_5_VLForConditionalGeneration, "paligemma": t.PaliGemmaForConditionalGeneration}[family]


def family_of(folder):
    mt = json.load(open(os.path.join(folder, "config.json")))["model_type"]
    return {"llava": "llava", "llava_next": "llava_next", "qwen2_vl": "qwen2_vl", "qwen2_5_vl": "qwen2_5_vl", "paligemma": "paligemma"}[mt]


def reference(folder, cases, steps=8, dtype=torch.float32, model=None):
    family = family_of(folder)
    proc = processor(folder, family)
    if model is None:
        model = model_class(family).from_pretrained(folder, dtype=dtype).eval()
    out = []
    for c in cases:
        imgs = [Image.open(p).convert("RGB") for p in c["images"]]
        if family == "paligemma":
            prompt = "<image>" * len(imgs) + c["question"]
            inputs = proc(text=prompt, images=[imgs], return_tensors="pt")
            prompt_text = c["question"]
        else:
            content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": c["question"]}]
            prompt = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
            inputs = proc(text=prompt, images=imgs, return_tensors="pt")
            prompt_text = prompt
        with torch.no_grad():
            pv = inputs["pixel_values"]
            mm = model.model
            if family == "llava":
                feats = mm.get_image_features(pv).pooler_output
                feats = torch.cat(list(feats)) if isinstance(feats, (list, tuple)) else feats
            elif family == "llava_next":
                f = mm.get_image_features(pv, inputs["image_sizes"]).pooler_output
                feats = torch.cat(list(f)) if isinstance(f, (list, tuple)) else f
            elif family in ("qwen2_vl", "qwen2_5_vl"):
                feats = torch.cat(list(mm.get_image_features(pv, inputs["image_grid_thw"]).pooler_output))
            else:
                feats = mm.get_image_features(pv).pooler_output
            logits = model(**inputs).logits[0]
            gen = model.generate(**inputs, max_new_tokens=steps, do_sample=False)[0, inputs["input_ids"].shape[1]:]
        r = {"name": c["name"], "prompt": prompt_text, "ids": inputs["input_ids"][0].tolist(), "pixels_shape": list(pv.shape),
             "pixels": pv.float().numpy(), "features": feats.float().reshape(-1, feats.shape[-1]).numpy(),
             "logits": logits.float().numpy(), "greedy": gen.tolist(), "answer": proc.decode(gen, skip_special_tokens=True)}
        if "image_grid_thw" in inputs:
            r["grids"] = inputs["image_grid_thw"].tolist()
        if "image_sizes" in inputs:
            r["image_sizes"] = inputs["image_sizes"].tolist()
        out.append(r)
    return out


def write(folder, results):
    exp = []
    for r in results:
        r["pixels"].astype("<f4").tofile(os.path.join(folder, r["name"] + ".pixels.f32"))
        r["features"][:64].astype("<f4").tofile(os.path.join(folder, r["name"] + ".features.f32"))
        n = r["logits"].shape[0]
        rows = sorted(set(list(range(0, n, 16)) + list(range(max(0, n - 4), n))))
        r["logit_rows"] = rows
        r["logits"][rows].astype("<f4").tofile(os.path.join(folder, r["name"] + ".logits.f32"))
        exp.append({k: v for k, v in r.items() if k not in ("pixels", "features", "logits")} | {"features_rows": int(r["features"].shape[0]),
                   "features_kept": min(64, int(r["features"].shape[0])), "vocab": int(r["logits"].shape[-1]), "pixels_count": int(r["pixels"].size)})
    json.dump({"cases": exp}, open(os.path.join(folder, "expected.json"), "w"), indent=1)


def pictures(folder):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:45, 0:70]
    big = np.stack([(xx * 3) % 256, (yy * 5) % 256, rng.integers(0, 256, (45, 70))], -1).astype(np.uint8)
    tall = rng.integers(0, 256, (40, 22, 3)).astype(np.uint8)
    small = rng.integers(0, 256, (20, 18, 3)).astype(np.uint8)
    tiny = rng.integers(0, 256, (9, 13, 3)).astype(np.uint8)
    for name, a in [("wide", big), ("tall", tall), ("small", small), ("tiny", tiny)]:
        Image.fromarray(a).save(os.path.join(folder, name + ".ppm"))


def cases_for(folder, family):
    p = lambda n: os.path.join(folder, n + ".ppm")  # noqa: E731
    if family == "paligemma":
        return [{"name": "wide", "images": [p("wide")], "question": "caption en"},
                {"name": "two", "images": [p("small"), p("tiny")], "question": "answer en what is this"}]
    return [{"name": "wide", "images": [p("wide")], "question": "What is in this picture?"},
            {"name": "tall", "images": [p("tall")], "question": "Describe the image."},
            {"name": "two", "images": [p("small"), p("tiny")], "question": "How many colours are there?"}]


def make(name, out, _pictures, _write):
    folder = os.path.join(out, name)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    if name == "llava_orig":
        src = os.path.join(out, "llava")
        build_llava_orig(folder, src)
        for f in os.listdir(src):
            if f.endswith((".ppm", ".f32")) or f == "expected.json":
                shutil.copy(os.path.join(src, f), os.path.join(folder, f))
        print(folder, sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(folder) for f in fs), "bytes (expected = llava's)")
        return
    {"llava": lambda f: build_llava(f), "llava_next": lambda f: build_llava(f, True), "qwen2_vl": lambda f: build_qwen(f), "qwen2_5_vl": lambda f: build_qwen(f, True),
     "paligemma": build_paligemma}[name](folder)
    pictures(folder)
    cases = cases_for(folder, name)
    res = reference(folder, cases)
    for c, r in zip(cases, res):
        r["images"] = [os.path.basename(x) for x in c["images"]]
        r["question"] = c["question"]
    write(folder, res)
    total = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    print(folder, total, "bytes;", [(r["name"], len(r["ids"]), r["pixels_shape"], r["features"].shape, r["answer"]) for r in res])
