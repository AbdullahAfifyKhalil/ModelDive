"""Vision-language runners (round ten): a tiny random-weight SmolVLM / Idefics3.

    .venv/bin/python research/test-models/make_runners10.py      (repo-root .venv)

The model is built from configs: a 2-layer SigLIP-style tower (patch 4, 32 px tiles), the
pixel-shuffle connector (scale 2) + linear projection, and a 2-layer Llama (SmolLM2) decoder.
The tokenizer is a byte-level BPE trained here on a few sentences, with SmolVLM's special
tokens (<|im_start|>, <end_of_utterance>, <fake_token_around_image>, <image>, <global-img>,
<row_i_col_j>) and SmolVLM's chat template. The processor configs have SmolVLM's format
(longest_edge resize, max_image_size tiles, LANCZOS), scaled down.

expected.json: for each case (one picture that is split into tiles + a small one that is not,
asked in one user turn): the prompt, the token ids, the tiles' pixel values (file
`<case>.pixels.u8`, 8-bit levels, n × 3 × 32 × 32), the connector output (`<case>.features.f32`), the logits
at every position (`<case>.logits.f32`) and a greedy continuation of 8 tokens.

Output: native/crates/engine/tests/fixtures/runners10/smolvlm/ (< 500 KB).
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners10")

TEMPLATE = ("<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'][0]['type'] == 'image' %}{{':'}}"
            "{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}"
            "{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}"
            "{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}")

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<fake_token_around_image>", "<image>", "<end_of_utterance>", "<global-img>"] + [
    f"<row_{i + 1}_col_{j + 1}>" for i in range(6) for j in range(6)]


def tokenizer(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["User: What is in this picture? Assistant: A red square and a blue circle.",
              "Describe the image. The picture shows a cat on a mat.", "How many colours are there? Three."] * 20
    tr = trainers.BpeTrainer(vocab_size=320, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, tr)
    tok.save(os.path.join(folder, "tokenizer.json"))
    added = {str(tok.token_to_id(t)): {"content": t, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True} for t in SPECIAL}
    cfg = {"tokenizer_class": "GPT2Tokenizer", "bos_token": "<|im_start|>", "eos_token": "<end_of_utterance>", "pad_token": "<|im_end|>", "unk_token": "<|endoftext|>",
           "add_prefix_space": False, "model_max_length": 8192, "added_tokens_decoder": added,
           "additional_special_tokens": ["<fake_token_around_image>", "<image>", "<end_of_utterance>"]}
    json.dump(cfg, open(os.path.join(folder, "tokenizer_config.json"), "w"), indent=1)
    json.dump({"bos_token": "<|im_start|>", "eos_token": "<end_of_utterance>", "pad_token": "<|im_end|>", "unk_token": "<|endoftext|>",
               "additional_special_tokens": ["<fake_token_around_image>", "<image>", "<end_of_utterance>"]}, open(os.path.join(folder, "special_tokens_map.json"), "w"))
    return tok.get_vocab_size(), {t: tok.token_to_id(t) for t in SPECIAL}


def build(folder):
    from transformers import Idefics3Config, Idefics3ForConditionalGeneration
    vocab, ids = tokenizer(folder)
    cfg = Idefics3Config(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=4,
                           hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6),
        text_config=dict(model_type="llama", vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, rms_norm_eps=1e-5, rope_theta=100000.0, max_position_embeddings=2048, tie_word_embeddings=False,
                         bos_token_id=ids["<|im_start|>"], eos_token_id=ids["<end_of_utterance>"], pad_token_id=ids["<|im_end|>"]),
        scale_factor=2, image_token_id=ids["<image>"], tie_word_embeddings=False)
    torch.manual_seed(0)
    model = Idefics3ForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n and n.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    model.half().save_pretrained(folder, safe_serialization=True)  # f16 keeps the fixture small; both sides widen to f32
    json.dump({"image_processor_type": "Idefics3ImageProcessor", "do_convert_rgb": True, "do_resize": True, "size": {"longest_edge": 96},
               "max_image_size": {"longest_edge": 32}, "resample": 1, "do_image_splitting": True, "do_rescale": True, "rescale_factor": 1 / 255,
               "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "do_pad": True, "processor_class": "Idefics3Processor"},
              open(os.path.join(folder, "preprocessor_config.json"), "w"), indent=1)
    json.dump({"image_seq_len": 16, "processor_class": "Idefics3Processor"}, open(os.path.join(folder, "processor_config.json"), "w"))
    json.dump({"chat_template": TEMPLATE}, open(os.path.join(folder, "chat_template.json"), "w"))
    json.dump({"bos_token_id": ids["<|im_start|>"], "eos_token_id": ids["<end_of_utterance>"], "pad_token_id": ids["<|im_end|>"]},
              open(os.path.join(folder, "generation_config.json"), "w"))


def pictures(folder):
    rng = np.random.default_rng(1)
    big = np.zeros((45, 70, 3), np.uint8)
    yy, xx = np.mgrid[0:45, 0:70]
    big[..., 0] = (xx * 3) % 256
    big[..., 1] = (yy * 5) % 256
    big[..., 2] = rng.integers(0, 256, (45, 70))
    small = rng.integers(0, 256, (20, 18, 3)).astype(np.uint8)
    tiny = rng.integers(0, 256, (9, 13, 3)).astype(np.uint8)
    for name, a in [("wide", big), ("small", small), ("tiny", tiny)]:
        Image.fromarray(a).save(os.path.join(folder, name + ".ppm"))


def reference(folder, cases, steps=8, dtype=torch.float32):
    """Run transformers on each case; returns expected entries and writes the float files."""
    from transformers import AutoProcessor, Idefics3ForConditionalGeneration
    proc = AutoProcessor.from_pretrained(folder)
    from transformers.models.idefics3.image_processing_pil_idefics3 import Idefics3ImageProcessorPil
    proc.image_processor = Idefics3ImageProcessorPil.from_pretrained(folder)  # Pillow backend: the reference
    model = Idefics3ForConditionalGeneration.from_pretrained(folder, dtype=dtype).eval()
    out = []
    for c in cases:
        imgs = [Image.open(p).convert("RGB") for p in c["images"]]
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": c["question"]}]
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inputs = proc(text=prompt, images=[imgs], return_tensors="pt")
        with torch.no_grad():
            pv = inputs["pixel_values"]
            feats = model.model.get_image_features(pv, inputs.get("pixel_attention_mask")).pooler_output
            logits = model(**inputs).logits[0]
            gen = model.generate(**inputs, max_new_tokens=steps, do_sample=False)[0, inputs["input_ids"].shape[1]:]
        out.append({"name": c["name"], "prompt": prompt, "ids": inputs["input_ids"][0].tolist(), "pixels_shape": list(pv.shape[1:]),
                    "pixels": pv[0].float().numpy(), "features": feats.float().reshape(-1, feats.shape[-1]).numpy(),
                    "logits": logits.float().numpy(), "greedy": gen.tolist(), "answer": proc.decode(gen, skip_special_tokens=True)})
    return out


def write(folder, results, keep_logits=True):
    exp = []
    for r in results:
        # Pixel values are (level / 255 - 0.5) / 0.5 exactly: kept as 8-bit levels.
        np.clip(np.round(r["pixels"] * 127.5 + 127.5), 0, 255).astype(np.uint8).tofile(os.path.join(folder, r["name"] + ".pixels.u8"))
        r["features"][:64].astype("<f4").tofile(os.path.join(folder, r["name"] + ".features.f32"))  # first 64 rows (size)
        if keep_logits:
            n = r["logits"].shape[0]
            rows = sorted(set(list(range(0, n, 16)) + list(range(max(0, n - 4), n))))
            r["logit_rows"] = rows
            r["logits"][rows].astype("<f4").tofile(os.path.join(folder, r["name"] + ".logits.f32"))
        exp.append({k: v for k, v in r.items() if k not in ("pixels", "features", "logits")} | {"features_rows": int(r["features"].shape[0]), "features_kept": min(64, int(r["features"].shape[0])), "vocab": int(r["logits"].shape[-1])})
    json.dump({"cases": exp}, open(os.path.join(folder, "expected.json"), "w"), indent=1)


def main_smolvlm():
    folder = os.path.join(OUT, "smolvlm")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    build(folder)
    pictures(folder)
    cases = [{"name": "wide", "images": [os.path.join(folder, "wide.ppm")], "question": "What is in this picture?"},
             {"name": "two", "images": [os.path.join(folder, "small.ppm"), os.path.join(folder, "tiny.ppm")], "question": "How many colours are there?"}]
    res = reference(folder, cases)
    for c, r in zip(cases, res):
        r["images"] = [os.path.basename(p) for p in c["images"]]
        r["question"] = c["question"]
    write(folder, res)
    total = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    print(folder, total, "bytes;", [(r["name"], len(r["ids"]), r["pixels_shape"], r["answer"]) for r in res])


# ---------------------------------------------------------------- round eleven: LLaVA, Qwen2-VL, PaliGemma
#
#     .venv/bin/python research/test-models/make_runners10.py [smolvlm|llava|llava_orig|llava_next|qwen2_vl|qwen2_5_vl|paligemma|all]
#
# Each family: a tiny random-weight model built from configs with that family's real processor
# config format (sizes scaled down), a byte-level BPE tokenizer with the family's special tokens and
# a chat template of the family's form. Expected values as for SmolVLM (ids, pixels, features,
# logits, greedy). `llava_orig` is the llava fixture's weights in the original LLaVA-1.5 layout
# (mm_projector, separate CLIP tower folder) whose expected output is the llava fixture's.

import make_runners10_families as fam  # noqa: E402


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "smolvlm"
    names = ["smolvlm", "llava", "llava_orig", "llava_next", "qwen2_vl", "qwen2_5_vl", "paligemma"] if which == "all" else [which]
    for n in names:
        if n == "smolvlm":
            main_smolvlm()
        else:
            fam.make(n, OUT, pictures, write)


if __name__ == "__main__":
    sys.exit(main())
