"""Look-inside references for the vision-language fixtures (runners10/<name>), from transformers:

    .venv/bin/python research/test-models/make_runners10_look.py [NAME ...]   (repo-root .venv)

For the first case ("wide") of each fixture, the prompt + its greedy answer (expected.json) run once
with eager attention, `output_attentions` and `output_hidden_states`. Written beside the fixture:
  look.attn.f32  per layer: heads × answer × positions (attention from the answer's tokens)
  look.lens.f32  per hidden state (embeddings, each layer): the first 32 image positions × vocab,
                 log-softmax of the output head on the final-normed state (the last state is
                 already normed by transformers)
  look.json      shapes, image positions.
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
FIX = os.path.join(ROOT, "..", "..", "native", "crates", "engine", "tests", "fixtures", "runners10")
KEEP = 32


def load(name, folder):
    if name == "smolvlm":
        from transformers import AutoProcessor, Idefics3ForConditionalGeneration
        from transformers.models.idefics3.image_processing_pil_idefics3 import Idefics3ImageProcessorPil
        proc = AutoProcessor.from_pretrained(folder)
        proc.image_processor = Idefics3ImageProcessorPil.from_pretrained(folder)
        return "smolvlm", proc, Idefics3ForConditionalGeneration.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()
    import make_runners10_families as f
    fam = f.family_of(folder)
    return fam, f.processor(folder, fam), f.model_class(fam).from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()


def main(names):
    for name in names:
        folder = os.path.join(FIX, name)
        exp = json.load(open(os.path.join(folder, "expected.json")))["cases"][0]
        fam, proc, model = load(name, folder)
        imgs = [Image.open(os.path.join(folder, os.path.basename(p))).convert("RGB") for p in exp["images"]]
        if fam == "paligemma":
            inputs = proc(text="<image>" * len(imgs) + exp["question"], images=[imgs], return_tensors="pt")
        elif fam == "smolvlm":
            inputs = proc(text=exp["prompt"], images=[imgs], return_tensors="pt")
        else:
            inputs = proc(text=exp["prompt"], images=imgs, return_tensors="pt")
        ids = inputs["input_ids"][0].tolist()
        assert ids == exp["ids"], name
        answer = exp["greedy"]
        n0 = len(ids)
        full = torch.tensor([ids + answer])
        inputs["input_ids"] = full
        inputs["attention_mask"] = torch.ones_like(full)
        if "token_type_ids" in inputs:
            inputs["token_type_ids"] = torch.cat([torch.zeros(1, n0, dtype=torch.long), torch.ones(1, len(answer), dtype=torch.long)], 1)
        if "mm_token_type_ids" in inputs:
            inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros(1, len(answer), dtype=inputs["mm_token_type_ids"].dtype)], 1)
        inputs.pop("labels", None)
        with torch.no_grad():
            out = model(**inputs, output_attentions=True, output_hidden_states=True)
        lm = model.lm_head
        lang = model.model.language_model if hasattr(model.model, "language_model") else model.model.text_model
        norm = lang.norm
        image_token = model.config.image_token_id if hasattr(model.config, "image_token_id") else model.config.image_token_index
        places = [i for i, t in enumerate(ids) if t == image_token]
        attn = np.concatenate([a[0, :, n0:, :].float().numpy().reshape(-1) for a in out.attentions])
        attn.astype("<f4").tofile(os.path.join(folder, "look.attn.f32"))
        hs = out.hidden_states
        rows = []
        keep = places[:KEEP]
        for k, h in enumerate(hs):
            x = h[0, keep]
            x = x if k == len(hs) - 1 else norm(x)
            logits = lm(x).float()
            if fam == "paligemma" and getattr(model.config.text_config, "final_logit_softcapping", None):
                c = model.config.text_config.final_logit_softcapping
                logits = torch.tanh(logits / c) * c
            rows.append(torch.log_softmax(logits, -1).detach().numpy())
        np.stack(rows).astype("<f4").tofile(os.path.join(folder, "look.lens.f32"))
        a0 = out.attentions[0]
        json.dump({"layers": len(out.attentions), "heads": int(a0.shape[1]), "answer": answer, "positions": int(a0.shape[-1]), "places": places,
                   "lens_places": len(keep), "states": len(hs), "vocab": int(rows[0].shape[-1])}, open(os.path.join(folder, "look.json"), "w"))
        print(name, "layers", len(out.attentions), "heads", a0.shape[1], "places", len(places))


if __name__ == "__main__":
    main(sys.argv[1:] or ["smolvlm", "llava", "llava_next", "qwen2_vl", "qwen2_5_vl", "paligemma"])
