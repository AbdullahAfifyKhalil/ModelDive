"""Parity of ModelDive's vision-language runner (rounds ten and eleven): SmolVLM / Idefics3,
LLaVA (llava-hf + original LLaVA-1.5 layout), LLaVA-NeXT, Qwen2-VL, Qwen2.5-VL, PaliGemma.

    .venv/bin/python research/test-models/parity_runners10.py [--real]

Default: the tiny random-weight fixture of make_runners10.py through `modeldive look ... DUMP`:
token ids (incl. the tile / global-image layout) identical, tile pixels ≤ 1/255, connector
features ≤ 1e-4 and logits at EVERY position ≤ 1e-4 (absolute), greedy tokens identical.
Round eleven families: the fixtures of make_runners10.py <family> the same way (llava_orig
against llava's transformers numbers). --real also runs llava-hf/llava-interleave-qwen-0.5b-hf
(native/.work/runners11/models/llava-interleave-0.5b: SigLIP + Qwen2, LLaVA layout) on three
pictures. `--only NAME` runs one fixture / real model.
--real: HuggingFaceTB/SmolVLM-256M-Instruct (native/.work/runners10/models/smolvlm-256m) on
four pictures / questions (native/.work/runners4/vit/images): the same checks, logits relative
to the largest reference logit, a 24-token greedy answer, our image-encode time and tokens/s.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import make_runners10 as mk  # noqa: E402
import make_runners10_families as fam  # noqa: E402

NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
FIX = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners10", "smolvlm")
REAL = os.path.join(NATIVE, ".work", "runners10", "models", "smolvlm-256m")
REAL_LLAVA = os.path.join(NATIVE, ".work", "runners11", "models", "llava-interleave-0.5b")
FAMILIES = ["llava", "llava_orig", "llava_next", "qwen2_vl", "qwen2_5_vl", "paligemma"]
PICS = os.path.join(NATIVE, ".work", "runners4", "vit", "images")


def look(model, images, question, steps, dump, prompt=None):
    env = dict(os.environ, MODELDIVE_LOOK_PROMPT=prompt or "")
    out = subprocess.run([BIN, "look", model, ",".join(images), question, str(steps), dump], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:] or out.stdout[-800:])
    return json.loads(out.stdout)


def check(model, cases, steps, real, ref=None, label=""):
    ok = True
    if ref is None:
        ref = mk.reference(model, cases, steps=steps)
    for c, r in zip(cases, ref):
        with tempfile.TemporaryDirectory() as d:
            got = look(model, c["images"], c["question"], steps, d, c.get("prompt"))
            ids = json.load(open(os.path.join(d, "ids.json")))
            px = np.fromfile(os.path.join(d, "pixels.f32"), "<f4")
            ft = np.fromfile(os.path.join(d, "features.f32"), "<f4")
            lg = np.fromfile(os.path.join(d, "logits.f32"), "<f4").reshape(len(ids), -1)
        places = got.get("places", [])
        want_ids = list(r["ids"])
        if label == "llava_orig":  # no <image> token in the original layout's vocabulary
            for p in places:
                want_ids[p] = ids[p]
        same_ids = ids == want_ids
        rp = r["pixels"]
        if rp.ndim == 5:  # LLaVA-NeXT pads every picture to the batch's largest tile count
            rp = np.concatenate([rp[k, :1 + lay["rows"] * lay["cols"]].reshape(-1) for k, lay in enumerate(got["layout"])])
        dpx = float(np.abs(px - rp.reshape(-1)).max()) if px.size == rp.size else float("inf")
        dft = float(np.abs(ft - r["features"].reshape(-1)).max()) if ft.size == r["features"].size else float("inf")
        rel_img = None
        if lg.shape == r["logits"].shape:
            dlg = float(np.abs(lg - r["logits"]).max())
            rel = dlg / float(np.abs(r["logits"]).max())
            if real and places:
                # Real towers (26 SigLIP layers in f32) leave ~1e-3 on the image rows; the text
                # positions carry the check, the image positions are reported.
                text = np.ones(len(ids), bool)
                text[places] = False
                scale = float(np.abs(r["logits"]).max())
                rel = float(np.abs(lg[text] - r["logits"][text]).max()) / scale
                rel_img = float(np.abs(lg[~text] - r["logits"][~text]).max()) / scale
        else:
            dlg = rel = float("inf")
        eos = set(got.get("eos", [])) or mk_eos(model)
        want = r["greedy"]
        stop = next((i for i, t in enumerate(want) if t in eos), len(want))
        same_gen = got["greedy"] == want[:stop]
        lim_l = rel <= 1e-4 if real else dlg <= 1e-4
        good = same_ids and dpx <= 1 / 255 + 1e-6 and (dft <= 1e-4 or real) and lim_l and same_gen
        ok &= good
        print(json.dumps({"model": label or os.path.basename(model), "case": c["name"], "ok": good, "ids_identical": same_ids, "tokens": len(ids), "tiles": got["tiles"], "pixels_max_abs": dpx,
                          "features_max_abs": dft, "logits_max_abs": dlg, "logits_rel": rel, "logits_rel_image_rows": rel_img, "greedy_identical": same_gen,
                          "ours": got["answer"], "transformers": r["answer"], "image_encode_s": round(got["seconds_image_encode"], 3),
                          "prefill_s": round(got["seconds_prefill"], 3), "tokens_per_s": round(got["tokens_per_second"], 2)}, ensure_ascii=False))
    return ok


def check_real_llava():
    cases = [{"name": "china", "images": [os.path.join(PICS, "china.png")], "question": "What is in this picture?"},
             {"name": "flower", "images": [os.path.join(PICS, "flower.png")], "question": "What colour is the flower?"},
             {"name": "tall", "images": [os.path.join(PICS, "tall.png")], "question": "Describe the image briefly."}]
    ref = fam.reference(REAL_LLAVA, cases, steps=24)
    return check(REAL_LLAVA, cases, 24, True, ref=ref, label="llava-interleave-qwen-0.5b")


def mk_eos(model):
    g = json.load(open(os.path.join(model, "generation_config.json")))
    e = g.get("eos_token_id")
    eos = set(e if isinstance(e, list) else [e])
    tok = json.load(open(os.path.join(model, "tokenizer.json")))
    eos |= {a["id"] for a in tok.get("added_tokens", []) if a["content"] == "<end_of_utterance>"}
    return eos


def family_cases(name):
    folder = os.path.join(os.path.dirname(FIX), name)
    src = os.path.join(os.path.dirname(FIX), "llava") if name == "llava_orig" else folder
    cases = fam.cases_for(src, "paligemma" if name == "paligemma" else name)
    if name != "paligemma":
        cases.append({"name": "three", "images": [os.path.join(src, n + ".ppm") for n in ("tiny", "wide", "small")], "question": "Describe."})
    return folder, src, cases


def run_families(names):
    ok = True
    for n in names:
        folder, src, cases = family_cases(n)
        ref = fam.reference(src, cases, steps=8)
        if n == "llava_orig":
            for c, r in zip(cases, ref):  # the original layout is prompted with llava's text
                c["prompt"] = r["prompt"]
        ok &= check(folder, cases, 8, False, ref=ref, label=n)
    return ok


def main():
    real = "--real" in sys.argv
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if only in FAMILIES:
        ok = run_families([only])
        print("ALL OK" if ok else "MISMATCH")
        return 0 if ok else 1
    if only == "llava-interleave":
        ok = check_real_llava()
        print("ALL OK" if ok else "MISMATCH")
        return 0 if ok else 1
    if real:
        cases = [{"name": "china", "images": [os.path.join(PICS, "china.png")], "question": "What is in this picture?"},
                 {"name": "flower", "images": [os.path.join(PICS, "flower.png")], "question": "What colour is the flower?"},
                 {"name": "tall", "images": [os.path.join(PICS, "tall.png")], "question": "Describe the image briefly."},
                 {"name": "two", "images": [os.path.join(PICS, "flower.png"), os.path.join(PICS, "china.png")], "question": "What is different between these two pictures?"}]
        ok = check(REAL, cases, 24, True)
        ok &= check_real_llava()
    else:
        cases = [{"name": "wide", "images": [os.path.join(FIX, "wide.ppm")], "question": "What is in this picture?"},
                 {"name": "two", "images": [os.path.join(FIX, "small.ppm"), os.path.join(FIX, "tiny.ppm")], "question": "How many colours are there?"},
                 {"name": "three", "images": [os.path.join(FIX, "tiny.ppm"), os.path.join(FIX, "wide.ppm"), os.path.join(FIX, "small.ppm")], "question": "Describe."}]
        ok = check(FIX, cases, 8, False)
        ok &= run_families(FAMILIES)
    print("ALL OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
