"""Parity of ModelDive's vision-transformer runner (round four).

    .venv/bin/python research/test-models/parity_runners4.py [--real]

Default: every tiny fixture of make_runners4.py through `modeldive classify --pixels` (the
pixel tensors transformers / timm saw) against the hidden states, pooled outputs and logits in
expected.json, at the training resolution and an interpolated one.
--real: facebook/deit-tiny-patch16-224 and facebook/dinov2-small (native/.work/runners4/models)
on the pictures in native/.work/runners4/vit/images:
  * preprocessing: our pixel tensor (`classify MODEL IMAGE OUT.f32`) against the processor's
    Pillow backend and its default (torchvision) backend: max / mean difference in 8-bit levels
    and the share of values more than 1/255 apart. PNG pictures isolate the resampling; JPEGs
    add the decoder (ImageIO vs libjpeg);
  * the model on the reference pixels (pure model parity), and end to end on our own pixels:
    logits (relative), top-1 agreement, pooled output and last hidden state (relative, cosine),
    at the native resolution and an interpolated one.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, "..", "..", "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
FIX = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners4")
WORK = os.path.join(NATIVE, ".work", "runners4")
TOL = 1e-4


def classify(model, *args):
    out = subprocess.run([BIN, "classify", model, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:])
    return json.loads(out.stdout)


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-6))


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def with_pixels(model, px):
    """Run ours on a 3 × H × W float tensor."""
    px = np.ascontiguousarray(px, np.float32)
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as f:
        f.write(px.tobytes())
    try:
        return classify(model, "--pixels", f.name, str(px.shape[1]), str(px.shape[2]))
    finally:
        os.unlink(f.name)


def run(*args):
    out = subprocess.run([BIN, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:])
    return json.loads(out.stdout)


def contrast_fixture(name, e):
    """A CLIP / SigLIP fixture (or an image tower alone): embeddings, logits, token ids."""
    folder = os.path.join(FIX, name)
    two = bool(e["texts"])
    line, bad = [], 0
    files = []
    args = []
    for c in e["images"]:
        px = np.ascontiguousarray(np.asarray(c["pixels"], np.float32).reshape(3, c["height"], c["width"]))
        f = tempfile.NamedTemporaryFile(suffix=".f32", delete=False)
        f.write(px.tobytes())
        f.close()
        files.append(f.name)
        args += ["--pixels", f.name, str(c["height"]), str(c["width"])]
    try:
        if two:
            for t in e["texts"]:
                args += ["--ids", ",".join(map(str, t["ids"]))]
            got = run("clip", folder, *args)
            imgs, txts = got["images"], got["texts"]
        else:
            imgs = [run("classify", folder, "--pixels", fn, str(c["height"]), str(c["width"])) for fn, c in zip(files, e["images"])]
            txts = []
    finally:
        for fn in files:
            os.unlink(fn)
    worst = {}
    for g, c in zip(imgs, e["images"]):
        for k in ("embeds", "pooled", "hidden"):
            if c.get(k) is not None:
                worst[f"image {k}"] = max(worst.get(f"image {k}", 0), rel(g[k], c[k]))
    for g, c in zip(txts, e["texts"]):
        for k in ("embeds", "pooled"):
            worst[f"text {k}"] = max(worst.get(f"text {k}", 0), rel(g[k], c[k]))
    if two and e.get("logits_per_image"):
        worst["logits_per_image"] = rel(got["logits_per_image"], e["logits_per_image"])
    for k, v in worst.items():
        line.append(f"{k} {v:.1e}")
        bad += v > TOL
    if e.get("tokens"):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump([t["text"] for t in e["tokens"]], f)
        try:
            ours = run("clip-tokens", folder, f.name)["ids"]
        finally:
            os.unlink(f.name)
        same = sum(a == t["ids"] for a, t in zip(ours, e["tokens"]))
        line.append(f"token ids {same}/{len(e['tokens'])} identical")
        bad += same != len(e["tokens"])
    print(f"{name:14s} " + ", ".join(line))
    return bad


FIX12 = os.path.join(NATIVE, "crates", "engine", "tests", "fixtures", "runners12")
WORK12 = os.path.join(NATIVE, ".work", "runners12")


def fixtures():
    bad = 0
    folders = [os.path.join(FIX, n) for n in sorted(os.listdir(FIX))] + [os.path.join(FIX12, n) for n in sorted(os.listdir(FIX12))]
    for folder in folders:
        name = os.path.basename(folder)
        e = json.load(open(os.path.join(folder, "expected.json")))
        if "images" in e:
            bad += contrast_fixture(name, e)  # runners4 only
            continue
        parts = []
        for c in e["cases"]:
            px = np.asarray(c["pixels"], np.float32).reshape(3, c["height"], c["width"])
            got = with_pixels(folder, px)
            line = []
            for k in ("hidden", "pooled", "logits"):
                if c.get(k) is None:
                    continue
                d = rel(got[k], c[k])
                line.append(f"{k} {d:.1e}")
                bad += d > TOL
            parts.append(f"{c['height']}x{c['width']}: " + ", ".join(line))
        print(f"{name:14s} " + " | ".join(parts))
    print(f"fixtures: {'all within' if not bad else str(bad) + ' outside'} {TOL:g} relative")
    return bad == 0


def load_rgb(path):
    """The picture as the processors expect it: RGB, transparency over white."""
    from PIL import Image
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    return im


def levels(ours, ref, std):
    d = np.abs(ours - ref) * 255.0 * np.asarray(std, np.float32).reshape(3, 1, 1)
    return float(d.max()), float(d.mean()), float((d > 1.0 + 1e-3).mean()), float((d > 0.5).mean())


def real():
    import torch
    import transformers as T
    # deit-tiny-patch16-224 is stored in the ViT layout (model_type "vit").
    import copy
    models = {"deit-tiny": T.AutoModelForImageClassification, "dinov2-small": T.AutoModel,
              # Round twelve: hierarchical backbones (Swin, ConvNeXt, ConvNeXt-V2, ResNet).
              "swin-tiny": T.AutoModelForImageClassification, "convnext-tiny": T.AutoModelForImageClassification,
              "convnextv2-atto": T.AutoModelForImageClassification, "resnet-18": T.AutoModelForImageClassification}
    images = sorted(os.path.join(WORK, "vit", "images", f) for f in os.listdir(os.path.join(WORK, "vit", "images")))
    ok = True
    for name, cls in models.items():
        folder = os.path.join(WORK, "models", name)
        if not os.path.isdir(folder):
            folder = os.path.join(WORK12, "models", name)
        if not os.path.isdir(folder):
            print(f"{name}: not fetched, skipped")
            continue
        model = cls.from_pretrained(folder).eval()
        pristine = copy.deepcopy(model)
        proc = type(T.AutoImageProcessor.from_pretrained(folder)).__name__.removesuffix("Fast")
        pil = getattr(T, proc + "Pil").from_pretrained(folder)
        fast = getattr(T, proc).from_pretrained(folder)
        print(f"== {name}: {type(model).__name__}, processor {proc}Pil (and {proc})")
        std = pil.image_std
        agree = total = 0
        for img in images:
            rgb = load_rgb(img)
            ref = pil(rgb, return_tensors="pt")["pixel_values"]
            ref_fast = fast(rgb, return_tensors="pt")["pixel_values"]
            with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as f:
                dump = f.name
            ours_e2e = classify(folder, img, dump)
            ours_px = np.fromfile(dump, np.float32).reshape(ref.shape[1:])
            os.unlink(dump)
            mx, mean, share, any_ = levels(ours_px, ref[0].numpy(), std)
            fmx, fmean, fshare, fany = levels(ours_px, ref_fast[0].numpy(), std)
            print(f"  {os.path.basename(img):11s} {rgb.size[0]}x{rgb.size[1]} pixels vs Pillow backend: max {mx:.2f} mean {mean:.4f} levels, {any_ * 100:.2f}% differ, {share * 100:.2f}% > 1 level | vs torchvision backend: max {fmx:.2f} mean {fmean:.4f}, {fany * 100:.2f}% differ, {fshare * 100:.2f}% > 1 level")
            for label, px in (("native", ref), ("interp", torch.nn.functional.interpolate(ref, size=(ref.shape[2] + 56, ref.shape[3] + 28), mode="bilinear", align_corners=False))):
                with torch.no_grad():
                    kw = {} if name.startswith(("dinov2", "convnext", "resnet")) else {"interpolate_pos_encoding": True}
                    # A fresh copy each time: transformers' Swin keeps a clamped window/shift
                    # after a run whose last-stage grid was no larger than the window.
                    out = copy.deepcopy(pristine)(pixel_values=px, **kw)
                ours = with_pixels(folder, px[0].numpy())
                if hasattr(out, "logits"):
                    ref_logits = out.logits[0].numpy()
                    d = rel(ours["logits"], ref_logits)
                    t_ref, t_ours = int(ref_logits.argmax()), int(np.argmax(ours["logits"]))
                    e2e = ""
                    if label == "native":
                        total += 1
                        t_e2e = int(np.argmax(ours_e2e["logits"]))
                        agree += t_e2e == t_ref
                        e2e = f"; end to end top-1 {ours_e2e['top'][0]['label']!r} ({'same' if t_e2e == t_ref else 'DIFFERENT'}), logits rel {rel(ours_e2e['logits'], ref_logits):.1e}"
                    print(f"    {label} {tuple(px.shape[2:])}: logits rel {d:.1e}, top-1 {model.config.id2label[t_ref]!r} {'same' if t_ref == t_ours else 'DIFFERENT'}{e2e}")
                    ok &= d < TOL and t_ref == t_ours
                else:
                    dp = rel(ours["pooled"], out.pooler_output[0].numpy())
                    dh = rel(ours["hidden"], out.last_hidden_state[0].numpy())
                    e2e = f"; end to end pooled cosine {cos(ours_e2e['pooled'], out.pooler_output[0].numpy()):.6f}" if label == "native" else ""
                    print(f"    {label} {tuple(px.shape[2:])}: pooled rel {dp:.1e}, hidden rel {dh:.1e}{e2e}")
                    ok &= dp < TOL and dh < TOL
        if total:
            print(f"  top-1 agreement end to end: {agree}/{total}")
    return ok


def real_tokenizers():
    """Token ids of an awkward multilingual set against the reference tokenizers."""
    import shutil
    import transformers as T
    texts = open(os.path.join(WORK, "clip", "texts.txt"), encoding="utf-8").read().split("\n")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(texts, f)
    ok = True
    for name, siglip in (("tinyclip-8m", False), ("siglip-tok", True), ("siglip2-tok", True)):
        folder = os.path.join(WORK, "models", name)
        if not os.path.isdir(folder):
            print(f"{name}: not fetched, skipped")
            continue
        tok = T.AutoTokenizer.from_pretrained(folder)
        kw = dict(padding="max_length", max_length=64, truncation=True) if siglip else dict(truncation=True, max_length=77)
        ref = tok(texts, **kw)["input_ids"]
        ours = run("clip-tokens", folder, f.name)["ids"]
        same = sum(a == b for a, b in zip(ours, ref))
        print(f"tokens {name:12s} ({type(tok).__name__}): {same}/{len(texts)} identical")
        ok &= same == len(texts)
    # open_clip's own SimpleTokenizer (ftfy + its gzipped vocabulary) against ours on the same file.
    try:
        import open_clip
        from open_clip.tokenizer import SimpleTokenizer, default_bpe
        d = tempfile.mkdtemp()
        shutil.copy(default_bpe(), os.path.join(d, "bpe_simple_vocab_16e6.txt.gz"))
        ref = SimpleTokenizer()(texts).tolist()
        ours = run("clip-tokens", d, f.name)["ids"]
        ours = [o + [0] * (77 - len(o)) for o in ours]
        same = sum(a == b for a, b in zip(ours, ref))
        print(f"tokens open_clip SimpleTokenizer {open_clip.__version__} (bpe_simple_vocab_16e6.txt.gz): {same}/{len(texts)} identical")
        ok &= same == len(texts)
        shutil.rmtree(d)
    except ImportError:
        print("open_clip not installed: its tokenizer skipped")
    os.unlink(f.name)
    return ok


def real_clip():
    """TinyCLIP (wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M) against transformers."""
    import torch
    import transformers as T
    folder = os.path.join(WORK, "models", "tinyclip-8m")
    if not os.path.isdir(folder):
        print("tinyclip-8m: not fetched, skipped")
        return True
    model = T.CLIPModel.from_pretrained(folder).eval()
    tok = T.AutoTokenizer.from_pretrained(folder)
    pil = T.CLIPImageProcessorPil.from_pretrained(folder)
    images = sorted(os.path.join(WORK, "vit", "images", f) for f in os.listdir(os.path.join(WORK, "vit", "images")))
    texts = ["a photo of a flower", "a photo of a building", "a photo of a cat", "a diagram", "chinese temple at sunset"]
    ok = True
    ref_px = [pil(load_rgb(i), return_tensors="pt")["pixel_values"] for i in images]
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, pixel_values=torch.cat(ref_px))
    files = []
    args = []
    for px in ref_px:
        f = tempfile.NamedTemporaryFile(suffix=".f32", delete=False)
        f.write(np.ascontiguousarray(px[0].numpy(), np.float32).tobytes())
        f.close()
        files.append(f.name)
        args += ["--pixels", f.name, str(px.shape[2]), str(px.shape[3])]
    for t in texts:
        args += ["--text", t]
    got = run("clip", folder, *args)
    e2e_args = sum((["--image", i] for i in images), []) + sum((["--text", t] for t in texts), [])
    e2e = run("clip", folder, *e2e_args)
    for fn in files:
        os.unlink(fn)
    # transformers 5 returns the embeddings already normalised.
    unit = lambda v: np.asarray(v) / np.linalg.norm(v)
    di = max(rel(unit(g["embeds"]), unit(r)) for g, r in zip(got["images"], out.image_embeds.numpy()))
    dt = max(rel(unit(g["embeds"]), unit(r)) for g, r in zip(got["texts"], out.text_embeds.numpy()))
    dl = rel(got["logits_per_image"], out.logits_per_image.numpy())
    ids_same = all(g["ids"] == [i for i, m in zip(r, a) if m] for g, r, a in zip(got["texts"], enc.input_ids.tolist(), enc.attention_mask.tolist()))
    print(f"== tinyclip-8m (CLIPModel, {model.config.vision_config.num_hidden_layers}+{model.config.text_config.num_hidden_layers} layers) on the processor's pixels: image embeds rel {di:.1e}, text embeds rel {dt:.1e}, logits_per_image rel {dl:.1e}, token ids {'identical' if ids_same else 'DIFFERENT'}")
    ok &= di < TOL and dt < TOL and dl < TOL and ids_same
    ref = out.logits_per_image.numpy().reshape(len(images), len(texts))
    ours = np.asarray(e2e["logits_per_image"]).reshape(len(images), len(texts))
    agree = int((ref.argmax(1) == ours.argmax(1)).sum())
    print(f"  end to end on our own pixels: logits rel {rel(ours, ref):.1e}, best text per picture {agree}/{len(images)} the same")
    for i, img in enumerate(images):
        print(f"    {os.path.basename(img):11s} best {texts[int(ours[i].argmax())]!r} (reference {texts[int(ref[i].argmax())]!r})")
    return ok


if __name__ == "__main__":
    good = fixtures()
    if "--real" in sys.argv:
        good &= real()
        good &= real_tokenizers()
        good &= real_clip()
    sys.exit(0 if good else 1)
