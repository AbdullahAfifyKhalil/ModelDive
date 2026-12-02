"""Latent diffusion parity (runners round six): ModelDive's `sd` command against diffusers.

    .venv/bin/python research/test-models/parity_runners6.py          # tiny random pipelines
    .venv/bin/python research/test-models/parity_runners6.py --real   # + the real model in native/.work/runners6/models
    .venv/bin/python research/test-models/parity_runners6.py --real --quick
        # routine check (~4 min instead of ~15): text to image with two samplers (euler,
        # dpmpp_2m_karras), one image to image and one inpaint (euler); no single-file load.
        # Use the full --real run only for diffusion work.

Tiny: whole pipelines built by `make_runners6.py pipes` (SD 1.x / 2.x v-prediction / XL style,
TinyCLIP tokenizer) — the same seed must give the same picture (max and mean difference in
8-bit levels) for every scheduler, guidance rescale, clip_skip and image to image. Also runs
`cargo test --test sd_runners6` (UNet / VAE / schedulers / RNG fixtures).
Real: one 512×512 picture per configured case, compared with diffusers for the same seed.
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NATIVE = os.path.join(ROOT, "native")
BIN = os.path.join(NATIVE, "target", "release", "modeldive")
WORK = os.path.join(NATIVE, ".work", "runners6")
QUICK = "--quick" in sys.argv


def load_png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(np.int32)


def ours(model, out, opts):
    t = time.time()
    r = subprocess.run([BIN, "sd", model, out, json.dumps(opts)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"sd failed: {r.stderr or r.stdout}")
    info = json.loads(r.stdout)
    info["wall"] = time.time() - t
    return info


def latent_rel(c, dump):
    """Our last-step latent against diffusers' (callback_on_step_end), same seed and sampler."""
    import torch
    from diffusers import DDIMScheduler, DiffusionPipeline, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, LCMScheduler, PNDMScheduler
    from PIL import Image
    pipe = DiffusionPipeline.from_pretrained(c["model"], safety_checker=None, requires_safety_checker=False) if "sdxl" not in c["tag"] else DiffusionPipeline.from_pretrained(c["model"])
    if c.get("init"):
        from diffusers import StableDiffusionImg2ImgPipeline
        pipe = StableDiffusionImg2ImgPipeline(**pipe.components)
    pipe.set_progress_bar_config(disable=True)
    cls = {"pndm": PNDMScheduler, "ddim": DDIMScheduler, "euler": EulerDiscreteScheduler, "euler_a": EulerAncestralDiscreteScheduler, "dpmpp_2m_karras": DPMSolverMultistepScheduler, "lcm": LCMScheduler}[c["scheduler"]]
    pipe.scheduler = cls.from_config(pipe.scheduler.config, **({"use_karras_sigmas": True} if "karras" in c["scheduler"] else {}))
    last = {}
    def cb(p, i, t, kw):
        last["x"] = kw["latents"].clone()
        return kw
    kw = dict(prompt=c["prompt"], negative_prompt=c["negative"], num_inference_steps=c["steps"], guidance_scale=c["guidance"], generator=torch.Generator().manual_seed(c["seed"]), output_type="latent", callback_on_step_end=cb)
    if c.get("rescale"):
        kw["guidance_rescale"] = c["rescale"]
    if c.get("init"):
        kw.update(image=Image.open(c["init"]).convert("RGB"), strength=c["strength"])
    else:
        kw.update(height=c["size"], width=c["size"])
    with torch.no_grad():
        pipe(**kw)
    ref = last["x"].numpy().reshape(-1)
    files = sorted(f for f in os.listdir(dump) if f.endswith(".f32"))
    got = np.fromfile(os.path.join(dump, files[-1]), dtype=np.float32)
    for f in files:
        os.remove(os.path.join(dump, f))
    return float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6))


def extra_cases():
    """LoRA / inpainting / single-file cases built by `make_runners6.py lora|...` under .work/runners7:
    our final latent against diffusers' stored one."""
    base = os.path.join(NATIVE, ".work", "runners7")
    worst, n = 0.0, 0
    for sub in ["lora", "inpaint", "clipskip", "single", "img2img"]:
        path = os.path.join(base, sub, "cases.json")
        if not os.path.exists(path):
            continue
        for c in json.load(open(path)):
            opts = {"prompt": c.get("prompt", "a red fox in the snow"), "negative": c.get("negative", "blurry"), "steps": c.get("steps", 6), "guidance": c.get("guidance", 7.5),
                    "seed": c.get("seed", 1234), "width": c.get("size", 64), "height": c.get("size", 64), "scheduler": c.get("scheduler", "ddim")}
            for k in ["lora", "init", "mask", "strength", "clip_skip"]:
                if c.get(k) is not None:
                    opts[k] = c[k]
            if c.get("scale") is not None:
                opts["lora_scale"] = c["scale"]
            dump = os.path.join(base, sub, "dump")
            os.makedirs(dump, exist_ok=True)
            for f in os.listdir(dump):  # a stale step file from another run would be read as the last step
                os.remove(os.path.join(dump, f))
            os.environ["MODELDIVE_SD_DUMP"] = dump
            info = ours(c["model"], os.path.join(base, sub, c["tag"] + ".ours.png"), opts)
            files = sorted(f for f in os.listdir(dump) if f.endswith(".f32"))
            got = np.fromfile(os.path.join(dump, files[-1]), dtype=np.float32)
            for f in files:
                os.remove(os.path.join(dump, f))
            ref = np.load(c["ref"]).reshape(-1)
            rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6))
            extra = f"  lora modules {info.get('lora_modules')}, unmatched {len(info.get('lora_unmatched', []))}" if c.get("lora") else ""
            print(f"{sub}/{c['tag']:24s} final latent rel {rel:.1e}{extra}")
            worst, n = max(worst, rel), n + 1
    if n:
        print("runners7 cases:", "OK" if worst < 1e-4 else "FAIL", f"({n} cases, worst {worst:.1e})")
    return n == 0 or worst < 1e-4


def tiny():
    path = os.path.join(WORK, "tiny", "cases.json")
    if not os.path.exists(path):
        raise SystemExit("run make_runners6.py pipes first")
    worst, worst_lat = 0, 0.0
    for c in json.load(open(path)):
        opts = {"prompt": c["prompt"], "negative": c["negative"], "steps": c["steps"], "guidance": c["guidance"], "rescale": c["rescale"], "seed": c["seed"],
                "width": c["size"], "height": c["size"], "scheduler": c["scheduler"]}
        if c.get("clip_skip"):
            opts["clip_skip"] = c["clip_skip"]
        if c.get("init"):
            opts.update(init=c["init"], strength=c["strength"])
        out = os.path.join(WORK, "tiny", c["tag"] + ".ours.png")
        dump = os.path.join(WORK, "tiny", "dump_" + c["tag"])
        os.makedirs(dump, exist_ok=True)
        os.environ["MODELDIVE_SD_DUMP"] = dump
        ours(c["model"], out, opts)
        lat_rel = latent_rel(c, dump)
        a, b = load_png(out), load_png(c["png"])
        d = np.abs(a - b)
        worst = max(worst, int(d.max()))
        print(f"{c['tag']:28s} max {int(d.max()):3d}  mean {d.mean():.3f} (8-bit levels)   final latent rel {lat_rel:.1e}")
        worst_lat = max(worst_lat, lat_rel)
    ok = worst_lat < 1e-4
    print("tiny pipelines:", "OK" if ok else "FAIL", f"(worst final-latent rel {worst_lat:.1e}; worst pixel {worst} levels - random weights give latents far from the VAE's range, where decode rounding is amplified)")
    r = subprocess.run(["cargo", "test", "--release", "-p", "modeldive-engine", "--test", "sd_runners6", "--", "--test-threads=1"], cwd=NATIVE, capture_output=True, text=True,
                       env=dict(os.environ, PATH=os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin") + ":" + os.environ["PATH"]))
    passed = "test result: ok" in r.stdout
    print("fixture tests (UNet / VAE / schedulers / RNG):", "OK" if passed else "FAIL")
    return ok and passed and extra_cases()


def real():
    import torch
    from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler
    from PIL import Image
    models = os.path.join(WORK, "models")
    found = [os.path.join(models, d) for d in sorted(os.listdir(models)) if os.path.exists(os.path.join(models, d, "model_index.json"))] if os.path.isdir(models) else []
    if not found:
        print("no real model in", models, "- skipped")
        return True
    model = found[0]
    torch.set_num_threads(8)
    pipe = DiffusionPipeline.from_pretrained(model, torch_dtype=torch.float32, variant="fp16", safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    # The model's own scheduler config: every case derives its sampler from this (deriving from
    # pipe.scheduler after the Karras case would leak use_karras_sigmas into later samplers).
    base_cfg = dict(pipe.scheduler.config)
    turbo = "turbo" in model
    prompt, negative = "a lighthouse on a cliff at sunset, oil painting", "blurry, low quality"
    cases = [("euler", EulerDiscreteScheduler, 4 if turbo else 20, 0.0 if turbo else 7.5)]
    if not turbo:
        cases.append(("dpmpp_2m_karras", DPMSolverMultistepScheduler, 20, 7.5))
    else:
        cases.append(("euler_a", EulerAncestralDiscreteScheduler, 2, 0.0))
    size = int(os.environ.get("RUNNERS6_SIZE", "512"))
    ok = True
    for name, cls, steps, g in cases:
        extra = {"use_karras_sigmas": True} if "karras" in name else {}
        pipe.scheduler = cls.from_config(base_cfg, **extra)
        t = time.time()
        with torch.no_grad():
            img = pipe(prompt=prompt, negative_prompt=negative if g > 1 else None, num_inference_steps=steps, guidance_scale=g, height=size, width=size,
                       generator=torch.Generator().manual_seed(42), output_type="np").images[0]
        ref_s = time.time() - t
        ref = os.path.join(WORK, f"real_{name}.diffusers.png")
        Image.fromarray((img * 255).round().astype(np.uint8)).save(ref)
        out = os.path.join(WORK, f"real_{name}.ours.png")
        opts = {"prompt": prompt, "negative": negative if g > 1 else "", "steps": steps, "guidance": g, "seed": 42, "width": size, "height": size, "scheduler": name}
        info = ours(model, out, opts)
        a, b = load_png(out), load_png(ref)
        d = np.abs(a - b)
        print(f"real {os.path.basename(model)} {name} {steps} steps {size}px: max {int(d.max())} mean {d.mean():.3f} levels; ours {info['seconds_per_step']:.2f} s/step, decode {info['decode_seconds']:.1f} s,"
              f" peak {info['peak_footprint_bytes'] / 2**30:.2f} GB (estimate work {info['estimate_work_bytes'] / 2**30:.2f} GB); diffusers {ref_s:.1f} s total")
        ok = ok and d.mean() < 2.0
    if os.environ.get("RUNNERS6_EXTRA", "1") != "0" and not turbo:
        ok = real_extra(pipe, base_cfg, model, prompt, negative, size) and ok
    return ok


def real_extra(pipe, base_cfg, model, prompt, negative, size):
    """Image to image and inpainting (standard UNet, latent blend) for every sampler, and a
    single-file load, on the real model. RUNNERS6_SAMPLERS=euler,ddim,... narrows the samplers."""
    import torch
    from diffusers import (DDIMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, LCMScheduler, PNDMScheduler,
                           StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline)
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_runners6
    r7 = os.path.join(NATIVE, ".work", "runners7", "real")
    os.makedirs(r7, exist_ok=True)
    init = os.path.join(WORK, "real_euler.diffusers.png")
    m = np.zeros((size, size), np.uint8)
    m[size // 4: size * 3 // 4, size // 3: size * 5 // 6] = 255
    mask = os.path.join(r7, "mask.png")
    Image.fromarray(m).save(mask)
    ok = True
    samplers = {"euler": (EulerDiscreteScheduler, {}), "euler_a": (EulerAncestralDiscreteScheduler, {}), "ddim": (DDIMScheduler, {}), "pndm": (PNDMScheduler, {}),
                "dpmpp_2m": (DPMSolverMultistepScheduler, {}), "dpmpp_2m_karras": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True}), "lcm": (LCMScheduler, {})}
    wanted = os.environ.get("RUNNERS6_SAMPLERS", "euler" if QUICK else ",".join(samplers)).split(",")
    night = "a lighthouse on a cliff at night, stars, oil painting"
    for sname in wanted:
        scls, skw = samplers[sname]
        for tag, cls, extra, mine in [("img2img", StableDiffusionImg2ImgPipeline, {"strength": 0.6}, {"init": init, "strength": 0.6}),
                                      ("inpaint", StableDiffusionInpaintPipeline, {"strength": 1.0, "mask_image": Image.open(mask)}, {"init": init, "mask": mask, "strength": 1.0})]:
            p = cls(**pipe.components)
            p.scheduler = scls.from_config(base_cfg, **skw)
            p.set_progress_bar_config(disable=True)
            t = time.time()
            with torch.no_grad():
                img = p(prompt=night, negative_prompt=negative, image=Image.open(init).convert("RGB"), num_inference_steps=20, guidance_scale=7.5,
                        generator=torch.Generator().manual_seed(7), output_type="np", **({} if tag == "img2img" else {"height": size, "width": size}), **extra).images[0]
            ref_s = time.time() - t
            ref = os.path.join(r7, f"{tag}_{sname}.diffusers.png")
            Image.fromarray((img * 255).round().astype(np.uint8)).save(ref)
            out = os.path.join(r7, f"{tag}_{sname}.ours.png")
            info = ours(model, out, dict(prompt=night, negative=negative, steps=20, guidance=7.5, seed=7, width=size, height=size, scheduler=sname, **mine))
            d = np.abs(load_png(out) - load_png(ref))
            print(f"real {tag} {sname} 20 steps {size}px: max {int(d.max())} mean {d.mean():.3f} levels; ours {info['seconds_per_step']:.2f} s/step; diffusers {ref_s:.1f} s total")
            # Checked against diffusers itself (native/.work/runners9/selfcheck.py, 2026-11-13): the
            # same LCM call at 8 and at 3 torch threads differs by up to 5 levels in two
            # high-contrast pixels (and ours matches the 3-thread run within 1); Euler a differs
            # by at most 1. So LCM may differ by diffusers' own spread (5), the rest by 2.
            ok = ok and (d.max() <= 2 or (sname == "lcm" and d.max() <= 5)) and d.mean() < 0.02
            for f in (ref, out):
                os.remove(f)
    if QUICK:
        return ok
    ckpt = os.path.join(r7, "sd15_single.safetensors")
    if not os.path.exists(ckpt):
        make_runners6.to_ldm(model, ckpt, half=True)
    out = os.path.join(r7, "single.ours.png")
    info = ours(ckpt, out, {"prompt": prompt, "negative": negative, "steps": 20, "guidance": 7.5, "seed": 42, "width": size, "height": size, "scheduler": "euler"})
    a, b, c = load_png(out), load_png(os.path.join(WORK, "real_euler.ours.png")), load_png(init)
    print(f"real single file ({os.path.getsize(ckpt) / 2**30:.2f} GB, layout {info.get('layout')}): vs our folder run max {int(np.abs(a - b).max())}, vs diffusers max {int(np.abs(a - c).max())} mean {np.abs(a - c).mean():.3f} levels")
    return ok and int(np.abs(a - b).max()) == 0


if __name__ == "__main__":
    ok = tiny()
    if "--real" in sys.argv:
        ok = real() and ok
    sys.exit(0 if ok else 1)
