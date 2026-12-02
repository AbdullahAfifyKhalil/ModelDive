"""Latent diffusion fixtures for ModelDive's native Stable Diffusion runner (runners round six).

Run with the repo-root .venv (torch + diffusers + transformers):

    .venv/bin/python research/test-models/make_runners6.py fixtures   # -> native/crates/engine/tests/fixtures/runners6
    .venv/bin/python research/test-models/make_runners6.py pipes      # -> native/.work/runners6/tiny/{sd1,sd2,sdxl}

`fixtures` writes tiny random UNets (SD 1.x, SD 2.x, SDXL style) and a tiny VAE with fixed
inputs and diffusers' outputs, every scheduler's trajectory under a fake model, and torch's
CPU normal generator for a few seeds: small enough for `cargo test`.

`pipes` writes whole tiny pipelines (text encoders on the TinyCLIP tokenizer) and diffusers'
images for fixed seeds, used by parity_runners6.py.
"""

import json
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIX = os.path.join(ROOT, "native", "crates", "engine", "tests", "fixtures", "runners6")
WORK = os.path.join(ROOT, "native", ".work", "runners6", "tiny")
TOK = os.path.join(ROOT, "native", ".work", "runners4", "models", "tinyclip-8m")

torch.set_num_threads(4)


def flat(t):
    return [float(v) for v in t.detach().double().reshape(-1).tolist()]


def unet_cfg(kind):
    base = dict(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, norm_num_groups=4, block_out_channels=(8, 16),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=12,
                attention_head_dim=2)
    if kind == "sd1":
        return base
    if kind == "sd2":
        base.update(attention_head_dim=(2, 4, 4), use_linear_projection=True, block_out_channels=(8, 16, 16), layers_per_block=2,
                    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"))
        return base
    # SDXL: text_time added embeddings, transformer depth per block, no attention in the first block.
    base.update(block_out_channels=(8, 16, 16), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
                up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"), attention_head_dim=(2, 2, 4), transformer_layers_per_block=(1, 1, 2),
                use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=4, projection_class_embeddings_input_dim=4 * 6 + 10,
                cross_attention_dim=20)
    return base


def vae_cfg():
    return dict(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 8, 16, 16), layers_per_block=1, norm_num_groups=4,
                down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4, sample_size=64, scaling_factor=0.18215)


def save_model(model, d):
    from safetensors.torch import save_file
    os.makedirs(d, exist_ok=True)
    model.save_config(d)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, "diffusion_pytorch_model.safetensors"))


def fake_eps(x, t):
    """The model the scheduler fixtures run: elementwise, so the Rust test can repeat it."""
    return 0.3 * x * np.cos(float(t) / 100.0) + 0.05


def schedulers():
    from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, LCMScheduler, PNDMScheduler
    sd = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1)
    cases = []
    for name, cls, extra in [
        ("ddim", DDIMScheduler, dict(clip_sample=False, set_alpha_to_one=False)),
        ("ddim_v_trailing_zsnr", DDIMScheduler, dict(clip_sample=False, set_alpha_to_one=False, prediction_type="v_prediction", timestep_spacing="trailing", rescale_betas_zero_snr=True)),
        ("pndm", PNDMScheduler, dict(skip_prk_steps=True, set_alpha_to_one=False)),
        ("pndm_v", PNDMScheduler, dict(skip_prk_steps=True, set_alpha_to_one=False, prediction_type="v_prediction")),
        ("euler", EulerDiscreteScheduler, dict()),
        ("euler_v_karras", EulerDiscreteScheduler, dict(prediction_type="v_prediction", use_karras_sigmas=True)),
        ("euler_trailing", EulerDiscreteScheduler, dict(timestep_spacing="trailing")),
        ("euler_a", EulerAncestralDiscreteScheduler, dict()),
        ("euler_leading", EulerDiscreteScheduler, dict(timestep_spacing="leading")),
        ("euler_a_leading", EulerAncestralDiscreteScheduler, dict(timestep_spacing="leading")),
        ("ddim_clip", DDIMScheduler, dict(set_alpha_to_one=False)),
        ("dpmpp_2m", DPMSolverMultistepScheduler, dict()),
        ("dpmpp_2m_karras", DPMSolverMultistepScheduler, dict(use_karras_sigmas=True)),
        ("dpmpp_2m_v_leading", DPMSolverMultistepScheduler, dict(prediction_type="v_prediction", timestep_spacing="leading")),
        ("lcm", LCMScheduler, dict(set_alpha_to_one=True, timestep_spacing="leading")),
        ("ddim_sample", DDIMScheduler, dict(clip_sample=False, set_alpha_to_one=False, prediction_type="sample")),
    ]:
        cfg = dict(sd, **extra)
        s = cls(**cfg)
        steps = 4 if name == "lcm" else 6
        s.set_timesteps(steps)
        g = torch.Generator().manual_seed(7)
        x0 = torch.randn((1, 4, 2, 2), generator=torch.Generator().manual_seed(3))
        x = x0 * s.init_noise_sigma
        traj = []
        for t in s.timesteps:
            xin = s.scale_model_input(x, t)
            eps = torch.from_numpy(fake_eps(xin.numpy().astype(np.float64), t)).float()
            kw = {"generator": g} if name.startswith("euler_a") or name == "lcm" else {}
            out = s.step(eps, t, x, **kw)
            x = out.prev_sample
            traj.append(flat(x if name != "lcm" else out.denoised))
        cases.append({"name": name, "config": {"_class_name": cls.__name__, **{k: (str(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in dict(s.config).items()}}, "steps": steps, "noise": flat(x0), "timesteps": [float(t) for t in s.timesteps], "init_noise_sigma": float(s.init_noise_sigma), "trajectory": traj})
    return cases


def fixtures():
    from diffusers import AutoencoderKL, UNet2DConditionModel
    os.makedirs(FIX, exist_ok=True)
    out = {}
    for kind in ["sd1", "sd2", "sdxl"]:
        torch.manual_seed({"sd1": 1, "sd2": 2, "sdxl": 3}[kind])
        unet = UNet2DConditionModel(**unet_cfg(kind)).eval()
        save_model(unet, os.path.join(FIX, f"{kind}_unet"))
        g = torch.Generator().manual_seed(11)
        x = torch.randn((1, 4, 8, 8), generator=g)
        enc = torch.randn((1, 5, unet.config.cross_attention_dim), generator=g)
        t = torch.tensor(421.0)
        kw = {}
        case = {"sample": flat(x), "encoder": flat(enc), "tokens": 5, "timestep": 421.0}
        if kind == "sdxl":
            text = torch.randn((1, 10), generator=g)
            ids = torch.tensor([[64.0, 64.0, 0.0, 0.0, 64.0, 64.0]])
            kw["added_cond_kwargs"] = {"text_embeds": text, "time_ids": ids}
            case.update(text_embeds=flat(text), time_ids=flat(ids))
        with torch.no_grad():
            y = unet(x, t, encoder_hidden_states=enc, **kw).sample
        case["output"] = flat(y)
        out[kind] = case
    torch.manual_seed(5)
    vae = AutoencoderKL(**vae_cfg()).eval()
    save_model(vae, os.path.join(FIX, "vae"))
    g = torch.Generator().manual_seed(12)
    z = torch.randn((1, 4, 4, 4), generator=g)
    img = torch.rand((1, 3, 32, 32), generator=g) * 2 - 1
    with torch.no_grad():
        dec = vae.decode(z).sample
        enc = vae.encode(img).latent_dist
    out["vae"] = {"latent": flat(z), "decoded": flat(dec), "image": flat(img), "mean": flat(enc.mean), "logvar": flat(enc.logvar)}
    out["schedulers"] = schedulers()
    rng = []
    for seed, n in [(0, 64), (42, 20), (1234, 7), (2**33 + 5, 33)]:
        g = torch.Generator().manual_seed(seed)
        a = torch.randn((n,), generator=g)
        b = torch.randn((5,), generator=g)
        c = torch.randn((16,), generator=g)
        rng.append({"seed": seed, "sizes": [n, 5, 16], "values": [flat(a), flat(b), flat(c)]})
    out["rng"] = rng
    with open(os.path.join(FIX, "cases.json"), "w") as f:
        json.dump(out, f)
    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fs in os.walk(FIX) for fn in fs)
    print("fixtures", FIX, total // 1024, "KB")


def text_encoder(hidden, layers, projection=False, seed=0):
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection
    torch.manual_seed(seed)
    cfg = CLIPTextConfig(vocab_size=49408, hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=layers, num_attention_heads=2, max_position_embeddings=77,
                         projection_dim=10, hidden_act="gelu" if projection else "quick_gelu")
    return (CLIPTextModelWithProjection if projection else CLIPTextModel)(cfg).eval()


def tokenizer(pad):
    from transformers import CLIPTokenizerFast
    t = CLIPTokenizerFast(tokenizer_file=os.path.join(TOK, "tokenizer.json"), model_max_length=77)
    t.pad_token = pad
    return t


def pipes():
    from diffusers import AutoencoderKL, DDIMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, LCMScheduler, PNDMScheduler
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline, StableDiffusionXLPipeline, UNet2DConditionModel
    from PIL import Image
    sd = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1)
    scheds = {
        "pndm": lambda c: PNDMScheduler(**sd, skip_prk_steps=True, set_alpha_to_one=False, **c),
        "ddim": lambda c: DDIMScheduler(**sd, clip_sample=False, set_alpha_to_one=False, **c),
        "euler": lambda c: EulerDiscreteScheduler(**sd, **c),
        "euler_a": lambda c: EulerAncestralDiscreteScheduler(**sd, **c),
        "dpmpp_2m_karras": lambda c: DPMSolverMultistepScheduler(**sd, use_karras_sigmas=True, **c),
        "lcm": lambda c: LCMScheduler(**sd, set_alpha_to_one=True, **c),
    }
    results = []
    prompt, negative = "a red fox in the snow", "blurry"
    for kind in ["sd1", "sd2", "sdxl"]:
        d = os.path.join(WORK, kind)
        shutil.rmtree(d, ignore_errors=True)
        torch.manual_seed(20)
        ucfg = unet_cfg(kind)
        if kind == "sdxl":
            ucfg.update(cross_attention_dim=24, projection_class_embeddings_input_dim=4 * 6 + 10)
        else:
            ucfg.update(cross_attention_dim=16)
        unet = UNet2DConditionModel(**ucfg).eval()
        torch.manual_seed(21)
        # A larger scaling factor keeps the random UNet's large latents in the decoder's sane range
        # (its attention saturates on inputs near 100, which makes float rounding visible).
        vae = AutoencoderKL(**dict(vae_cfg(), scaling_factor=4.0)).eval()
        pred = {"prediction_type": "v_prediction"} if kind == "sd2" else {}
        if kind == "sdxl":
            pipe = StableDiffusionXLPipeline(vae=vae, text_encoder=text_encoder(8, 3, seed=1), text_encoder_2=text_encoder(16, 3, True, seed=2), tokenizer=tokenizer("<|endoftext|>"),
                                             tokenizer_2=tokenizer("!"), unet=unet, scheduler=scheds["euler"]({}))
        else:
            pipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder(16, 3, seed=1), tokenizer=tokenizer("<|endoftext|>" if kind == "sd1" else "!"), unet=unet,
                                           scheduler=scheds["pndm"](pred), safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        pipe.set_progress_bar_config(disable=True)
        pipe.save_pretrained(d)
        base = pipe.scheduler.config  # samplers are swapped the way users do it: from_config
        for sname, make in scheds.items():
            if kind != "sd1" and sname not in ("euler", "dpmpp_2m_karras", "ddim"):
                continue
            fresh = make(pred)
            pipe.scheduler = type(fresh).from_config(base, **({'use_karras_sigmas': True} if 'karras' in sname else {}))
            for cfg in ([{"g": 7.5, "rescale": 0.0, "skip": None}, {"g": 5.0, "rescale": 0.7, "skip": None}] if sname == "ddim" and kind == "sd1" else [{"g": 7.5, "rescale": 0.0, "skip": None}]):
                steps = 4 if sname == "lcm" else 6
                kw = dict(prompt=prompt, negative_prompt=negative, num_inference_steps=steps, guidance_scale=cfg["g"], guidance_rescale=cfg["rescale"], height=64, width=64,
                          generator=torch.Generator().manual_seed(1234), output_type="np")
                if kind != "sdxl":
                    kw["clip_skip"] = cfg["skip"]
                with torch.no_grad():
                    img = pipe(**kw).images[0]
                tag = f"{kind}_{sname}" + ("_rescale" if cfg["rescale"] else "")
                png = os.path.join(WORK, tag + ".png")
                Image.fromarray((img * 255).round().astype(np.uint8)).save(png)
                np.save(os.path.join(WORK, tag + ".npy"), img.astype(np.float32))
                results.append({"tag": tag, "model": d, "scheduler": sname, "prompt": prompt, "negative": negative, "steps": steps, "guidance": cfg["g"], "rescale": cfg["rescale"], "clip_skip": cfg["skip"],
                                "seed": 1234, "size": 64, "png": png})
        if kind == "sd1":
            # Image to image from the first picture, strength 0.6, DDIM.
            i2i = StableDiffusionImg2ImgPipeline(**pipe.components)
            i2i.scheduler = DDIMScheduler.from_config(base)
            i2i.set_progress_bar_config(disable=True)
            init = Image.open(os.path.join(WORK, "sd1_pndm.png")).convert("RGB")
            with torch.no_grad():
                img = i2i(prompt=prompt, negative_prompt=negative, image=init, strength=0.6, num_inference_steps=10, guidance_scale=7.5, generator=torch.Generator().manual_seed(99), output_type="np").images[0]
            png = os.path.join(WORK, "sd1_img2img.png")
            Image.fromarray((img * 255).round().astype(np.uint8)).save(png)
            results.append({"tag": "sd1_img2img", "model": d, "scheduler": "ddim", "prompt": prompt, "negative": negative, "steps": 10, "guidance": 7.5, "rescale": 0.0, "clip_skip": None,
                            "seed": 99, "size": 64, "png": png, "init": os.path.join(WORK, "sd1_pndm.png"), "strength": 0.6})
    with open(os.path.join(WORK, "cases.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(len(results), "pipeline cases in", WORK)


def lora():
    """Tiny random LoRA fixtures on the tiny SD 1.x pipeline (diffusers/peft and kohya layouts) and
    diffusers' reference final latents with `load_lora_weights` + `set_adapters`."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file
    out = os.path.join(os.path.dirname(os.path.dirname(WORK)), "runners7", "lora")
    os.makedirs(out, exist_ok=True)
    model = os.path.join(WORK, "sd1")
    pipe = StableDiffusionPipeline.from_pretrained(model, safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    torch.manual_seed(7)
    pipe.unet.add_adapter(LoraConfig(r=4, lora_alpha=4, init_lora_weights=False, target_modules=["to_q", "to_k", "to_v", "to_out.0", "proj_in", "conv1"]))
    pipe.text_encoder.add_adapter(LoraConfig(r=4, lora_alpha=4, init_lora_weights=False, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
    unet_sd = get_peft_model_state_dict(pipe.unet)
    te_sd = get_peft_model_state_dict(pipe.text_encoder)
    # Scale B up so the change is visible on these tiny random weights.
    unet_sd = {k: (v * 3 if "lora_B" in k else v).contiguous() for k, v in unet_sd.items()}
    te_sd = {k: (v * 3 if "lora_B" in k else v).contiguous() for k, v in te_sd.items()}
    StableDiffusionPipeline.save_lora_weights(out, unet_lora_layers=unet_sd, text_encoder_lora_layers=te_sd, weight_name="diffusers_lora.safetensors")
    # kohya layout of the same adapter, with alpha 8 on rank 4 (so the deltas are 2x). Effective
    # strengths above ~1 make these random nets chaotic: diffusers fused vs unfused then differ by 2-3%.
    kohya = {}
    for prefix, sd, tag in [("unet.", unet_sd, "lora_unet_"), ("text_encoder.", te_sd, "lora_te_")]:
        for k, v in sd.items():
            mod, part = k.rsplit(".lora_", 1)
            mod = mod.removeprefix(prefix) if mod.startswith(prefix) else mod
            if tag == "lora_te_" and not mod.startswith("text_model."):
                mod = "text_model." + mod
            key = tag + mod.replace(".", "_")
            kohya[key + (".lora_down.weight" if part.startswith("A") else ".lora_up.weight")] = v.clone()
            kohya[key + ".alpha"] = torch.tensor(8.0)
    save_file(kohya, os.path.join(out, "kohya_lora.safetensors"))
    cases = []
    for name, scale in [("diffusers_lora", 1.0), ("diffusers_lora", 0.5), ("kohya_lora", 0.25)]:
        p = StableDiffusionPipeline.from_pretrained(model, safety_checker=None, requires_safety_checker=False)
        p.set_progress_bar_config(disable=True)
        p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
        p.load_lora_weights(out, weight_name=name + ".safetensors", adapter_name="a")
        p.set_adapters(["a"], adapter_weights=[scale])
        last = {}
        def cb(pp, i, t, kw):
            last["x"] = kw["latents"].clone()
            return kw
        with torch.no_grad():
            p(prompt="a red fox in the snow", negative_prompt="blurry", num_inference_steps=6, guidance_scale=7.5, height=64, width=64, generator=torch.Generator().manual_seed(1234), output_type="latent", callback_on_step_end=cb)
        tag = f"{name}_{scale}"
        np.save(os.path.join(out, tag + ".npy"), last["x"].numpy().reshape(-1).astype(np.float32))
        cases.append({"tag": tag, "model": model, "lora": os.path.join(out, name + ".safetensors"), "scale": scale, "ref": os.path.join(out, tag + ".npy")})
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print(len(cases), "LoRA cases in", out, "; files", {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".safetensors")})


def inpaint():
    """Inpainting on the tiny SD 1.x pipeline: the standard UNet (latent blend) at strength 1.0 and
    0.75, and a tiny random 9-channel inpainting UNet; a mask picture and a transparent hole."""
    from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline, StableDiffusionPipeline, UNet2DConditionModel
    from PIL import Image
    out = os.path.join(os.path.dirname(os.path.dirname(WORK)), "runners7", "inpaint")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(WORK, "sd1")
    init = Image.open(os.path.join(WORK, "sd1_pndm.png")).convert("RGB")
    m = np.zeros((64, 64), np.uint8)
    m[16:48, 20:52] = 255
    mask_png = os.path.join(out, "mask.png")
    Image.fromarray(m).save(mask_png)
    # Transparent pixels are read as white (the picture is drawn over white), so the hole is white
    # in the RGB diffusers gets too.
    rgb_hole = np.asarray(init).copy()
    rgb_hole[m > 0] = 255
    rgba = np.concatenate([rgb_hole, (255 - m)[..., None]], axis=2)
    hole_png = os.path.join(out, "init_hole.png")
    Image.fromarray(rgba, "RGBA").save(hole_png)
    init_png = os.path.join(out, "init.png")
    init.save(init_png)
    nine = os.path.join(out, "sd1_inpaint9")
    if not os.path.isdir(nine):
        p = StableDiffusionPipeline.from_pretrained(base, safety_checker=None, requires_safety_checker=False)
        torch.manual_seed(31)
        u9 = UNet2DConditionModel(**dict(unet_cfg("sd1"), in_channels=9, cross_attention_dim=16)).eval()
        p.unet = u9
        p.save_pretrained(nine)
    cases = []
    for tag, model, strength, ours_init, ours_mask in [("blend_full", base, 1.0, init_png, mask_png), ("blend_075", base, 0.75, hole_png, "alpha"), ("nine_full", nine, 1.0, init_png, mask_png), ("nine_06", nine, 0.6, init_png, mask_png)]:
        p = StableDiffusionInpaintPipeline.from_pretrained(model, safety_checker=None, requires_safety_checker=False)
        p.set_progress_bar_config(disable=True)
        p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
        last = {}
        def cb(pp, i, t, kw):
            last["x"] = kw["latents"].clone()
            return kw
        with torch.no_grad():
            p(prompt="a red fox in the snow", negative_prompt="blurry", image=Image.open(ours_init).convert("RGB"), mask_image=Image.open(mask_png), strength=strength, num_inference_steps=6, guidance_scale=7.5,
              height=64, width=64, generator=torch.Generator().manual_seed(1234), output_type="latent", callback_on_step_end=cb)
        np.save(os.path.join(out, tag + ".npy"), last["x"].numpy().reshape(-1).astype(np.float32))
        cases.append({"tag": tag, "model": model, "init": ours_init, "mask": ours_mask, "strength": strength, "ref": os.path.join(out, tag + ".npy")})
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print(len(cases), "inpainting cases in", out)


def clipskip():
    """clip_skip against a hand-computed reference: hidden_states[-(k + 1)] through the final layer
    norm (diffusers' definition), passed to the pipeline as prompt_embeds."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    out = os.path.join(os.path.dirname(os.path.dirname(WORK)), "runners7", "clipskip")
    os.makedirs(out, exist_ok=True)
    model = os.path.join(WORK, "sd1")
    p = StableDiffusionPipeline.from_pretrained(model, safety_checker=None, requires_safety_checker=False)
    p.set_progress_bar_config(disable=True)
    p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
    te = p.text_encoder
    def embed(text, k):
        ids = p.tokenizer(text, padding="max_length", max_length=p.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
        hs = te(ids, output_hidden_states=True).hidden_states
        tm = te.text_model if hasattr(te, "text_model") else te
        return tm.final_layer_norm(hs[-(k + 1)])
    cases = []
    for k in [1, 2]:
        last = {}
        def cb(pp, i, t, kw):
            last["x"] = kw["latents"].clone()
            return kw
        with torch.no_grad():
            p(prompt_embeds=embed("a red fox in the snow", k), negative_prompt_embeds=embed("blurry", k), num_inference_steps=6, guidance_scale=7.5, height=64, width=64,
              generator=torch.Generator().manual_seed(1234), output_type="latent", callback_on_step_end=cb)
        tag = f"clip_skip_{k}"
        np.save(os.path.join(out, tag + ".npy"), last["x"].numpy().reshape(-1).astype(np.float32))
        cases.append({"tag": tag, "model": model, "clip_skip": k, "ref": os.path.join(out, tag + ".npy")})
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print(len(cases), "clip_skip cases in", out)


def to_ldm(folder, out_file, half=False):
    """A diffusers SD 1.x folder as one LDM-layout .safetensors (the reverse of diffusers'
    single-file loader, any layers_per_block), with the tokenizer copied beside it."""
    from safetensors.torch import load_file, save_file
    def load(sub):
        d = os.path.join(folder, sub)
        f = [x for x in os.listdir(d) if x.endswith(".safetensors")]
        f = sorted(f, key=lambda x: ("fp16" not in x) if half else ("fp16" in x))[0]
        return load_file(os.path.join(d, f))
    ucfg = json.load(open(os.path.join(folder, "unet", "config.json")))
    lpb = ucfg["layers_per_block"]
    nb = len(ucfg["block_out_channels"])
    res = [("norm1", "in_layers.0"), ("conv1", "in_layers.2"), ("time_emb_proj", "emb_layers.1"), ("norm2", "out_layers.0"), ("conv2", "out_layers.3"), ("conv_shortcut", "skip_connection")]
    def resnet(r):
        for a, b in res:
            if r.startswith(a + "."):
                return b + r[len(a):]
        return r
    sd = {}
    for k, v in load("unet").items():
        n = None
        for a, b in [("time_embedding.linear_1.", "time_embed.0."), ("time_embedding.linear_2.", "time_embed.2."), ("conv_in.", "input_blocks.0.0."), ("conv_norm_out.", "out.0."), ("conv_out.", "out.2.")]:
            if k.startswith(a):
                n = b + k[len(a):]
        parts = k.split(".")
        if n is None and parts[0] == "down_blocks":
            b, kind = int(parts[1]), parts[2]
            if kind == "downsamplers":
                n = f"input_blocks.{(b + 1) * (lpb + 1)}.0.op." + ".".join(parts[5:])
            else:
                j, rest = int(parts[3]), ".".join(parts[4:])
                idx = 1 + b * (lpb + 1) + j
                n = f"input_blocks.{idx}.0.{resnet(rest)}" if kind == "resnets" else f"input_blocks.{idx}.1.{rest}"
        if n is None and parts[0] == "mid_block":
            j, rest = int(parts[2]), ".".join(parts[3:])
            n = f"middle_block.{2 * j}.{resnet(rest)}" if parts[1] == "resnets" else f"middle_block.1.{rest}"
        if n is None and parts[0] == "up_blocks":
            b, kind = int(parts[1]), parts[2]
            has_attn = ucfg["up_block_types"][b].startswith("CrossAttn")
            if kind == "upsamplers":
                n = f"output_blocks.{b * (lpb + 1) + lpb}.{2 if has_attn else 1}.conv." + ".".join(parts[5:])
            else:
                j, rest = int(parts[3]), ".".join(parts[4:])
                idx = b * (lpb + 1) + j
                n = f"output_blocks.{idx}.0.{resnet(rest)}" if kind == "resnets" else f"output_blocks.{idx}.1.{rest}"
        if n is None:
            raise SystemExit("unmapped unet key " + k)
        sd["model.diffusion_model." + n] = v
    vcfg = json.load(open(os.path.join(folder, "vae", "config.json")))
    nup = len(vcfg["block_out_channels"])
    for k, v in load("vae").items():
        parts = k.split(".")
        side = parts[0]
        if side in ("encoder", "decoder") and parts[1] in ("down_blocks", "up_blocks"):
            i = int(parts[2])
            if parts[1] == "up_blocks":
                i = nup - 1 - i
            pre = f"{side}.{'down' if parts[1] == 'down_blocks' else 'up'}.{i}."
            if parts[3] == "resnets":
                rest = f"block.{parts[4]}." + ".".join(parts[5:])
            else:
                rest = ("downsample" if parts[3] == "downsamplers" else "upsample") + ".conv." + ".".join(parts[6:])
            n = pre + rest
        elif side in ("encoder", "decoder") and parts[1] == "mid_block":
            if parts[2] == "resnets":
                n = f"{side}.mid.block_{int(parts[3]) + 1}." + ".".join(parts[4:])
            else:
                rest = ".".join(parts[4:])
                for a, b in [("group_norm.", "norm."), ("to_q.", "q."), ("to_k.", "k."), ("to_v.", "v."), ("to_out.0.", "proj_out.")]:
                    if rest.startswith(a):
                        rest = b + rest[len(a):]
                n = f"{side}.mid.attn_1.{rest}"
                if v.dim() == 2:
                    v = v[:, :, None, None]
        elif side in ("encoder", "decoder") and parts[1] == "conv_norm_out":
            n = f"{side}.norm_out." + ".".join(parts[2:])
        else:
            n = k
        n = n.replace("conv_shortcut", "nin_shortcut")
        sd["first_stage_model." + n] = v
    for k, v in load("text_encoder").items():
        kk = k if k.startswith("text_model.") else "text_model." + k
        sd["cond_stage_model.transformer." + kk] = v
    sd = {k: (v.half() if half else v.float()).contiguous() for k, v in sd.items()}
    save_file(sd, out_file)
    tok = os.path.join(os.path.dirname(out_file), "tokenizer")
    shutil.rmtree(tok, ignore_errors=True)
    shutil.copytree(os.path.join(folder, "tokenizer"), tok)
    return out_file


def single():
    """A tiny single-file checkpoint from the tiny SD 1.x folder (layers_per_block 2), with the
    folder's diffusers final latents as the reference."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    out = os.path.join(os.path.dirname(os.path.dirname(WORK)), "runners7", "single")
    os.makedirs(out, exist_ok=True)
    folder = os.path.join(out, "sd1_lpb2")
    if not os.path.isdir(folder):
        p = StableDiffusionPipeline.from_pretrained(os.path.join(WORK, "sd1"), safety_checker=None, requires_safety_checker=False)
        torch.manual_seed(41)
        p.unet = UNet2DConditionModel(**dict(unet_cfg("sd1"), layers_per_block=2, cross_attention_dim=16)).eval()
        # Single files carry no VAE config: SD 1.x's scaling factor is assumed.
        p.vae.register_to_config(scaling_factor=0.18215)
        p.save_pretrained(folder)
    ckpt = to_ldm(folder, os.path.join(out, "tiny_sd1.safetensors"))
    # The tiny model's group count cannot be read from the weights: a sidecar config gives it.
    with open(os.path.join(out, "tiny_sd1.config.json"), "w") as f:
        json.dump({"unet": {"norm_num_groups": 4, "num_attention_heads": [2, 2]}, "vae": {"norm_num_groups": 4}, "text_encoder": {"num_attention_heads": 2}}, f)
    p = StableDiffusionPipeline.from_pretrained(folder, safety_checker=None, requires_safety_checker=False)
    p.set_progress_bar_config(disable=True)
    p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
    last = {}
    def cb(pp, i, t, kw):
        last["x"] = kw["latents"].clone()
        return kw
    with torch.no_grad():
        p(prompt="a red fox in the snow", negative_prompt="blurry", num_inference_steps=6, guidance_scale=7.5, height=64, width=64, generator=torch.Generator().manual_seed(1234), output_type="latent", callback_on_step_end=cb)
    np.save(os.path.join(out, "single.npy"), last["x"].numpy().reshape(-1).astype(np.float32))
    cases = [{"tag": "single", "model": ckpt, "ref": os.path.join(out, "single.npy")}, {"tag": "folder", "model": folder, "ref": os.path.join(out, "single.npy")}]
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print("single file", ckpt, os.path.getsize(ckpt), "bytes")



SAMPLERS = ["ddim", "pndm", "euler", "euler_a", "dpmpp_2m", "dpmpp_2m_karras", "lcm"]


def sched_cls(name):
    from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, LCMScheduler, PNDMScheduler
    return {"ddim": DDIMScheduler, "pndm": PNDMScheduler, "euler": EulerDiscreteScheduler, "euler_a": EulerAncestralDiscreteScheduler,
            "dpmpp_2m": DPMSolverMultistepScheduler, "dpmpp_2m_karras": DPMSolverMultistepScheduler, "lcm": LCMScheduler}[name], ({"use_karras_sigmas": True} if "karras" in name else {})


def partial():
    """Part-way schedules under the fake model, for every sampler: image to image (start at
    t_start, `add_noise` at the first kept timestep, `set_begin_index`) and the standard-UNet
    inpainting blend (the original re-noised to the next timestep outside a fixed mask).
    Added to the runners6 fixture as "partial"."""
    sd = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1, skip_prk_steps=True, set_alpha_to_one=False, clip_sample=False)
    cases = []
    for name in SAMPLERS:
        for mode, strength in [("img2img", 0.6), ("inpaint", 0.75), ("inpaint", 1.0)]:
            cls, extra = sched_cls(name)
            s = cls.from_config(dict(sd, **extra))
            steps = 8
            s.set_timesteps(steps)
            init_t = min(int(steps * strength), steps)
            t_start = max(steps - init_t, 0)
            ts = s.timesteps[t_start * s.order:]
            if hasattr(s, "set_begin_index"):
                s.set_begin_index(t_start * s.order)
            init = torch.randn((1, 4, 2, 2), generator=torch.Generator().manual_seed(5))
            noise = torch.randn((1, 4, 2, 2), generator=torch.Generator().manual_seed(3))
            mask = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
            x = noise * s.init_noise_sigma if (mode == "inpaint" and strength >= 1.0) else s.add_noise(init, noise, ts[:1])
            g = torch.Generator().manual_seed(7)
            traj = []
            for i, t in enumerate(ts):
                xin = s.scale_model_input(x, t)
                eps = torch.from_numpy(fake_eps(xin.numpy().astype(np.float64), t)).float()
                kw = {"generator": g} if name in ("euler_a", "lcm") else {}
                x = s.step(eps, t, x, **kw).prev_sample
                if mode == "inpaint":
                    proper = s.add_noise(init, noise, torch.tensor([ts[i + 1]])) if i < len(ts) - 1 else init
                    x = (1 - mask) * proper + mask * x
                traj.append(flat(x))
            cases.append({"name": f"{name}_{mode}_{strength}", "sampler": name, "mode": mode, "strength": strength, "steps": steps,
                          "config": {"_class_name": cls.__name__, **{k: (str(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in dict(s.config).items()}},
                          "init": flat(init), "noise": flat(noise), "mask": [0.0, 1.0, 1.0, 0.0], "timesteps": [float(t) for t in ts], "trajectory": traj})
    path = os.path.join(FIX, "cases.json")
    data = json.load(open(path))
    data["partial"] = cases
    with open(path, "w") as f:
        json.dump(data, f)
    print(len(cases), "partial-schedule cases added to", path)


def samplers():
    """Whole tiny SD 1.x pipelines, image to image (0.6) and standard-UNet inpainting (1.0 and 0.75)
    for every sampler: diffusers' final latents in .work/runners7/img2img (read by parity_runners6)."""
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline
    from PIL import Image
    r7 = os.path.join(os.path.dirname(os.path.dirname(WORK)), "runners7")
    out = os.path.join(r7, "img2img")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(WORK, "sd1")
    init_png, mask_png = os.path.join(r7, "inpaint", "init.png"), os.path.join(r7, "inpaint", "mask.png")
    cases = []
    for name in SAMPLERS:
        cls, extra = sched_cls(name)
        for mode, strength in [("img2img", 0.6), ("inpaint", 1.0), ("inpaint", 0.75)]:
            pc = StableDiffusionImg2ImgPipeline if mode == "img2img" else StableDiffusionInpaintPipeline
            p = pc.from_pretrained(base, safety_checker=None, requires_safety_checker=False)
            p.set_progress_bar_config(disable=True)
            p.scheduler = cls.from_config(p.scheduler.config, **extra)
            last = {}
            def cb(pp, i, t, kw):
                last["x"] = kw["latents"].clone()
                return kw
            kw = dict(prompt="a red fox in the snow", negative_prompt="blurry", image=Image.open(init_png).convert("RGB"), strength=strength, num_inference_steps=8, guidance_scale=7.5,
                      generator=torch.Generator().manual_seed(1234), output_type="latent", callback_on_step_end=cb)
            if mode == "inpaint":
                kw.update(mask_image=Image.open(mask_png), height=64, width=64)
            with torch.no_grad():
                p(**kw)
            tag = f"{name}_{mode}_{strength}"
            np.save(os.path.join(out, tag + ".npy"), last["x"].numpy().reshape(-1).astype(np.float32))
            c = {"tag": tag, "model": base, "scheduler": name, "steps": 8, "init": init_png, "strength": strength, "ref": os.path.join(out, tag + ".npy")}
            if mode == "inpaint":
                c["mask"] = mask_png
            cases.append(c)
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print(len(cases), "sampler cases in", out)

def taesd():
    """A tiny random AutoencoderTiny (TAESD layout) with diffusers' encode and decode outputs,
    saved both as a diffusers folder and as the original single-file decoder/encoder names."""
    from diffusers import AutoencoderTiny
    from safetensors.torch import save_file
    torch.manual_seed(9)
    m = AutoencoderTiny(encoder_block_out_channels=(8, 8, 8, 8), decoder_block_out_channels=(8, 8, 8, 8), latent_channels=4).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(1.7)  # random init is small enough that deep ReLU stacks fade out
    d = os.path.join(FIX, "taesd")
    save_model(m, d)
    sd = m.state_dict()
    # The original repo's files: decoder Sequential starts with Clamp at index 0.
    save_file({k[len("decoder.layers."):]: v.contiguous() for k, v in sd.items() if k.startswith("decoder.layers.")}, os.path.join(d, "taesd_decoder.safetensors"))
    g = torch.Generator().manual_seed(13)
    z = torch.randn((1, 4, 4, 5), generator=g) * 2
    img = torch.rand((1, 3, 16, 24), generator=g) * 2 - 1
    with torch.no_grad():
        dec = m.decode(z).sample
        enc = m.encode(img).latents
    with open(os.path.join(d, "case.json"), "w") as f:
        json.dump({"latent": flat(z), "latent_shape": [4, 4, 5], "decoded": flat(dec), "image": flat(img), "image_shape": [3, 16, 24], "encoded": flat(enc)}, f)
    print("taesd", d, float(dec.abs().mean()), float(enc.abs().mean()))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    {"fixtures": fixtures, "pipes": pipes, "lora": lora, "inpaint": inpaint, "clipskip": clipskip, "single": single, "partial": partial, "samplers": samplers, "taesd": taesd}[what]()
