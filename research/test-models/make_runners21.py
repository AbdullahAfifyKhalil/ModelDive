"""Rectified-flow transformer fixtures for ModelDive's native SD3 / SD3.5 / Flux runner
(runners round twenty-one).

Run with the repo-root .venv (torch + diffusers + transformers):

    .venv/bin/python research/test-models/make_runners21.py fixtures   # -> native/crates/engine/tests/fixtures/runners21
    .venv/bin/python research/test-models/make_runners21.py pipes      # -> native/.work/runners21/tiny/{sd3,sd3_not5,sd35,flux_dev,flux_schnell}

`fixtures`: tiny random transformers (SD3, SD3.5 with QK-norm and a dual-attention block,
Flux dev with the guidance embedding, Flux schnell) in diffusers layout and in the original
checkpoint layout (`joint_blocks.*` / `double_blocks.*`, checked by converting back with
diffusers' own single-file converters), with fixed inputs and diffusers' outputs; a 16-channel
VAE with a shift factor; FlowMatchEuler trajectories (static shift, dynamic mu, Karras,
shift_terminal) under a fixed fake model.

`pipes`: whole tiny pipelines (TinyCLIP tokenizer for CLIP, t5-small's tokenizer for a tiny
T5 encoder) and diffusers' final latents and pictures for fixed seeds, used by
parity_runners21.py.
"""

import json
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIX = os.path.join(ROOT, "native", "crates", "engine", "tests", "fixtures", "runners21")
WORK = os.path.join(ROOT, "native", ".work", "runners21", "tiny")
CLIPTOK = os.path.join(ROOT, "native", ".work", "runners4", "models", "tinyclip-8m")
T5TOK = os.path.join(ROOT, "native", ".work", "runners3", "models", "t5-small")

torch.set_num_threads(4)


def flat(t):
    return [float(v) for v in t.detach().double().reshape(-1).tolist()]


def save_sd(sd, path):
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in sd.items()}, path)


def save_model(model, d):
    os.makedirs(d, exist_ok=True)
    model.save_config(d)
    save_sd(model.state_dict(), os.path.join(d, "diffusion_pytorch_model.safetensors"))


SD3 = dict(sample_size=32, patch_size=2, in_channels=16, num_layers=2, attention_head_dim=8, num_attention_heads=2, joint_attention_dim=32,
           caption_projection_dim=16, pooled_projection_dim=20, out_channels=16, pos_embed_max_size=32)
SD35 = dict(SD3, num_layers=3, qk_norm="rms_norm", dual_attention_layers=(0,))
FLUX = dict(patch_size=1, in_channels=64, num_layers=1, num_single_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
            pooled_projection_dim=16, axes_dims_rope=(4, 6, 6))


def swap(t):
    a, b = t.chunk(2, dim=0)
    return torch.cat([b, a], dim=0)


def sd3_original(sd, layers):
    """diffusers SD3 names -> the original `joint_blocks` layout (the inverse of diffusers'
    convert_sd3_transformer_checkpoint_to_diffusers)."""
    o = {}
    o["pos_embed"] = sd["pos_embed.pos_embed"]
    for s in ["weight", "bias"]:
        o[f"x_embedder.proj.{s}"] = sd[f"pos_embed.proj.{s}"]
        o[f"t_embedder.mlp.0.{s}"] = sd[f"time_text_embed.timestep_embedder.linear_1.{s}"]
        o[f"t_embedder.mlp.2.{s}"] = sd[f"time_text_embed.timestep_embedder.linear_2.{s}"]
        o[f"y_embedder.mlp.0.{s}"] = sd[f"time_text_embed.text_embedder.linear_1.{s}"]
        o[f"y_embedder.mlp.2.{s}"] = sd[f"time_text_embed.text_embedder.linear_2.{s}"]
        o[f"context_embedder.{s}"] = sd[f"context_embedder.{s}"]
        o[f"final_layer.linear.{s}"] = sd[f"proj_out.{s}"]
        o[f"final_layer.adaLN_modulation.1.{s}"] = swap(sd[f"norm_out.linear.{s}"])
    for i in range(layers):
        b, j = f"transformer_blocks.{i}", f"joint_blocks.{i}"
        last = i == layers - 1
        for s in ["weight", "bias"]:
            o[f"{j}.x_block.attn.qkv.{s}"] = torch.cat([sd[f"{b}.attn.to_{x}.{s}"] for x in "qkv"])
            o[f"{j}.context_block.attn.qkv.{s}"] = torch.cat([sd[f"{b}.attn.add_{x}_proj.{s}"] for x in "qkv"])
            o[f"{j}.x_block.attn.proj.{s}"] = sd[f"{b}.attn.to_out.0.{s}"]
            o[f"{j}.x_block.adaLN_modulation.1.{s}"] = sd[f"{b}.norm1.linear.{s}"]
            o[f"{j}.x_block.mlp.fc1.{s}"] = sd[f"{b}.ff.net.0.proj.{s}"]
            o[f"{j}.x_block.mlp.fc2.{s}"] = sd[f"{b}.ff.net.2.{s}"]
            if last:
                o[f"{j}.context_block.adaLN_modulation.1.{s}"] = swap(sd[f"{b}.norm1_context.linear.{s}"])
            else:
                o[f"{j}.context_block.attn.proj.{s}"] = sd[f"{b}.attn.to_add_out.{s}"]
                o[f"{j}.context_block.adaLN_modulation.1.{s}"] = sd[f"{b}.norm1_context.linear.{s}"]
                o[f"{j}.context_block.mlp.fc1.{s}"] = sd[f"{b}.ff_context.net.0.proj.{s}"]
                o[f"{j}.context_block.mlp.fc2.{s}"] = sd[f"{b}.ff_context.net.2.{s}"]
            if f"{b}.attn2.to_q.{s}" in sd:
                o[f"{j}.x_block.attn2.qkv.{s}"] = torch.cat([sd[f"{b}.attn2.to_{x}.{s}"] for x in "qkv"])
                o[f"{j}.x_block.attn2.proj.{s}"] = sd[f"{b}.attn2.to_out.0.{s}"]
        for a, x in [("norm_q", "x_block.attn.ln_q"), ("norm_k", "x_block.attn.ln_k"), ("norm_added_q", "context_block.attn.ln_q"), ("norm_added_k", "context_block.attn.ln_k")]:
            if f"{b}.attn.{a}.weight" in sd:
                o[f"{j}.{x}.weight"] = sd[f"{b}.attn.{a}.weight"]
        for a, x in [("norm_q", "ln_q"), ("norm_k", "ln_k")]:
            if f"{b}.attn2.{a}.weight" in sd:
                o[f"{j}.x_block.attn2.{x}.weight"] = sd[f"{b}.attn2.{a}.weight"]
    return {"model.diffusion_model." + k: v for k, v in o.items()}


def flux_original(sd, double, single):
    """diffusers Flux names -> the original BFL layout (`double_blocks`, `single_blocks`)."""
    o = {}
    for s in ["weight", "bias"]:
        o[f"img_in.{s}"] = sd[f"x_embedder.{s}"]
        o[f"txt_in.{s}"] = sd[f"context_embedder.{s}"]
        o[f"time_in.in_layer.{s}"] = sd[f"time_text_embed.timestep_embedder.linear_1.{s}"]
        o[f"time_in.out_layer.{s}"] = sd[f"time_text_embed.timestep_embedder.linear_2.{s}"]
        o[f"vector_in.in_layer.{s}"] = sd[f"time_text_embed.text_embedder.linear_1.{s}"]
        o[f"vector_in.out_layer.{s}"] = sd[f"time_text_embed.text_embedder.linear_2.{s}"]
        if f"time_text_embed.guidance_embedder.linear_1.{s}" in sd:
            o[f"guidance_in.in_layer.{s}"] = sd[f"time_text_embed.guidance_embedder.linear_1.{s}"]
            o[f"guidance_in.out_layer.{s}"] = sd[f"time_text_embed.guidance_embedder.linear_2.{s}"]
        o[f"final_layer.linear.{s}"] = sd[f"proj_out.{s}"]
        o[f"final_layer.adaLN_modulation.1.{s}"] = swap(sd[f"norm_out.linear.{s}"])
    for i in range(double):
        b, j = f"transformer_blocks.{i}", f"double_blocks.{i}"
        for s in ["weight", "bias"]:
            o[f"{j}.img_attn.qkv.{s}"] = torch.cat([sd[f"{b}.attn.to_{x}.{s}"] for x in "qkv"])
            o[f"{j}.txt_attn.qkv.{s}"] = torch.cat([sd[f"{b}.attn.add_{x}_proj.{s}"] for x in "qkv"])
            o[f"{j}.img_attn.proj.{s}"] = sd[f"{b}.attn.to_out.0.{s}"]
            o[f"{j}.txt_attn.proj.{s}"] = sd[f"{b}.attn.to_add_out.{s}"]
            o[f"{j}.img_mod.lin.{s}"] = sd[f"{b}.norm1.linear.{s}"]
            o[f"{j}.txt_mod.lin.{s}"] = sd[f"{b}.norm1_context.linear.{s}"]
            o[f"{j}.img_mlp.0.{s}"] = sd[f"{b}.ff.net.0.proj.{s}"]
            o[f"{j}.img_mlp.2.{s}"] = sd[f"{b}.ff.net.2.{s}"]
            o[f"{j}.txt_mlp.0.{s}"] = sd[f"{b}.ff_context.net.0.proj.{s}"]
            o[f"{j}.txt_mlp.2.{s}"] = sd[f"{b}.ff_context.net.2.{s}"]
        o[f"{j}.img_attn.norm.query_norm.scale"] = sd[f"{b}.attn.norm_q.weight"]
        o[f"{j}.img_attn.norm.key_norm.scale"] = sd[f"{b}.attn.norm_k.weight"]
        o[f"{j}.txt_attn.norm.query_norm.scale"] = sd[f"{b}.attn.norm_added_q.weight"]
        o[f"{j}.txt_attn.norm.key_norm.scale"] = sd[f"{b}.attn.norm_added_k.weight"]
    for i in range(single):
        b, j = f"single_transformer_blocks.{i}", f"single_blocks.{i}"
        for s in ["weight", "bias"]:
            o[f"{j}.linear1.{s}"] = torch.cat([sd[f"{b}.attn.to_{x}.{s}"] for x in "qkv"] + [sd[f"{b}.proj_mlp.{s}"]])
            o[f"{j}.linear2.{s}"] = sd[f"{b}.proj_out.{s}"]
            o[f"{j}.modulation.lin.{s}"] = sd[f"{b}.norm.linear.{s}"]
        o[f"{j}.norm.query_norm.scale"] = sd[f"{b}.attn.norm_q.weight"]
        o[f"{j}.norm.key_norm.scale"] = sd[f"{b}.attn.norm_k.weight"]
    return o


def check_roundtrip(orig, sd, kind, **kw):
    from diffusers.loaders import single_file_utils as u
    conv = u.convert_sd3_transformer_checkpoint_to_diffusers
    if kind != "sd3":
        # diffusers' Flux converter assumes the real 3072-wide model; the same code, sized by kwargs.
        import inspect
        src = inspect.getsource(u.convert_flux_transformer_checkpoint_to_diffusers).replace("inner_dim = 3072", "inner_dim = kwargs.get('inner_dim', 3072)")
        ns = dict(vars(u))
        exec(src, ns)
        conv = ns["convert_flux_transformer_checkpoint_to_diffusers"]
    back = conv({k: v.clone() for k, v in orig.items()}, **kw)
    assert set(back) == set(sd), (kind, sorted(set(back) ^ set(sd))[:8])
    for k in sd:
        assert torch.equal(back[k], sd[k]), (kind, k)


def vae16():
    from diffusers import AutoencoderKL
    return AutoencoderKL(in_channels=3, out_channels=3, latent_channels=16, block_out_channels=(8, 8, 16, 16), layers_per_block=1, norm_num_groups=4,
                         down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4, sample_size=64, scaling_factor=1.5305, shift_factor=0.0609,
                         use_quant_conv=False, use_post_quant_conv=False).eval()


def fake_v(x, s):
    """The model the scheduler fixtures run: elementwise, repeatable in Rust."""
    return 0.4 * x * np.cos(float(s) * 3.0) - 0.1


def schedulers():
    from diffusers import FlowMatchEulerDiscreteScheduler
    cases = []
    for name, cfg, steps, mu, sig in [
        ("sd3_shift3", dict(shift=3.0), 8, None, None),
        ("shift1", dict(), 5, None, None),
        ("flux_dynamic", dict(shift=3.0, use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15, base_image_seq_len=256, max_image_seq_len=4096), 6, 0.71, "flux"),
        ("flux_dynamic_spaced", dict(use_dynamic_shifting=True), 4, 1.05, None),
        ("karras", dict(shift=3.0, use_karras_sigmas=True), 7, None, None),
        ("exponential", dict(shift=2.0, use_exponential_sigmas=True), 5, None, None),
        ("terminal", dict(shift=3.0, shift_terminal=0.05), 6, None, None),
        ("linear_dynamic", dict(use_dynamic_shifting=True, time_shift_type="linear"), 5, 0.8, "flux"),
    ]:
        s = FlowMatchEulerDiscreteScheduler(**cfg)
        sigmas = np.linspace(1.0, 1 / steps, steps) if sig == "flux" else None
        kw = {}
        if mu is not None:
            kw["mu"] = mu
        if sigmas is not None:
            s.set_timesteps(sigmas=sigmas, **kw)
        else:
            s.set_timesteps(steps, **kw)
        x0 = torch.randn((1, 4, 2, 2), generator=torch.Generator().manual_seed(3))
        x = x0.clone()
        traj = []
        for i, t in enumerate(s.timesteps):
            v = torch.from_numpy(fake_v(x.numpy().astype(np.float64), s.sigmas[i].item())).float()
            x = s.step(v, t, x).prev_sample
            traj.append(flat(x))
        cases.append({"name": name, "config": dict(s.config), "steps": steps, "mu": mu, "flux_sigmas": sig == "flux", "noise": flat(x0),
                      "timesteps": flat(s.timesteps), "sigmas": flat(s.sigmas), "trajectory": traj})
    return cases


def fixtures():
    from diffusers import FluxTransformer2DModel, SD3Transformer2DModel
    shutil.rmtree(FIX, ignore_errors=True)
    os.makedirs(FIX, exist_ok=True)
    out = {}
    for kind, cfg, seed in [("sd3", SD3, 1), ("sd35", SD35, 2)]:
        torch.manual_seed(seed)
        m = SD3Transformer2DModel(**cfg).eval()
        with torch.no_grad():  # random adaLN / qk weights (diffusers zero-inits some of them)
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        save_model(m, os.path.join(FIX, kind))
        sd = m.state_dict()
        orig = sd3_original(sd, cfg["num_layers"])
        check_roundtrip(orig, sd, "sd3")
        save_sd(orig, os.path.join(FIX, f"{kind}_original.safetensors"))
        g = torch.Generator().manual_seed(11)
        x = torch.randn((1, 16, 8, 6), generator=g)
        enc = torch.randn((1, 7, 32), generator=g)
        pooled = torch.randn((1, 20), generator=g)
        t = torch.tensor([637.5])
        with torch.no_grad():
            y = m(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t).sample
        out[kind] = {"sample": flat(x), "h": 8, "w": 6, "encoder": flat(enc), "tokens": 7, "pooled": flat(pooled), "timestep": 637.5, "output": flat(y)}
    for kind, guid, seed in [("flux_dev", True, 3), ("flux_schnell", False, 4)]:
        torch.manual_seed(seed)
        m = FluxTransformer2DModel(**FLUX, guidance_embeds=guid).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        save_model(m, os.path.join(FIX, kind))
        sd = m.state_dict()
        orig = flux_original(sd, FLUX["num_layers"], FLUX["num_single_layers"])
        check_roundtrip(orig, sd, "flux", inner_dim=FLUX["attention_head_dim"] * FLUX["num_attention_heads"])
        save_sd(orig, os.path.join(FIX, f"{kind}_original.safetensors"))
        g = torch.Generator().manual_seed(12)
        h2, w2 = 3, 4
        x = torch.randn((1, h2 * w2, 64), generator=g)
        enc = torch.randn((1, 5, 32), generator=g)
        pooled = torch.randn((1, 16), generator=g)
        img_ids = torch.zeros(h2, w2, 3)
        img_ids[..., 1] += torch.arange(h2)[:, None]
        img_ids[..., 2] += torch.arange(w2)[None, :]
        img_ids = img_ids.reshape(-1, 3)
        txt_ids = torch.zeros(5, 3)
        t = torch.tensor([0.8125])
        kw = {"guidance": torch.tensor([3.5])} if guid else {}
        with torch.no_grad():
            y = m(hidden_states=x, encoder_hidden_states=enc, pooled_projections=pooled, timestep=t, img_ids=img_ids, txt_ids=txt_ids, **kw).sample
        out[kind] = {"sample": flat(x), "h2": h2, "w2": w2, "encoder": flat(enc), "tokens": 5, "pooled": flat(pooled), "timestep": 812.5, "guidance": 3.5 if guid else None, "output": flat(y)}
    torch.manual_seed(5)
    vae = vae16()
    save_model(vae, os.path.join(FIX, "vae16"))
    g = torch.Generator().manual_seed(13)
    z = torch.randn((1, 16, 4, 4), generator=g)
    with torch.no_grad():
        dec = vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor).sample
    out["vae16"] = {"latent": flat(z), "decoded": flat(dec)}
    out["schedulers"] = schedulers()
    with open(os.path.join(FIX, "cases.json"), "w") as f:
        json.dump(out, f)
    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fs in os.walk(FIX) for fn in fs)
    print("fixtures", FIX, total // 1024, "KB")


def clip(hidden, layers, projection, seed):
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection
    torch.manual_seed(seed)
    cfg = CLIPTextConfig(vocab_size=49408, hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=layers, num_attention_heads=2, max_position_embeddings=77,
                         projection_dim=10, hidden_act="gelu")
    return (CLIPTextModelWithProjection if projection else CLIPTextModel)(cfg).eval()


def clip_tok(pad):
    from transformers import CLIPTokenizerFast
    t = CLIPTokenizerFast(tokenizer_file=os.path.join(CLIPTOK, "tokenizer.json"), model_max_length=77)
    t.pad_token = pad
    return t


def t5(seed):
    from transformers import T5Config, T5EncoderModel
    torch.manual_seed(seed)
    cfg = T5Config(vocab_size=32128, d_model=32, d_kv=8, d_ff=40, num_layers=2, num_heads=4, feed_forward_proj="gated-gelu", relative_attention_num_buckets=8,
                   relative_attention_max_distance=20, dense_act_fn="gelu_new", is_gated_act=True)
    return T5EncoderModel(cfg).eval()


def t5_tok():
    from transformers import T5TokenizerFast
    return T5TokenizerFast.from_pretrained(T5TOK)


def pipes():
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel, SD3Transformer2DModel, StableDiffusion3Pipeline
    from PIL import Image
    os.makedirs(WORK, exist_ok=True)
    results = []
    prompt, negative = "a red fox in the snow", "blurry"
    for kind in ["sd3", "sd3_not5", "sd35", "flux_dev", "flux_schnell"]:
        d = os.path.join(WORK, kind)
        shutil.rmtree(d, ignore_errors=True)
        torch.manual_seed(30)
        vae = vae16()
        if kind.startswith("sd3"):
            torch.manual_seed(31)
            tr = SD3Transformer2DModel(**(SD35 if kind == "sd35" else SD3)).eval()
            with torch.no_grad():
                for p in tr.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            pipe = StableDiffusion3Pipeline(transformer=tr, scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0), vae=vae, text_encoder=clip(8, 2, True, 1), tokenizer=clip_tok("<|endoftext|>"),
                                            text_encoder_2=clip(16, 2, True, 2), tokenizer_2=clip_tok("!"), text_encoder_3=None if kind == "sd3_not5" else t5(3),
                                            tokenizer_3=None if kind == "sd3_not5" else t5_tok())
        else:
            torch.manual_seed(32)
            tr = FluxTransformer2DModel(**FLUX, guidance_embeds=kind == "flux_dev").eval()
            with torch.no_grad():
                for p in tr.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            sch = FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15, base_image_seq_len=256, max_image_seq_len=4096)
            pipe = FluxPipeline(transformer=tr, scheduler=sch, vae=vae, text_encoder=clip(16, 2, False, 1), tokenizer=clip_tok("<|endoftext|>"), text_encoder_2=t5(3), tokenizer_2=t5_tok())
        pipe.set_progress_bar_config(disable=True)
        pipe.save_pretrained(d)
        flux = kind.startswith("flux")
        single = None
        if kind in ("sd35", "flux_dev"):
            # The same transformer as one original-layout file, opened with this folder as its base.
            sdict = tr.state_dict()
            orig = flux_original(sdict, FLUX["num_layers"], FLUX["num_single_layers"]) if flux else sd3_original(sdict, SD35["num_layers"])
            single = os.path.join(WORK, f"{kind}_original.safetensors")
            save_sd(orig, single)
        cases = [dict(steps=4 if kind == "flux_schnell" else 6, guidance=0.0 if kind == "flux_schnell" else (3.5 if flux else 5.0), t5_len=16, seed=1234, size=64)]
        if kind == "sd3":
            cases.append(dict(steps=5, guidance=1.0, t5_len=12, seed=7, size=48 if False else 64))
        if kind == "flux_dev":
            cases.append(dict(steps=3, guidance=2.0, t5_len=10, seed=99, size=48))
        for c in cases:
            kw = dict(prompt=prompt, num_inference_steps=c["steps"], guidance_scale=c["guidance"], height=c["size"], width=c["size"], max_sequence_length=c["t5_len"],
                      generator=torch.Generator().manual_seed(c["seed"]))
            if not flux:
                kw["negative_prompt"] = negative
            with torch.no_grad():
                lat = pipe(**kw, output_type="latent").images
                kw["generator"] = torch.Generator().manual_seed(c["seed"])
                img = pipe(**kw, output_type="np").images[0]
            if flux:
                lat = pipe._unpack_latents(lat, c["size"], c["size"], pipe.vae_scale_factor)
            tag = f"{kind}_s{c['seed']}"
            png = os.path.join(WORK, tag + ".png")
            Image.fromarray((img * 255).round().astype(np.uint8)).save(png)
            np.save(os.path.join(WORK, tag + "_latent.npy"), lat.float().numpy().reshape(-1))
            results.append(dict(c, tag=tag, model=d, prompt=prompt, negative=None if flux else negative, png=png, latent=os.path.join(WORK, tag + "_latent.npy")))
            if single and c is cases[0]:
                results.append(dict(results[-1], tag=tag + "_single", model=single, base=d))
        if kind in ("sd3", "flux_dev"):
            # Image to image from this pipeline's first picture, strength 0.6.
            from diffusers import FluxImg2ImgPipeline, StableDiffusion3Img2ImgPipeline
            i2i = (FluxImg2ImgPipeline if flux else StableDiffusion3Img2ImgPipeline)(**pipe.components)
            i2i.set_progress_bar_config(disable=True)
            init_png = os.path.join(WORK, f"{kind}_s1234.png")
            init = Image.open(init_png).convert("RGB")
            c = dict(steps=8, guidance=3.5 if flux else 5.0, t5_len=16, seed=77, size=64, strength=0.6)
            kw = dict(prompt=prompt, image=init, strength=0.6, num_inference_steps=8, guidance_scale=c["guidance"], max_sequence_length=16, generator=torch.Generator().manual_seed(77))
            kw.update(height=64, width=64)
            if not flux:
                kw["negative_prompt"] = negative
            with torch.no_grad():
                lat = i2i(**kw, output_type="latent").images
                kw["generator"] = torch.Generator().manual_seed(77)
                img = i2i(**kw, output_type="np").images[0]
            if flux:
                lat = pipe._unpack_latents(lat, 64, 64, pipe.vae_scale_factor)
            tag = f"{kind}_img2img_s77"
            png = os.path.join(WORK, tag + ".png")
            Image.fromarray((img * 255).round().astype(np.uint8)).save(png)
            np.save(os.path.join(WORK, tag + "_latent.npy"), lat.float().numpy().reshape(-1))
            results.append(dict(c, tag=tag, model=d, prompt=prompt, negative=None if flux else negative, png=png, latent=os.path.join(WORK, tag + "_latent.npy"), init=init_png))
    results += gguf_cases(prompt)
    with open(os.path.join(WORK, "cases.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("pipes", len(results))


def write_gguf(orig, path, qtype):
    """An original-layout state dict as a city96-style GGUF: 2-D weights quantised, the rest F32."""
    import gguf
    w = gguf.GGUFWriter(path, arch="flux")
    for k, v in orig.items():
        a = v.float().numpy()
        if a.ndim == 2 and a.shape[1] % 32 == 0:
            q = gguf.quants.quantize(a, qtype)
            w.add_tensor(k, q, raw_dtype=qtype)
        else:
            w.add_tensor(k, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def gguf_cases(prompt):
    """Flux dev's tiny transformer as Q8_0 / Q4_K GGUFs, run by diffusers' GGUF loader."""
    import gguf
    from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
    from PIL import Image
    d = os.path.join(WORK, "flux_dev")
    out = []
    # diffusers' Flux converter assumes the 3072-wide model: size it from img_in instead.
    import inspect
    from diffusers.loaders import single_file_model as sfm, single_file_utils as u
    src = inspect.getsource(u.convert_flux_transformer_checkpoint_to_diffusers).replace("inner_dim = 3072", "inner_dim = checkpoint['img_in.weight'].shape[0]")
    ns = dict(vars(u))
    exec(src, ns)
    sfm.SINGLE_FILE_LOADABLE_CLASSES["FluxTransformer2DModel"]["checkpoint_mapping_fn"] = ns["convert_flux_transformer_checkpoint_to_diffusers"]
    # diffusers multiplies Q8_0's fp16 scale by the int8 values in fp16 (rounding every weight to
    # half precision); llama.cpp and ModelDive dequantise in f32. The reference does it in f32.
    from diffusers.quantizers.gguf import utils as gu
    def q8_0_f32(blocks, block_size, type_size, dtype=None):
        d, x = gu.split_block_dims(blocks, 2)
        return d.view(torch.float16).float() * x.view(torch.int8).float()
    gu.dequantize_functions[gguf.GGMLQuantizationType.Q8_0] = q8_0_f32
    base = FluxTransformer2DModel.from_pretrained(d, subfolder="transformer")
    orig = flux_original(base.state_dict(), FLUX["num_layers"], FLUX["num_single_layers"])
    for qname, qtype in [("q8_0", gguf.GGMLQuantizationType.Q8_0)]:
        path = os.path.join(WORK, f"flux_dev_{qname}.gguf")
        write_gguf(orig, path, qtype)
        tr = FluxTransformer2DModel.from_single_file(path, quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float32), config=d, subfolder="transformer", torch_dtype=torch.float32)
        pipe = FluxPipeline.from_pretrained(d, transformer=tr)
        pipe.set_progress_bar_config(disable=True)
        c = dict(steps=6, guidance=3.5, t5_len=16, seed=1234, size=64)
        kw = dict(prompt=prompt, num_inference_steps=c["steps"], guidance_scale=c["guidance"], height=64, width=64, max_sequence_length=16, generator=torch.Generator().manual_seed(1234))
        with torch.no_grad():
            lat = pipe(**kw, output_type="latent").images
            kw["generator"] = torch.Generator().manual_seed(1234)
            img = pipe(**kw, output_type="np").images[0]
        lat = pipe._unpack_latents(lat, 64, 64, pipe.vae_scale_factor)
        tag = f"flux_dev_{qname}_s1234"
        png = os.path.join(WORK, tag + ".png")
        Image.fromarray((img * 255).round().astype(np.uint8)).save(png)
        np.save(os.path.join(WORK, tag + "_latent.npy"), lat.float().numpy().reshape(-1))
        out.append(dict(c, tag=tag, model=path, base=d, prompt=prompt, negative=None, png=png, latent=os.path.join(WORK, tag + "_latent.npy")))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    {"fixtures": fixtures, "pipes": pipes}[what]()
