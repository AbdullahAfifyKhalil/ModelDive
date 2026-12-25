//! Rectified-flow pipelines the way diffusers runs them: `StableDiffusion3Pipeline` (CLIP-L and
//! CLIP-G penultimate states side by side, zero-padded to the T5 width, then T5-XXL's states —
//! or zeros without T5; the two pooled vectors joined; classifier-free guidance) and
//! `FluxPipeline` (CLIP-L's pooled output and T5 states; 2×2-packed latents with (row, column)
//! ids; resolution-dependent `mu`; dev's guidance embedding, schnell's few steps). Both start
//! from seeded torch noise, step with `FlowMatchEulerDiscreteScheduler` and decode with a
//! 16-channel VAE (`latent / scaling + shift`).
//!
//! Opens a diffusers folder, or one transformer file (safetensors in either layout, or a GGUF)
//! with the text encoders and VAE taken from a diffusers folder beside it
//! (`MODELDIVE_FLOW_BASE` names one elsewhere).

use std::path::{Path, PathBuf};
use std::time::Instant;

use modeldive_core::{bail, Json, Result, Source};

use crate::clip_text::TextTower;
use crate::clip_tok::ClipBpe;
use crate::sd_attn::CrossMaps;
use crate::sd_dit::{BlockEvent, Dit, DitKind};
use crate::sd_flow::{calculate_shift, FlowConfig, FlowScheduler};
use crate::sd_nn::{has, Map};
use crate::sd_pipe::{add_maps, Family, Guided, Output, Pipeline, Preview, Request, StageMaps, StageTime, StepInfo, TextEncoder};
use crate::sd_rng::TorchGen;
use crate::sd_unet::{Stage, StageStat, Unet};
use crate::sd_vae::{to_rgb8, Vae};

pub struct T5Text {
    pub weights: crate::s2s_arch::Weights,
    pub tok: Option<crate::s2s_tok::S2sTokenizer>,
}

pub struct FlowParts {
    pub dit: Dit,
    pub t5: Option<T5Text>,
    pub sched: FlowConfig,
    pub t5_bytes: usize,
    /// The latent side the model was trained at (diffusers' `sample_size`).
    pub sample_size: usize,
    /// The transformer file when it came apart from the folder.
    pub transformer_file: Option<PathBuf>,
}

/// Defaults a front end shows for a pipeline: steps, guidance, T5 tokens.
pub fn defaults(p: &Pipeline) -> (usize, f32, usize) {
    match (&p.flow, p.family) {
        (Some(f), Family::Flux) if f.dit.guidance.is_none() => (4, 0.0, 256),
        (Some(_), Family::Flux) => (28, 3.5, 512),
        _ => (28, 7.0, 256),
    }
}

impl FlowParts {
    pub fn native_size(&self, factor: usize) -> usize {
        self.sample_size * factor
    }

    /// Peak working memory for a picture: the joint sequence's activations through a block
    /// (q/k/v, the 4× feed-forward, Flux's single-block concat), the blocked attention scores
    /// and the VAE decode.
    pub fn work_bytes(&self, vae: &Vae, width: usize, height: usize, tile: Option<usize>) -> usize {
        let (lh, lw) = (height / vae.factor, width / vae.factor);
        let img = (lh / 2) * (lw / 2);
        let txt = 77 + 512;
        let n = img + txt;
        let d = self.dit.inner;
        let acts = n * d * 4 * 24;
        let scores = self.dit.heads * n * n.min(1024) * 4;
        let (th, tw) = match tile {
            Some(t) => (lh.min(t), lw.min(t)),
            None => (lh, lw),
        };
        (acts + scores + (64 << 20)).max(vae.decode_peak(th, tw))
    }
}

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

fn class_of(folder: &Path) -> String {
    read_json(&folder.join("model_index.json")).get("_class_name").and_then(Json::as_str).unwrap_or("").to_string()
}

fn flow_class(c: &str) -> bool {
    c.starts_with("StableDiffusion3") || c.starts_with("Flux")
}

/// A transformer file alone (diffusers or original names, safetensors or GGUF).
fn transformer_file(path: &Path) -> Option<(Box<dyn Source>, String)> {
    if path.is_dir() {
        return None;
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "safetensors" | "gguf") {
        return None;
    }
    let s = modeldive_core::open(path).ok()?;
    for p in ["", "model.diffusion_model.", "transformer."] {
        if crate::sd_dit::detect(s.as_ref(), p).is_some() {
            return Some((s, p.to_string()));
        }
    }
    None
}

/// The diffusers folder holding a lone transformer file's text encoders and VAE.
fn base_for(file: &Path) -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("MODELDIVE_FLOW_BASE") {
        c.push(PathBuf::from(v));
    }
    if let Some(d) = file.parent() {
        c.push(d.to_path_buf());
        if let Some(dd) = d.parent() {
            c.push(dd.to_path_buf());
        }
        if let Ok(rd) = std::fs::read_dir(d) {
            c.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
    }
    c.into_iter().find(|f| flow_class(&class_of(f)) && f.join("vae").is_dir())
}

/// Whether this runner opens `path`: an SD3 / Flux diffusers folder or a transformer file.
pub fn supports(path: &Path) -> bool {
    if path.is_dir() {
        return flow_class(&class_of(path)) && path.join("vae").is_dir() && (path.join("transformer").is_dir() || path.join("transformer.gguf").is_file());
    }
    transformer_file(path).is_some()
}

fn clip_encoder(s: &dyn Source, folder: &Path, sub: &str, tsub: &str) -> Result<Option<TextEncoder>> {
    let prefix = if has(s, &format!("{sub}/text_model.embeddings.token_embedding.weight")) {
        format!("{sub}/text_model.")
    } else if has(s, &format!("{sub}/embeddings.token_embedding.weight")) {
        format!("{sub}/")
    } else {
        return Ok(None);
    };
    let tc = read_json(&folder.join(sub).join("config.json"));
    let proj = format!("{sub}/text_projection.weight");
    let with_projection = has(s, &proj);
    let tower = TextTower::hf(s, &tc, &prefix, false, Some(&proj))?;
    let tf = folder.join(tsub);
    let tok = ClipBpe::open(&tf)?;
    let pad = ["special_tokens_map.json", "tokenizer_config.json"]
        .iter()
        .find_map(|f| {
            let j = read_json(&tf.join(f));
            let p = j.get("pad_token").and_then(|p| p.as_str().map(str::to_string).or_else(|| p.get("content").and_then(Json::as_str).map(str::to_string)))?;
            tok.id(&p)
        })
        .unwrap_or(tok.eos);
    let max_len = read_json(&tf.join("tokenizer_config.json")).get("model_max_length").and_then(Json::as_f64).filter(|&v| v > 0.0 && v < 1e6).map_or(77, |v| v as usize).min(tower.context);
    Ok(Some(TextEncoder { tower, tok, pad, max_len, with_projection }))
}

fn t5_encoder(s: &dyn Source, folder: &Path, sub: &str, tsub: &str) -> Result<(Option<T5Text>, usize)> {
    if !has(s, &format!("{sub}/encoder.block.0.layer.0.SelfAttention.q.weight")) {
        return Ok((None, 0));
    }
    let cfg = read_json(&folder.join(sub).join("config.json"));
    let p = crate::musicgen::Prefixed::new(s, &format!("{sub}/"));
    let bytes = p.tensors().iter().map(|t| t.nbytes as usize).sum();
    let weights = crate::s2s_arch::load(&p, &cfg)?;
    let tok_dir = folder.join(tsub);
    let tok = crate::s2s_tok::S2sTokenizer::open(&tok_dir, "t5", &cfg)
        .map_err(|e| modeldive_core::Error::new(format!("Failed to open T5 tokenizer in {}: {e}", tok_dir.display())))?;
    Ok((Some(T5Text { weights, tok: Some(tok) }), bytes))
}

pub fn open(path: &Path, adapters: &[crate::sd_lora::Adapter]) -> Result<Pipeline> {
    let lone = transformer_file(path);
    let folder = match &lone {
        Some(_) => base_for(path).ok_or_else(|| modeldive_core::Error::new("This transformer file needs its text encoders and VAE: put it beside (or inside) a diffusers SD3 / Flux folder, or name one with MODELDIVE_FLOW_BASE"))?,
        None => path.to_path_buf(),
    };
    let source = modeldive_core::open(&folder)?;
    let merged = crate::sd_lora::Merged::new(source.as_ref(), adapters)?;
    let tcfg = read_json(&folder.join("transformer/config.json"));
    let before = crate::linear::set_widen_budget(0);
    let dit = match &lone {
        Some((s, prefix)) => {
            let m = crate::sd_lora::Merged::new(s.as_ref(), adapters)?;
            Dit::load(&m, prefix, &tcfg)
        }
        None => Dit::load(&merged, "transformer/", &tcfg),
    };
    crate::linear::set_widen_budget(before);
    let dit = dit?;
    let mut p = from_parts(&merged, &folder, dit)?;
    p.lora = merged.applied;
    if lone.is_some() {
        if let Some(f) = p.flow.as_mut() {
            f.transformer_file = Some(path.to_path_buf());
        }
        p.layout = "single file";
        p.folder = path.to_path_buf();
    }
    Ok(p)
}

/// The pipeline around a loaded transformer: text encoders, VAE and scheduler from `folder`.
pub fn from_parts(s: &dyn Source, folder: &Path, dit: Dit) -> Result<Pipeline> {
    let class_name = class_of(folder);
    let family = if dit.kind == DitKind::Flux { Family::Flux } else { Family::Sd3 };
    let vae = Vae::load(s, "vae/", &read_json(&folder.join("vae/config.json")))?;
    let mut text = Vec::new();
    let (t5, t5_bytes) = match family {
        Family::Flux => {
            text.extend(clip_encoder(s, folder, "text_encoder", "tokenizer")?);
            t5_encoder(s, folder, "text_encoder_2", "tokenizer_2")?
        }
        _ => {
            text.extend(clip_encoder(s, folder, "text_encoder", "tokenizer")?);
            text.extend(clip_encoder(s, folder, "text_encoder_2", "tokenizer_2")?);
            t5_encoder(s, folder, "text_encoder_3", "tokenizer_3")?
        }
    };
    if text.is_empty() {
        bail!("No CLIP text encoder in {}", folder.display());
    }
    let sched = FlowConfig::from_json(&read_json(&folder.join("scheduler/scheduler_config.json")))?;
    let sample_size = dit.config.get("sample_size").and_then(Json::as_i64).map_or(128, |v| v as usize);
    let flow = FlowParts { dit, t5, sched, t5_bytes, sample_size, transformer_file: None };
    let mut p = Pipeline {
        folder: folder.to_path_buf(),
        family,
        unet: Unet::placeholder(),
        vae,
        text,
        scheduler: crate::sd_sched::Config::from_json(&Json::object())?,
        force_zeros: false,
        layout: "diffusers folder",
        class_name,
        lora: Default::default(),
        taesd: Default::default(),
        flow: Some(Box::new(flow)),
    };
    p = p.with_taesd_beside();
    Ok(p)
}

fn t5_ids(t5: &T5Text, text: &str, len: usize) -> Result<(Vec<u32>, Vec<String>)> {
    let tok = t5
        .tok
        .as_ref()
        .ok_or_else(|| modeldive_core::Error::new("T5 tokenizer is missing; cannot encode prompt for SD3 / Flux"))?;
    let (mut pieces, mut ids) = tok.encode(text, None);
    let eos = tok.eos;
    let pad = tok.pad;
    if ids.len() > len {
        ids.truncate(len.saturating_sub(1));
        ids.push(eos);
        pieces.truncate(len.saturating_sub(1));
        pieces.push("</s>".into());
    }
    pieces.truncate(ids.len());
    ids.resize(len, pad);
    // SentencePiece's word marker reads as a leading space; a lone marker stays visible.
    let pieces = pieces.iter().map(|p| match p.trim_start_matches('▁') {
        "" => "▁".to_string(),
        s => s.to_string(),
    }).collect();
    Ok((ids, pieces))
}

/// Text states for one prompt: (`tokens × joint_dim`, pooled, readable tokens, tokens counted
/// in the maps).
pub fn encode_text(p: &Pipeline, f: &FlowParts, text: &str, t5_len: usize, no_t5: bool, clip_skip: Option<usize>) -> Result<(Vec<f32>, usize, Vec<f32>, Vec<String>)> {
    let jd = f.dit.joint_dim;
    let t5_states = |pieces: &mut Vec<String>| -> Result<Vec<f32>> {
        match (&f.t5, no_t5) {
            (Some(t5), false) => {
                let (ids, pc) = t5_ids(t5, text, t5_len)?;
                *pieces = pc;
                let st = t5.weights.encode(&ids, false)?.states;
                if st.len() != t5_len * jd {
                    bail!("The T5 encoder is {} wide; the transformer reads {jd}", st.len() / t5_len.max(1));
                }
                Ok(st)
            }
            _ => Ok(vec![0f32; t5_len * jd]),
        }
    };
    match p.family {
        Family::Flux => {
            let te = &p.text[0];
            let (ids, real) = te.ids(text);
            let clip_pieces: Vec<String> = ids[..real].iter().map(|&i| te.tok.display(i)).collect();
            let pooled = te.tower.forward(&ids, |_| {})?.pooled;
            let mut pieces = Vec::new();
            let states = t5_states(&mut pieces)?;
            if pieces.is_empty() {
                pieces = clip_pieces;
            }
            Ok((states, t5_len, pooled, pieces))
        }
        _ => {
            let n = p.text[0].max_len;
            let mut clip = vec![0f32; n * jd];
            let mut pooled = Vec::new();
            let mut pieces = Vec::new();
            let mut off = 0;
            for (k, te) in p.text.iter().enumerate() {
                let (ids, real) = te.ids(text);
                if k == 0 {
                    pieces = ids[..real].iter().map(|&i| te.tok.display(i)).collect();
                }
                let layers = te.tower.layers();
                let st = te.tower.hidden_states(&ids, layers.saturating_sub(1 + clip_skip.unwrap_or(0)), false)?;
                let d = te.tower.hidden;
                if off + d > jd {
                    bail!("The CLIP states ({} wide) do not fit the transformer's {jd}", off + d);
                }
                for t in 0..n.min(te.max_len) {
                    clip[t * jd + off..t * jd + off + d].copy_from_slice(&st[t * d..(t + 1) * d]);
                }
                off += d;
                pooled.extend(te.tower.forward(&ids, |_| {})?.embeds);
            }
            let mut tp = Vec::new();
            clip.extend(t5_states(&mut tp)?);
            Ok((clip, n + t5_len, pooled, pieces))
        }
    }
}

/// A cheap 16-channel latent → RGB approximation for step previews (SD3's published factors;
/// approximate for Flux too).
pub fn latent_rgb16(z: &Map) -> Vec<u8> {
    const F: [[f32; 3]; 16] = [
        [-0.0645, 0.0177, 0.1052],
        [0.0028, 0.0312, 0.0650],
        [0.1848, 0.0762, 0.0360],
        [0.0944, 0.0360, 0.0889],
        [0.0897, 0.0506, -0.0364],
        [-0.0020, 0.1203, 0.0284],
        [0.0855, 0.0118, 0.0283],
        [-0.0539, 0.0658, 0.1047],
        [-0.0057, 0.0116, 0.0700],
        [-0.0412, 0.0281, -0.0039],
        [0.1106, 0.1171, 0.1220],
        [-0.0248, 0.0682, -0.0481],
        [0.0815, 0.0846, 0.1207],
        [-0.0120, -0.0055, -0.0867],
        [-0.0749, -0.0634, -0.0456],
        [-0.1418, -0.1457, -0.1259],
    ];
    let mut out = Vec::with_capacity(z.pixels() * 3);
    for p in 0..z.pixels() {
        let row = &z.data[p * z.c..(p + 1) * z.c];
        for ch in 0..3 {
            let v: f32 = row.iter().take(16).enumerate().map(|(i, x)| x * F[i][ch]).sum();
            out.push((((v + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    out
}

/// Fold one block's image→text maps (`image tokens × all text`) into the step's maps.
fn fold_maps(all: &mut Vec<StageMaps>, native: &mut Vec<StageMaps>, stage: Stage, m: &[f32], gh: usize, gw: usize, nt: usize, keep: usize, grid: (usize, usize), want_native: bool) {
    let k = keep.min(nt).max(1);
    let mut maps = vec![0f32; gh * gw * k];
    for i in 0..gh * gw {
        maps[i * k..(i + 1) * k].copy_from_slice(&m[i * nt..i * nt + k]);
    }
    let cm = CrossMaps { h: gh, w: gw, tokens: k, maps };
    add_maps(all, stage, &cm, grid);
    if want_native {
        add_maps(native, stage, &cm, (gh, gw));
    }
}

/// Run a request. Quantised (GGUF) weights are decoded before each product, as diffusers'
/// GGUF loader computes, rather than multiplied against 8-bit-rounded activations.
pub fn generate(p: &Pipeline, f: &FlowParts, req: &Request, on_step: &mut dyn FnMut(&StepInfo), on_stage: &mut dyn FnMut(usize, Stage)) -> Result<Output> {
    crate::linear::with_exact_quant(|| run(p, f, req, on_step, on_stage))
}

fn run(p: &Pipeline, f: &FlowParts, req: &Request, on_step: &mut dyn FnMut(&StepInfo), on_stage: &mut dyn FnMut(usize, Stage)) -> Result<Output> {
    let step = p.size_step();
    if req.width == 0 || req.height == 0 || !req.width.is_multiple_of(step) || !req.height.is_multiple_of(step) {
        bail!("Width and height must be multiples of {step}");
    }
    if req.mask.is_some() {
        bail!("Inpainting is not supported for SD3 / Flux yet");
    }
    let started = Instant::now();
    let flux = p.family == Family::Flux;
    let t5_len = req.t5_len.unwrap_or(if flux { 512 } else { 256 }).clamp(1, 512);
    let cfg_on = !flux && req.guidance > 1.0;
    let (cond, nt, pooled, pieces) = encode_text(p, f, &req.prompt, t5_len, req.no_t5, req.clip_skip)?;
    let uncond = if cfg_on { Some(encode_text(p, f, &req.negative, t5_len, req.no_t5, req.clip_skip)?) } else { None };
    let text_seconds = started.elapsed().as_secs_f32();
    let c = f.dit.out_channels.min(if flux { f.dit.in_channels / 4 } else { f.dit.in_channels });
    let (lh, lw) = (req.height / p.vae.factor, req.width / p.vae.factor);
    let numel = c * lh * lw;
    let (gh, gw) = (lh / 2, lw / 2);
    let seq = gh * gw;
    let mut sc = f.sched.clone();
    if let Some(s) = req.shift {
        sc.shift = s as f64;
        sc.dynamic = false;
    }
    let mu = if flux || sc.dynamic { Some(calculate_shift(seq, sc.base_seq, sc.max_seq, sc.base_shift, sc.max_shift)) } else { None };
    let sig_in = flux.then(|| (0..req.steps).map(|i| 1.0 + (1.0 / req.steps as f64 - 1.0) * if req.steps > 1 { i as f64 / (req.steps - 1) as f64 } else { 0.0 }).collect());
    let mut sched = FlowScheduler::new(sc, req.steps, sig_in, mu)?;
    let mut gen = TorchGen::new(req.seed);
    let mut x: Vec<f32> = match &req.init {
        Some((w, h, rgb)) => {
            if *w != req.width || *h != req.height || rgb.len() != w * h * 3 {
                bail!("The starting picture must be {}×{}", req.width, req.height);
            }
            let mut img = Map::new(3, *h, *w);
            for (o, v) in img.data.iter_mut().zip(rgb) {
                *o = *v as f32 / 255.0 * 2.0 - 1.0;
            }
            let init = p.encode_sample(&img, &mut gen)?;
            sched.start_at(req.strength);
            if sched.steps() == 0 {
                bail!("Strength {} leaves no steps to run", req.strength);
            }
            let noise = gen.randn(numel);
            sched.scale_noise(&init, &noise, 0)
        }
        None => match &req.latents {
            Some(l) if l.len() == numel => l.clone(),
            Some(l) => bail!("The starting latents have {} values; {numel} are needed", l.len()),
            None => gen.randn(numel),
        },
    };
    let total = sched.steps();
    let grid = {
        let g = gh.min(24);
        (g, ((g * gw) as f32 / gh.max(1) as f32).round().max(1.0) as usize)
    };
    let ids = crate::sd_dit::image_ids(gh, gw);
    let guidance = f.dit.guidance.as_ref().map(|_| req.guidance * 1000.0);
    let keep = if flux { pieces.len() } else { pieces.len() };
    let mut step_time = 0f32;
    for i in 0..total {
        crate::stop::check()?;
        let t0 = Instant::now();
        let t = sched.timesteps[i];
        let mut maps: Vec<StageMaps> = Vec::new();
        let mut native: Vec<StageMaps> = Vec::new();
        let mut stats: Vec<StageTime> = Vec::new();
        let run = |states: &[f32], n_txt: usize, pooled: &[f32], want: bool, collect: &mut dyn FnMut(&BlockEvent)| -> Result<Vec<f32>> {
            if flux {
                let tok = crate::sd_dit::pack(&x, c, lh, lw);
                let tm = (t / 1000.0) * 1000.0;
                let v = f.dit.forward_flux(&tok, seq, &ids, tm, guidance, states, n_txt, pooled, want, collect)?;
                Ok(crate::sd_dit::unpack(&v, c, lh, lw))
            } else {
                let xin = Map::from_planar(c, lh, lw, &x);
                Ok(f.dit.forward_sd3(&xin, t, states, n_txt, pooled, want, collect)?.to_planar())
            }
        };
        let want_cond = req.maps && !(req.map_uncond && cfg_on);
        let nblocks = f.dit.joint.len();
        let mut on_block = |e: &BlockEvent| {
            let stage = if e.single { Stage::Single(e.index - nblocks) } else { Stage::Block(e.index) };
            if let Some(m) = e.maps {
                fold_maps(&mut maps, &mut native, stage, m, gh, gw, nt, keep, grid, req.native_maps);
            }
            stats.push(StageTime { stage, stat: StageStat { h: gh, w: gw, c: f.dit.inner, magnitude: e.img_mag }, seconds: e.seconds });
            on_stage(i, stage);
        };
        let vc = run(&cond, nt, &pooled, want_cond, &mut on_block)?;
        let mut guided_info = None;
        let v = match &uncond {
            Some((u, un_t, up, _)) => {
                let mut on_u = |e: &BlockEvent| {
                    if let (Some(m), true) = (e.maps, req.maps && req.map_uncond) {
                        let stage = if e.single { Stage::Single(e.index - nblocks) } else { Stage::Block(e.index) };
                        fold_maps(&mut maps, &mut native, stage, m, gh, gw, *un_t, keep, grid, req.native_maps);
                    }
                };
                let vu = run(u, *un_t, up, req.maps && req.map_uncond, &mut on_u)?;
                if req.maps {
                    let plane = lh * lw;
                    let mean = |v: &[f32]| v.iter().map(|x| x.abs() as f64).sum::<f64>() as f32 / v.len().max(1) as f32;
                    let gap = vc.iter().zip(&vu).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() as f32 / vc.len().max(1) as f32;
                    guided_info = Some(Guided { cond: vc[..plane].to_vec(), uncond: vu[..plane].to_vec(), cond_mag: mean(&vc), uncond_mag: mean(&vu), gap });
                }
                vu.iter().zip(&vc).map(|(u, cc)| u + req.guidance * (cc - u)).collect()
            }
            None => vc,
        };
        let noise = if sched.config.stochastic { Some(gen.randn(numel)) } else { None };
        let (prev, x0) = sched.step(&v, &x, i, noise.as_deref());
        let before = Map::from_planar(c, lh, lw, &x);
        let (s, sn) = (sched.sigmas[i], sched.sigmas[i + 1]);
        // x + (σ' − σ)·v with v = (x − clean) / σ, or fresh noise around the clean estimate.
        let next = if noise.is_some() { Some([0.0, 1.0 - sn]) } else { (s > 1e-12).then(|| [sn / s, 1.0 - sn / s]) };
        let rule = Some(crate::sd_sched::Rule { clean: [1.0, -s], next, noise: if noise.is_some() { sn } else { 0.0 } });
        x = prev;
        let secs = t0.elapsed().as_secs_f32();
        step_time += secs;
        let denoised = Map::from_planar(c, lh, lw, &x0);
        let preview = match req.preview {
            Preview::None => None,
            Preview::Vae => {
                let img = p.vae.decode(&denoised, req.tile)?;
                Some((img.w, img.h, to_rgb8(&img)))
            }
            Preview::Taesd => match p.taesd_model() {
                Some(t) => {
                    let img = t.decode(&denoised)?;
                    Some((img.w, img.h, to_rgb8(&img)))
                }
                None => Some((lw, lh, latent_rgb16(&denoised))),
            },
            Preview::Approx => Some((lw, lh, latent_rgb16(&denoised))),
        };
        on_step(&StepInfo {
            index: i,
            total,
            timestep: t,
            sigma: sched.sigmas[i],
            latent: Map::from_planar(c, lh, lw, &x),
            noise: Map::from_planar(c, lh, lw, &v),
            denoised,
            before,
            rule,
            preview,
            maps,
            grid,
            stages: stats,
            native,
            guided: guided_info,
            seconds: secs,
        });
    }
    let latent = Map::from_planar(c, lh, lw, &x);
    let d0 = Instant::now();
    let img = p.vae.decode(&latent, req.tile)?;
    let decode_seconds = d0.elapsed().as_secs_f32();
    Ok(Output { width: img.w, height: img.h, rgb: to_rgb8(&img), latent, tokens: pieces, step_seconds: step_time / total.max(1) as f32, decode_seconds, text_seconds })
}

/// One part of a pipeline on disk: (component, parameters, bytes as stored).
pub struct Component {
    pub name: String,
    pub params: u64,
    pub bytes: u64,
}

/// The parts of an SD3 / Flux pipeline from the tensor list alone (nothing loaded): the
/// transformer, each text encoder and the VAE, with their parameter counts.
pub fn components(s: &dyn Source) -> Vec<Component> {
    let mut out: Vec<Component> = Vec::new();
    for t in s.tensors() {
        let name = match t.name.split_once('/') {
            Some((sub, _)) => sub.to_string(),
            None => "transformer".to_string(),
        };
        let params: u64 = t.shape.iter().product::<u64>().max(1);
        match out.iter_mut().find(|c| c.name == name) {
            Some(c) => {
                c.params += params;
                c.bytes += t.nbytes;
            }
            None => out.push(Component { name, params, bytes: t.nbytes }),
        }
    }
    out.retain(|c| c.name.starts_with("transformer") || c.name.starts_with("text_encoder") || c.name == "vae");
    out.sort_by_key(|c| std::cmp::Reverse(c.params));
    out
}

/// Bytes per parameter of the precisions a transformer can be stored in (GGUF block sizes
/// included), largest first.
pub const PRECISIONS: [(&str, f64); 6] = [("float32", 4.0), ("bf16 / fp16", 2.0), ("Q8_0", 34.0 / 32.0), ("Q6_K", 210.0 / 256.0), ("Q5_K", 176.0 / 256.0), ("Q4_K", 144.0 / 256.0)];

/// The largest precision at which `params` transformer weights plus `rest` bytes (text
/// encoders, VAE, working memory) fit in `budget` bytes.
pub fn fitting_precision(params: u64, rest: u64, budget: u64) -> Option<(&'static str, u64)> {
    PRECISIONS.iter().skip(1).find_map(|&(n, b)| {
        let size = (params as f64 * b) as u64;
        (size + rest <= budget).then_some((n, size))
    })
}

/// Prompt pieces in the order the attention maps list them (CLIP's for SD3, T5's for Flux).
pub fn prompt_tokens(p: &Pipeline, text: &str) -> Vec<String> {
    match (&p.flow, p.family) {
        (Some(f), Family::Flux) => match &f.t5 {
            Some(t5) => t5_ids(t5, text, 512).map(|(_, p)| p).unwrap_or_default(),
            None => Vec::new(),
        },
        _ => {
            let te = &p.text[0];
            let (ids, real) = te.ids(text);
            ids[..real].iter().map(|&i| te.tok.display(i)).collect()
        }
    }
}
