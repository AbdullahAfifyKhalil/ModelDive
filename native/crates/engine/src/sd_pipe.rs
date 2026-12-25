//! Stable Diffusion pipelines (1.x, 2.x, XL): text to image and image to image, the way
//! diffusers runs them — CLIP text conditioning (with `clip_skip`, SDXL's two encoders and
//! pooled text), seeded torch noise, a sampler, classifier-free guidance (with rescale), the
//! VAE. Every step reports the latent, the guided noise, the clean-latent estimate, a preview
//! and (optionally) cross-attention maps per prompt token.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use modeldive_core::{bail, Json, Result, Source};

use crate::clip_text::TextTower;
use crate::clip_tok::ClipBpe;
use crate::sd_attn::CrossMaps;
use crate::sd_nn::{has, Map};
use crate::sd_rng::TorchGen;
use crate::sd_sched::{Config as SchedConfig, Kind, Scheduler};
use crate::sd_unet::{Added, Stage, Unet};
use crate::sd_vae::{latent_rgb, to_rgb8, Vae};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Sd1,
    Sd2,
    Sdxl,
    /// Stable Diffusion 3 / 3.5 (MMDiT, rectified flow).
    Sd3,
    /// Flux.1 dev / schnell (double- and single-stream transformer, rectified flow).
    Flux,
}

impl Family {
    pub fn label(self) -> &'static str {
        match self {
            Family::Sd1 => "Stable Diffusion 1.x",
            Family::Sd2 => "Stable Diffusion 2.x",
            Family::Sdxl => "Stable Diffusion XL",
            Family::Sd3 => "Stable Diffusion 3",
            Family::Flux => "Flux.1",
        }
    }

    /// A rectified-flow transformer pipeline (SD3, Flux) rather than a UNet one.
    pub fn is_flow(self) -> bool {
        matches!(self, Family::Sd3 | Family::Flux)
    }
}

pub struct TextEncoder {
    pub tower: TextTower,
    pub tok: ClipBpe,
    pub pad: u32,
    pub max_len: usize,
    pub with_projection: bool,
}

impl TextEncoder {
    pub fn ids(&self, text: &str) -> (Vec<u32>, usize) {
        let mut ids = self.tok.encode(text, self.max_len);
        let real = ids.len();
        ids.resize(self.max_len, self.pad);
        (ids, real)
    }
}

pub struct Pipeline {
    pub folder: PathBuf,
    pub family: Family,
    pub unet: Unet,
    pub vae: Vae,
    pub text: Vec<TextEncoder>,
    pub scheduler: SchedConfig,
    pub force_zeros: bool,
    /// Where the weights came from ("diffusers folder" or "single file").
    pub layout: &'static str,
    pub class_name: String,
    /// LoRA adapters merged at load time, and the weights they changed.
    pub lora: crate::sd_lora::Applied,
    /// A TAESD for fast previews: found beside the model at load, or set with `set_taesd`.
    pub taesd: std::sync::Mutex<Option<(PathBuf, Arc<crate::sd_taesd::Taesd>)>>,
    /// SD3 / Flux: the transformer, the T5 encoder and the flow scheduler (`unet` is then an
    /// empty placeholder).
    pub flow: Option<Box<crate::sd_flowpipe::FlowParts>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preview {
    None,
    /// A fixed 4 → 3 linear map of the clean-latent estimate (cheap, approximate colours).
    Approx,
    /// The VAE decode of the clean-latent estimate (exact, slow).
    Vae,
    /// TAESD's decode of the clean-latent estimate (near-exact, fast); falls back to `Approx`
    /// when no TAESD is set.
    Taesd,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: String,
    pub negative: String,
    pub steps: usize,
    pub guidance: f32,
    pub rescale: f32,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub scheduler: Option<Kind>,
    pub karras: Option<bool>,
    pub clip_skip: Option<usize>,
    /// Image to image: an RGB picture (already the output size) and the strength.
    pub init: Option<(usize, usize, Vec<u8>)>,
    pub strength: f32,
    pub preview: Preview,
    pub maps: bool,
    /// Cross-attention maps of one head (None: every head averaged).
    pub map_head: Option<usize>,
    /// Maps from the unconditional (negative prompt) pass instead of the conditional one.
    pub map_uncond: bool,
    /// Also hand back each stage's maps at the stage's own resolution (`StepInfo::native`).
    pub native_maps: bool,
    /// Tiled VAE decode, in latent pixels per tile.
    pub tile: Option<usize>,
    /// Starting latents (NCHW) instead of seeded noise.
    pub latents: Option<Vec<f32>>,
    /// Inpainting: one value per output pixel, ≥ 0.5 where the picture is repainted (needs `init`).
    pub mask: Option<Vec<f32>>,
    /// SD3 / Flux: T5 tokens read (SD3 256, Flux 512 by default).
    pub t5_len: Option<usize>,
    /// SD3 / Flux: leave the T5 encoder out (zero states, as diffusers does without it).
    pub no_t5: bool,
    /// SD3 / Flux: the flow scheduler's shift instead of the model's (static shift only).
    pub shift: Option<f32>,
}

impl Default for Request {
    fn default() -> Request {
        Request {
            prompt: String::new(),
            negative: String::new(),
            steps: 20,
            guidance: 7.5,
            rescale: 0.0,
            width: 512,
            height: 512,
            seed: 0,
            scheduler: None,
            karras: None,
            clip_skip: None,
            init: None,
            strength: 0.75,
            preview: Preview::Approx,
            maps: false,
            map_head: None,
            map_uncond: false,
            native_maps: false,
            tile: None,
            latents: None,
            mask: None,
            t5_len: None,
            no_t5: false,
            shift: None,
        }
    }
}

/// Cross-attention of one UNet stage, resampled to the map grid and averaged over its blocks.
#[derive(Debug, Clone)]
pub struct StageMaps {
    pub stage: Stage,
    /// Source resolution.
    pub h: usize,
    pub w: usize,
    /// `grid_h × grid_w × tokens`.
    pub maps: Vec<f32>,
}

/// One UNet stage of the conditional pass: its output summary and how long it took.
#[derive(Debug, Clone, Copy)]
pub struct StageTime {
    pub stage: Stage,
    pub stat: crate::sd_unet::StageStat,
    pub seconds: f32,
}

/// How the two predictions met under guidance (channel 0 of each, latent grid; and their
/// mean absolute values over every channel).
#[derive(Debug, Clone)]
pub struct Guided {
    pub cond: Vec<f32>,
    pub uncond: Vec<f32>,
    pub cond_mag: f32,
    pub uncond_mag: f32,
    /// Mean |cond − uncond|: the part guidance amplifies.
    pub gap: f32,
}

#[derive(Debug, Clone)]
pub struct StepInfo {
    pub index: usize,
    pub total: usize,
    pub timestep: f32,
    pub sigma: f32,
    pub latent: Map,
    pub noise: Map,
    pub denoised: Map,
    /// The sample before the step, and how the step blends its values.
    pub before: Map,
    pub rule: Option<crate::sd_sched::Rule>,
    /// Preview pixels (RGB8) and their size.
    pub preview: Option<(usize, usize, Vec<u8>)>,
    pub maps: Vec<StageMaps>,
    pub grid: (usize, usize),
    /// The conditional pass's stages in order (empty when the UNet did not report them).
    pub stages: Vec<StageTime>,
    pub guided: Option<Guided>,
    /// With `native_maps`: each stage's maps on its own `h × w` grid (`maps` is `h·w × tokens`).
    pub native: Vec<StageMaps>,
    pub seconds: f32,
}

#[derive(Debug, Clone)]
pub struct Output {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub latent: Map,
    /// Prompt tokens as read (for the attention maps), without padding.
    pub tokens: Vec<String>,
    pub step_seconds: f32,
    pub decode_seconds: f32,
    pub text_seconds: f32,
}

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

fn pad_id(folder: &Path, tok: &ClipBpe) -> u32 {
    for f in ["special_tokens_map.json", "tokenizer_config.json"] {
        let j = read_json(&folder.join(f));
        let pad = j.get("pad_token").and_then(|p| p.as_str().map(str::to_string).or_else(|| p.get("content").and_then(Json::as_str).map(str::to_string)));
        if let Some(p) = pad {
            if let Some(id) = tok.id(&p) {
                return id;
            }
        }
    }
    tok.eos
}

/// Whether a folder is a Stable Diffusion pipeline this runner reads.
pub fn supports(folder: &Path) -> bool {
    let idx = read_json(&folder.join("model_index.json"));
    let class = idx.get("_class_name").and_then(Json::as_str).unwrap_or("");
    class.starts_with("StableDiffusion") && !class.contains('3') && folder.join("unet").is_dir() && folder.join("vae").is_dir() || crate::sd_ldm::is_checkpoint(folder) || crate::sd_flowpipe::supports(folder)
}

impl Pipeline {
    pub fn open(path: &Path) -> Result<Pipeline> {
        Pipeline::open_with(path, &[])
    }

    /// Opens the pipeline with LoRA adapters merged into its weights.
    pub fn open_with(path: &Path, adapters: &[crate::sd_lora::Adapter]) -> Result<Pipeline> {
        if crate::sd_flowpipe::supports(path) {
            return crate::sd_flowpipe::open(path, adapters);
        }
        if crate::sd_ldm::is_checkpoint(path) {
            return crate::sd_ldm::open_with(path, adapters);
        }
        let source = modeldive_core::open(path)?;
        let merged = crate::sd_lora::Merged::new(source.as_ref(), adapters)?;
        let mut p = Pipeline::from_source(&merged, path)?;
        p.lora = merged.applied;
        Ok(p)
    }

    pub fn from_source(s: &dyn Source, folder: &Path) -> Result<Pipeline> {
        let idx = read_json(&folder.join("model_index.json"));
        let class_name = idx.get("_class_name").and_then(Json::as_str).unwrap_or("StableDiffusionPipeline").to_string();
        let ucfg = read_json(&folder.join("unet/config.json"));
        let vcfg = read_json(&folder.join("vae/config.json"));
        let unet = load_unet(s, &ucfg)?;
        let vae = Vae::load(s, "vae/", &vcfg)?;
        let mut text = Vec::new();
        for (sub, tsub) in [("text_encoder", "tokenizer"), ("text_encoder_2", "tokenizer_2")] {
            // transformers 5 saves CLIPTextModel without the `text_model.` level.
            let prefix = if has(s, &format!("{sub}/text_model.embeddings.token_embedding.weight")) {
                format!("{sub}/text_model.")
            } else if has(s, &format!("{sub}/embeddings.token_embedding.weight")) {
                format!("{sub}/")
            } else {
                continue;
            };
            let tc = read_json(&folder.join(sub).join("config.json"));
            let proj = format!("{sub}/text_projection.weight");
            let with_projection = has(s, &proj);
            let tower = TextTower::hf(s, &tc, &prefix, false, Some(&proj))?;
            let tf = folder.join(tsub);
            let tok = ClipBpe::open(&tf)?;
            let pad = pad_id(&tf, &tok);
            let max_len = read_json(&tf.join("tokenizer_config.json")).get("model_max_length").and_then(Json::as_f64).filter(|&v| v > 0.0 && v < 1e6).map_or(77, |v| v as usize).min(tower.context);
            text.push(TextEncoder { tower, tok, pad, max_len, with_projection });
        }
        if text.is_empty() {
            bail!("No CLIP text encoder in {}", folder.display());
        }
        let scheduler = SchedConfig::from_json(&read_json(&folder.join("scheduler/scheduler_config.json")))?;
        let family = if unet.add.is_some() || text.len() == 2 {
            Family::Sdxl
        } else if scheduler.prediction == crate::sd_sched::Prediction::V || unet.cross_dim == 1024 {
            Family::Sd2
        } else {
            Family::Sd1
        };
        let force_zeros = read_json(&folder.join("model_index.json")).get("force_zeros_for_empty_prompt").and_then(Json::as_bool).unwrap_or(family == Family::Sdxl);
        Ok(Pipeline { folder: folder.to_path_buf(), family, unet, vae, text, scheduler, force_zeros, layout: "diffusers folder", class_name, lora: Default::default(), taesd: Default::default(), flow: None }.with_taesd_beside())
    }

    /// Picture pixels per latent pixel, and the multiple sizes must be.
    pub fn size_step(&self) -> usize {
        if let Some(f) = &self.flow {
            // SD3 patches the latent 2×2; Flux packs 2×2 latent pixels per token.
            return self.vae.factor * f.dit.patch.max(2);
        }
        self.vae.factor * (1 << self.unet.downsamples())
    }

    pub fn native_size(&self) -> usize {
        if let Some(f) = &self.flow {
            return f.native_size(self.vae.factor);
        }
        let s = self.unet.config.get("sample_size").and_then(Json::as_i64).unwrap_or(64) as usize;
        s * self.vae.factor
    }

    pub fn weight_bytes(&self) -> (usize, usize, usize) {
        if let Some(f) = &self.flow {
            let clip: usize = self.text.iter().map(|t| t.tower.hidden * t.tower.hidden * 12 * t.tower.layers() * 2).sum();
            return (f.dit.bytes(), self.vae.bytes(), clip + f.t5_bytes);
        }
        let text = self.text.iter().map(|t| t.tower.hidden * t.tower.hidden * 12 * t.tower.layers() * 2).sum();
        (self.unet.bytes(), self.vae.bytes(), text)
    }

    /// Peak working memory (bytes) for a picture: UNet activations at the latent size plus
    /// the VAE decode, which is the largest stage.
    pub fn work_bytes(&self, width: usize, height: usize, tile: Option<usize>) -> usize {
        if let Some(f) = &self.flow {
            return f.work_bytes(&self.vae, width, height, tile);
        }
        let (lh, lw) = (height / self.vae.factor, width / self.vae.factor);
        let (th, tw) = match tile {
            Some(t) => (lh.min(t), lw.min(t)),
            None => (lh, lw),
        };
        // Calibrated on SD 1.5 (measured peak footprint minus the weights, 2026-11-13): 0.34,
        // 0.91 and 1.92 GB at 256, 384 and 512 px. Per latent pixel: the UNet's skip maps,
        // column matrices and feed-forward buffers (linear) and the self-attention score
        // blocks (quadratic up to 64×64 latents, where the blocked attention stops growing that
        // way: 768 px measured 2.56 GB); kept above the measurements with room to spare.
        let widest = self.unet.conv_in.cout * 3;
        let n = lh * lw;
        let unet = n * widest * 4 * 96 + n * n.min(4096) * 48 + (64 << 20);
        unet.max(self.vae.decode_peak(th, tw) + n * widest * 4 * 24)
    }

    /// Text states for one prompt: (`tokens × cross_dim`, pooled, readable tokens).
    pub fn encode_text(&self, text: &str, clip_skip: Option<usize>, zeros: bool) -> Result<(Vec<f32>, Vec<f32>, Vec<String>)> {
        let mut parts: Vec<Vec<f32>> = Vec::new();
        let mut pooled = Vec::new();
        let mut pieces = Vec::new();
        let n = self.text[0].max_len;
        for (k, te) in self.text.iter().enumerate() {
            let (ids, real) = te.ids(text);
            if k == 0 {
                pieces = ids[..real].iter().map(|&i| te.tok.display(i)).collect();
            }
            let layers = te.tower.layers();
            let states = if self.family == Family::Sdxl {
                te.tower.hidden_states(&ids, layers.saturating_sub(1 + clip_skip.unwrap_or(0)), false)?
            } else {
                te.tower.hidden_states(&ids, layers.saturating_sub(clip_skip.unwrap_or(0)), true)?
            };
            parts.push(states);
            if te.with_projection {
                pooled = te.tower.forward(&ids, |_| {})?.embeds;
            }
        }
        let width: usize = self.text.iter().map(|t| t.tower.hidden).sum();
        let mut out = vec![0f32; n * width];
        let mut off = 0;
        for (te, st) in self.text.iter().zip(&parts) {
            let d = te.tower.hidden;
            for t in 0..n {
                out[t * width + off..t * width + off + d].copy_from_slice(&st[t * d..(t + 1) * d]);
            }
            off += d;
        }
        if zeros {
            out.iter_mut().for_each(|v| *v = 0.0);
            pooled.iter_mut().for_each(|v| *v = 0.0);
        }
        Ok((out, pooled, pieces))
    }

    /// Run a request. `on_step` hears every finished step; `on_stage` every UNet stage.
    pub fn generate(&self, req: &Request, on_step: &mut dyn FnMut(&StepInfo), on_stage: &mut dyn FnMut(usize, Stage)) -> Result<Output> {
        if let Some(f) = &self.flow {
            return crate::sd_flowpipe::generate(self, f, req, on_step, on_stage);
        }
        let step = self.size_step();
        if req.width == 0 || req.height == 0 || !req.width.is_multiple_of(step) || !req.height.is_multiple_of(step) {
            bail!("Width and height must be multiples of {step}");
        }
        let started = Instant::now();
        let mut cfg = match req.scheduler {
            Some(k) => self.scheduler.with_kind(k),
            None => self.scheduler.clone(),
        };
        if let Some(k) = req.karras {
            cfg.karras = k;
        }
        let lcm_embed = self.unet.cond_proj.is_some();
        let cfg_on = req.guidance > 1.0 && !lcm_embed;
        let tokens = self.text[0].max_len;
        let (cond, pooled, pieces) = self.encode_text(&req.prompt, req.clip_skip, false)?;
        let neg_zeros = self.family == Family::Sdxl && self.force_zeros && req.negative.is_empty();
        let uncond = if cfg_on { Some(self.encode_text(&req.negative, req.clip_skip, neg_zeros)?) } else { None };
        let text_seconds = started.elapsed().as_secs_f32();
        let guidance_embed = lcm_embed.then(|| {
            let dim = self.unet.cond_proj.as_ref().map_or(256, |c| c.cols);
            let w = (req.guidance - 1.0) * 1000.0;
            let half = dim / 2;
            let e = (10000f32).ln() / (half as f32 - 1.0);
            let f: Vec<f32> = (0..half).map(|i| w * (i as f32 * -e).exp()).collect();
            let mut v: Vec<f32> = f.iter().map(|x| x.sin()).chain(f.iter().map(|x| x.cos())).collect();
            v.resize(dim, 0.0);
            v
        });
        let (lh, lw) = (req.height / self.vae.factor, req.width / self.vae.factor);
        // A 9-channel inpainting UNet reads the latent, the mask and the masked picture's latent.
        let nine = self.unet.in_channels == 9;
        if nine && req.mask.is_none() {
            bail!("This is an inpainting UNet: give a starting picture and a mask");
        }
        if req.mask.is_some() && req.init.is_none() {
            bail!("Inpainting needs a starting picture as well as the mask");
        }
        let lc = if nine { 4 } else { self.unet.in_channels };
        let numel = lc * lh * lw;
        let mut gen = TorchGen::new(req.seed);
        let mut sched = Scheduler::new(cfg, req.steps)?;
        let time_ids = [req.height as f32, req.width as f32, 0.0, 0.0, req.height as f32, req.width as f32];
        let mut inpaint: Option<Inpaint> = None;
        let mut x: Vec<f32> = match &req.init {
            Some((w, h, rgb)) => {
                if *w != req.width || *h != req.height || rgb.len() != w * h * 3 {
                    bail!("The starting picture must be {}×{}", req.width, req.height);
                }
                let mut img = Map::new(3, *h, *w);
                for (o, v) in img.data.iter_mut().zip(rgb) {
                    *o = *v as f32 / 255.0 * 2.0 - 1.0;
                }
                let full = req.mask.is_some() && req.strength >= 1.0;
                // diffusers encodes the picture first (one draw from the generator) unless a
                // 9-channel UNet starts from pure noise.
                let init = if nine && full { None } else { Some(self.encode_sample(&img, &mut gen)?) };
                sched.start_at(req.strength);
                if sched.steps() == 0 {
                    bail!("Strength {} leaves no steps to run", req.strength);
                }
                let noise = gen.randn(numel);
                let x = match (&init, full) {
                    (Some(i), false) => sched.add_noise(i, &noise, 0),
                    _ => noise.iter().map(|v| v * sched.init_noise_sigma).collect(),
                };
                if let Some(mask) = &req.mask {
                    if mask.len() != w * h {
                        bail!("The mask must be {}×{}", req.width, req.height);
                    }
                    let keep: Vec<bool> = mask.iter().map(|&m| m < 0.5).collect();
                    let mut masked = img.clone();
                    for (p, k) in masked.data.chunks_mut(3).zip(&keep) {
                        if !k {
                            p.fill(0.0);
                        }
                    }
                    let masked = self.encode_sample(&masked, &mut gen)?;
                    // Nearest-neighbour resize to the latent grid, as torch's interpolate does.
                    let f = self.vae.factor;
                    let small: Vec<f32> = (0..lh * lw).map(|i| if keep[(i / lw) * f * w + (i % lw) * f] { 0.0 } else { 1.0 }).collect();
                    inpaint = Some(Inpaint { mask: small, masked, init, noise });
                }
                x
            }
            None => {
                let base = match &req.latents {
                    Some(l) if l.len() == numel => l.clone(),
                    Some(l) => bail!("The starting latents have {} values; {numel} are needed", l.len()),
                    None => gen.randn(numel),
                };
                base.iter().map(|v| v * sched.init_noise_sigma).collect()
            }
        };
        let total = sched.steps();
        let mut step_time = 0f32;
        let grid = {
            let gh = lh.min(24);
            (gh, ((gh * lw) as f32 / lh as f32).round().max(1.0) as usize)
        };
        for i in 0..total {
            crate::stop::check()?;
            let t0 = Instant::now();
            let t = sched.timesteps[i];
            let mut uncond_dir: Option<Guided> = None;
            let mut scaled = sched.scale_input(&x, i);
            if let (true, Some(ip)) = (nine, &inpaint) {
                scaled.extend_from_slice(&ip.mask);
                scaled.extend_from_slice(&ip.masked);
            }
            let xin = Map::from_planar(self.unet.in_channels, lh, lw, &scaled);
            let mut maps: Vec<StageMaps> = Vec::new();
            let mut native: Vec<StageMaps> = Vec::new();
            let pick = req.maps.then_some(req.map_head.unwrap_or(crate::sd_attn::ALL_HEADS));
            // Which pass hands back the maps (no unconditional pass without guidance).
            let (cond_maps, uncond_maps) = if req.map_uncond && cfg_on { (None, pick) } else { (pick, None) };
            let mut stats: Vec<StageTime> = Vec::new();
            let mut lap = Instant::now();
            let added_c = Added { text_embeds: &pooled, time_ids: &time_ids };
            let added = (self.family == Family::Sdxl).then_some(&added_c);
            let mut collect = |stage: Stage, m: Option<CrossMaps>, st: Option<crate::sd_unet::StageStat>| {
                if let Some(m) = m {
                    add_maps(&mut maps, stage, &m, grid);
                    if req.native_maps {
                        add_maps(&mut native, stage, &m, (m.h, m.w));
                    }
                }
                if let Some(st) = st {
                    let now = Instant::now();
                    stats.push(StageTime { stage, stat: st, seconds: now.duration_since(lap).as_secs_f32() });
                    lap = now;
                    on_stage(i, stage);
                }
            };
            let cond_out = self.unet.forward(&xin, t, &cond, tokens, added, guidance_embed.as_deref(), cond_maps, &mut collect)?;
            let noise = match &uncond {
                Some((u, up, _)) => {
                    let added_u = Added { text_embeds: up, time_ids: &time_ids };
                    let added = (self.family == Family::Sdxl).then_some(&added_u);
                    let un = self.unet.forward(&xin, t, u, tokens, added, None, uncond_maps, &mut |stage, m, _| {
                        if let Some(m) = m {
                            add_maps(&mut maps, stage, &m, grid);
                            if req.native_maps {
                                add_maps(&mut native, stage, &m, (m.h, m.w));
                            }
                        }
                    })?;
                    let text = cond_out.to_planar();
                    let un = un.to_planar();
                    if req.maps {
                        let plane = lh * lw;
                        let mean = |v: &[f32]| v.iter().map(|x| x.abs() as f64).sum::<f64>() as f32 / v.len().max(1) as f32;
                        let gap = text.iter().zip(&un).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() as f32 / text.len().max(1) as f32;
                        uncond_dir = Some(Guided { cond: text[..plane].to_vec(), uncond: un[..plane].to_vec(), cond_mag: mean(&text), uncond_mag: mean(&un), gap });
                    }
                    let mut g: Vec<f32> = un.iter().zip(&text).map(|(u, c)| u + req.guidance * (c - u)).collect();
                    if req.rescale > 0.0 && !g.is_empty() && !text.is_empty() {
                        let std = |v: &[f32]| {
                            let m = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
                            (v.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt()
                        };
                        let sg = std(&g);
                        if sg > 1e-8 && sg.is_finite() {
                            let ratio = (std(&text) / sg) as f32;
                            if ratio.is_finite() {
                                g = g.iter().map(|v| req.rescale * v * ratio + (1.0 - req.rescale) * v).collect();
                            }
                        }
                    }
                    g
                }
                None => cond_out.to_planar(),
            };
            let rule = sched.rule().filter(|_| inpaint.is_none());
            let out = sched.step(&noise, &x, &mut gen)?;
            let before = Map::from_planar(lc, lh, lw, &x);
            x = out.prev;
            // A standard UNet inpaints by putting the (re-noised) picture back outside the mask.
            if let (false, Some(Inpaint { mask, init: Some(init), noise: n0, .. })) = (nine, &inpaint) {
                sched.inpaint_blend(&mut x, init, n0, mask, i);
            }
            let secs = t0.elapsed().as_secs_f32();
            step_time += secs;
            let denoised = Map::from_planar(lc, lh, lw, &out.denoised);
            let preview = match req.preview {
                Preview::None => None,
                Preview::Approx => Some((lw, lh, latent_rgb(&denoised, self.family == Family::Sdxl))),
                Preview::Vae => {
                    let img = self.vae.decode(&denoised, req.tile)?;
                    Some((img.w, img.h, to_rgb8(&img)))
                }
                Preview::Taesd => match self.taesd_model() {
                    Some(t) => {
                        let img = t.decode(&denoised)?;
                        Some((img.w, img.h, to_rgb8(&img)))
                    }
                    None => Some((lw, lh, latent_rgb(&denoised, self.family == Family::Sdxl))),
                },
            };
            on_step(&StepInfo {
                index: i,
                total,
                timestep: t,
                sigma: sched.sigma_at(i),
                latent: Map::from_planar(lc, lh, lw, &x),
                noise: Map::from_planar(lc, lh, lw, &noise),
                denoised,
                before,
                rule,
                preview,
                maps,
                grid,
                stages: stats,
                native,
                guided: uncond_dir,
                seconds: secs,
            });
        }
        // LCM's output is the last clean estimate (equal to the final sample).
        let latent = Map::from_planar(lc, lh, lw, &x);
        let d0 = Instant::now();
        let img = self.vae.decode(&latent, req.tile)?;
        let decode_seconds = d0.elapsed().as_secs_f32();
        Ok(Output { width: img.w, height: img.h, rgb: to_rgb8(&img), latent, tokens: pieces, step_seconds: step_time / total.max(1) as f32, decode_seconds, text_seconds })
    }
}

/// Memory the caller says is free for the UNet's weights as f32 (0 = keep them 16-bit and
/// memory-mapped). Set from the system's available memory by the CLI and the app.
static WEIGHT_MEMORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Allow the next loads to widen the UNet's 16-bit weights to owned f32 when `available` bytes
/// are free: kept is everything above 3 GB for the run's work and the rest of the system.
/// `MODELDIVE_SD_WIDEN=0` turns it off.
pub fn set_available_memory(available: u64) {
    let off = std::env::var("MODELDIVE_SD_WIDEN").is_ok_and(|v| v == "0");
    let budget = if off { 0 } else { available.saturating_sub(3 << 30) };
    WEIGHT_MEMORY.store(budget, std::sync::atomic::Ordering::SeqCst);
}

/// Load the UNet, widening its 16-bit weights to f32 at load while the memory budget lasts
/// (no page-ins or per-use conversion during the steps); the rest stay mapped.
pub fn load_unet(s: &dyn Source, ucfg: &Json) -> Result<Unet> {
    struct BudgetGuard(u64);
    impl Drop for BudgetGuard {
        fn drop(&mut self) {
            crate::linear::set_widen_budget(self.0);
        }
    }
    let _guard = BudgetGuard(crate::linear::set_widen_budget(WEIGHT_MEMORY.load(std::sync::atomic::Ordering::SeqCst)));
    Unet::load(s, "unet/", ucfg)
}

struct Inpaint {
    /// Latent-grid mask, 1 where repainted.
    mask: Vec<f32>,
    masked: Vec<f32>,
    init: Option<Vec<f32>>,
    noise: Vec<f32>,
}

impl Pipeline {
    /// A sample from the VAE's posterior for a picture in [-1, 1], scaled into latent space (planar).
    pub(crate) fn encode_sample(&self, img: &Map, gen: &mut TorchGen) -> Result<Vec<f32>> {
        let (mean, logvar) = self.vae.encode_raw(img)?;
        let eps = gen.randn(mean.c * mean.h * mean.w);
        let lv = logvar.to_planar();
        let mp = mean.to_planar();
        let sample: Vec<f32> = mp.iter().zip(&lv).zip(&eps).map(|((m, l), e)| m + (0.5 * l.clamp(-30.0, 20.0)).exp() * e).collect();
        let mut z = Map::from_planar(mean.c, mean.h, mean.w, &sample);
        self.vae.to_latent(&mut z);
        Ok(z.to_planar())
    }
}

/// Resample one transformer's maps onto the grid and fold them into its stage's average.
pub(crate) fn add_maps(all: &mut Vec<StageMaps>, stage: Stage, m: &CrossMaps, (gh, gw): (usize, usize)) {
    let k = m.tokens;
    let mut g = vec![0f32; gh * gw * k];
    for y in 0..gh {
        for x in 0..gw {
            // Average the source cells this grid cell covers (at least one).
            let (y0, y1) = (y * m.h / gh, ((y + 1) * m.h).div_ceil(gh).max(y * m.h / gh + 1));
            let (x0, x1) = (x * m.w / gw, ((x + 1) * m.w).div_ceil(gw).max(x * m.w / gw + 1));
            let cnt = ((y1 - y0) * (x1 - x0)) as f32;
            for sy in y0..y1.min(m.h) {
                for sx in x0..x1.min(m.w) {
                    let src = &m.maps[(sy * m.w + sx) * k..(sy * m.w + sx + 1) * k];
                    for (o, v) in g[(y * gw + x) * k..(y * gw + x + 1) * k].iter_mut().zip(src) {
                        *o += v / cnt;
                    }
                }
            }
        }
    }
    match all.iter_mut().find(|s| s.stage == stage) {
        Some(s) => {
            // Running mean over the stage's transformers (equal weights).
            for (a, b) in s.maps.iter_mut().zip(&g) {
                *a = (*a + b) / 2.0;
            }
        }
        None => all.push(StageMaps { stage, h: m.h, w: m.w, maps: g }),
    }
}

impl Pipeline {
    /// Load a TAESD found beside the model, if any (an unreadable one is skipped).
    pub fn with_taesd_beside(self) -> Pipeline {
        if let Some(p) = crate::sd_taesd::find_beside(&self.folder) {
            let _ = self.set_taesd(&p);
        }
        self
    }

    /// Use the TAESD at `path` (a diffusers `AutoencoderTiny` file or folder, or an original
    /// `taesd_decoder.safetensors`) for previews.
    pub fn set_taesd(&self, path: &Path) -> Result<()> {
        let file = if path.is_dir() { path.join("diffusion_pytorch_model.safetensors") } else { path.to_path_buf() };
        let s = modeldive_core::open(&file)?;
        let t = crate::sd_taesd::Taesd::load(s.as_ref())?;
        if let Ok(mut g) = self.taesd.lock() {
            *g = Some((file, Arc::new(t)));
        }
        Ok(())
    }

    pub fn taesd_model(&self) -> Option<Arc<crate::sd_taesd::Taesd>> {
        self.taesd.lock().ok().and_then(|g| g.as_ref().map(|(_, t)| t.clone()))
    }

    pub fn taesd_path(&self) -> Option<PathBuf> {
        self.taesd.lock().ok().and_then(|g| g.as_ref().map(|(p, _)| p.clone()))
    }
}
