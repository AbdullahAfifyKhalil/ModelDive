//! Single-file Stable Diffusion checkpoints (`.safetensors` / `.ckpt` in the original LDM key
//! layout, as A1111 / ComfyUI share them) seen as a diffusers folder.
//!
//! A renaming source maps every diffusers name onto the stored tensor (or a row slice of it:
//! OpenCLIP's fused `in_proj` becomes q/k/v; small tensors that must be transposed are kept
//! in memory). UNet, VAE and text-encoder configs are inferred from the weights; the
//! tokenizer comes from a `tokenizer/` folder (or `tokenizer.json`) beside the file, or from
//! `MODELDIVE_CLIP_TOKENIZER`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Json, Result, Source, TensorInfo};

use crate::clip_text::TextTower;
use crate::clip_tok::ClipBpe;
use crate::sd_pipe::{Family, Pipeline, TextEncoder};
use crate::sd_sched::Config as SchedConfig;
use crate::sd_vae::Vae;

enum Target {
    /// Stored tensor name and element offset.
    Slice(String, u64),
    Owned(Vec<f32>),
}

pub struct Renamed {
    inner: Box<dyn Source>,
    tensors: Vec<TensorInfo>,
    map: HashMap<String, Target>,
}

impl Renamed {
    fn add(&mut self, name: String, from: &str) {
        if let Ok(info) = self.inner.info(from) {
            let mut i = info.clone();
            i.name = name.clone();
            self.tensors.push(i);
            self.map.insert(name, Target::Slice(from.to_string(), 0));
        }
    }

    fn add_rows(&mut self, name: String, from: &str, part: u64, parts: u64) {
        let Ok(info) = self.inner.info(from) else { return };
        let mut shape = info.shape.clone();
        if shape.is_empty() || shape[0] % parts != 0 {
            return;
        }
        shape[0] /= parts;
        let per: u64 = shape.iter().product();
        let bytes = info.nbytes / parts;
        let mut i = TensorInfo::new(name.clone(), shape, info.dtype.clone(), bytes);
        i.readable = info.readable;
        self.tensors.push(i);
        self.map.insert(name, Target::Slice(from.to_string(), part * per));
    }

    fn add_owned(&mut self, name: String, shape: Vec<u64>, data: Vec<f32>) {
        let n = data.len() as u64 * 4;
        self.tensors.push(TensorInfo::new(name.clone(), shape, "float32", n));
        self.map.insert(name, Target::Owned(data));
    }
}

impl Source for Renamed {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        match self.map.get(name) {
            Some(Target::Slice(from, off)) => self.inner.read_range(from, off + start, count),
            Some(Target::Owned(v)) => {
                let (a, b) = (start as usize, (start + count) as usize);
                if b > v.len() {
                    bail!("{name}: range past the end");
                }
                Ok(v[a..b].to_vec())
            }
            None => bail!("No tensor named {name:?}"),
        }
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        match self.map.get(name) {
            Some(Target::Slice(from, off)) => self.inner.read_bytes(from, off + start, count),
            _ => bail!("{name}: raw bytes are not available"),
        }
    }
    fn mapped(&self, name: &str) -> Option<modeldive_core::map::Mapped> {
        match self.map.get(name)? {
            Target::Slice(from, off) => {
                let mut m = self.inner.mapped(from)?;
                let size = self.inner.info(from).ok()?.dtype.contains("16").then_some(2)?;
                let skip = *off as usize * size;
                let info = self.tensors.iter().find(|t| t.name == name)?;
                m.offset += skip;
                m.len = info.numel() as usize * size;
                Some(m)
            }
            Target::Owned(_) => None,
        }
    }
}

const UNET: &str = "model.diffusion_model.";
const VAE: &str = "first_stage_model.";

/// Whether a path is a single-file checkpoint with an LDM UNet.
pub fn is_checkpoint(path: &Path) -> bool {
    if path.is_dir() {
        return false;
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "safetensors" | "ckpt" | "pt" | "pth") {
        return false;
    }
    match modeldive_core::open(path) {
        Ok(s) => s.info(&format!("{UNET}input_blocks.0.0.weight")).is_ok(),
        Err(_) => false,
    }
}

fn resnet_inner(rest: &str) -> String {
    let pairs = [("in_layers.0", "norm1"), ("in_layers.2", "conv1"), ("emb_layers.1", "time_emb_proj"), ("out_layers.0", "norm2"), ("out_layers.3", "conv2"), ("skip_connection", "conv_shortcut")];
    for (a, b) in pairs {
        if let Some(r) = rest.strip_prefix(a) {
            return format!("{b}{r}");
        }
    }
    rest.to_string()
}

fn split_index(s: &str) -> Option<(usize, &str)> {
    let (n, r) = s.split_once('.')?;
    Some((n.parse().ok()?, r))
}

/// One LDM UNet key (after the prefix) as its diffusers name.
fn unet_name(key: &str, lpb: usize) -> Option<String> {
    let direct = [("time_embed.0.", "time_embedding.linear_1."), ("time_embed.2.", "time_embedding.linear_2."), ("label_emb.0.0.", "add_embedding.linear_1."), ("label_emb.0.2.", "add_embedding.linear_2."), ("input_blocks.0.0.", "conv_in."), ("out.0.", "conv_norm_out."), ("out.2.", "conv_out.")];
    for (a, b) in direct {
        if let Some(r) = key.strip_prefix(a) {
            return Some(format!("{b}{r}"));
        }
    }
    if let Some(r) = key.strip_prefix("input_blocks.") {
        let (i, r) = split_index(r)?;
        let (part, r) = split_index(r)?;
        let (b, layer) = ((i - 1) / (lpb + 1), (i - 1) % (lpb + 1));
        return Some(if layer == lpb {
            format!("down_blocks.{b}.downsamplers.0.conv.{}", r.strip_prefix("op.")?)
        } else if part == 0 {
            format!("down_blocks.{b}.resnets.{layer}.{}", resnet_inner(r))
        } else {
            format!("down_blocks.{b}.attentions.{layer}.{r}")
        });
    }
    if let Some(r) = key.strip_prefix("middle_block.") {
        let (part, r) = split_index(r)?;
        return Some(match part {
            0 => format!("mid_block.resnets.0.{}", resnet_inner(r)),
            1 => format!("mid_block.attentions.0.{r}"),
            _ => format!("mid_block.resnets.1.{}", resnet_inner(r)),
        });
    }
    if let Some(r) = key.strip_prefix("output_blocks.") {
        let (i, r) = split_index(r)?;
        let (part, r) = split_index(r)?;
        let (b, layer) = (i / (lpb + 1), i % (lpb + 1));
        return Some(if part == 0 {
            format!("up_blocks.{b}.resnets.{layer}.{}", resnet_inner(r))
        } else if let Some(c) = r.strip_prefix("conv.") {
            format!("up_blocks.{b}.upsamplers.0.conv.{c}")
        } else {
            format!("up_blocks.{b}.attentions.{layer}.{r}")
        });
    }
    None
}

fn vae_name(key: &str, up_blocks: usize) -> Option<String> {
    let inner = |r: &str| -> String {
        let r = r.replace("nin_shortcut", "conv_shortcut");
        for (a, b) in [("norm.", "group_norm."), ("q.", "to_q."), ("k.", "to_k."), ("v.", "to_v."), ("proj_out.", "to_out.0.")] {
            if let Some(x) = r.strip_prefix(a) {
                return format!("{b}{x}");
            }
        }
        r
    };
    for side in ["encoder.", "decoder."] {
        let Some(r) = key.strip_prefix(side) else { continue };
        let s = side.trim_end_matches('.');
        if let Some(r) = r.strip_prefix("mid.") {
            if let Some(x) = r.strip_prefix("block_1.") {
                return Some(format!("{s}.mid_block.resnets.0.{}", inner(x)));
            }
            if let Some(x) = r.strip_prefix("block_2.") {
                return Some(format!("{s}.mid_block.resnets.1.{}", inner(x)));
            }
            if let Some(x) = r.strip_prefix("attn_1.") {
                return Some(format!("{s}.mid_block.attentions.0.{}", inner(x)));
            }
        }
        if let Some(x) = r.strip_prefix("norm_out.") {
            return Some(format!("{s}.conv_norm_out.{x}"));
        }
        for (old, new) in [("down.", "down_blocks"), ("up.", "up_blocks")] {
            if let Some(x) = r.strip_prefix(old) {
                let (i, x) = split_index(x)?;
                let i = if new == "up_blocks" { up_blocks.checked_sub(1 + i)? } else { i };
                if let Some(y) = x.strip_prefix("block.") {
                    let (j, y) = split_index(y)?;
                    return Some(format!("{s}.{new}.{i}.resnets.{j}.{}", inner(y)));
                }
                if let Some(y) = x.strip_prefix("downsample.conv.") {
                    return Some(format!("{s}.{new}.{i}.downsamplers.0.conv.{y}"));
                }
                if let Some(y) = x.strip_prefix("upsample.conv.") {
                    return Some(format!("{s}.{new}.{i}.upsamplers.0.conv.{y}"));
                }
            }
        }
        return Some(format!("{s}.{r}"));
    }
    Some(key.to_string())
}

/// OpenCLIP text tower keys under `p` as transformers' `{to}text_model.*` (+ projection).
fn map_open_clip(r: &mut Renamed, p: &str, to: &str) -> Result<(usize, usize)> {
    let width = r.inner.info(&format!("{p}token_embedding.weight"))?.shape.get(1).copied().unwrap_or(0);
    let mut layers = 0;
    while r.inner.info(&format!("{p}transformer.resblocks.{layers}.ln_1.weight")).is_ok() {
        layers += 1;
    }
    let t = format!("{to}text_model.");
    r.add(format!("{t}embeddings.token_embedding.weight"), &format!("{p}token_embedding.weight"));
    r.add(format!("{t}embeddings.position_embedding.weight"), &format!("{p}positional_embedding"));
    r.add(format!("{t}final_layer_norm.weight"), &format!("{p}ln_final.weight"));
    r.add(format!("{t}final_layer_norm.bias"), &format!("{p}ln_final.bias"));
    for l in 0..layers {
        let (a, b) = (format!("{p}transformer.resblocks.{l}."), format!("{t}encoder.layers.{l}."));
        for (x, y) in [("ln_1", "layer_norm1"), ("ln_2", "layer_norm2"), ("attn.out_proj", "self_attn.out_proj"), ("mlp.c_fc", "mlp.fc1"), ("mlp.c_proj", "mlp.fc2")] {
            r.add(format!("{b}{y}.weight"), &format!("{a}{x}.weight"));
            r.add(format!("{b}{y}.bias"), &format!("{a}{x}.bias"));
        }
        for (k, n) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            r.add_rows(format!("{b}self_attn.{n}.weight"), &format!("{a}attn.in_proj_weight"), k as u64, 3);
            r.add_rows(format!("{b}self_attn.{n}.bias"), &format!("{a}attn.in_proj_bias"), k as u64, 3);
        }
    }
    let proj = format!("{p}text_projection");
    if let Ok(info) = r.inner.info(&proj) {
        if let [d, e] = info.shape[..] {
            let v = r.inner.read_range(&proj, 0, d * e)?;
            let mut tr = vec![0f32; v.len()];
            for i in 0..d as usize {
                for j in 0..e as usize {
                    tr[j * d as usize + i] = v[i * e as usize + j];
                }
            }
            r.add_owned(format!("{to}text_projection.weight"), vec![e, d], tr);
        }
    }
    Ok((width as usize, layers))
}

fn find_tokenizer(path: &Path) -> Result<PathBuf> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut options = vec![dir.join("tokenizer"), dir.to_path_buf()];
    if let Some(e) = std::env::var_os("MODELDIVE_CLIP_TOKENIZER") {
        options.insert(0, PathBuf::from(e));
    }
    for o in options {
        if o.join("tokenizer.json").is_file() || o.join("vocab.json").is_file() {
            return Ok(o);
        }
    }
    bail!("A single-file checkpoint carries no tokenizer: put a CLIP tokenizer (tokenizer.json, or vocab.json + merges.txt) in a tokenizer/ folder beside it, or set MODELDIVE_CLIP_TOKENIZER")
}

pub fn open(path: &Path) -> Result<Pipeline> {
    open_with(path, &[])
}

pub fn open_with(path: &Path, adapters: &[crate::sd_lora::Adapter]) -> Result<Pipeline> {
    let inner = modeldive_core::open(path)?;
    let keys: Vec<String> = inner.tensors().iter().map(|t| t.name.clone()).collect();
    let mut r = Renamed { inner, tensors: Vec::new(), map: HashMap::new() };
    let xl = keys.iter().any(|k| k.starts_with(&format!("{UNET}label_emb.")));
    // Layers per block: the first downsampler sits at input block lpb + 1 (2 in every released model).
    let lpb = (1..8).find(|i| keys.iter().any(|k| k.starts_with(&format!("{UNET}input_blocks.{}.0.op.", i + 1)))).unwrap_or(2);
    let up_blocks = (0..8).filter(|i| keys.iter().any(|k| k.starts_with(&format!("{VAE}decoder.up.{i}.")))).count();
    for k in &keys {
        if let Some(rest) = k.strip_prefix(UNET) {
            if let Some(n) = unet_name(rest, lpb) {
                r.add(format!("unet/{n}"), k);
            }
        } else if let Some(rest) = k.strip_prefix(VAE) {
            if let Some(n) = vae_name(rest, up_blocks) {
                r.add(format!("vae/{n}"), k);
            }
        }
    }
    // Text encoders: HF CLIP-L (SD 1.x, SDXL's first) and OpenCLIP (SD 2.x, SDXL's second).
    let mut text_cfg: Vec<(String, Json)> = Vec::new();
    let hf = |prefix: &str| keys.iter().any(|k| k.starts_with(prefix));
    let hf_text = |r: &mut Renamed, prefix: &str, to: &str| {
        for k in &keys {
            if let Some(rest) = k.strip_prefix(prefix) {
                let rest = rest.strip_prefix("text_model.").unwrap_or(rest);
                r.add(format!("{to}text_model.{rest}"), k);
            }
        }
    };
    if xl {
        hf_text(&mut r, "conditioner.embedders.0.transformer.", "text_encoder/");
        text_cfg.push(("text_encoder".into(), obj! { "hidden_act" => "quick_gelu", "num_attention_heads" => 12 }));
        let (w, _) = map_open_clip(&mut r, "conditioner.embedders.1.model.", "text_encoder_2/")?;
        text_cfg.push(("text_encoder_2".into(), obj! { "hidden_act" => "gelu", "num_attention_heads" => (w / 64) as i64 }));
    } else if hf("cond_stage_model.transformer.") {
        hf_text(&mut r, "cond_stage_model.transformer.", "text_encoder/");
        text_cfg.push(("text_encoder".into(), obj! { "hidden_act" => "quick_gelu", "num_attention_heads" => 12 }));
    } else if hf("cond_stage_model.model.") {
        let (w, _) = map_open_clip(&mut r, "cond_stage_model.model.", "text_encoder/")?;
        text_cfg.push(("text_encoder".into(), obj! { "hidden_act" => "gelu", "num_attention_heads" => (w / 64) as i64 }));
    } else {
        bail!("No text encoder found in this checkpoint");
    }
    let cross = r.info("unet/down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight").or_else(|_| r.info("unet/mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight")).map(|i| i.shape.get(1).copied().unwrap_or(768)).unwrap_or(768);
    let family = if xl {
        Family::Sdxl
    } else if cross == 1024 {
        Family::Sd2
    } else {
        Family::Sd1
    };
    let mut blocks = 0;
    while r.info(&format!("unet/down_blocks.{blocks}.resnets.0.conv1.weight")).is_ok() {
        blocks += 1;
    }
    let heads: Vec<Json> = (0..blocks)
        .map(|b| {
            let ch = r.info(&format!("unet/down_blocks.{b}.resnets.0.conv2.weight")).map(|i| i.shape[0] as i64).unwrap_or(320);
            Json::from(if family == Family::Sd1 { 8 } else { (ch / 64).max(1) })
        })
        .collect();
    let mut ucfg = obj! { "norm_num_groups" => 32, "sample_size" => if xl { 128 } else if family == Family::Sd2 { 96 } else { 64 }, "flip_sin_to_cos" => true, "freq_shift" => 0 };
    ucfg.insert("num_attention_heads", Json::Array(heads));
    if xl {
        ucfg.insert("addition_time_embed_dim", Json::from(256));
    }
    let mut vcfg = obj! { "norm_num_groups" => 32, "scaling_factor" => if xl { 0.13025 } else { 0.18215 } };
    let merged = crate::sd_lora::Merged::new(&r, adapters)?;
    // A `<name>.config.json` beside the file may override the inferred configs ({"unet": {..}, "vae": {..}}).
    let side = std::fs::read_to_string(path.with_extension("config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_else(Json::object);
    for (part, cfg) in [("unet", &mut ucfg), ("vae", &mut vcfg)] {
        for (k, v) in side.get(part).and_then(Json::as_object).unwrap_or(&[]) {
            cfg.insert(k.clone(), v.clone());
        }
    }
    let unet = crate::sd_pipe::load_unet(&merged, &ucfg)?;
    let vae = Vae::load(&merged, "vae/", &vcfg)?;
    let tok_dir = find_tokenizer(path)?;
    let mut text = Vec::new();
    for (sub, tc) in &mut text_cfg {
        for (k, v) in side.get(sub.as_str()).and_then(Json::as_object).unwrap_or(&[]) {
            tc.insert(k.clone(), v.clone());
        }
    }
    for (sub, tc) in &text_cfg {
        let proj = format!("{sub}/text_projection.weight");
        let with_projection = r.info(&proj).is_ok() && sub == "text_encoder_2";
        let mut tower = TextTower::hf(&merged, tc, &format!("{sub}/text_model."), false, if with_projection { Some(&proj) } else { None })?;
        // SD 2.x's diffusers text encoder drops OpenCLIP's last layer (the penultimate one is read).
        if family == Family::Sd2 {
            tower.drop_last_layer();
        }
        let tok = ClipBpe::open(&tok_dir)?;
        // OpenCLIP pads with 0 ("!"); OpenAI CLIP with the end token.
        let pad = if sub == "text_encoder_2" || family == Family::Sd2 { 0 } else { tok.eos };
        text.push(TextEncoder { tower, tok, pad, max_len: 77, with_projection });
    }
    let pred = if family == Family::Sd2 && std::env::var("MODELDIVE_SD_PREDICTION").as_deref() != Ok("epsilon") { "v_prediction" } else { "epsilon" };
    let class = if xl { "EulerDiscreteScheduler" } else { "PNDMScheduler" };
    let scfg = obj! { "_class_name" => class, "num_train_timesteps" => 1000, "beta_start" => 0.00085, "beta_end" => 0.012, "beta_schedule" => "scaled_linear", "steps_offset" => 1, "prediction_type" => pred, "skip_prk_steps" => true, "set_alpha_to_one" => false };
    let scheduler = SchedConfig::from_json(&scfg)?;
    let class_name = if xl { "StableDiffusionXLPipeline" } else { "StableDiffusionPipeline" }.to_string();
    Ok(Pipeline { folder: path.to_path_buf(), family, unet, vae, text, scheduler, force_zeros: xl, layout: "single file", class_name, lora: merged.applied, taesd: Default::default(), flow: None }.with_taesd_beside())
}
