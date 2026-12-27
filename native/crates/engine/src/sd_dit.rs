//! Rectified-flow diffusion transformers: Stable Diffusion 3 / 3.5's MMDiT
//! (`SD3Transformer2DModel`) and Flux.1's (`FluxTransformer2DModel`).
//!
//! Both run *joint attention*: image patches and text tokens are two streams with their own
//! weights (adaLN-Zero modulation from the timestep + pooled text, q/k/v, output projection,
//! feed-forward), concatenated only inside attention so each attends to both. SD3 adds learned
//! 2-D sin-cos positions to 2×2 patches of the latent; SD3.5 normalises q and k per head (RMS)
//! and its first blocks add a second, image-only attention ("dual attention"). Flux packs the
//! latent into 2×2 tokens itself, rotates q and k by RoPE over (text, row, column) ids, then
//! after its double-stream blocks runs single-stream blocks over the concatenated sequence
//! (attention and a parallel MLP in one projection); Flux dev adds a guidance embedding.
//!
//! Loads diffusers names or the original checkpoint layouts (`joint_blocks.*` for SD3,
//! `double_blocks.*` / `single_blocks.*` for Flux, including city96 GGUF files), splitting fused
//! qkv matrices by rows (mapped and quantised weights stay where they are).

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::nn::{self, Keep, Mask};
use crate::ops::{Norm, NormKind};
use crate::sd_nn::{has, Conv, Map};
use crate::sd_unet::timestep_embedding;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitKind {
    Sd3,
    Flux,
}

/// One stream's half of a joint block.
pub struct Stream {
    /// adaLN linear: 6·d (zero), 9·d (SD3.5 dual), 2·d (SD3's last text stream: continuous).
    pub modl: Linear,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Option<Linear>,
    pub nq: Option<Norm>,
    pub nk: Option<Norm>,
    pub ff: Option<(Linear, Linear)>,
}

/// SD3.5's extra image-only attention.
pub struct SelfAttn {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub nq: Option<Norm>,
    pub nk: Option<Norm>,
}

pub struct JointBlock {
    pub img: Stream,
    pub txt: Stream,
    pub attn2: Option<SelfAttn>,
    /// The text stream ends here (SD3's last block).
    pub pre_only: bool,
}

pub struct SingleBlock {
    pub modl: Linear,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub nq: Option<Norm>,
    pub nk: Option<Norm>,
    pub mlp: Linear,
    pub out: Linear,
}

pub struct Dit {
    pub kind: DitKind,
    pub inner: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch: usize,
    pub joint_dim: usize,
    pub pooled_dim: usize,
    /// SD3: patch conv and the stored position table (side × side × inner).
    pub patch_conv: Option<Conv>,
    pub pos: Vec<f32>,
    pub pos_side: usize,
    /// Flux: the packed-token embedding and RoPE axis widths.
    pub x_embed: Option<Linear>,
    pub axes: Vec<usize>,
    pub theta: f64,
    pub time: (Linear, Linear),
    pub guidance: Option<(Linear, Linear)>,
    pub text: (Linear, Linear),
    pub context: Linear,
    pub joint: Vec<JointBlock>,
    pub single: Vec<SingleBlock>,
    /// adaLN-continuous out: scale then shift.
    pub norm_out: Linear,
    pub proj_out: Linear,
    pub config: Json,
    pub layout: &'static str,
}

/// What a block reports while the transformer runs.
pub struct BlockEvent<'a> {
    pub index: usize,
    pub single: bool,
    /// Image query → text key attention (heads averaged; `image tokens × text tokens`).
    pub maps: Option<&'a [f32]>,
    /// Mean absolute value of the image stream after the block.
    pub img_mag: f32,
    pub txt_mag: f32,
    pub seconds: f32,
}

fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    let bias = format!("{base}.bias");
    Linear::load(s, &format!("{base}.weight"), has(s, &bias).then_some(bias.as_str()))
}

/// A fused matrix split into equal (or given) row parts.
fn split(s: &dyn Source, base: &str, parts: &[usize]) -> Result<Vec<Linear>> {
    let full = lin(s, base)?;
    let total: usize = parts.iter().sum();
    if full.rows != total {
        bail!("{base}: {} rows, expected {total}", full.rows);
    }
    let mut out = Vec::new();
    let mut at = 0;
    for &p in parts {
        out.push(full.select_rows(&[(at, p)]));
        at += p;
    }
    Ok(out)
}

/// Swap the two halves of a (shift, scale) modulation into diffusers' (scale, shift).
fn swap_halves(l: Linear) -> Linear {
    let h = l.rows / 2;
    l.select_rows(&[(h, h), (0, h)])
}

fn norm_opt(s: &dyn Source, base: &str, rms: bool) -> Result<Option<Norm>> {
    let w = format!("{base}.weight");
    let w = if has(s, &w) { w } else { format!("{base}.scale") };
    if !has(s, &w) {
        return Ok(None);
    }
    let b = format!("{base}.bias");
    Ok(Some(Norm {
        kind: if rms { NormKind::Rms } else { NormKind::Layer },
        weight: Some(crate::linear::vector(s, &w)?),
        bias: if !rms && has(s, &b) { Some(crate::linear::vector(s, &b)?) } else { None },
        offset: false,
        eps: 1e-6,
    }))
}

fn int(c: &Json, k: &str, d: usize) -> usize {
    c.get(k).and_then(Json::as_i64).map_or(d, |v| v.max(0) as usize)
}

/// Whether a tensor list is a Flux / SD3 transformer, and in which layout.
pub fn detect(s: &dyn Source, p: &str) -> Option<(DitKind, bool)> {
    let h = |n: &str| has(s, &format!("{p}{n}"));
    if h("transformer_blocks.0.attn.to_q.weight") && (h("x_embedder.weight") || h("single_transformer_blocks.0.proj_mlp.weight")) {
        Some((DitKind::Flux, false))
    } else if h("transformer_blocks.0.attn.to_q.weight") && h("pos_embed.proj.weight") {
        Some((DitKind::Sd3, false))
    } else if h("double_blocks.0.img_attn.qkv.weight") {
        Some((DitKind::Flux, true))
    } else if h("joint_blocks.0.x_block.attn.qkv.weight") {
        Some((DitKind::Sd3, true))
    } else {
        None
    }
}

impl Dit {
    /// `p`: name prefix (`transformer/` in a diffusers folder, `model.diffusion_model.` or ``
    /// in single files). `config`: the diffusers config when there is one (an empty object
    /// otherwise: sizes come from the weights).
    pub fn load(s: &dyn Source, p: &str, config: &Json) -> Result<Dit> {
        let Some((kind, original)) = detect(s, p) else { bail!("No SD3 / Flux transformer weights found") };
        let n = |x: &str| format!("{p}{x}");
        let count = |pat: &str| (0..).take_while(|i| has(s, &n(&pat.replace("{}", &i.to_string())))).count();
        let mut cfg = config.clone();
        if !matches!(cfg, Json::Object(_)) {
            cfg = Json::object();
        }
        if original {
            return Dit::load_original(s, p, kind, &cfg, &count);
        }
        let inner = lin(s, &n("context_embedder"))?.rows;
        let head_dim = int(&cfg, "attention_head_dim", if kind == DitKind::Flux { 128 } else { 64 });
        let heads = int(&cfg, "num_attention_heads", inner / head_dim.max(1));
        let rms = kind == DitKind::Flux || cfg.get("qk_norm").and_then(Json::as_str) != Some("layer_norm");
        let stream = |b: &str, ctx: bool, pre_only: bool| -> Result<Stream> {
            let (m, q, k, v, o, nq, nk, ff) = if ctx {
                (format!("{b}.norm1_context.linear"), "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "norm_added_q", "norm_added_k", "ff_context")
            } else {
                (format!("{b}.norm1.linear"), "to_q", "to_k", "to_v", "to_out.0", "norm_q", "norm_k", "ff")
            };
            let has_out = has(s, &format!("{b}.attn.{o}.weight"));
            Ok(Stream {
                modl: lin(s, &m)?,
                q: lin(s, &format!("{b}.attn.{q}"))?,
                k: lin(s, &format!("{b}.attn.{k}"))?,
                v: lin(s, &format!("{b}.attn.{v}"))?,
                out: if has_out { Some(lin(s, &format!("{b}.attn.{o}"))?) } else { None },
                nq: norm_opt(s, &format!("{b}.attn.{nq}"), rms)?,
                nk: norm_opt(s, &format!("{b}.attn.{nk}"), rms)?,
                ff: if pre_only { None } else { Some((lin(s, &format!("{b}.{ff}.net.0.proj"))?, lin(s, &format!("{b}.{ff}.net.2"))?)) },
            })
        };
        let mut joint = Vec::new();
        for i in 0..count("transformer_blocks.{}.attn.to_q.weight") {
            let b = n(&format!("transformer_blocks.{i}"));
            let pre_only = !has(s, &format!("{b}.ff_context.net.2.weight"));
            let attn2 = if has(s, &format!("{b}.attn2.to_q.weight")) {
                let a = format!("{b}.attn2");
                Some(SelfAttn { q: lin(s, &format!("{a}.to_q"))?, k: lin(s, &format!("{a}.to_k"))?, v: lin(s, &format!("{a}.to_v"))?, out: lin(s, &format!("{a}.to_out.0"))?, nq: norm_opt(s, &format!("{a}.norm_q"), rms)?, nk: norm_opt(s, &format!("{a}.norm_k"), rms)? })
            } else {
                None
            };
            joint.push(JointBlock { img: stream(&b, false, false)?, txt: stream(&b, true, pre_only)?, attn2, pre_only });
        }
        let mut single = Vec::new();
        for i in 0..count("single_transformer_blocks.{}.attn.to_q.weight") {
            let b = n(&format!("single_transformer_blocks.{i}"));
            single.push(SingleBlock {
                modl: lin(s, &format!("{b}.norm.linear"))?,
                q: lin(s, &format!("{b}.attn.to_q"))?,
                k: lin(s, &format!("{b}.attn.to_k"))?,
                v: lin(s, &format!("{b}.attn.to_v"))?,
                nq: norm_opt(s, &format!("{b}.attn.norm_q"), true)?,
                nk: norm_opt(s, &format!("{b}.attn.norm_k"), true)?,
                mlp: lin(s, &format!("{b}.proj_mlp"))?,
                out: lin(s, &format!("{b}.proj_out"))?,
            });
        }
        let te = "time_text_embed";
        let time = (lin(s, &n(&format!("{te}.timestep_embedder.linear_1")))?, lin(s, &n(&format!("{te}.timestep_embedder.linear_2")))?);
        let guidance = if has(s, &n(&format!("{te}.guidance_embedder.linear_1.weight"))) { Some((lin(s, &n(&format!("{te}.guidance_embedder.linear_1")))?, lin(s, &n(&format!("{te}.guidance_embedder.linear_2")))?)) } else { None };
        let text = (lin(s, &n(&format!("{te}.text_embedder.linear_1")))?, lin(s, &n(&format!("{te}.text_embedder.linear_2")))?);
        let context = lin(s, &n("context_embedder"))?;
        let proj_out = lin(s, &n("proj_out"))?;
        let norm_out = lin(s, &n("norm_out.linear"))?;
        let (patch_conv, pos, pos_side, x_embed, patch) = match kind {
            DitKind::Sd3 => {
                let conv = Conv::load(s, &n("pos_embed.proj"), 2, [0; 4])?;
                let patch = conv.k;
                let conv = Conv { stride: patch, ..conv };
                let pos = crate::linear::vector(s, &n("pos_embed.pos_embed"))?;
                let side = ((pos.len() / inner) as f64).sqrt().round() as usize;
                (Some(conv), pos, side, None, patch)
            }
            DitKind::Flux => (None, Vec::new(), 0, Some(lin(s, &n("x_embedder"))?), 1),
        };
        let in_channels = match (&patch_conv, &x_embed) {
            (Some(c), _) => c.cin,
            (_, Some(x)) => x.cols,
            _ => 16,
        };
        let out_channels = proj_out.rows / (patch * patch);
        let axes = cfg.get("axes_dims_rope").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_else(|| vec![16, 56, 56]);
        Ok(Dit {
            kind,
            inner,
            heads,
            head_dim: inner / heads.max(1),
            in_channels,
            out_channels,
            patch,
            joint_dim: context.cols,
            pooled_dim: text.0.cols,
            patch_conv,
            pos,
            pos_side,
            x_embed,
            axes,
            theta: 10000.0,
            time,
            guidance,
            text,
            context,
            joint,
            single,
            norm_out,
            proj_out,
            config: cfg,
            layout: "diffusers",
        })
    }

    fn load_original(s: &dyn Source, p: &str, kind: DitKind, cfg: &Json, count: &dyn Fn(&str) -> usize) -> Result<Dit> {
        let n = |x: &str| format!("{p}{x}");
        let ctx = lin(s, &n(if kind == DitKind::Flux { "txt_in" } else { "context_embedder" }))?;
        let inner = ctx.rows;
        let head_dim = int(cfg, "attention_head_dim", if kind == DitKind::Flux { 128 } else { 64 });
        let heads = inner / head_dim.max(1);
        let d = inner;
        let mut joint = Vec::new();
        let mut single = Vec::new();
        let (time, guidance, text, x_embed, patch_conv, pos, pos_side, patch);
        let (norm_out, proj_out);
        match kind {
            DitKind::Flux => {
                for i in 0..count("double_blocks.{}.img_attn.qkv.weight") {
                    let b = n(&format!("double_blocks.{i}"));
                    let side = |x: &str| -> Result<Stream> {
                        let mut qkv = split(s, &format!("{b}.{x}_attn.qkv"), &[d, d, d])?.into_iter();
                        Ok(Stream {
                            modl: lin(s, &format!("{b}.{x}_mod.lin"))?,
                            q: qkv.next().unwrap_or_else(|| Linear::from_f32(0, 0, vec![])),
                            k: qkv.next().unwrap_or_else(|| Linear::from_f32(0, 0, vec![])),
                            v: qkv.next().unwrap_or_else(|| Linear::from_f32(0, 0, vec![])),
                            out: Some(lin(s, &format!("{b}.{x}_attn.proj"))?),
                            nq: norm_opt(s, &format!("{b}.{x}_attn.norm.query_norm"), true)?,
                            nk: norm_opt(s, &format!("{b}.{x}_attn.norm.key_norm"), true)?,
                            ff: Some((lin(s, &format!("{b}.{x}_mlp.0"))?, lin(s, &format!("{b}.{x}_mlp.2"))?)),
                        })
                    };
                    joint.push(JointBlock { img: side("img")?, txt: side("txt")?, attn2: None, pre_only: false });
                }
                for i in 0..count("single_blocks.{}.linear1.weight") {
                    let b = n(&format!("single_blocks.{i}"));
                    let l1 = lin(s, &format!("{b}.linear1"))?;
                    let mlp_rows = l1.rows - 3 * d;
                    let mut parts = [(0, d), (d, d), (2 * d, d), (3 * d, mlp_rows)].into_iter().map(|r| l1.select_rows(&[r]));
                    let (q, k, v, mlp) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
                    single.push(SingleBlock {
                        modl: lin(s, &format!("{b}.modulation.lin"))?,
                        q,
                        k,
                        v,
                        nq: norm_opt(s, &format!("{b}.norm.query_norm"), true)?,
                        nk: norm_opt(s, &format!("{b}.norm.key_norm"), true)?,
                        mlp,
                        out: lin(s, &format!("{b}.linear2"))?,
                    });
                }
                time = (lin(s, &n("time_in.in_layer"))?, lin(s, &n("time_in.out_layer"))?);
                guidance = if has(s, &n("guidance_in.in_layer.weight")) { Some((lin(s, &n("guidance_in.in_layer"))?, lin(s, &n("guidance_in.out_layer"))?)) } else { None };
                text = (lin(s, &n("vector_in.in_layer"))?, lin(s, &n("vector_in.out_layer"))?);
                x_embed = Some(lin(s, &n("img_in"))?);
                patch_conv = None;
                pos = Vec::new();
                pos_side = 0;
                patch = 1;
                norm_out = swap_halves(lin(s, &n("final_layer.adaLN_modulation.1"))?);
                proj_out = lin(s, &n("final_layer.linear"))?;
            }
            DitKind::Sd3 => {
                let blocks = count("joint_blocks.{}.x_block.attn.qkv.weight");
                for i in 0..blocks {
                    let b = n(&format!("joint_blocks.{i}"));
                    let pre_only = !has(s, &format!("{b}.context_block.mlp.fc2.weight"));
                    let side = |x: &str, last: bool| -> Result<Stream> {
                        let mut qkv = split(s, &format!("{b}.{x}.attn.qkv"), &[d, d, d])?.into_iter();
                        let modl = lin(s, &format!("{b}.{x}.adaLN_modulation.1"))?;
                        let has_out = has(s, &format!("{b}.{x}.attn.proj.weight"));
                        Ok(Stream {
                            modl: if last { swap_halves(modl) } else { modl },
                            q: qkv.next().unwrap(),
                            k: qkv.next().unwrap(),
                            v: qkv.next().unwrap(),
                            out: if has_out { Some(lin(s, &format!("{b}.{x}.attn.proj"))?) } else { None },
                            nq: norm_opt(s, &format!("{b}.{x}.attn.ln_q"), true)?,
                            nk: norm_opt(s, &format!("{b}.{x}.attn.ln_k"), true)?,
                            ff: if last { None } else { Some((lin(s, &format!("{b}.{x}.mlp.fc1"))?, lin(s, &format!("{b}.{x}.mlp.fc2"))?)) },
                        })
                    };
                    let attn2 = if has(s, &format!("{b}.x_block.attn2.qkv.weight")) {
                        let mut qkv = split(s, &format!("{b}.x_block.attn2.qkv"), &[d, d, d])?.into_iter();
                        Some(SelfAttn { q: qkv.next().unwrap(), k: qkv.next().unwrap(), v: qkv.next().unwrap(), out: lin(s, &format!("{b}.x_block.attn2.proj"))?, nq: norm_opt(s, &format!("{b}.x_block.attn2.ln_q"), true)?, nk: norm_opt(s, &format!("{b}.x_block.attn2.ln_k"), true)? })
                    } else {
                        None
                    };
                    joint.push(JointBlock { img: side("x_block", false)?, txt: side("context_block", pre_only)?, attn2, pre_only });
                }
                time = (lin(s, &n("t_embedder.mlp.0"))?, lin(s, &n("t_embedder.mlp.2"))?);
                guidance = None;
                text = (lin(s, &n("y_embedder.mlp.0"))?, lin(s, &n("y_embedder.mlp.2"))?);
                x_embed = None;
                let conv = Conv::load(s, &n("x_embedder.proj"), 2, [0; 4])?;
                patch = conv.k;
                patch_conv = Some(Conv { stride: patch, ..conv });
                pos = crate::linear::vector(s, &n("pos_embed"))?;
                pos_side = ((pos.len() / inner) as f64).sqrt().round() as usize;
                norm_out = swap_halves(lin(s, &n("final_layer.adaLN_modulation.1"))?);
                proj_out = lin(s, &n("final_layer.linear"))?;
            }
        }
        let in_channels = match (&patch_conv, &x_embed) {
            (Some(c), _) => c.cin,
            (_, Some(x)) => x.cols,
            _ => 16,
        };
        let out_channels = proj_out.rows / (patch * patch);
        let axes = cfg.get("axes_dims_rope").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_else(|| {
            // Flux.1: (16, 56, 56) for 128-wide heads; scaled for other widths.
            let a = head_dim / 8;
            vec![head_dim - 2 * (head_dim - a) / 2, (head_dim - a) / 2, (head_dim - a) / 2]
        });
        Ok(Dit { kind, inner, heads, head_dim, in_channels, out_channels, patch, joint_dim: ctx.cols, pooled_dim: text.0.cols, patch_conv, pos, pos_side, x_embed, axes, theta: 10000.0, time, guidance, text, context: ctx, joint, single, norm_out, proj_out, config: cfg.clone(), layout: "original" })
    }

    pub fn bytes(&self) -> usize {
        let st = |s: &Stream| s.modl.bytes() + s.q.bytes() + s.k.bytes() + s.v.bytes() + s.out.as_ref().map_or(0, Linear::bytes) + s.ff.as_ref().map_or(0, |f| f.0.bytes() + f.1.bytes());
        let j: usize = self.joint.iter().map(|b| st(&b.img) + st(&b.txt) + b.attn2.as_ref().map_or(0, |a| a.q.bytes() + a.k.bytes() + a.v.bytes() + a.out.bytes())).sum();
        let sg: usize = self.single.iter().map(|b| b.modl.bytes() + b.q.bytes() + b.k.bytes() + b.v.bytes() + b.mlp.bytes() + b.out.bytes()).sum();
        j + sg + self.context.bytes() + self.proj_out.bytes() + self.norm_out.bytes() + self.time.0.bytes() + self.time.1.bytes() + self.text.0.bytes() + self.text.1.bytes() + self.x_embed.as_ref().map_or(0, Linear::bytes) + self.patch_conv.as_ref().map_or(0, Conv::bytes) + self.pos.len() * 4
    }

    /// Parameter count (from the matrix sizes).
    pub fn params(&self) -> usize {
        let l = |x: &Linear| x.rows * x.cols;
        let st = |s: &Stream| l(&s.modl) + l(&s.q) + l(&s.k) + l(&s.v) + s.out.as_ref().map_or(0, l) + s.ff.as_ref().map_or(0, |f| l(&f.0) + l(&f.1));
        let j: usize = self.joint.iter().map(|b| st(&b.img) + st(&b.txt) + b.attn2.as_ref().map_or(0, |a| l(&a.q) + l(&a.k) + l(&a.v) + l(&a.out))).sum();
        let sg: usize = self.single.iter().map(|b| l(&b.modl) + l(&b.q) + l(&b.k) + l(&b.v) + l(&b.mlp) + l(&b.out)).sum();
        j + sg + l(&self.context) + l(&self.proj_out) + l(&self.norm_out)
    }

    /// The conditioning vector after SiLU (what every adaLN reads).
    /// SD3: `t` is the scheduler timestep; Flux: σ·1000 (the pipeline's `t/1000` scaled back).
    pub fn conditioning(&self, t: f32, guidance: Option<f32>, pooled: &[f32]) -> Vec<f32> {
        let mlp = |pair: &(Linear, Linear), x: &[f32]| {
            let mut h = pair.0.forward(x, 1);
            crate::sd_nn::silu(&mut h);
            pair.1.forward(&h, 1)
        };
        let mut c = mlp(&self.time, &timestep_embedding(t, 256, true, 0.0));
        if let (Some(g), Some(gv)) = (&self.guidance, guidance) {
            let ge = mlp(g, &timestep_embedding(gv, 256, true, 0.0));
            c.iter_mut().zip(&ge).for_each(|(a, b)| *a += b);
        }
        let te = mlp(&self.text, pooled);
        c.iter_mut().zip(&te).for_each(|(a, b)| *a += b);
        crate::sd_nn::silu(&mut c);
        c
    }

    /// RoPE tables (`tokens × head_dim` cos and sin) for Flux ids (`tokens × 3`).
    pub fn rope(&self, ids: &[[f32; 3]]) -> (Vec<f32>, Vec<f32>) {
        let hd = self.head_dim;
        let mut cos = vec![0f32; ids.len() * hd];
        let mut sin = vec![0f32; ids.len() * hd];
        for (t, id) in ids.iter().enumerate() {
            let mut off = 0;
            for (a, &dim) in self.axes.iter().enumerate() {
                for i in 0..dim / 2 {
                    let f = 1.0 / self.theta.powf((2 * i) as f64 / dim as f64);
                    let ang = id[a.min(2)] as f64 * f;
                    let (s, c) = (ang.sin() as f32, ang.cos() as f32);
                    for j in 0..2 {
                        cos[t * hd + off + 2 * i + j] = c;
                        sin[t * hd + off + 2 * i + j] = s;
                    }
                }
                off += dim;
            }
        }
        (cos, sin)
    }

    /// SD3: a latent (pixel-major map) → velocity map. `ctx`: `tokens × joint_dim` text states.
    pub fn forward_sd3(&self, x: &Map, t: f32, ctx: &[f32], n_txt: usize, pooled: &[f32], maps: bool, on_block: &mut dyn FnMut(&BlockEvent)) -> Result<Map> {
        let Some(conv) = &self.patch_conv else { bail!("Not an SD3 transformer") };
        let p = self.patch;
        if !x.h.is_multiple_of(p) || !x.w.is_multiple_of(p) {
            bail!("The latent must be a multiple of {p}");
        }
        let (gh, gw) = (x.h / p, x.w / p);
        if gh > self.pos_side || gw > self.pos_side {
            bail!("{}×{} latent patches are more than the {} position table rows", gh, gw, self.pos_side);
        }
        let mut img = conv.forward(x)?.data;
        let d = self.inner;
        let (top, left) = ((self.pos_side - gh) / 2, (self.pos_side - gw) / 2);
        for y in 0..gh {
            for xx in 0..gw {
                let src = ((top + y) * self.pos_side + left + xx) * d;
                let dst = (y * gw + xx) * d;
                for c in 0..d {
                    img[dst + c] += self.pos[src + c];
                }
            }
        }
        let cond = self.conditioning(t, None, pooled);
        let mut txt = self.context.forward(ctx, n_txt);
        let ni = gh * gw;
        for (i, b) in self.joint.iter().enumerate() {
            crate::stop::check()?;
            let t0 = std::time::Instant::now();
            let m = self.joint_block(b, &mut img, ni, &mut txt, n_txt, &cond, None, false, maps);
            crate::inner::layer(i, &mut img, self.inner);
            on_block(&BlockEvent { index: i, single: false, maps: m.as_deref(), img_mag: mag(&img), txt_mag: mag(&txt), seconds: t0.elapsed().as_secs_f32() });
        }
        let out = self.finish(&img, ni, &cond);
        // Unpatchify: (h, w, p, q, c) → pixel-major (h·p, w·q, c).
        let c = self.out_channels;
        let mut m = Map::new(c, gh * p, gw * p);
        for y in 0..gh {
            for xx in 0..gw {
                let row = &out[(y * gw + xx) * p * p * c..];
                for py in 0..p {
                    for px in 0..p {
                        let dst = ((y * p + py) * gw * p + xx * p + px) * c;
                        m.data[dst..dst + c].copy_from_slice(&row[(py * p + px) * c..(py * p + px + 1) * c]);
                    }
                }
            }
        }
        Ok(m)
    }

    /// Flux: packed tokens (`tokens × in_channels`) → packed velocity. `t` is σ·1000 as the
    /// model sees it; `guidance` the distilled guidance scale (dev) ·1000.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_flux(&self, x: &[f32], ni: usize, img_ids: &[[f32; 3]], t: f32, guidance: Option<f32>, ctx: &[f32], n_txt: usize, pooled: &[f32], maps: bool, on_block: &mut dyn FnMut(&BlockEvent)) -> Result<Vec<f32>> {
        let Some(xe) = &self.x_embed else { bail!("Not a Flux transformer") };
        let mut img = xe.forward(x, ni);
        let cond = self.conditioning(t, guidance, pooled);
        let mut txt = self.context.forward(ctx, n_txt);
        let mut ids = vec![[0f32; 3]; n_txt];
        ids.extend_from_slice(img_ids);
        let rope = self.rope(&ids);
        let d = self.inner;
        for (i, b) in self.joint.iter().enumerate() {
            crate::stop::check()?;
            let t0 = std::time::Instant::now();
            let m = self.joint_block(b, &mut img, ni, &mut txt, n_txt, &cond, Some(&rope), true, maps);
            crate::inner::layer(i, &mut img, self.inner);
            on_block(&BlockEvent { index: i, single: false, maps: m.as_deref(), img_mag: mag(&img), txt_mag: mag(&txt), seconds: t0.elapsed().as_secs_f32() });
        }
        let total = n_txt + ni;
        let mut h = txt;
        h.extend_from_slice(&img);
        for (i, b) in self.single.iter().enumerate() {
            crate::stop::check()?;
            let t0 = std::time::Instant::now();
            let m = self.single_block(b, &mut h, total, n_txt, &cond, &rope, maps);
            crate::inner::layer(self.joint.len() + i, &mut h[n_txt * d..], d);
            let (tx, im) = h.split_at(n_txt * d);
            on_block(&BlockEvent { index: self.joint.len() + i, single: true, maps: m.as_deref(), img_mag: mag(im), txt_mag: mag(tx), seconds: t0.elapsed().as_secs_f32() });
        }
        Ok(self.finish(&h[n_txt * d..], ni, &cond))
    }

    fn finish(&self, img: &[f32], ni: usize, cond: &[f32]) -> Vec<f32> {
        let d = self.inner;
        let m = self.norm_out.forward(cond, 1);
        let (scale, shift) = m.split_at(d);
        let mut x = img.to_vec();
        ln(&mut x, d);
        modulate(&mut x, d, shift, scale);
        self.proj_out.forward(&x, ni)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn joint_block(&self, b: &JointBlock, img: &mut [f32], ni: usize, txt: &mut [f32], nt: usize, cond: &[f32], rope: Option<&(Vec<f32>, Vec<f32>)>, txt_first: bool, maps: bool) -> Option<Vec<f32>> {
        let d = self.inner;
        let mi = b.img.modl.forward(cond, 1);
        let ch = |k: usize| &mi[k * d..(k + 1) * d];
        let mut nimg = img.to_vec();
        ln(&mut nimg, d);
        let mut x = nimg.clone();
        modulate(&mut x, d, ch(0), ch(1));
        let x2 = b.attn2.as_ref().map(|_| {
            let mut x2 = nimg.clone();
            modulate(&mut x2, d, ch(6), ch(7));
            x2
        });
        drop(nimg);
        let mt = b.txt.modl.forward(cond, 1);
        let cc = |k: usize| &mt[k * d..(k + 1) * d];
        let mut xt = txt.to_vec();
        ln(&mut xt, d);
        if b.pre_only {
            modulate(&mut xt, d, cc(1), cc(0));
        } else {
            modulate(&mut xt, d, cc(0), cc(1));
        }
        let proj = |s: &Stream, x: &[f32], n: usize| {
            let mut q = s.q.forward(x, n);
            let mut k = s.k.forward(x, n);
            if let Some(nq) = &s.nq {
                nq.apply(&mut q, self.head_dim);
            }
            if let Some(nk) = &s.nk {
                nk.apply(&mut k, self.head_dim);
            }
            (q, k, s.v.forward(x, n))
        };
        let (qi, ki, vi) = proj(&b.img, &x, ni);
        let (qt, kt, vt) = proj(&b.txt, &xt, nt);
        let cat = |a: Vec<f32>, b2: Vec<f32>| if txt_first { [b2, a].concat() } else { [a, b2].concat() };
        let (mut q, mut k, v) = (cat(qi, qt), cat(ki, kt), cat(vi, vt));
        let n = ni + nt;
        if let Some((cos, sin)) = rope {
            apply_rope(&mut q, cos, sin, n, self.heads, self.head_dim);
            apply_rope(&mut k, cos, sin, n, self.heads, self.head_dim);
        }
        let img_at = if txt_first { nt } else { 0 };
        let txt_at = if txt_first { 0 } else { ni };
        let m = maps.then(|| text_maps(&q, &k, n, (img_at, ni), (txt_at, nt), self.heads, self.head_dim));
        let (mixed, _) = nn::attention(&q, n, &k, &v, n, self.heads, self.head_dim, (self.head_dim as f32).powf(-0.5), Mask::Full, Keep::Nothing);
        let ai = &mixed[img_at * d..(img_at + ni) * d];
        let at = &mixed[txt_at * d..(txt_at + nt) * d];
        let ai = match &b.img.out {
            Some(o) => o.forward(ai, ni),
            None => ai.to_vec(),
        };
        gated_add(img, &ai, ch(2), d);
        if let (Some(a2), Some(x2)) = (&b.attn2, &x2) {
            let mut q = a2.q.forward(x2, ni);
            let mut k = a2.k.forward(x2, ni);
            if let Some(nq) = &a2.nq {
                nq.apply(&mut q, self.head_dim);
            }
            if let Some(nk) = &a2.nk {
                nk.apply(&mut k, self.head_dim);
            }
            let v = a2.v.forward(x2, ni);
            let (o, _) = nn::attention(&q, ni, &k, &v, ni, self.heads, self.head_dim, (self.head_dim as f32).powf(-0.5), Mask::Full, Keep::Nothing);
            gated_add(img, &a2.out.forward(&o, ni), ch(8), d);
        }
        let mut h = img.to_vec();
        ln(&mut h, d);
        modulate(&mut h, d, ch(3), ch(4));
        if let Some((f1, f2)) = &b.img.ff {
            gated_add(img, &ff(f1, f2, &h, ni), ch(5), d);
        }
        if !b.pre_only {
            let at = match &b.txt.out {
                Some(o) => o.forward(at, nt),
                None => at.to_vec(),
            };
            gated_add(txt, &at, cc(2), d);
            let mut h = txt.to_vec();
            ln(&mut h, d);
            modulate(&mut h, d, cc(3), cc(4));
            if let Some((f1, f2)) = &b.txt.ff {
                gated_add(txt, &ff(f1, f2, &h, nt), cc(5), d);
            }
        }
        m
    }

    #[allow(clippy::too_many_arguments)]
    fn single_block(&self, b: &SingleBlock, h: &mut [f32], n: usize, nt: usize, cond: &[f32], rope: &(Vec<f32>, Vec<f32>), maps: bool) -> Option<Vec<f32>> {
        let d = self.inner;
        let m = b.modl.forward(cond, 1);
        let mut x = h.to_vec();
        ln(&mut x, d);
        modulate(&mut x, d, &m[..d], &m[d..2 * d]);
        let mut mlp = b.mlp.forward(&x, n);
        for v in &mut mlp {
            *v = gelu_tanh(*v);
        }
        let mut q = b.q.forward(&x, n);
        let mut k = b.k.forward(&x, n);
        if let Some(nq) = &b.nq {
            nq.apply(&mut q, self.head_dim);
        }
        if let Some(nk) = &b.nk {
            nk.apply(&mut k, self.head_dim);
        }
        let v = b.v.forward(&x, n);
        apply_rope(&mut q, &rope.0, &rope.1, n, self.heads, self.head_dim);
        apply_rope(&mut k, &rope.0, &rope.1, n, self.heads, self.head_dim);
        let maps = maps.then(|| text_maps(&q, &k, n, (nt, n - nt), (0, nt), self.heads, self.head_dim));
        let (a, _) = nn::attention(&q, n, &k, &v, n, self.heads, self.head_dim, (self.head_dim as f32).powf(-0.5), Mask::Full, Keep::Nothing);
        let hm = mlp.len() / n;
        let mut joined = vec![0f32; n * (d + hm)];
        for t in 0..n {
            joined[t * (d + hm)..t * (d + hm) + d].copy_from_slice(&a[t * d..(t + 1) * d]);
            joined[t * (d + hm) + d..(t + 1) * (d + hm)].copy_from_slice(&mlp[t * hm..(t + 1) * hm]);
        }
        let o = b.out.forward(&joined, n);
        gated_add(h, &o, &m[2 * d..3 * d], d);
        maps
    }
}

fn mag(v: &[f32]) -> f32 {
    v.iter().map(|x| x.abs() as f64).sum::<f64>() as f32 / v.len().max(1) as f32
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// LayerNorm without affine weights (eps 1e-6), per row of `d`.
fn ln(x: &mut [f32], d: usize) {
    for row in x.chunks_mut(d) {
        let n = d as f32;
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let r = 1.0 / (var + 1e-6).sqrt();
        row.iter_mut().for_each(|v| *v = (*v - mean) * r);
    }
}

fn modulate(x: &mut [f32], d: usize, shift: &[f32], scale: &[f32]) {
    for row in x.chunks_mut(d) {
        for ((v, s), b) in row.iter_mut().zip(scale).zip(shift) {
            *v = *v * (1.0 + s) + b;
        }
    }
}

fn gated_add(x: &mut [f32], y: &[f32], gate: &[f32], d: usize) {
    for (row, yr) in x.chunks_mut(d).zip(y.chunks(d)) {
        for ((v, a), g) in row.iter_mut().zip(yr).zip(gate) {
            *v += g * a;
        }
    }
}

fn ff(f1: &Linear, f2: &Linear, x: &[f32], n: usize) -> Vec<f32> {
    let mut h = f1.forward(x, n);
    for v in &mut h {
        *v = gelu_tanh(*v);
    }
    f2.forward(&h, n)
}

/// Interleaved-pair rotation (diffusers' `apply_rotary_emb`, `use_real`, unbind −1).
fn apply_rope(x: &mut [f32], cos: &[f32], sin: &[f32], n: usize, heads: usize, hd: usize) {
    for t in 0..n {
        let (c, s) = (&cos[t * hd..(t + 1) * hd], &sin[t * hd..(t + 1) * hd]);
        for h in 0..heads {
            let row = &mut x[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            for i in 0..hd / 2 {
                let (a, b) = (row[2 * i], row[2 * i + 1]);
                row[2 * i] = a * c[2 * i] - b * s[2 * i];
                row[2 * i + 1] = b * c[2 * i + 1] + a * s[2 * i + 1];
            }
        }
    }
}

/// Each image query's attention to the text keys (full softmax over every key), heads averaged:
/// `image tokens × text tokens`.
fn text_maps(q: &[f32], k: &[f32], n: usize, img: (usize, usize), txt: (usize, usize), heads: usize, hd: usize) -> Vec<f32> {
    let w = heads * hd;
    let scale = (hd as f32).powf(-0.5);
    let (i0, ni) = img;
    let (t0, nt) = txt;
    let mut out = vec![0f32; ni * nt];
    let threads = crate::linear::threads().max(1);
    let per = ni.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (c, chunk) in out.chunks_mut(per * nt).enumerate() {
            sc.spawn(move || {
                let mut logits = vec![0f32; n];
                for (r, orow) in chunk.chunks_mut(nt).enumerate() {
                    let qi = i0 + c * per + r;
                    for h in 0..heads {
                        let qv = &q[qi * w + h * hd..qi * w + (h + 1) * hd];
                        let mut mx = f32::MIN;
                        for (j, l) in logits.iter_mut().enumerate() {
                            let kv = &k[j * w + h * hd..j * w + (h + 1) * hd];
                            *l = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(*l);
                        }
                        let sum: f32 = logits.iter().map(|l| (l - mx).exp()).sum();
                        for (j, o) in orow.iter_mut().enumerate() {
                            *o += (logits[t0 + j] - mx).exp() / sum / heads as f32;
                        }
                    }
                }
            });
        }
    });
    out
}

/// Pack a latent (`c × h × w` planar) into Flux tokens (`(h/2·w/2) × 4c`), and back.
pub fn pack(lat: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let (h2, w2) = (h / 2, w / 2);
    let mut out = vec![0f32; c * h * w];
    for y in 0..h2 {
        for x in 0..w2 {
            let t = y * w2 + x;
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[t * c * 4 + ch * 4 + dy * 2 + dx] = lat[ch * h * w + (2 * y + dy) * w + 2 * x + dx];
                    }
                }
            }
        }
    }
    out
}

pub fn unpack(tok: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let (h2, w2) = (h / 2, w / 2);
    let mut out = vec![0f32; c * h * w];
    for y in 0..h2 {
        for x in 0..w2 {
            let t = y * w2 + x;
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[ch * h * w + (2 * y + dy) * w + 2 * x + dx] = tok[t * c * 4 + ch * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    out
}

/// Flux image ids: (0, row, column) per packed token.
pub fn image_ids(h2: usize, w2: usize) -> Vec<[f32; 3]> {
    (0..h2 * w2).map(|i| [0.0, (i / w2) as f32, (i % w2) as f32]).collect()
}
