//! Swin and Swin-v2 (transformers `swin` / `swinv2`, timm `swin_*` / `swinv2_*`).
//!
//! Patches of 4 × 4 pixels, then stages of blocks that attend only inside windows of
//! `window × window` cells; every second block shifts the windows by half a window (a cyclic
//! roll, with a mask of -100 between cells that were not neighbours before the roll), and
//! between stages a patch merging step joins each 2 × 2 group of cells (4C → 2C).
//!
//! v1: pre-norm blocks, scaled dot-product attention plus a learned relative position table.
//! v2: post-norm blocks (`h += norm(attn(h))`), cosine attention times a learned per-head scale
//! (clamped at log 100), and a small MLP turning log-spaced relative coordinates into the bias
//! (`16 · sigmoid`); merging reduces before it normalises; the key has no bias.
//!
//! The window and shift follow each library: transformers v1 clamps the window to the stage's
//! grid at run time; transformers v2 and timm decide it from the configured input resolution
//! (timm: the grid it is given, as a model built for that input size). transformers pads to whole windows before the
//! roll, timm rolls first. transformers v2 adds its mask twice (-200).

use modeldive_core::{bail, Json, Result, Source};

use crate::bb::{cell, has, int, ints, norms, Report};
use crate::linear::Linear;
use crate::ops::{Activation, Norm};
use crate::sd_nn::Map;
use crate::vit_core::PatchEmbed;

enum Bias {
    /// v1: `(2w-1)² × heads` table learned for a `win × win` window.
    Table { table: Vec<f32>, win: usize },
    /// v2: the continuous position bias MLP (2 → 512 → heads) and the pretrained window size.
    Cpb { fc1: Linear, fc2: Linear, pretrained: usize },
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    /// Queries, keys, values (`3 × dim` outputs).
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
    act: Activation,
    heads: usize,
    dim: usize,
    shifted: bool,
    bias: Bias,
    /// v2: the per-head scale, already clamped and exponentiated.
    logit_scale: Option<Vec<f32>>,
}

struct Merge {
    norm: Norm,
    reduction: Linear,
    /// v2: reduce, then normalise.
    post: bool,
}

struct Stage {
    down: Option<Merge>,
    blocks: Vec<Block>,
    /// The grid the library sized this stage's windows for (transformers v2), else None.
    configured: Option<(usize, usize)>,
}

pub struct Swin {
    pub v2: bool,
    timm: bool,
    embed: PatchEmbed,
    embed_norm: Option<Norm>,
    stages: Vec<Stage>,
    norm: Norm,
    head: Option<Linear>,
    window: usize,
}

fn lin(s: &dyn Source, w: &str) -> Result<Linear> {
    Linear::load(s, &format!("{w}.weight"), Some(&format!("{w}.bias")))
}

fn ln(s: &dyn Source, w: &str, eps: f32) -> Result<Norm> {
    crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), eps)
}

/// The first of several names the weights hold.
fn pick<'a>(s: &dyn Source, names: &[&'a str]) -> Option<&'a str> {
    names.iter().copied().find(|n| has(s, &format!("{n}.weight")) || has(s, n))
}

/// The count of `prefix{i}.` groups present, probing `prefix{i}.{probe}`.
fn count(s: &dyn Source, prefix: &str, probe: &str) -> usize {
    (0..).take_while(|i| has(s, &format!("{prefix}{i}.{probe}"))).count()
}

/// v2's per-head scale, `exp(min(scale, log 100))`.
fn logit_scale(s: &dyn Source, name: &str) -> Result<Vec<f32>> {
    Ok(crate::linear::vector(s, name)?.into_iter().map(|v| v.min(100f32.ln()).exp()).collect())
}

/// v2's relative bias for a `wh × ww` window: `heads × area × area`, `16 · sigmoid(mlp(coords))`.
fn cpb_bias(fc1: &Linear, fc2: &Linear, heads: usize, wh: usize, ww: usize, pretrained: usize) -> Vec<f32> {
    let (th, tw) = (2 * wh - 1, 2 * ww - 1);
    let log8 = 8f32.log2();
    let norm = |d: f32, w: usize| {
        let div = if pretrained > 0 { (pretrained - 1) as f32 } else { (w.max(2) - 1) as f32 };
        let v = d / div * 8.0;
        v.signum() * (v.abs() + 1.0).log2() / log8
    };
    let mut coords = Vec::with_capacity(th * tw * 2);
    for i in 0..th {
        for j in 0..tw {
            coords.push(norm(i as f32 - (wh as f32 - 1.0), wh));
            coords.push(norm(j as f32 - (ww as f32 - 1.0), ww));
        }
    }
    let mut mid = fc1.forward(&coords, th * tw);
    mid.iter_mut().for_each(|v| *v = v.max(0.0));
    let table: Vec<f32> = fc2.forward(&mid, th * tw).into_iter().map(|v| 16.0 / (1.0 + (-v).exp())).collect();
    expand(&table, heads, wh, ww)
}

/// A `(2wh-1)(2ww-1) × heads` table spread to `heads × area × area` by relative position.
fn expand(table: &[f32], heads: usize, wh: usize, ww: usize) -> Vec<f32> {
    let area = wh * ww;
    let mut out = vec![0f32; heads * area * area];
    for i in 0..area {
        let (yi, xi) = (i / ww, i % ww);
        for j in 0..area {
            let (yj, xj) = (j / ww, j % ww);
            let idx = (yi + wh - 1 - yj) * (2 * ww - 1) + (xi + ww - 1 - xj);
            for h in 0..heads {
                out[(h * area + i) * area + j] = table[idx * heads + h];
            }
        }
    }
    out
}

/// Gather the 2 × 2 neighbours of every cell of the half-size grid (zero beyond the edge), in
/// the order both libraries use: (0,0), (1,0), (0,1), (1,1).
fn merge(m: &Merge, x: &Map) -> Map {
    let (h2, w2, c) = (x.h.div_ceil(2), x.w.div_ceil(2), x.c);
    let mut cat = vec![0f32; h2 * w2 * 4 * c];
    for y in 0..h2 {
        for xx in 0..w2 {
            let dst = &mut cat[(y * w2 + xx) * 4 * c..(y * w2 + xx + 1) * 4 * c];
            for (k, (dy, dx)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                let (sy, sx) = (2 * y + dy, 2 * xx + dx);
                if sy < x.h && sx < x.w {
                    dst[k * c..(k + 1) * c].copy_from_slice(&x.data[(sy * x.w + sx) * c..(sy * x.w + sx + 1) * c]);
                }
            }
        }
    }
    let n = h2 * w2;
    let data = if m.post {
        let mut y = m.reduction.forward(&cat, n);
        m.norm.apply(&mut y, m.reduction.rows);
        y
    } else {
        m.norm.apply(&mut cat, 4 * c);
        m.reduction.forward(&cat, n)
    };
    Map { c: m.reduction.rows, h: h2, w: w2, data }
}

struct Shared(*mut f32);
unsafe impl Sync for Shared {}

impl Block {
    /// Window attention over a `h × w` grid (`x` already normalised for v1): the mixed values
    /// before the output projection, and the reported maps (`heads × h·w`).
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, x: &[f32], h: usize, w: usize, win: (usize, usize), shift: (usize, usize), timm: bool, mask_value: f32, focus: Option<usize>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (c, heads) = (self.dim, self.heads);
        let hd = c / heads;
        let n = h * w;
        let (wh, ww) = win;
        let (sh, sw) = shift;
        let (hp, wp) = (h.div_ceil(wh) * wh, w.div_ceil(ww) * ww);
        let (nww, area) = (wp / ww, wh * ww);
        let windows = (hp / wh) * nww;
        // Every token's queries, keys and values, plus one zero row standing for padding.
        let mut xin = Vec::with_capacity((n + 1) * c);
        xin.extend_from_slice(&x[..n * c]);
        xin.extend(std::iter::repeat_n(0f32, c));
        let qkv = self.qkv.forward(&xin, n + 1);
        // Which token sits in each window slot, and its shift region (for the mask).
        let masked = sh > 0 || sw > 0;
        let mut slots = vec![n; windows * area];
        let mut region = vec![0u8; windows * area];
        for py in 0..hp {
            for px in 0..wp {
                let tok = if timm {
                    if py < h && px < w { ((py + sh) % h) * w + (px + sw) % w } else { n }
                } else {
                    let (oy, ox) = ((py + sh) % hp, (px + sw) % wp);
                    if oy < h && ox < w { oy * w + ox } else { n }
                };
                let slot = ((py / wh) * nww + px / ww) * area + (py % wh) * ww + px % ww;
                slots[slot] = tok;
                if masked {
                    let rh = (py >= hp - wh) as u8 + (sh > 0 && py >= hp - sh) as u8;
                    let rw = (px >= wp - ww) as u8 + (sw > 0 && px >= wp - sw) as u8;
                    region[slot] = rh * 3 + rw;
                }
            }
        }
        let bias = match &self.bias {
            Bias::Table { table, win } => {
                if (wh, ww) != (*win, *win) {
                    bail!("This Swin block learned {win} × {win} windows; a {wh} × {ww} window needs a resized position table");
                }
                expand(table, heads, wh, ww)
            }
            Bias::Cpb { fc1, fc2, pretrained } => cpb_bias(fc1, fc2, heads, wh, ww, *pretrained),
        };
        let mut mixed = vec![0f32; n * c];
        let mut maps = vec![0f32; heads * n];
        let (mixed_p, maps_p) = (Shared(mixed.as_mut_ptr()), Shared(maps.as_mut_ptr()));
        let scale = (hd as f32).powf(-0.5);
        crate::pool::run(windows, |wi| {
            let (mixed_p, maps_p) = (&mixed_p, &maps_p);
            let toks = &slots[wi * area..(wi + 1) * area];
            let regs = &region[wi * area..(wi + 1) * area];
            let real: Vec<usize> = (0..area).filter(|&i| toks[i] < n).collect();
            let fslot = focus.and_then(|f| (0..area).find(|&i| toks[i] == f));
            let mut q = vec![0f32; area * hd];
            let mut k = vec![0f32; area * hd];
            let mut p = vec![0f32; area * area];
            for hh in 0..heads {
                for i in 0..area {
                    let row = &qkv[toks[i] * 3 * c..(toks[i] + 1) * 3 * c];
                    q[i * hd..(i + 1) * hd].copy_from_slice(&row[hh * hd..(hh + 1) * hd]);
                    k[i * hd..(i + 1) * hd].copy_from_slice(&row[c + hh * hd..c + (hh + 1) * hd]);
                }
                let mut s = scale;
                if let Some(ls) = &self.logit_scale {
                    // Cosine attention: unit queries and keys, the head's own scale.
                    for v in q.chunks_mut(hd).chain(k.chunks_mut(hd)) {
                        let len = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
                        v.iter_mut().for_each(|a| *a /= len);
                    }
                    s = ls[hh];
                }
                for i in 0..area {
                    let qi = &q[i * hd..(i + 1) * hd];
                    let row = &mut p[i * area..(i + 1) * area];
                    let b = &bias[(hh * area + i) * area..(hh * area + i + 1) * area];
                    let mut top = f32::NEG_INFINITY;
                    for j in 0..area {
                        let dot: f32 = qi.iter().zip(&k[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum();
                        let mut v = dot * s + b[j];
                        if masked && regs[i] != regs[j] {
                            v += mask_value;
                        }
                        row[j] = v;
                        top = top.max(v);
                    }
                    let mut sum = 0f32;
                    for v in row.iter_mut() {
                        *v = (*v - top).exp();
                        sum += *v;
                    }
                    row.iter_mut().for_each(|v| *v /= sum);
                }
                for &i in &real {
                    // Each token sits in exactly one slot of one window: its rows are this task's.
                    let out = unsafe { std::slice::from_raw_parts_mut(mixed_p.0.add(toks[i] * c + hh * hd), hd) };
                    out.fill(0.0);
                    for j in 0..area {
                        let pj = p[i * area + j];
                        let vrow = &qkv[toks[j] * 3 * c + 2 * c + hh * hd..toks[j] * 3 * c + 2 * c + (hh + 1) * hd];
                        for (o, v) in out.iter_mut().zip(vrow) {
                            *o += pj * v;
                        }
                    }
                }
                match (focus, fslot) {
                    (Some(_), Some(fi)) => {
                        for j in 0..area {
                            if toks[j] < n {
                                // Each real token belongs to one window; write via raw pointer without aliasing `&mut [f32]`.
                                unsafe {
                                    *maps_p.0.add(hh * n + toks[j]) = p[fi * area + j];
                                }
                            }
                        }
                    }
                    (Some(_), None) => {}
                    (None, _) => {
                        // Attention each cell receives from the cells of its window.
                        for j in 0..area {
                            if toks[j] < n {
                                let acc = real.iter().map(|&i| p[i * area + j]).sum::<f32>() / real.len().max(1) as f32;
                                unsafe {
                                    *maps_p.0.add(hh * n + toks[j]) = acc;
                                }
                            }
                        }
                    }
                }
            }
        });
        Ok((mixed, maps))
    }
}

impl Swin {
    pub fn classes(&self) -> usize {
        self.head.as_ref().map_or(0, |h| h.rows)
    }
    pub fn max_heads(&self) -> usize {
        self.stages.iter().flat_map(|s| s.blocks.iter().map(|b| b.heads)).max().unwrap_or(1)
    }
    pub fn depths(&self) -> Vec<usize> {
        self.stages.iter().map(|s| s.blocks.len()).collect()
    }
    pub fn widths(&self) -> Vec<usize> {
        self.stages.iter().map(|s| s.blocks.first().map_or(0, |b| b.dim)).collect()
    }
    pub fn embed_dim(&self) -> usize {
        self.embed.proj.rows
    }

    /// transformers `swin` / `swinv2` (`SwinModel`, `...ForImageClassification`), old and new
    /// weight names.
    pub fn hf(s: &dyn Source, config: &Json, v2: bool) -> Result<Swin> {
        let stem = if v2 { "swinv2." } else { "swin." };
        let p = if has(s, &format!("{stem}embeddings.patch_embeddings.projection.weight")) { stem.to_string() } else { String::new() };
        let patch = int(config, "patch_size").unwrap_or(4);
        let eps = config.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(1e-5) as f32;
        let window = int(config, "window_size").unwrap_or(7);
        let act = Activation::from_name(config.get("hidden_act").and_then(Json::as_str).unwrap_or("gelu"));
        let image = int(config, "image_size").unwrap_or(224);
        let embed = PatchEmbed::load(s, &format!("{p}embeddings.patch_embeddings.projection.weight"), &format!("{p}embeddings.patch_embeddings.projection.bias"), patch)?;
        if has(s, &format!("{p}embeddings.position_embeddings")) {
            bail!("Swin with absolute position embeddings is not supported yet");
        }
        let embed_norm = ln(s, &format!("{p}embeddings.norm"), eps).ok();
        let nstages = count(s, &format!("{p}encoder.layers."), "blocks.0.layernorm_before.weight");
        if nstages == 0 {
            bail!("No Swin stages ({p}encoder.layers.0.blocks.0…) in the weights");
        }
        let pretrained = ints(config, "pretrained_window_sizes").unwrap_or_default();
        let grid = image / patch.max(1);
        let mut stages = Vec::new();
        for i in 0..nstages {
            let sp = format!("{p}encoder.layers.{i}.");
            let down = if i > 0 { Some(Self::merge_hf(s, &format!("{p}encoder.layers.{}.downsample", i - 1), v2, eps)?) } else { None };
            let nb = count(s, &format!("{sp}blocks."), "layernorm_before.weight");
            let mut blocks = Vec::new();
            for j in 0..nb {
                let b = format!("{sp}blocks.{j}.");
                let a = format!("{b}attention.");
                let (qkv, proj, bias, ls) = if v2 {
                    let q = format!("{a}self.");
                    let qkv = crate::vit_core::fuse_qkv(s, [&format!("{q}query.weight"), &format!("{q}key.weight"), &format!("{q}value.weight")], [&format!("{q}query.bias"), &format!("{q}key.bias"), &format!("{q}value.bias")])?;
                    let cpb = Bias::Cpb { fc1: lin(s, &format!("{q}continuous_position_bias_mlp.0"))?, fc2: lin(s, &format!("{q}continuous_position_bias_mlp.2"))?, pretrained: pretrained.get(i).copied().unwrap_or(0) };
                    (qkv, lin(s, &format!("{a}output.dense"))?, cpb, Some(logit_scale(s, &format!("{q}logit_scale"))?))
                } else {
                    let (qn, kn, vn, on) = match pick(s, &[&format!("{a}q_proj"), &format!("{a}self.query")]) {
                        Some(n) if n.ends_with("q_proj") => (format!("{a}q_proj"), format!("{a}k_proj"), format!("{a}v_proj"), format!("{a}o_proj")),
                        _ => (format!("{a}self.query"), format!("{a}self.key"), format!("{a}self.value"), format!("{a}output.dense")),
                    };
                    let qkv = crate::vit_core::fuse_qkv(s, [&format!("{qn}.weight"), &format!("{kn}.weight"), &format!("{vn}.weight")], [&format!("{qn}.bias"), &format!("{kn}.bias"), &format!("{vn}.bias")])?;
                    let tname = [format!("{a}relative_position_bias.relative_position_bias_table"), format!("{a}self.relative_position_bias_table")].into_iter().find(|n| has(s, n));
                    let Some(tname) = tname else { bail!("No relative position table in {a}") };
                    (qkv, lin(s, &on)?, Bias::Table { table: crate::linear::vector(s, &tname)?, win: window }, None)
                };
                let (fc1, fc2) = match pick(s, &[&format!("{b}mlp.fc1"), &format!("{b}intermediate.dense")]) {
                    Some(n) if n.ends_with("fc1") => (lin(s, &format!("{b}mlp.fc1"))?, lin(s, &format!("{b}mlp.fc2"))?),
                    _ => (lin(s, &format!("{b}intermediate.dense"))?, lin(s, &format!("{b}output.dense"))?),
                };
                let dim = proj.rows;
                let heads = match &bias {
                    Bias::Table { table, win } => table.len() / ((2 * win - 1) * (2 * win - 1)).max(1),
                    Bias::Cpb { fc2, .. } => fc2.rows,
                }
                .max(1);
                blocks.push(Block { norm1: ln(s, &format!("{b}layernorm_before"), eps)?, norm2: ln(s, &format!("{b}layernorm_after"), eps)?, qkv, proj, fc1, fc2, act, heads, dim, shifted: j % 2 == 1, bias, logit_scale: ls });
            }
            let side = grid >> i;
            stages.push(Stage { down, blocks, configured: v2.then_some((side, side)) });
        }
        let norm = ln(s, &format!("{p}layernorm"), eps)?;
        let head = if has(s, "classifier.weight") { Some(lin(s, "classifier")?) } else { None };
        Ok(Swin { v2, timm: false, embed, embed_norm, stages, norm, head, window })
    }

    fn merge_hf(s: &dyn Source, d: &str, v2: bool, eps: f32) -> Result<Merge> {
        Ok(Merge { norm: ln(s, &format!("{d}.norm"), eps)?, reduction: Linear::load(s, &format!("{d}.reduction.weight"), None)?, post: v2 })
    }

    /// timm `swin_*` / `swinv2_*`: sizes from the weights, the window from `model_args` or the
    /// name (`window7`), the built-for input size from `pretrained_cfg.input_size`.
    pub fn timm(s: &dyn Source, config: &Json, name: &str) -> Result<Swin> {
        let v2 = name.starts_with("swinv2");
        let args = config.get("model_args").cloned().unwrap_or(Json::Null);
        let eps = 1e-5;
        let pw = s.info("patch_embed.proj.weight")?;
        let patch = pw.shape.get(2).copied().unwrap_or(4) as usize;
        let embed = PatchEmbed::load(s, "patch_embed.proj.weight", "patch_embed.proj.bias", patch)?;
        let embed_norm = ln(s, "patch_embed.norm", eps).ok();
        let from_name = name.split('_').find_map(|w| w.strip_prefix("window").and_then(|v| v.split("to").last()).and_then(|v| v.parse::<usize>().ok()));
        let window = int(&args, "window_size").or(from_name).unwrap_or(7);
        let pretrained = ints(&args, "pretrained_window_sizes").unwrap_or_default();
        let nstages = count(s, "layers.", "blocks.0.norm1.weight");
        if nstages == 0 {
            bail!("No Swin stages (layers.0.blocks.0…) in the weights");
        }
        let mut stages = Vec::new();
        for i in 0..nstages {
            let sp = format!("layers.{i}.");
            let down = if has(s, &format!("{sp}downsample.reduction.weight")) {
                Some(Merge { norm: ln(s, &format!("{sp}downsample.norm"), eps)?, reduction: Linear::load(s, &format!("{sp}downsample.reduction.weight"), None)?, post: v2 })
            } else {
                None
            };
            let nb = count(s, &format!("{sp}blocks."), "norm1.weight");
            let mut blocks = Vec::new();
            for j in 0..nb {
                let b = format!("{sp}blocks.{j}.");
                let qkv = if v2 {
                    // q_bias, zero key bias, v_bias.
                    let w = Linear::load(s, &format!("{b}attn.qkv.weight"), None)?;
                    let d = w.rows / 3;
                    let mut bias = crate::linear::vector(s, &format!("{b}attn.q_bias"))?;
                    bias.extend(std::iter::repeat_n(0f32, d));
                    bias.extend(crate::linear::vector(s, &format!("{b}attn.v_bias"))?);
                    w.with_bias(Some(bias))
                } else {
                    lin(s, &format!("{b}attn.qkv"))?
                };
                let proj = lin(s, &format!("{b}attn.proj"))?;
                let dim = proj.rows;
                let (bias, ls, heads) = if v2 {
                    let fc2 = Linear::load(s, &format!("{b}attn.cpb_mlp.2.weight"), None)?;
                    let heads = fc2.rows.max(1);
                    (Bias::Cpb { fc1: lin(s, &format!("{b}attn.cpb_mlp.0"))?, fc2, pretrained: pretrained.get(i).copied().unwrap_or(0) }, Some(logit_scale(s, &format!("{b}attn.logit_scale"))?), heads)
                } else {
                    let table = crate::linear::vector(s, &format!("{b}attn.relative_position_bias_table"))?;
                    let heads = (table.len() / ((2 * window - 1) * (2 * window - 1)).max(1)).max(1);
                    (Bias::Table { table, win: window }, None, heads)
                };
                blocks.push(Block { norm1: ln(s, &format!("{b}norm1"), eps)?, norm2: ln(s, &format!("{b}norm2"), eps)?, qkv, proj, fc1: lin(s, &format!("{b}mlp.fc1"))?, fc2: lin(s, &format!("{b}mlp.fc2"))?, act: Activation::Gelu, heads, dim, shifted: j % 2 == 1, bias, logit_scale: ls });
            }
            stages.push(Stage { down, blocks, configured: None });
        }
        let norm = ln(s, "norm", eps)?;
        let head = if has(s, "head.fc.weight") { Some(lin(s, "head.fc")?) } else if has(s, "head.weight") { Some(lin(s, "head")?) } else { None };
        Ok(Swin { v2, timm: true, embed, embed_norm, stages, norm, head, window })
    }

    /// Patch embedding (padding the picture to whole patches, as transformers does) and its norm.
    pub fn stem(&self, pixels: &[f32], height: usize, width: usize) -> Result<Map> {
        let p = self.embed.patch;
        let (hp, wp) = (height.div_ceil(p) * p, width.div_ceil(p) * p);
        let (gh, gw, mut data) = if (hp, wp) == (height, width) {
            self.embed.forward(pixels, height, width)?
        } else {
            let mut padded = vec![0f32; 3 * hp * wp];
            for c in 0..3 {
                for y in 0..height {
                    padded[(c * hp + y) * wp..(c * hp + y) * wp + width].copy_from_slice(&pixels[(c * height + y) * width..(c * height + y + 1) * width]);
                }
            }
            self.embed.forward(&padded, hp, wp)?
        };
        let c = self.embed.proj.rows;
        if let Some(n) = &self.embed_norm {
            n.apply(&mut data, c);
        }
        Ok(Map { c, h: gh, w: gw, data })
    }

    /// The patch projection alone, without its norm (CLAP fuses features in between); the
    /// input must be whole patches.
    pub fn project(&self, pixels: &[f32], height: usize, width: usize) -> Result<Map> {
        let (gh, gw, data) = self.embed.forward(pixels, height, width)?;
        Ok(Map { c: self.embed.proj.rows, h: gh, w: gw, data })
    }

    /// The patch embedding's norm, when it has one.
    pub fn norm_stem(&self, x: &mut Map) {
        if let Some(n) = &self.embed_norm {
            n.apply(&mut x.data, x.c);
        }
    }

    /// The window and shift a block uses on a `h × w` grid of stage `si`.
    fn window_for(&self, b: &Block, si: usize, h: usize, w: usize) -> ((usize, usize), (usize, usize)) {
        let win = self.window;
        let shift = if b.shifted { win / 2 } else { 0 };
        let fixed = |res: (usize, usize)| {
            let (wh, ww) = (res.0.min(win), res.1.min(win));
            ((wh, ww), (if res.0 <= wh { 0 } else { shift }, if res.1 <= ww { 0 } else { shift }))
        };
        if let Some(res) = self.stages[si].configured {
            return fixed(res);
        }
        if self.timm {
            // As a timm model built for this input size (`img_size` / `set_input_size`).
            return fixed((h, w));
        }
        // transformers v1: clamp to the grid it is given.
        if h.min(w) <= win {
            let m = h.min(w);
            return ((m, m), (0, 0));
        }
        ((win, win), (shift, shift))
    }

    /// The stages from the stem's output: (final hidden state after the norm, pooled, logits).
    pub fn run(&self, mut x: Map, at: crate::bb::FocusAt, report: &mut dyn FnMut(Report)) -> Result<(Map, Vec<f32>, Vec<f32>)> {
        let mask_value = if self.v2 && !self.timm { -200.0 } else { -100.0 };
        let mut at_block = 0;
        for (si, stage) in self.stages.iter().enumerate() {
            if let Some(m) = &stage.down {
                x = merge(m, &x);
            }
            for b in &stage.blocks {
                crate::stop::check()?;
                at_block += 1;
                if crate::rely::skipped(at_block - 1) {
                    continue;
                }
                if x.c != b.dim {
                    bail!("A Swin block of width {} got {} channels", b.dim, x.c);
                }
                let (h, w, c) = (x.h, x.w, x.c);
                let n = h * w;
                let (win, shift) = self.window_for(b, si, h, w);
                let focus = at.map(|a| cell(a, h, w));
                if self.v2 {
                    let (mixed, maps) = b.attend(&x.data, h, w, win, shift, self.timm, mask_value, focus)?;
                    let mut y = b.proj.forward(&mixed, n);
                    b.norm1.apply(&mut y, c);
                    crate::nn::add(&mut x.data, &y);
                    let mut f = b.fc1.forward(&x.data, n);
                    f.iter_mut().for_each(|v| *v = b.act.apply(*v));
                    let mut f = b.fc2.forward(&f, n);
                    b.norm2.apply(&mut f, c);
                    crate::nn::add(&mut x.data, &f);
                    crate::inner::layer(at_block - 1, &mut x.data, c);
                    report(Report { h, w, heads: b.heads, maps, norms: norms(&x.data, c) });
                } else {
                    let mut a = x.data.clone();
                    b.norm1.apply(&mut a, c);
                    let (mixed, maps) = b.attend(&a, h, w, win, shift, self.timm, mask_value, focus)?;
                    crate::nn::add(&mut x.data, &b.proj.forward(&mixed, n));
                    let mut f = x.data.clone();
                    b.norm2.apply(&mut f, c);
                    let mut f = b.fc1.forward(&f, n);
                    f.iter_mut().for_each(|v| *v = b.act.apply(*v));
                    crate::nn::add(&mut x.data, &b.fc2.forward(&f, n));
                    crate::inner::layer(at_block - 1, &mut x.data, c);
                    report(Report { h, w, heads: b.heads, maps, norms: norms(&x.data, c) });
                }
            }
        }
        self.norm.apply(&mut x.data, x.c);
        let pooled = crate::bb::mean_cells(&x);
        let logits = self.head.as_ref().map(|h| h.forward(&pooled, 1)).unwrap_or_default();
        Ok((x, pooled, logits))
    }
}
