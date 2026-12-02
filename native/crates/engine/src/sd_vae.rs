//! diffusers' `AutoencoderKL`: the VAE that turns latents into pictures and back.
//!
//! Decoder: `post_quant_conv`, `conv_in`, a mid block (ResNet, single-head attention, ResNet),
//! up blocks (ResNets, nearest 2× + conv), `norm → SiLU → conv_out`. Encoder: the mirror with
//! stride-2 convs padded only right and bottom, `quant_conv`, and the mean / log-variance
//! halves. Latents are scaled by `scaling_factor` (and shifted by `shift_factor` when set).
//! Large pictures decode in overlapping tiles blended linearly, which bounds memory.

use modeldive_core::{bail, Json, Result, Source};

use crate::sd_attn::VaeAttention;
use crate::sd_nn::{has, Conv, GroupNorm, Map};
use crate::sd_unet::Resnet;

pub struct Coder {
    pub conv_in: Conv,
    /// Each block's ResNets and its resampling conv.
    pub blocks: Vec<(Vec<Resnet>, Option<Conv>)>,
    pub mid1: Resnet,
    pub mid_attn: Option<VaeAttention>,
    pub mid2: Resnet,
    pub norm_out: GroupNorm,
    pub conv_out: Conv,
}

pub struct Vae {
    pub decoder: Coder,
    pub encoder: Option<Coder>,
    pub post_quant: Option<Conv>,
    pub quant: Option<Conv>,
    pub latent_channels: usize,
    pub scaling: f32,
    pub shift: f32,
    /// Picture pixels per latent pixel.
    pub factor: usize,
}

fn load_coder(s: &dyn Source, p: &str, up: bool, groups: usize) -> Result<Coder> {
    let eps = 1e-6;
    let kind = if up { "up_blocks" } else { "down_blocks" };
    let mut blocks = Vec::new();
    let mut i = 0;
    while has(s, &format!("{p}.{kind}.{i}.resnets.0.conv1.weight")) {
        let mut resnets = Vec::new();
        let mut j = 0;
        while has(s, &format!("{p}.{kind}.{i}.resnets.{j}.conv1.weight")) {
            resnets.push(Resnet::load(s, &format!("{p}.{kind}.{i}.resnets.{j}"), groups, eps)?);
            j += 1;
        }
        let sample = if up {
            let c = format!("{p}.{kind}.{i}.upsamplers.0.conv");
            if has(s, &format!("{c}.weight")) { Some(Conv::same(s, &c)?) } else { None }
        } else {
            let c = format!("{p}.{kind}.{i}.downsamplers.0.conv");
            if has(s, &format!("{c}.weight")) { Some(Conv::load(s, &c, 2, [0, 0, 1, 1])?) } else { None }
        };
        blocks.push((resnets, sample));
        i += 1;
    }
    if blocks.is_empty() {
        bail!("No VAE {kind} found under {p}");
    }
    let attn = format!("{p}.mid_block.attentions.0");
    let mid_attn = if has(s, &format!("{attn}.to_q.weight")) || has(s, &format!("{attn}.query.weight")) { Some(VaeAttention::load(s, &attn, groups, eps)?) } else { None };
    Ok(Coder {
        conv_in: Conv::same(s, &format!("{p}.conv_in"))?,
        blocks,
        mid1: Resnet::load(s, &format!("{p}.mid_block.resnets.0"), groups, eps)?,
        mid_attn,
        mid2: Resnet::load(s, &format!("{p}.mid_block.resnets.1"), groups, eps)?,
        norm_out: GroupNorm::load(s, &format!("{p}.conv_norm_out"), groups, eps)?,
        conv_out: Conv::same(s, &format!("{p}.conv_out"))?,
    })
}

impl Coder {
    fn forward(&self, x: &Map, up: bool) -> Result<Map> {
        let mut h = self.conv_in.forward(x)?;
        let mid = |h: &Map| -> Result<Map> {
            let mut h = self.mid1.forward(h, None)?;
            if let Some(a) = &self.mid_attn {
                h = a.forward(&h);
            }
            self.mid2.forward(&h, None)
        };
        if up {
            h = mid(&h)?;
        }
        for (resnets, sample) in &self.blocks {
            for r in resnets {
                h = r.forward(&h, None)?;
            }
            if let Some(c) = sample {
                h = if up { c.forward(&h.upsample2())? } else { c.forward(&h)? };
            }
        }
        if !up {
            h = mid(&h)?;
        }
        self.conv_out.forward(&self.norm_out.forward(&h, true))
    }

    fn bytes(&self) -> usize {
        self.conv_in.bytes() + self.conv_out.bytes() + self.blocks.iter().map(|(r, c)| r.iter().map(Resnet::bytes).sum::<usize>() + c.as_ref().map_or(0, Conv::bytes)).sum::<usize>() + self.mid1.bytes() + self.mid2.bytes() + self.mid_attn.as_ref().map_or(0, |a| a.attn.bytes())
    }
}

impl Vae {
    pub fn load(s: &dyn Source, p: &str, config: &Json) -> Result<Vae> {
        let groups = config.get("norm_num_groups").and_then(Json::as_i64).unwrap_or(32).max(1) as usize;
        let decoder = load_coder(s, &format!("{p}decoder"), true, groups)?;
        let encoder = if has(s, &format!("{p}encoder.conv_in.weight")) { Some(load_coder(s, &format!("{p}encoder"), false, groups)?) } else { None };
        let opt = |n: &str| -> Result<Option<Conv>> { if has(s, &format!("{p}{n}.weight")) { Ok(Some(Conv::same(s, &format!("{p}{n}"))?)) } else { Ok(None) } };
        let latent_channels = decoder.conv_in.cin;
        let factor = 1 << decoder.blocks.iter().filter(|b| b.1.is_some()).count();
        Ok(Vae {
            post_quant: opt("post_quant_conv")?,
            quant: opt("quant_conv")?,
            decoder,
            encoder,
            latent_channels,
            scaling: config.get("scaling_factor").and_then(Json::as_f64).unwrap_or(0.18215) as f32,
            shift: config.get("shift_factor").and_then(Json::as_f64).unwrap_or(0.0) as f32,
            factor,
        })
    }

    pub fn bytes(&self) -> usize {
        self.decoder.bytes() + self.encoder.as_ref().map_or(0, Coder::bytes)
    }

    /// Raw decoder: latent as the decoder reads it (already divided by the scaling factor).
    pub fn decode_raw(&self, z: &Map) -> Result<Map> {
        let z = match &self.post_quant {
            Some(c) => c.forward(z)?,
            None => z.clone(),
        };
        self.decoder.forward(&z, true)
    }

    /// A pipeline latent to a picture in [-1, 1] (pixel-major RGB). Tiles when `tile` latent
    /// pixels is smaller than the latent.
    pub fn decode(&self, latent: &Map, tile: Option<usize>) -> Result<Map> {
        let mut z = latent.clone();
        for v in &mut z.data {
            *v = *v / self.scaling + self.shift;
        }
        match tile {
            Some(t) if z.h > t || z.w > t => self.decode_tiled(&z, t),
            _ => self.decode_raw(&z),
        }
    }

    fn decode_tiled(&self, z: &Map, tile: usize) -> Result<Map> {
        let tile = tile.max(8);
        let overlap = (tile / 4).max(1);
        let stride = tile - overlap;
        let f = self.factor;
        let (oh, ow) = (z.h * f, z.w * f);
        let mut acc = vec![0f32; oh * ow * 3];
        let mut weight = vec![0f32; oh * ow];
        let starts = |n: usize| -> Vec<usize> {
            let mut v = vec![0];
            while v[v.len() - 1] + tile < n {
                v.push((v[v.len() - 1] + stride).min(n.saturating_sub(tile)));
            }
            v
        };
        for &y0 in &starts(z.h) {
            for &x0 in &starts(z.w) {
                let (th, tw) = (tile.min(z.h - y0), tile.min(z.w - x0));
                let mut part = Map::new(z.c, th, tw);
                for y in 0..th {
                    let s = ((y0 + y) * z.w + x0) * z.c;
                    part.data[y * tw * z.c..(y + 1) * tw * z.c].copy_from_slice(&z.data[s..s + tw * z.c]);
                }
                let img = self.decode_raw(&part)?;
                // Weights fall off linearly over the overlap (except at the picture's edges).
                let ramp = |i: usize, n: usize, start: usize, total: usize| -> f32 {
                    let o = (overlap * f) as f32;
                    let a = if start == 0 { 1.0 } else { ((i as f32 + 0.5) / o).min(1.0) };
                    let b = if start + n / f >= total { 1.0 } else { ((n - i) as f32 - 0.5).max(0.0) / o };
                    a.min(b.min(1.0)).max(1e-3)
                };
                for y in 0..img.h {
                    for x in 0..img.w {
                        let wgt = ramp(y, img.h, y0, z.h) * ramp(x, img.w, x0, z.w);
                        let d = (y0 * f + y) * ow + x0 * f + x;
                        weight[d] += wgt;
                        for ch in 0..3 {
                            acc[d * 3 + ch] += wgt * img.data[(y * img.w + x) * img.c + ch];
                        }
                    }
                }
            }
        }
        for (p, w) in weight.iter().enumerate() {
            for ch in 0..3 {
                acc[p * 3 + ch] /= w.max(1e-6);
            }
        }
        Ok(Map { c: 3, h: oh, w: ow, data: acc })
    }

    /// A picture in [-1, 1] to the encoder's (mean, log-variance), unscaled.
    pub fn encode_raw(&self, img: &Map) -> Result<(Map, Map)> {
        let Some(enc) = &self.encoder else { bail!("This VAE has no encoder weights") };
        let mut h = enc.forward(img, false)?;
        if let Some(q) = &self.quant {
            h = q.forward(&h)?;
        }
        let c = h.c / 2;
        let mut mean = Map::new(c, h.h, h.w);
        let mut logvar = Map::new(c, h.h, h.w);
        for p in 0..h.pixels() {
            mean.data[p * c..(p + 1) * c].copy_from_slice(&h.data[p * h.c..p * h.c + c]);
            logvar.data[p * c..(p + 1) * c].copy_from_slice(&h.data[p * h.c + c..(p + 1) * h.c]);
        }
        Ok((mean, logvar))
    }

    /// Scale an encoder sample into a pipeline latent.
    pub fn to_latent(&self, z: &mut Map) {
        for v in &mut z.data {
            *v = (*v - self.shift) * self.scaling;
        }
    }

    /// Bytes the decoder holds at its largest stage for a latent of `h × w` (the peak of a
    /// generation): two full-size feature maps of the widest channel count at that size plus
    /// one column band.
    pub fn decode_peak(&self, h: usize, w: usize) -> usize {
        let mut size = h * w;
        let mut peak = 0usize;
        let mut c = self.decoder.conv_in.cout;
        for (resnets, sample) in &self.decoder.blocks {
            for r in resnets {
                c = r.conv2.cout;
                peak = peak.max(size * c.max(r.conv1.cin) * 4 * 4);
            }
            if sample.is_some() {
                size *= 4;
                peak = peak.max(size * c * 4 * 4);
            }
        }
        peak + (64 << 20)
    }
}

/// A cheap latent → RGB approximation (a fixed 4 × 3 map), for per-step previews.
pub fn latent_rgb(z: &Map, xl: bool) -> Vec<u8> {
    const SD: [[f32; 3]; 4] = [[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350], [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]];
    const XL: [[f32; 3]; 4] = [[0.3651, 0.4232, 0.4341], [-0.2533, -0.0042, 0.1068], [0.1076, 0.1111, -0.0362], [-0.3165, -0.2492, -0.2188]];
    let (m, bias) = if xl { (XL, [0.1084, -0.0175, -0.0011]) } else { (SD, [0.0; 3]) };
    let mut out = Vec::with_capacity(z.pixels() * 3);
    for p in 0..z.pixels() {
        let row = &z.data[p * z.c..(p + 1) * z.c];
        for ch in 0..3 {
            let v: f32 = bias[ch] + row.iter().take(4).enumerate().map(|(i, x)| x * m[i][ch]).sum::<f32>();
            out.push((((v + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    out
}

/// A decoded picture in [-1, 1] to 8-bit RGB, as diffusers' `numpy → PIL` (`round(x · 255)`).
pub fn to_rgb8(img: &Map) -> Vec<u8> {
    let mut out = Vec::with_capacity(img.pixels() * 3);
    for p in 0..img.pixels() {
        for ch in 0..3 {
            let v = (img.data[p * img.c + ch] / 2.0 + 0.5).clamp(0.0, 1.0);
            out.push((v * 255.0).round() as u8);
        }
    }
    out
}
