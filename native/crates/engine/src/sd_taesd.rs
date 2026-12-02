//! TAESD, diffusers' `AutoencoderTiny`: a small conv-only VAE that turns latents into pictures
//! (and back) far faster than the full VAE, close enough for step previews.
//!
//! Both coders are a flat `Sequential` of 3×3 convs, ReLU and residual blocks
//! (`conv → ReLU → conv → ReLU → conv`, plus the input, then ReLU). Encoder: the input mapped
//! from [-1, 1] to [0, 1], a first conv, then per stage a stride-2 conv (no bias) and blocks,
//! and a last conv to the latent channels. Decoder: `tanh(z / 3) · 3`, a conv and ReLU, then
//! per stage blocks, nearest 2× upsampling and a conv (no bias; the last one has a bias and
//! gives RGB), and the result mapped to [-1, 1]. Layers without weights (ReLU, Upsample,
//! Clamp) are gaps in the numbering, so the order is read from the weight names: a diffusers
//! folder (`encoder.layers.N.…`, `decoder.layers.N.…`) or the original single files
//! (`taesd_decoder.safetensors`, `N.…`).

use modeldive_core::{bail, Result, Source};

use crate::sd_nn::{has, Conv, Map};

enum Layer {
    Conv(Conv),
    /// A conv after a nearest 2× upsampling (decoder).
    UpConv(Conv),
    Block([Conv; 3], Option<Conv>),
}

pub struct Coder {
    layers: Vec<Layer>,
}

fn relu(m: &mut Map) {
    for v in &mut m.data {
        *v = v.max(0.0);
    }
}

impl Coder {
    /// The layers under `prefix` (ending in "." or empty); `decoder` picks the decoder's rules.
    pub fn load(s: &dyn Source, prefix: &str, decoder: bool) -> Result<Coder> {
        let mut idx: Vec<usize> = s
            .tensors()
            .iter()
            .filter_map(|t| t.name.strip_prefix(prefix))
            .filter_map(|rest| rest.split('.').next()?.parse::<usize>().ok())
            .collect();
        idx.sort_unstable();
        idx.dedup();
        if idx.is_empty() {
            bail!("No TAESD layers under \"{prefix}\"");
        }
        let mut layers = Vec::new();
        for (k, i) in idx.iter().enumerate() {
            let p = format!("{prefix}{i}");
            if has(s, &format!("{p}.conv.0.weight")) {
                let c = |j: usize| Conv::same(s, &format!("{p}.conv.{j}"));
                let skip = if has(s, &format!("{p}.skip.weight")) { Some(Conv::same(s, &format!("{p}.skip"))?) } else { None };
                layers.push(Layer::Block([c(0)?, c(2)?, c(4)?], skip));
            } else if has(s, &format!("{p}.weight")) {
                let biased = has(s, &format!("{p}.bias"));
                let layer = match (decoder, k == 0 || biased) {
                    (_, true) => Layer::Conv(Conv::same(s, &p)?),
                    (false, false) => Layer::Conv(Conv::load(s, &p, 2, [1; 4])?),
                    (true, false) => Layer::UpConv(Conv::same(s, &p)?),
                };
                layers.push(layer);
            } else {
                bail!("TAESD layer {p} is neither a conv nor a block");
            }
        }
        Ok(Coder { layers })
    }

    fn run(&self, x: &Map, relu_after_first: bool) -> Result<Map> {
        let mut h = x.clone();
        for (k, l) in self.layers.iter().enumerate() {
            h = match l {
                Layer::Conv(c) => c.forward(&h)?,
                Layer::UpConv(c) => c.forward(&h.upsample2())?,
                Layer::Block([a, b, c], skip) => {
                    let mut y = a.forward(&h)?;
                    relu(&mut y);
                    y = b.forward(&y)?;
                    relu(&mut y);
                    y = c.forward(&y)?;
                    match skip {
                        Some(sk) => y.add(&sk.forward(&h)?),
                        None => y.add(&h),
                    }
                    relu(&mut y);
                    y
                }
            };
            if k == 0 && relu_after_first {
                relu(&mut h);
            }
        }
        Ok(h)
    }

    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                Layer::Conv(c) | Layer::UpConv(c) => c.bytes(),
                Layer::Block(cs, sk) => cs.iter().map(Conv::bytes).sum::<usize>() + sk.as_ref().map_or(0, Conv::bytes),
            })
            .sum()
    }
}

pub struct Taesd {
    pub decoder: Coder,
    pub encoder: Option<Coder>,
}

impl Taesd {
    /// From an opened TAESD source: a diffusers folder or an original decoder file.
    pub fn load(s: &dyn Source) -> Result<Taesd> {
        let names = |p: &str| s.tensors().iter().any(|t| t.name.starts_with(p));
        if names("decoder.layers.") {
            let encoder = if names("encoder.layers.") { Some(Coder::load(s, "encoder.layers.", false)?) } else { None };
            return Ok(Taesd { decoder: Coder::load(s, "decoder.layers.", true)?, encoder });
        }
        Ok(Taesd { decoder: Coder::load(s, "", true)?, encoder: None })
    }

    /// A pipeline latent (already scaled, as the UNet sees it) to a picture in [-1, 1].
    pub fn decode(&self, z: &Map) -> Result<Map> {
        let mut x = z.clone();
        for v in &mut x.data {
            *v = (*v / 3.0).tanh() * 3.0;
        }
        let mut out = self.decoder.run(&x, true)?;
        for v in &mut out.data {
            *v = *v * 2.0 - 1.0;
        }
        Ok(out)
    }

    /// A picture in [-1, 1] to a pipeline latent.
    pub fn encode(&self, img: &Map) -> Result<Map> {
        let Some(enc) = &self.encoder else { bail!("This TAESD file has no encoder") };
        let mut x = img.clone();
        for v in &mut x.data {
            *v = (*v + 1.0) / 2.0;
        }
        enc.run(&x, false)
    }

    pub fn bytes(&self) -> usize {
        self.decoder.bytes() + self.encoder.as_ref().map_or(0, Coder::bytes)
    }
}

/// A TAESD beside a pipeline folder: `taesd/` (diffusers) or `taesd_decoder.safetensors`, in the
/// folder or its parent.
pub fn find_beside(folder: &std::path::Path) -> Option<std::path::PathBuf> {
    let dirs = [Some(folder), folder.parent()];
    for d in dirs.into_iter().flatten() {
        for name in ["taesd", "taesd_decoder.safetensors", "taesd/diffusion_pytorch_model.safetensors"] {
            let p = d.join(name);
            if p.join("diffusion_pytorch_model.safetensors").is_file() {
                return Some(p.join("diffusion_pytorch_model.safetensors"));
            }
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}
