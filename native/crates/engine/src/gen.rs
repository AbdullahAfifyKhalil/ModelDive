//! GANs and normalising flows behind one face: open a file, say what it is, map seeds to latents
//! (torch's CPU generator, so `seed` gives the latent `torch.manual_seed(seed); torch.randn(1, nz)`
//! gives), generate pictures (with truncation and per-layer traces), encode / decode with flows,
//! and the latent tools the Generate view uses (interpolation, principal directions).

use std::path::Path;
use std::sync::Arc;

use modeldive_core::{bail, Json, Result, Source};

use crate::flow::{Glow, RealNvp};
use crate::gan::{Dcgan, StyleGan2};
use crate::gen_nn::Chw;

#[derive(Clone)]
pub enum Model {
    Dcgan(Dcgan),
    StyleGan2(Box<StyleGan2>),
    Glow(Glow),
    RealNvp(RealNvp),
    /// A generator exported to ONNX (z → picture), run by the graph interpreter.
    Onnx(Arc<crate::graph::Network>, usize),
}

#[derive(Clone)]
pub struct Gen {
    pub model: Model,
    pub origin: String,
    /// Glow: the picture size it was trained on (from the sidecar; default 32).
    pub size: usize,
    pub notes: Vec<String>,
}

/// A sidecar beside the file (`<stem>.gen.json` / `gen.json`).
pub fn sidecar(path: &Path) -> Json {
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = stem.trim_end_matches("_full").trim_end_matches("_ts").trim_end_matches("_ckpt").to_string();
    for name in [format!("{stem}.gen.json"), "gen.json".into()] {
        if let Ok(t) = std::fs::read_to_string(dir.join(name)) {
            if let Ok(j) = Json::parse(&t) {
                return j;
            }
        }
    }
    Json::object()
}

/// Which generative family an opened file holds, if any.
pub fn family_of(src: &dyn Source, side: &Json) -> Option<&'static str> {
    if let Some(t) = side.get("type").and_then(Json::as_str) {
        return Some(match t {
            "stylegan2" => "stylegan2",
            "glow" => "glow",
            "realnvp" => "realnvp",
            _ => "dcgan",
        });
    }
    if crate::gan::sg2_prefix(src).is_some() {
        return Some("stylegan2");
    }
    if crate::flow::glow_prefix(src).is_some() {
        return Some("glow");
    }
    if crate::flow::is_realnvp(src) {
        return Some("realnvp");
    }
    if crate::gan::looks_like_dcgan(src) {
        return Some("dcgan");
    }
    None
}

/// Whether a path is a GAN or flow ModelDive can run (reads headers and names only).
pub fn looks_generative(path: &Path) -> bool {
    let Ok(src) = modeldive_core::open(path) else { return false };
    let side = sidecar(path);
    if src.format().contains("onnx") {
        return side.get("type").and_then(Json::as_str).is_some_and(|t| t.starts_with("dcgan"));
    }
    family_of(src.as_ref(), &side).is_some()
}

impl Gen {
    pub fn open(path: &Path) -> Result<Gen> {
        let src = modeldive_core::open(path)?;
        let side = sidecar(path);
        let size = side.get("size").and_then(Json::as_i64).unwrap_or(32) as usize;
        if src.format().contains("onnx") {
            let net = crate::graph::Network::from_source(src.as_ref())?;
            let nz = net.inputs.first().and_then(|p| p.dims.get(1).copied().flatten()).unwrap_or(100);
            return Ok(Gen { model: Model::Onnx(Arc::new(net), nz), origin: "ONNX graph".into(), size, notes: vec!["run by the ONNX interpreter: no per-layer view".into()] });
        }
        let meta = src.metadata();
        let origin = if meta.get("modules").is_some() {
            "pickled PyTorch model"
        } else if meta.get("torchscript_modules").is_some() {
            "TorchScript"
        } else {
            "PyTorch state dict"
        };
        let model = match family_of(src.as_ref(), &side) {
            Some("stylegan2") => Model::StyleGan2(Box::new(crate::gan::open_stylegan2(src.as_ref(), origin)?)),
            Some("glow") => Model::Glow(crate::flow::open_glow(src.as_ref())?),
            Some("realnvp") => Model::RealNvp(crate::flow::open_realnvp(src.as_ref())?),
            Some(_) => Model::Dcgan(crate::gan::open_dcgan(src.as_ref(), &side)?),
            None => bail!("not a GAN or normalising flow ModelDive recognises"),
        };
        Ok(Gen { model, origin: origin.into(), size, notes: Vec::new() })
    }

    pub fn is_flow(&self) -> bool {
        matches!(self.model, Model::Glow(_) | Model::RealNvp(_))
    }

    pub fn is_discriminator(&self) -> bool {
        matches!(&self.model, Model::Dcgan(d) if !d.generator)
    }

    pub fn family(&self) -> &'static str {
        match &self.model {
            Model::Dcgan(d) if d.generator => "DCGAN generator",
            Model::Dcgan(_) => "DCGAN discriminator",
            Model::StyleGan2(_) => "StyleGAN2 generator",
            Model::Glow(_) => "Glow",
            Model::RealNvp(_) => "RealNVP",
            Model::Onnx(..) => "GAN generator (ONNX)",
        }
    }

    pub fn params(&self) -> usize {
        match &self.model {
            Model::Dcgan(d) => d.params(),
            Model::StyleGan2(g) => g.params,
            Model::Glow(g) => g.params,
            Model::RealNvp(r) => r.params,
            Model::Onnx(n, _) => n.weights.values().map(|t| t.data.len()).sum(),
        }
    }

    pub fn describe(&self) -> String {
        let p = self.params();
        match &self.model {
            Model::Dcgan(d) if d.generator => format!("DCGAN generator ({} latents → {}×{} picture, {} layers, {p} parameters, {})", d.nz, d.out_size(), d.out_size(), d.layers.len(), self.origin),
            Model::Dcgan(d) => format!("DCGAN discriminator ({} channels in, {} layers, {p} parameters, {})", d.nz, d.layers.len(), self.origin),
            Model::StyleGan2(g) => format!("StyleGAN2 generator ({}×{}, style {} , {} mapping layers, {p} parameters, {})", g.size, g.size, g.style_dim, g.n_mlp, self.origin),
            Model::Glow(g) => format!("Glow ({} blocks × {} flows, {} 1×1 convs, {} coupling, {p} parameters, {})", g.n_block(), g.n_flow, if g.lu { "LU" } else { "plain" }, if g.affine { "affine" } else { "additive" }, self.origin),
            Model::RealNvp(r) => format!("RealNVP ({}-D, {} couplings, {p} parameters, {})", r.dim, r.layers(), self.origin),
            Model::Onnx(_, nz) => format!("GAN generator from ONNX ({nz} latents)"),
        }
    }

    /// The latent length.
    pub fn latent_dim(&self) -> usize {
        match &self.model {
            Model::Dcgan(d) => {
                if d.generator {
                    d.nz
                } else {
                    0
                }
            }
            Model::StyleGan2(g) => g.style_dim,
            Model::Glow(g) => g.in_channel * self.size * self.size,
            Model::RealNvp(r) => r.dim,
            Model::Onnx(_, nz) => *nz,
        }
    }

    /// `torch.manual_seed(seed); torch.randn(1, latent_dim)`.
    pub fn z_from_seed(&self, seed: u64) -> Vec<f32> {
        crate::sd_rng::TorchGen::new(seed).randn(self.latent_dim())
    }

    /// Latent → picture (C × H × W, values about [−1, 1] for GANs, [−0.5, 0.5] for Glow; a
    /// 1 × 1 × D "picture" for RealNVP). `psi` truncates StyleGAN2; `temperature` scales flow ε.
    pub fn generate(&self, z: &[f32], psi: f32, temperature: f32) -> Result<Chw> {
        Ok(match &self.model {
            Model::Dcgan(d) if d.generator => d.generate(z, false).0,
            Model::Dcgan(_) => bail!("a discriminator scores pictures; it does not generate"),
            Model::StyleGan2(g) => g.generate(z, psi, false).0,
            Model::Glow(g) => g.decode(&self.split_glow(g, z), false, temperature, None),
            Model::RealNvp(r) => {
                let zz: Vec<f32> = z.iter().map(|v| v * temperature).collect();
                Chw::new(1, 1, r.dim, r.sample(&zz, None))
            }
            Model::Onnx(net, nz) => {
                use crate::graph::Tensor;
                let name = net.inputs.first().map(|p| p.name.clone()).unwrap_or_default();
                let outs = net.run(vec![(name, Tensor::new(vec![1, *nz, 1, 1], z.to_vec()))], &mut |_| crate::inspect::Flow::Continue)?;
                let first = net.outputs.first().map(|o| o.name.clone()).unwrap_or_default();
                let y = outs.get(&first).ok_or_else(|| modeldive_core::Error::new("no output"))?;
                let s = &y.shape;
                if s.len() != 4 {
                    bail!("the ONNX generator's output is not a picture batch: {s:?}");
                }
                Chw::new(s[1], s[2], s[3], y.data.clone())
            }
        })
    }

    /// Split a flat Glow latent into the per-block ε shapes.
    pub fn split_glow(&self, g: &Glow, z: &[f32]) -> Vec<Chw> {
        let mut out = Vec::new();
        let mut at = 0;
        for (c, h, w) in g.latent_shapes(self.size, self.size) {
            let n = c * h * w;
            let mut d = z.get(at..at + n).map(<[f32]>::to_vec).unwrap_or_default();
            d.resize(n, 0.0);
            out.push(Chw::new(c, h, w, d));
            at += n;
        }
        out
    }

    /// Value range of the generated pictures (for display).
    pub fn range(&self) -> (f32, f32) {
        match &self.model {
            Model::Glow(_) => (-0.5, 0.5),
            _ => (-1.0, 1.0),
        }
    }
}

/// Linear interpolation.
pub fn lerp(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + (b - a) * t).collect()
}

/// Spherical interpolation (falls back to linear for nearly parallel vectors).
pub fn slerp(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    let na = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb = b.iter().map(|v| v * v).sum::<f32>().sqrt();
    let dot = (a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / (na * nb).max(1e-12)).clamp(-1.0, 1.0);
    let om = dot.acos();
    if om.abs() < 1e-4 {
        return lerp(a, b, t);
    }
    let so = om.sin();
    let (fa, fb) = (((1.0 - t) * om).sin() / so, (t * om).sin() / so);
    a.iter().zip(b).map(|(a, b)| fa * a + fb * b).collect()
}

/// The top `k` principal directions of sampled latent rows (power iteration with deflation),
/// with each direction's standard deviation.
pub fn principal_directions(rows: &[Vec<f32>], k: usize) -> Vec<(Vec<f32>, f32)> {
    let n = rows.len();
    if n < 2 {
        return Vec::new();
    }
    let d = rows[0].len();
    let mut mean = vec![0f64; d];
    for r in rows {
        for (m, v) in mean.iter_mut().zip(r) {
            *m += *v as f64 / n as f64;
        }
    }
    let mut cov = vec![0f64; d * d];
    for r in rows {
        let c: Vec<f64> = r.iter().zip(&mean).map(|(v, m)| *v as f64 - m).collect();
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] += c[i] * c[j] / (n - 1) as f64;
            }
        }
    }
    let mut out = Vec::new();
    for comp in 0..k.min(d) {
        let mut v: Vec<f64> = (0..d).map(|i| if i == comp { 1.0 } else { 0.1 / (1 + i) as f64 }).collect();
        let mut lambda = 0.0;
        for _ in 0..200 {
            let mut nv = vec![0f64; d];
            for i in 0..d {
                for j in 0..d {
                    nv[i] += cov[i * d + j] * v[j];
                }
            }
            let norm = nv.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-18 {
                break;
            }
            lambda = norm;
            v = nv.iter().map(|x| x / norm).collect();
        }
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] -= lambda * v[i] * v[j];
            }
        }
        out.push((v.iter().map(|&x| x as f32).collect(), lambda.sqrt() as f32));
    }
    out
}

/// A C × H × W picture as RGBA pixels (grey for one channel), mapping `range` to 0–255.
pub fn to_rgba(x: &Chw, range: (f32, f32)) -> Vec<u32> {
    let hw = x.h * x.w;
    let (lo, hi) = range;
    let q = |v: f32| (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0).round() as u32;
    (0..hw)
        .map(|p| {
            let (r, g, b) = if x.c >= 3 { (x.data[p], x.data[hw + p], x.data[2 * hw + p]) } else { (x.data[p], x.data[p], x.data[p]) };
            0xff00_0000 | (q(r) << 16) | (q(g) << 8) | q(b)
        })
        .collect()
}

/// A picture as Glow input: 8-bit RGBA (or grey) resized to `size` → C × size × size in
/// [−0.5, 0.5] (`floor(v/256·n_bins)/n_bins − 0.5` with 8 bits = v/256 − 0.5).
pub fn from_rgba(px: &[u32], w: usize, h: usize, size: usize, channels: usize) -> Chw {
    let mut out = Chw::zeros(channels, size, size);
    for y in 0..size {
        for x in 0..size {
            let sx = (x * w / size).min(w - 1);
            let sy = (y * h / size).min(h - 1);
            let p = px[sy * w + sx];
            let rgb = [(p >> 16) & 255, (p >> 8) & 255, p & 255];
            for c in 0..channels {
                let v = if channels == 1 { (rgb[0] + rgb[1] + rgb[2]) as f32 / 3.0 } else { rgb[c] as f32 };
                out.data[(c * size + y) * size + x] = (v.floor() / 256.0) - 0.5;
            }
        }
    }
    out
}
