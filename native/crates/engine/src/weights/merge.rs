//! Tensor-by-tensor model merging for checkpoints sharing an architecture.
//!
//! Implements the published academic merging formulations:
//! - Weighted linear interpolation.
//! - SLERP (Shoemake, *Animating Rotation with Quaternion Curves*, SIGGRAPH 1985).
//! - Task Arithmetic (Ilharco et al., *Editing Models with Task Arithmetic*, ICLR 2023).
//! - TIES-Merging (Yadav et al., *TIES-Merging: Resolving Interference When Merging Models*, NeurIPS 2023).
//! - DARE (Yu et al., *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*, ICML 2024).

use std::path::Path;

use modeldive_core::{bail, obj, Json, Result, Source};

use super::st_write::{Decl, Dtype, StWriter};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Linear,
    Slerp,
    TaskArithmetic,
    Ties,
    DareTies,
    DareLinear,
}

impl Method {
    pub fn from_name(s: &str) -> Option<Method> {
        Some(match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "linear" => Method::Linear,
            "slerp" => Method::Slerp,
            "task_arithmetic" => Method::TaskArithmetic,
            "ties" => Method::Ties,
            "dare_ties" => Method::DareTies,
            "dare_linear" | "dare" => Method::DareLinear,
            _ => return None,
        })
    }
    pub fn needs_base(self) -> bool {
        !matches!(self, Method::Linear | Method::Slerp)
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub method: Method,
    /// Models and their weights (SLERP: exactly two, `t` is the second's weight).
    pub models: Vec<(String, f32)>,
    pub base: Option<String>,
    pub t: f32,
    pub density: f32,
    pub normalize: bool,
    pub seed: u64,
    pub dtype: Option<Dtype>,
}

/// splitmix64: the deterministic generator DARE uses (reproduced in the Python reference).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64, name: &str) -> Rng {
        let mut h = 0xcbf29ce484222325u64 ^ seed;
        for b in name.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        Rng(h)
    }
    pub fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Spherical linear interpolation (Shoemake 1985), falling back to linear interpolation when
/// the vectors are nearly collinear ($|\hat{a}\cdot\hat{b}| > 0.9995$), with a $10^{-8}$ norm guard.
pub fn slerp(t: f32, a: &[f32], b: &[f32]) -> Vec<f32> {
    let norm = |v: &[f32]| v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let (na, nb) = (norm(a), norm(b));
    let (sa, sb) = (if na > 1e-8 { 1.0 / na } else { 1.0 }, if nb > 1e-8 { 1.0 / nb } else { 1.0 });
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * sa * y as f64 * sb).sum();
    let t = t as f64;
    if dot.abs() > 0.9995 {
        return a.iter().zip(b).map(|(&x, &y)| ((1.0 - t) * x as f64 + t * y as f64) as f32).collect();
    }
    let theta0 = dot.acos();
    let s0t = theta0.sin();
    let th = theta0 * t;
    let (s0, s1) = ((theta0 - th).sin() / s0t, th.sin() / s0t);
    a.iter().zip(b).map(|(&x, &y)| (s0 * x as f64 + s1 * y as f64) as f32).collect()
}

/// Magnitude trim mask (Yadav et al. 2023): keep the top `density` fraction of entries by $|d_i|$.
pub fn magnitude_mask(d: &[f32], density: f32) -> Vec<bool> {
    if density >= 1.0 {
        return vec![true; d.len()];
    }
    let k = (density as f64 * d.len() as f64) as usize;
    let mut idx: Vec<usize> = (0..d.len()).collect();
    idx.sort_by(|&a, &b| d[b].abs().total_cmp(&d[a].abs()).then(a.cmp(&b)));
    let mut m = vec![false; d.len()];
    for &i in &idx[..k.min(d.len())] {
        m[i] = true;
    }
    m
}

/// Merge one tensor. `xs` = the models' values, `base` = the base model's (task methods).
pub fn merge_tensor(o: &Options, name: &str, xs: &[Vec<f32>], base: Option<&[f32]>) -> Vec<f32> {
    let n = xs[0].len();
    let w: Vec<f32> = o.models.iter().map(|m| m.1).collect();
    match o.method {
        Method::Linear => {
            let sw: f32 = w.iter().sum();
            let div = if o.normalize && sw != 0.0 { sw } else { 1.0 };
            (0..n).map(|i| xs.iter().zip(&w).map(|(x, &wi)| x[i] * wi).sum::<f32>() / div).collect()
        }
        Method::Slerp => slerp(o.t, &xs[0], &xs[1]),
        _ => {
            let base = base.expect("task methods need a base");
            // Task vectors, sparsified.
            let mut deltas: Vec<Vec<f32>> = xs.iter().map(|x| x.iter().zip(base).map(|(a, b)| a - b).collect()).collect();
            match o.method {
                Method::Ties => {
                    for d in deltas.iter_mut() {
                        let m = magnitude_mask(d, o.density);
                        d.iter_mut().zip(m).for_each(|(v, k)| if !k { *v = 0.0 });
                    }
                }
                Method::DareTies | Method::DareLinear => {
                    for (mi, d) in deltas.iter_mut().enumerate() {
                        let mut r = Rng::new(o.seed.wrapping_add(mi as u64), name);
                        let keep = o.density.clamp(1e-6, 1.0);
                        for v in d.iter_mut() {
                            *v = if r.next_f32() < keep { *v / keep } else { 0.0 };
                        }
                    }
                }
                _ => {}
            }
            let weighted: Vec<Vec<f32>> = deltas.iter().zip(&w).map(|(d, &wi)| d.iter().map(|v| v * wi).collect()).collect();
            let consensus = matches!(o.method, Method::Ties | Method::DareTies);
            // torch.sign: 0 for 0 (f32::signum gives ±1 for ±0).
            let sgn = |v: f32| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
            let mut out = vec![0f32; n];
            for i in 0..n {
                let (mut mixed, mut div) = (0f32, 0f32);
                let sign = if consensus { sgn(weighted.iter().map(|d| d[i]).sum::<f32>()) } else { 0.0 };
                for (k, d) in weighted.iter().enumerate() {
                    let keep = !consensus || sgn(d[i]) == sign;
                    if keep {
                        mixed += d[i];
                        div += w[k];
                    }
                }
                if o.normalize {
                    // Guard zero divisor when normalising consensus or task-arithmetic sums.
                    if (consensus && div == 0.0) || (!consensus && div.abs() < 1e-8) {
                        div = 1.0;
                    }
                    mixed /= div;
                }
                out[i] = base[i] + mixed;
            }
            out
        }
    }
}

/// Merge whole models into safetensors at `out` (a folder or a .safetensors path).
pub fn run(o: &Options, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    if o.models.is_empty() || (o.method == Method::Slerp && o.models.len() != 2) {
        bail!("SLERP merges exactly two models; the other methods need at least one");
    }
    if o.method.needs_base() && o.base.is_none() {
        bail!("This method works on differences from a base model; choose the base");
    }
    let sources: Vec<Box<dyn Source>> = o.models.iter().map(|m| crate::gguf::open(Path::new(&m.0))).collect::<Result<_>>()?;
    let base = match &o.base {
        Some(b) => Some(crate::gguf::open(Path::new(b))?),
        None => None,
    };
    let first = &sources[0];
    for (s, m) in sources.iter().zip(&o.models).skip(1) {
        for t in first.tensors() {
            let other = s.info(&t.name).map_err(|_| modeldive_core::Error::new(format!("{} has no tensor {} — the models must share an architecture", m.0, t.name)))?;
            if other.shape != t.shape {
                bail!("{}: shape {:?} in one model and {:?} in {}", t.name, t.shape, other.shape, m.0);
            }
        }
    }
    if let Some(b) = &base {
        let bname = o.base.as_deref().unwrap_or("base");
        for t in first.tensors() {
            let other = b.info(&t.name).map_err(|_| modeldive_core::Error::new(format!("{bname} has no tensor {} — the base model must share an architecture", t.name)))?;
            if other.shape != t.shape {
                bail!("{}: shape {:?} in model and {:?} in {bname}", t.name, t.shape, other.shape);
            }
        }
    }
    let out = if out.extension().is_none() { out.join("model.safetensors") } else { out.to_path_buf() };
    let decls: Vec<Decl> = first.tensors().iter().map(|t| Decl::new(&t.name, &t.shape, o.dtype.unwrap_or_else(|| Dtype::like(&t.dtype)))).collect();
    let part = out.with_extension("safetensors.part");
    let meta = vec![("format".to_string(), "pt".to_string()), ("merge_method".into(), format!("{:?}", o.method).to_lowercase())];
    let mut w = StWriter::create(&part, decls.clone(), &meta)?;
    let total: u64 = first.tensors().iter().map(|t| t.numel()).sum();
    let mut done = 0u64;
    let r = (|| -> Result<()> {
        for (t, d) in first.tensors().iter().zip(&decls) {
            modeldive_core::stop::check()?;
            let numel = t.numel();
            let dt = Dtype::from_name(&d.dtype).unwrap_or(Dtype::F32);
            // Whole tensors: TIES ranks magnitudes and SLERP normalises over the full tensor.
            let xs: Vec<Vec<f32>> = sources.iter().map(|s| s.read_range(&t.name, 0, numel)).collect::<Result<_>>()?;
            let b = match &base {
                Some(b) => Some(b.read_range(&t.name, 0, numel)?),
                None => None,
            };
            let y = if t.shape.len() < 2 && o.method == Method::Slerp {
                slerp(o.t, &xs[0], &xs[1])
            } else {
                merge_tensor(o, &t.name, &xs, b.as_deref())
            };
            let mut bytes = Vec::with_capacity(y.len() * dt.size());
            dt.encode(&y, &mut bytes);
            w.tensor(&bytes)?;
            done += numel;
            progress(done as f64 / total.max(1) as f64, &t.name);
        }
        Ok(())
    })();
    if let Err(e) = r {
        drop(w);
        std::fs::remove_file(&part).ok();
        return Err(e);
    }
    let bytes = w.finish()?;
    if let Err(e) = std::fs::rename(&part, &out) {
        std::fs::remove_file(&part).ok();
        return Err(e.into());
    }
    super::tools::copy_sidecars(&first.folder(), out.parent().unwrap_or(Path::new(".")));
    Ok(obj! { "file" => out.to_string_lossy().to_string(), "tensors" => decls.len() as i64, "bytes" => bytes as i64, "seconds" => started.elapsed().as_secs_f64() })
}
