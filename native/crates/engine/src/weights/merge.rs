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

use super::output;
use super::st_write::{Decl, Dtype, ShardedStWriter, MAX_SHARD_BYTES};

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

/// Magnitude trim mask (Yadav et al. 2023): keep the top `density` fraction of entries by $|d_i|$
/// in expected $O(n)$ time via partial selection (`select_nth_unstable_by`).
pub fn magnitude_mask(d: &[f32], density: f32) -> Vec<bool> {
    if density >= 1.0 {
        return vec![true; d.len()];
    }
    let k = ((density as f64).max(0.0) * d.len() as f64) as usize;
    if k == 0 {
        return vec![false; d.len()];
    }
    if k >= d.len() {
        return vec![true; d.len()];
    }
    let mut idx: Vec<usize> = (0..d.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| d[b].abs().total_cmp(&d[a].abs()).then(a.cmp(&b)));
    let mut m = vec![false; d.len()];
    for &i in &idx[..k] {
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

/// Stream-merge one tensor directly into `w` in bounded chunks so large 70B tensors never
/// accumulate multi-GB intermediate buffers.
#[allow(clippy::too_many_arguments)]
fn stream_merge_tensor(
    o: &Options,
    name: &str,
    numel: u64,
    dt: Dtype,
    sources: &[Box<dyn Source>],
    base: Option<&dyn Source>,
    w: &mut ShardedStWriter,
) -> Result<()> {
    // 4M floats = 16 MiB per chunk buffer.
    const CHUNK: u64 = 4_194_304;
    let weights: Vec<f32> = o.models.iter().map(|m| m.1).collect();
    let mut bytes = Vec::new();
    match o.method {
        Method::Linear => {
            let sw: f32 = weights.iter().sum();
            let div = if o.normalize && sw != 0.0 { sw } else { 1.0 };
            let mut off = 0u64;
            let mut acc = Vec::new();
            while off < numel {
                modeldive_core::stop::check()?;
                let n = CHUNK.min(numel - off);
                acc.clear();
                acc.resize(n as usize, 0.0f32);
                for (s, &wi) in sources.iter().zip(&weights) {
                    let v = s.read_range(name, off, n)?;
                    for (a, &x) in acc.iter_mut().zip(&v) {
                        *a += x * wi;
                    }
                }
                if div != 1.0 {
                    acc.iter_mut().for_each(|a| *a /= div);
                }
                bytes.clear();
                dt.encode(&acc, &mut bytes);
                w.part(&bytes)?;
                off += n;
            }
            w.end()
        }
        Method::Slerp => {
            // Two-pass streaming SLERP: pass 1 computes norms & dot over chunks, pass 2 streams output.
            let (mut na2, mut nb2, mut dot_raw) = (0f64, 0f64, 0f64);
            let mut off = 0u64;
            while off < numel {
                modeldive_core::stop::check()?;
                let n = CHUNK.min(numel - off);
                let a = sources[0].read_range(name, off, n)?;
                let b = sources[1].read_range(name, off, n)?;
                for (&x, &y) in a.iter().zip(&b) {
                    let (xf, yf) = (x as f64, y as f64);
                    na2 += xf * xf;
                    nb2 += yf * yf;
                    dot_raw += xf * yf;
                }
                off += n;
            }
            let (na, nb) = (na2.sqrt(), nb2.sqrt());
            let (sa, sb) = (if na > 1e-8 { 1.0 / na } else { 1.0 }, if nb > 1e-8 { 1.0 / nb } else { 1.0 });
            let dot = dot_raw * sa * sb;
            let t = o.t as f64;
            let (s0, s1) = if dot.abs() > 0.9995 {
                (1.0 - t, t)
            } else {
                let theta0 = dot.clamp(-1.0, 1.0).acos();
                let s0t = theta0.sin();
                let th = theta0 * t;
                ((theta0 - th).sin() / s0t, th.sin() / s0t)
            };
            let mut off = 0u64;
            let mut out = Vec::new();
            while off < numel {
                modeldive_core::stop::check()?;
                let n = CHUNK.min(numel - off);
                let a = sources[0].read_range(name, off, n)?;
                let b = sources[1].read_range(name, off, n)?;
                out.clear();
                out.extend(a.iter().zip(&b).map(|(&x, &y)| (s0 * x as f64 + s1 * y as f64) as f32));
                bytes.clear();
                dt.encode(&out, &mut bytes);
                w.part(&bytes)?;
                off += n;
            }
            w.end()
        }
        Method::TaskArithmetic | Method::DareLinear => {
            let base = base.expect("task methods need a base");
            let mut rngs: Vec<Rng> = (0..sources.len()).map(|mi| Rng::new(o.seed.wrapping_add(mi as u64), name)).collect();
            let keep = o.density.clamp(1e-6, 1.0);
            let is_dare = o.method == Method::DareLinear;
            let sw: f32 = weights.iter().sum();
            let div = if o.normalize { if sw.abs() < 1e-8 { 1.0 } else { sw } } else { 1.0 };
            let mut off = 0u64;
            let mut acc = Vec::new();
            while off < numel {
                modeldive_core::stop::check()?;
                let n = CHUNK.min(numel - off);
                let bv = base.read_range(name, off, n)?;
                acc.clear();
                acc.resize(n as usize, 0.0f32);
                for (mi, (s, &wi)) in sources.iter().zip(&weights).enumerate() {
                    let v = s.read_range(name, off, n)?;
                    if is_dare {
                        let r = &mut rngs[mi];
                        for ((a, &x), &b) in acc.iter_mut().zip(&v).zip(&bv) {
                            let d = if r.next_f32() < keep { (x - b) / keep } else { 0.0 };
                            *a += d * wi;
                        }
                    } else {
                        for ((a, &x), &b) in acc.iter_mut().zip(&v).zip(&bv) {
                            *a += (x - b) * wi;
                        }
                    }
                }
                for (a, &b) in acc.iter_mut().zip(&bv) {
                    *a = b + *a / div;
                }
                bytes.clear();
                dt.encode(&acc, &mut bytes);
                w.part(&bytes)?;
                off += n;
            }
            w.end()
        }
        Method::Ties | Method::DareTies => {
            // Stream-accumulate consensus sign sums across models one model at a time (never
            // holding both raw `xs` AND `deltas` AND `weighted` simultaneously).
            let base = base.expect("task methods need a base");
            let bv = base.read_range(name, 0, numel)?;
            let n = bv.len();
            let sgn = |v: f32| if v > 0.0 { 1.0f32 } else if v < 0.0 { -1.0 } else { 0.0 };
            let mut weighted: Vec<Vec<f32>> = Vec::with_capacity(sources.len());
            let mut sum_signs = vec![0f32; n];
            let keep = o.density.clamp(1e-6, 1.0);
            for (mi, (s, &wi)) in sources.iter().zip(&weights).enumerate() {
                modeldive_core::stop::check()?;
                let mut d = s.read_range(name, 0, numel)?;
                for (v, &b) in d.iter_mut().zip(&bv) {
                    *v -= b;
                }
                if o.method == Method::Ties {
                    let mask = magnitude_mask(&d, o.density);
                    for (v, keep_i) in d.iter_mut().zip(mask) {
                        if !keep_i {
                            *v = 0.0;
                        }
                    }
                } else {
                    let mut r = Rng::new(o.seed.wrapping_add(mi as u64), name);
                    for v in d.iter_mut() {
                        *v = if r.next_f32() < keep { *v / keep } else { 0.0 };
                    }
                }
                for (v, ss) in d.iter_mut().zip(sum_signs.iter_mut()) {
                    *v *= wi;
                    *ss += *v;
                }
                weighted.push(d);
            }
            let mut out = vec![0f32; n];
            for i in 0..n {
                let sign = sgn(sum_signs[i]);
                let (mut mixed, mut div) = (0f32, 0f32);
                for (k, d) in weighted.iter().enumerate() {
                    if sgn(d[i]) == sign {
                        mixed += d[i];
                        div += weights[k];
                    }
                }
                if o.normalize {
                    if div == 0.0 {
                        div = 1.0;
                    }
                    mixed /= div;
                }
                out[i] = bv[i] + mixed;
            }
            drop(weighted);
            drop(sum_signs);
            drop(bv);
            for chunk in out.chunks(CHUNK as usize) {
                bytes.clear();
                dt.encode(chunk, &mut bytes);
                w.part(&bytes)?;
            }
            w.end()
        }
    }
}

/// Merge whole models into sharded safetensors (`<= 4.5 GB` per shard) at `out` (a folder or a `.safetensors` path).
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
    let target = output::safetensors_target(out)?;
    let out_dir = target.dir.clone();
    let decls: Vec<Decl> = first.tensors().iter().map(|t| Decl::new(&t.name, &t.shape, o.dtype.unwrap_or_else(|| Dtype::like(&t.dtype)))).collect();
    let groups: Vec<Vec<Decl>> = decls.iter().cloned().map(|d| vec![d]).collect();
    let meta = vec![("format".to_string(), "pt".to_string()), ("merge_method".into(), format!("{:?}", o.method).to_lowercase())];
    let mut w = ShardedStWriter::create(&target.file, groups, meta, MAX_SHARD_BYTES)?;
    let total: u64 = first.tensors().iter().map(|t| t.numel()).sum();
    let mut done = 0u64;
    for (t, d) in first.tensors().iter().zip(&decls) {
        modeldive_core::stop::check()?;
        let numel = t.numel();
        let dt = Dtype::from_name(&d.dtype).unwrap_or(Dtype::F32);
        stream_merge_tensor(o, &t.name, numel, dt, &sources, base.as_deref(), &mut w)?;
        done += numel;
        progress(done as f64 / total.max(1) as f64, &t.name);
    }
    let written = w.finish()?;
    super::tools::copy_sidecars(&first.folder(), &out_dir);
    let primary = written.files.first().cloned().unwrap_or_default();
    Ok(obj! {
        "file" => primary,
        "files" => Json::Array(written.files.into_iter().map(Json::Str).collect()),
        "tensors" => decls.len() as i64,
        "removed" => Json::Array(written.removed.into_iter().map(Json::Str).collect()),
        "float64_as_float32" => Json::Array(first.tensors().iter().filter(|t| o.dtype.is_none() && t.dtype == "float64").map(|t| Json::Str(t.name.clone())).collect()),
        "bytes" => written.bytes as i64,
        "seconds" => started.elapsed().as_secs_f64(),
    })
}
