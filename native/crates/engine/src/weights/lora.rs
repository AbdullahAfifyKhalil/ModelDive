//! LoRA tools on PEFT adapters (`adapter_config.json` + `adapter_model.safetensors`):
//! merge an adapter into its base model (W + s·B·A, s = alpha/r or alpha/√r with rsLoRA),
//! extract an adapter from a fine-tune (truncated SVD of W_ft − W_base at a chosen rank), and
//! change an adapter's rank (truncated SVD of s·B·A).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use modeldive_analysis::linalg::{accumulate_gram, eigh, Matrix};
use modeldive_core::{bail, obj, Error, Json, Result};

use super::st_write::{Decl, Dtype, StWriter};

pub const DEFAULT_TARGETS: &[&str] = &["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

pub struct Adapter {
    pub r: usize,
    pub alpha: f64,
    pub rslora: bool,
    /// Base tensor name ("model.layers.0.self_attn.q_proj.weight") → (A: r×in, B: out×r, r, in, out).
    pub pairs: HashMap<String, (Vec<f32>, Vec<f32>, usize, usize, usize)>,
    pub config: Json,
}

impl Adapter {
    pub fn scale(&self, r: usize) -> f64 {
        if r == 0 {
            return 0.0;
        }
        if self.rslora {
            self.alpha / (r as f64).sqrt()
        } else {
            self.alpha / r as f64
        }
    }
}

fn adapter_files(path: &Path) -> (PathBuf, PathBuf) {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().unwrap_or(Path::new(".")).to_path_buf() };
    let weights = if path.is_file() { path.to_path_buf() } else { dir.join("adapter_model.safetensors") };
    (dir.join("adapter_config.json"), weights)
}

/// "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight" → ("model.layers.0.self_attn.q_proj.weight", 'A').
fn split_name(n: &str) -> Option<(String, char)> {
    let n = n.strip_prefix("base_model.model.").unwrap_or(n);
    for (tag, c) in [(".lora_A.weight", 'A'), (".lora_B.weight", 'B'), (".lora_A.default.weight", 'A'), (".lora_B.default.weight", 'B')] {
        if let Some(stem) = n.strip_suffix(tag) {
            return Some((format!("{stem}.weight"), c));
        }
    }
    None
}

pub fn load(path: &Path) -> Result<Adapter> {
    let (cfg_path, weights) = adapter_files(path);
    let config = Json::parse(&std::fs::read_to_string(&cfg_path).map_err(|_| Error::new(format!("No adapter_config.json in {}", cfg_path.parent().unwrap_or(Path::new(".")).display())))?)?;
    if config.get("fan_in_fan_out").and_then(Json::as_bool) == Some(true) {
        bail!("fan_in_fan_out adapters (GPT-2 Conv1D layers) are not supported");
    }
    let r_raw = config.get("r").and_then(Json::as_i64).unwrap_or(8);
    if r_raw <= 0 {
        bail!("Invalid LoRA rank r={r_raw} in adapter_config.json");
    }
    let r = r_raw as usize;
    let alpha = config.get("lora_alpha").and_then(Json::as_f64).unwrap_or(r as f64);
    let rslora = config.get("use_rslora").and_then(Json::as_bool).unwrap_or(false);
    let s = modeldive_core::open(&weights)?;
    let mut a: HashMap<String, (Vec<f32>, Vec<u64>)> = HashMap::new();
    let mut b: HashMap<String, (Vec<f32>, Vec<u64>)> = HashMap::new();
    for t in s.tensors() {
        let Some((base, which)) = split_name(&t.name) else { continue };
        let v = s.read_range(&t.name, 0, t.numel())?;
        if which == 'A' {
            a.insert(base, (v, t.shape.clone()));
        } else {
            b.insert(base, (v, t.shape.clone()));
        }
    }
    let mut pairs = HashMap::new();
    for (k, (av, ash)) in a {
        let Some((bv, bsh)) = b.remove(&k) else { bail!("{k} has lora_A but no lora_B") };
        if ash.len() != 2 || bsh.len() != 2 || ash[0] == 0 || ash[1] == 0 || bsh[0] == 0 || ash[0] != bsh[1] {
            bail!("{k}: lora_A {ash:?} and lora_B {bsh:?} do not fit together");
        }
        pairs.insert(k, (av, bv, ash[0] as usize, ash[1] as usize, bsh[0] as usize));
    }
    if pairs.is_empty() {
        bail!("No lora_A / lora_B pairs found in {}", weights.display());
    }
    Ok(Adapter { r, alpha, rslora, pairs, config })
}

/// Merge an adapter into its base model; writes safetensors (base dtype kept).
pub fn merge(base: &Path, adapter: &Path, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    let ad = load(adapter)?;
    let src = crate::gguf::open(base)?;
    let out = if out.extension().is_none() { out.join("model.safetensors") } else { out.to_path_buf() };
    let decls: Vec<Decl> = src.tensors().iter().map(|t| Decl::new(&t.name, &t.shape, Dtype::like(&t.dtype))).collect();
    let mut used = 0;
    for k in ad.pairs.keys() {
        if src.info(k).is_err() {
            bail!("The adapter changes {k}, which the base model does not have");
        }
    }
    let part = out.with_extension("safetensors.part");
    let mut w = StWriter::create(&part, decls.clone(), &[("format".into(), "pt".into())])?;
    let total = decls.len();
    let r = (|| -> Result<()> {
        for (i, (t, d)) in src.tensors().iter().zip(&decls).enumerate() {
            modeldive_core::stop::check()?;
            let mut x = src.read_range(&t.name, 0, t.numel())?;
            if let Some((a, b, r, cin, cout)) = ad.pairs.get(&t.name) {
                let (rows, cols) = t.matrix_shape();
                if rows as usize != *cout || cols as usize != *cin {
                    bail!("{}: the adapter is {cout}×{cin}, the weight {rows}×{cols}", t.name);
                }
                let s = ad.scale(*r) as f32;
                add_product(&mut x, b, a, *cout, *r, *cin, s);
                used += 1;
            }
            let dt = Dtype::from_name(&d.dtype).unwrap_or(Dtype::F32);
            let mut bytes = Vec::new();
            dt.encode(&x, &mut bytes);
            w.tensor(&bytes)?;
            progress((i + 1) as f64 / total as f64, &t.name);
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
    super::tools::copy_sidecars(&src.folder(), out.parent().unwrap_or(Path::new(".")));
    Ok(obj! { "file" => out.to_string_lossy().to_string(), "merged_matrices" => used as i64, "bytes" => bytes as i64, "rank" => ad.r as i64, "scale" => ad.scale(ad.r), "seconds" => started.elapsed().as_secs_f64() })
}

/// x (out×in) += s · B (out×r) · A (r×in).
pub fn add_product(x: &mut [f32], b: &[f32], a: &[f32], out: usize, r: usize, cin: usize, s: f32) {
    let x_req = out.checked_mul(cin).expect("add_product x dimensions overflow");
    let b_req = out.checked_mul(r).expect("add_product b dimensions overflow");
    let a_req = r.checked_mul(cin).expect("add_product a dimensions overflow");
    assert!(x.len() >= x_req && b.len() >= b_req && a.len() >= a_req, "add_product buffer lengths do not fit dimensions ({out}×{r}×{cin})");
    if out == 0 || r == 0 || cin == 0 {
        return;
    }
    let xs = SharedF32(x.as_mut_ptr());
    crate::pool::run(out, |o| {
        let xs = &xs;
        // Each task writes its own row.
        let row = unsafe { std::slice::from_raw_parts_mut(xs.0.add(o * cin), cin) };
        for k in 0..r {
            let c = b[o * r + k] * s;
            if c == 0.0 {
                continue;
            }
            for (v, &av) in row.iter_mut().zip(&a[k * cin..(k + 1) * cin]) {
                *v += c * av;
            }
        }
    });
}

struct SharedF32(*mut f32);
unsafe impl Sync for SharedF32 {}

/// Best rank-`r` factors of a matrix d (out×in): returns (A: r×in, B: out×r, singular values,
/// relative Frobenius error of the approximation). B·A ≈ d, split evenly (B = U√S, A = √S·Vᵀ).
pub fn low_rank(d: &[f32], out: usize, cin: usize, r: usize) -> (Vec<f32>, Vec<f32>, Vec<f64>, f64) {
    let r = r.min(out).min(cin).max(1);
    let total: f64 = d.iter().map(|&v| (v as f64).powi(2)).sum();
    // Eigen-decompose the Gram matrix of the smaller side.
    let small_in = cin <= out;
    let side = if small_in { cin } else { out };
    let mut g = vec![0f64; side * side];
    accumulate_gram(d, out, cin, small_in, &mut g);
    let (vals, vecs) = eigh(&Matrix { rows: side, cols: side, data: g }, true);
    let vecs = vecs.unwrap();
    let sv: Vec<f64> = vals.iter().map(|&v| v.max(0.0).sqrt()).collect();
    let mut a = vec![0f32; r * cin];
    let mut b = vec![0f32; out * r];
    for k in 0..r {
        let s = sv[k];
        if s <= 0.0 {
            continue;
        }
        let v = vecs.row(k); // unit eigenvector of length `side`
        let rs = s.sqrt();
        if small_in {
            // v is a right singular vector; u·s = d·v.
            for o in 0..out {
                let us: f64 = d[o * cin..(o + 1) * cin].iter().zip(v).map(|(&x, &y)| x as f64 * y).sum();
                b[o * r + k] = (us / rs) as f32;
            }
            for (c, &vv) in v.iter().enumerate() {
                a[k * cin + c] = (vv * rs) as f32;
            }
        } else {
            // v is a left singular vector; s·vᵀ = uᵀ·d.
            for c in 0..cin {
                let sv_c: f64 = (0..out).map(|o| d[o * cin + c] as f64 * v[o]).sum();
                a[k * cin + c] = (sv_c / rs) as f32;
            }
            for (o, &uu) in v.iter().enumerate() {
                b[o * r + k] = (uu * rs) as f32;
            }
        }
    }
    let kept: f64 = sv[..r].iter().map(|s| s * s).sum();
    let err = ((total - kept).max(0.0) / total.max(1e-30)).sqrt();
    (a, b, sv, err)
}

fn targeted(name: &str, targets: &[String]) -> bool {
    let Some(stem) = name.strip_suffix(".weight") else { return false };
    let last = stem.rsplit('.').next().unwrap_or("");
    targets.iter().any(|t| t == last)
}

fn write_adapter(out: &Path, factors: &[(String, Vec<f32>, Vec<f32>, usize, usize, usize)], r: usize, alpha: f64, base_name: &str, targets: &[String]) -> Result<u64> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(out)?;
    let mut decls = Vec::new();
    for (n, _, _, rr, cin, cout) in factors {
        let stem = n.strip_suffix(".weight").unwrap_or(n);
        decls.push(Decl::new(&format!("base_model.model.{stem}.lora_A.weight"), &[*rr as u64, *cin as u64], Dtype::F32));
        decls.push(Decl::new(&format!("base_model.model.{stem}.lora_B.weight"), &[*cout as u64, *rr as u64], Dtype::F32));
    }
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let final_st = out.join("adapter_model.safetensors");
    let part_st = out.join(format!(".adapter_model.safetensors.{}.{seq}.part", std::process::id()));
    let mut w = StWriter::create(&part_st, decls, &[("format".into(), "pt".into())])?;
    for (_, a, b, ..) in factors {
        let mut bytes = Vec::new();
        Dtype::F32.encode(a, &mut bytes);
        w.tensor(&bytes)?;
        bytes.clear();
        Dtype::F32.encode(b, &mut bytes);
        w.tensor(&bytes)?;
    }
    let size = w.finish()?;
    if let Err(e) = std::fs::rename(&part_st, &final_st) {
        std::fs::remove_file(&part_st).ok();
        return Err(e.into());
    }
    let cfg = obj! {
        "peft_type" => "LORA",
        "task_type" => "CAUSAL_LM",
        "r" => r as i64,
        "lora_alpha" => alpha,
        "lora_dropout" => 0.0,
        "bias" => "none",
        "fan_in_fan_out" => false,
        "use_rslora" => false,
        "target_modules" => Json::Array(targets.iter().map(|t| Json::Str(t.clone())).collect()),
        "base_model_name_or_path" => base_name,
        "inference_mode" => true,
    };
    crate::interp::write_atomic(&out.join("adapter_config.json"), cfg.to_pretty().as_bytes())?;
    Ok(size)
}

/// Extract a rank-`r` adapter from `tuned` − `base`.
pub fn extract(base: &Path, tuned: &Path, out: &Path, r: usize, targets: &[String], progress: &dyn Fn(f64, &str)) -> Result<Json> {
    if r == 0 {
        bail!("LoRA rank r must be at least 1");
    }
    let started = std::time::Instant::now();
    let sb = crate::gguf::open(base)?;
    let st = crate::gguf::open(tuned)?;
    let names: Vec<String> = sb.tensors().iter().filter(|t| t.shape.len() == 2 && targeted(&t.name, targets)).map(|t| t.name.clone()).collect();
    if names.is_empty() {
        bail!("No matrices match the target modules {targets:?}");
    }
    let mut factors = Vec::new();
    let mut errs = Vec::new();
    for (i, n) in names.iter().enumerate() {
        modeldive_core::stop::check()?;
        let info = sb.info(n)?;
        let ti = st.info(n).map_err(|_| Error::new(format!("The fine-tune has no tensor {n}")))?;
        if ti.shape != info.shape {
            bail!("{n} has different shapes in the two models");
        }
        let (out_d, cin) = (info.shape[0] as usize, info.shape[1] as usize);
        let wb = sb.read_range(n, 0, info.numel())?;
        let wt = st.read_range(n, 0, info.numel())?;
        let d: Vec<f32> = wt.iter().zip(&wb).map(|(a, b)| a - b).collect();
        if d.iter().all(|&v| v == 0.0) {
            continue;
        }
        let (a, b, _, err) = low_rank(&d, out_d, cin, r);
        let rr = a.len() / cin;
        errs.push(obj! { "name" => n.as_str(), "rel_error" => err });
        factors.push((n.clone(), a, b, rr, cin, out_d));
        progress((i + 1) as f64 / names.len() as f64, n);
    }
    if factors.is_empty() {
        bail!("The two models are identical in the target matrices");
    }
    let base_name = base.to_string_lossy().to_string();
    let bytes = write_adapter(out, &factors, r, r as f64, &base_name, targets)?;
    let mean = errs.iter().filter_map(|e| e.get("rel_error").and_then(Json::as_f64)).sum::<f64>() / errs.len().max(1) as f64;
    Ok(obj! { "folder" => out.to_string_lossy().to_string(), "rank" => r as i64, "matrices" => factors.len() as i64, "bytes" => bytes as i64, "mean_rel_error" => mean, "errors" => Json::Array(errs), "seconds" => started.elapsed().as_secs_f64() })
}

/// Change an adapter's rank (alpha becomes the new rank, so the scale is 1).
pub fn resize(adapter: &Path, out: &Path, r: usize, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    if r == 0 {
        bail!("LoRA rank r must be at least 1");
    }
    let started = std::time::Instant::now();
    let ad = load(adapter)?;
    let mut names: Vec<&String> = ad.pairs.keys().collect();
    names.sort();
    let mut factors = Vec::new();
    let mut errs = Vec::new();
    for (i, n) in names.iter().enumerate() {
        modeldive_core::stop::check()?;
        let (a, b, rr, cin, cout) = &ad.pairs[*n];
        let mut d = vec![0f32; cout * cin];
        add_product(&mut d, b, a, *cout, *rr, *cin, ad.scale(*rr) as f32);
        let (na, nb, _, err) = low_rank(&d, *cout, *cin, r);
        let k = na.len() / cin;
        errs.push(err);
        factors.push(((*n).clone(), na, nb, k, *cin, *cout));
        progress((i + 1) as f64 / names.len() as f64, n);
    }
    let targets: Vec<String> = match ad.config.get("target_modules") {
        Some(Json::Array(t)) => t.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => DEFAULT_TARGETS.iter().map(|s| s.to_string()).collect(),
    };
    let base_name = ad.config.get("base_model_name_or_path").and_then(Json::as_str).unwrap_or("").to_string();
    let bytes = write_adapter(out, &factors, r, r as f64, &base_name, &targets)?;
    let max = errs.iter().copied().fold(0f64, f64::max);
    Ok(obj! { "folder" => out.to_string_lossy().to_string(), "from_rank" => ad.r as i64, "rank" => r as i64, "matrices" => factors.len() as i64, "bytes" => bytes as i64, "max_rel_error" => max, "seconds" => started.elapsed().as_secs_f64() })
}
