//! Every weights operation behind one entry point taking JSON arguments, shared by the CLI
//! (`modeldive quantize|imatrix|kld|merge|lora|cast|meta|spectra`), the catalog (API / MCP) and
//! the Convert tab. `estimate` answers before a run: output size, memory, time.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result};

use super::quants::QType;
use super::quantize::{self, Options as QOptions};
use super::st_write::Dtype;

pub const OPS: &[&str] = &["plan", "quantize", "imatrix", "kld", "tensor_errors", "merge", "lora_merge", "lora_extract", "lora_resize", "cast", "meta_read", "meta_edit", "spectra", "mlx", "mlx_plan", "hfquant", "hfquant_plan", "vision_fidelity", "audio_fidelity", "parity"];

fn s<'a>(a: &'a Json, k: &str) -> Option<&'a str> {
    a.get(k).and_then(Json::as_str).filter(|v| !v.is_empty())
}

fn need<'a>(a: &'a Json, k: &str) -> Result<&'a str> {
    s(a, k).ok_or_else(|| Error::new(format!("\"{k}\" is required")))
}

fn path(a: &Json, k: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(need(a, k)?))
}

fn num(a: &Json, k: &str, d: f64) -> f64 {
    a.get(k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok()))).unwrap_or(d)
}

fn flag(a: &Json, k: &str) -> bool {
    a.get(k).and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "true" || s == "1"))).unwrap_or(false)
}

fn strings(a: &Json, k: &str) -> Vec<String> {
    match a.get(k) {
        Some(Json::Array(v)) => v.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        Some(Json::Str(t)) if !t.is_empty() => t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        _ => Vec::new(),
    }
}

/// "a:b" pairs from an array of strings, an array of [a, b] or {from,to}, or "a:b,c:d".
fn pairs(a: &Json, k: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    fn push(out: &mut Vec<(String, String)>, t: &str) {
        if let Some((x, y)) = t.split_once(':').or_else(|| t.split_once('=')) {
            out.push((x.trim().to_string(), y.trim().to_string()));
        }
    }
    match a.get(k) {
        Some(Json::Array(v)) => {
            for x in v {
                match x {
                    Json::Str(t) => push(&mut out, t),
                    Json::Array(p) if p.len() == 2 => out.push((p[0].as_str().unwrap_or("").into(), p[1].as_str().map(String::from).unwrap_or_else(|| p[1].to_compact()))),
                    Json::Object(_) => {
                        let f = x.get("from").or_else(|| x.get("pattern")).or_else(|| x.get("key")).and_then(Json::as_str).unwrap_or("");
                        let t = x.get("to").or_else(|| x.get("type")).or_else(|| x.get("value")).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).unwrap_or_default();
                        out.push((f.to_string(), t));
                    }
                    _ => {}
                }
            }
        }
        Some(Json::Object(o)) => o.iter().for_each(|(k, v)| out.push((k.clone(), v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())))),
        Some(Json::Str(t)) => t.split(',').for_each(|x| push(&mut out, x)),
        _ => {}
    }
    out
}

/// "2G", "500M", "1024" → bytes.
pub fn size(t: &str) -> Option<u64> {
    let t = t.trim().to_ascii_uppercase();
    let (n, m) = match t.chars().last()? {
        'K' => (&t[..t.len() - 1], 1u64 << 10),
        'M' => (&t[..t.len() - 1], 1 << 20),
        'G' => (&t[..t.len() - 1], 1 << 30),
        _ => (&t[..], 1),
    };
    n.trim().parse::<f64>().ok().map(|v| (v * m as f64) as u64)
}

/// A recipe file / object merged into the arguments (arguments win).
fn with_recipe(a: &Json) -> Result<Json> {
    let mut r = match a.get("recipe") {
        Some(Json::Str(p)) if !p.is_empty() => Json::parse(&std::fs::read_to_string(p).map_err(|e| Error::new(format!("recipe {p}: {e}")))?)?,
        Some(o @ Json::Object(_)) => o.clone(),
        _ => Json::object(),
    };
    if let Json::Object(m) = a {
        for (k, v) in m {
            if k != "recipe" && !v.is_null() {
                r.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(r)
}

pub fn quantize_options(a: &Json) -> Result<QOptions> {
    let p = s(a, "preset").unwrap_or("Q4_K_M");
    let preset = quantize::preset(p).ok_or_else(|| Error::new(format!("Unknown preset {p}; one of {}", quantize::PRESETS.iter().map(|p| p.name).collect::<Vec<_>>().join(", "))))?;
    let mut o = QOptions::new(preset);
    o.pure = flag(a, "pure");
    let ty = |k: &str| -> Result<Option<QType>> {
        match s(a, k) {
            Some(t) => Ok(Some(QType::from_name(t).ok_or_else(|| Error::new(format!("Unknown tensor type {t}")))?)),
            None => Ok(None),
        }
    };
    o.output_type = ty("output_type")?;
    o.embedding_type = ty("embedding_type")?;
    for (pat, t) in pairs(a, "overrides") {
        let q = QType::from_name(&t).ok_or_else(|| Error::new(format!("Unknown tensor type {t} for {pat}")))?;
        o.overrides.push((pat, q));
    }
    if let Some(c) = a.get("chunk_bytes").and_then(|v| v.as_i64().map(|i| i as u64).or_else(|| v.as_str().and_then(size))) {
        o.chunk_bytes = (c as usize).max(1024);
    }
    if let Some(im) = s(a, "imatrix") {
        let m = super::imatrix::Imatrix::load(Path::new(im))?;
        o.imatrix_info = Some((im.to_string(), m.dataset.clone(), m.chunks as i64));
        o.imatrix = Some(m.weights());
    }
    Ok(o)
}

/// Adds `verdict` (identical | pass | fail), `pass` and the thresholds to a fidelity report.
pub fn parity_verdict(mut j: Json, kl_tol: f64, top1_min: f64) -> Json {
    let g = |k: &str| j.get(k).and_then(Json::as_f64).unwrap_or(f64::NAN);
    let (kl, top1, maxd) = (g("kld_mean"), g("top1_agreement"), g("logit_max_diff"));
    let verdict = if maxd.is_finite() && maxd <= 1e-3 && kl <= 1e-6 {
        "identical"
    } else if kl <= kl_tol && top1 >= top1_min {
        "pass"
    } else {
        "fail"
    };
    j.insert("verdict", verdict);
    j.insert("pass", verdict != "fail");
    j.insert("kl_tol", kl_tol);
    j.insert("top1_min", top1_min);
    j
}

fn load_model(p: &Path) -> Result<(crate::model::Model, crate::Tokenizer)> {
    let src = crate::gguf::open(p)?;
    let model = crate::model::Model::load(src.as_ref(), &|_, _| {})?;
    let tok = crate::gguf::tokenizer(src.as_ref())?;
    Ok((model, tok))
}

fn text_ids(a: &Json, tok: &crate::Tokenizer) -> Result<(Vec<u32>, String)> {
    let (text, label) = match (s(a, "text_file"), s(a, "text")) {
        (Some(f), _) => (std::fs::read_to_string(f).map_err(|e| Error::new(format!("{f}: {e}")))?, Path::new(f).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()),
        (None, Some(t)) => (t.to_string(), "inline text".to_string()),
        (None, None) => (crate::weights::ops::CALIBRATION.to_string(), "built-in calibration text".to_string()),
    };
    Ok((tok.encode(&text), label))
}

/// A short built-in calibration / evaluation text (written for ModelDive), used when none is given.
pub const CALIBRATION: &str = include_str!("calibration.txt");

/// Every operation that writes goes through here first: its output must not be one of the files
/// it reads (see [`super::output::guard`]).
fn check_output(op: &str, a: &Json, recipe: Option<&str>) -> Result<()> {
    use super::output::{guard, Writes};
    let Some(out) = s(a, "output").map(Path::new) else { return Ok(()) };
    let gguf = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let writes = match op {
        "quantize" | "imatrix" => Writes::File { split: false },
        "cast" if gguf(out) => Writes::File { split: false },
        "meta_edit" if s(a, "input").is_some_and(|i| gguf(Path::new(i))) => Writes::File { split: true },
        "cast" | "meta_edit" | "merge" | "lora_merge" => Writes::Safetensors,
        "mlx" | "hfquant" => Writes::NewConfig,
        "lora_extract" | "lora_resize" => Writes::Adapter,
        _ => return Ok(()),
    };
    let models = match a.get("models") {
        Some(Json::Array(v)) => v.iter().filter_map(|m| m.as_str().or_else(|| m.get("path").and_then(Json::as_str))).collect(),
        _ => Vec::new(),
    };
    // The model whose config and tokenizer are copied comes first.
    let inputs: Vec<&Path> = models.into_iter().chain(["input", "model", "base", "adapter", "tuned", "imatrix", "text_file"].iter().filter_map(|k| s(a, k))).chain(recipe).map(Path::new).collect();
    guard(out, writes, &inputs)
}

pub fn run(op: &str, args: &Json, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let a = with_recipe(args)?;
    check_output(op, &a, s(args, "recipe"))?;
    match op {
        "plan" => {
            let input = super::input::Input::open(&path(&a, "input")?)?;
            let o = quantize_options(&a)?;
            let p = quantize::plan(&input, &o);
            let out_bytes: u64 = p.iter().map(|t| t.bytes()).sum();
            Ok(obj! {
                "preset" => o.preset.name,
                "in_bytes" => input.in_bytes() as i64,
                "out_bytes" => out_bytes as i64,
                "tensors" => Json::Array(p.iter().map(|t| obj! { "name" => t.name.as_str(), "shape" => Json::Array(t.dims.iter().rev().map(|&d| Json::Int(d as i64)).collect()), "from" => modeldive_core::readers::gguf::type_name(t.from), "to" => t.to.name(), "why" => t.why, "bytes" => t.bytes() as i64 }).collect()),
                "estimate" => estimate("quantize", &a).unwrap_or(Json::Null),
            })
        }
        "quantize" => {
            let input = super::input::Input::open(&path(&a, "input")?)?;
            let o = quantize_options(&a)?;
            let out = path(&a, "output")?;
            let r = quantize::run(&input, &out, &o, progress)?;
            let mut j = r.to_json();
            j.insert("output", out.to_string_lossy().to_string());
            j.insert("preset", o.preset.name);
            Ok(j)
        }
        "imatrix" => {
            let (model, tok) = load_model(&path(&a, "model")?)?;
            let (ids, label) = text_ids(&a, &tok)?;
            let opts = super::imatrix::Options { chunk_size: num(&a, "chunk_size", 512.0) as usize, max_chunks: num(&a, "chunks", 0.0) as usize, process_output: flag(&a, "process_output") };
            let m = super::imatrix::compute(&model, &ids, &label, &opts, progress)?;
            let out = path(&a, "output")?;
            m.save(&out)?;
            let mut j = m.summary();
            j.insert("output", out.to_string_lossy().to_string());
            j.insert("tokens", ids.len() as i64);
            Ok(j)
        }
        "kld" => {
            let (base, tok) = load_model(&path(&a, "base")?)?;
            let (quant, _) = load_model(&path(&a, "quant")?)?;
            let (ids, label) = text_ids(&a, &tok)?;
            let opts = super::fidelity::Options { ctx: num(&a, "ctx", 512.0) as usize, max_chunks: num(&a, "chunks", 0.0) as usize };
            let r = super::fidelity::compare(&base, &quant, &ids, &opts, progress)?;
            let mut j = r.to_json();
            j.insert("text", label);
            if flag(&a, "tensors") {
                let im = match s(&a, "imatrix") {
                    Some(p) => Some(super::imatrix::Imatrix::load(Path::new(p))?.weights()),
                    None => None,
                };
                j.insert("tensors", super::fidelity::tensor_errors(&path(&a, "base")?, &path(&a, "quant")?, im.as_ref(), &|_, _| {})?);
            }
            Ok(j)
        }
        "parity" => {
            // Format converter parity check (ROADMAP E22): run the original and the converted
            // model on the same tokens and judge the difference.
            // Image classifiers and speech models: their own fidelity measures, same verdict.
            if a.get("images").is_some() || a.get("clips").is_some() {
                let vision = a.get("images").is_some();
                let mut b = a.clone();
                b.insert("quant", path(&a, "converted")?.to_string_lossy().to_string());
                let r = run(if vision { "vision_fidelity" } else { "audio_fidelity" }, &b, progress)?;
                let g = |k: &str| r.get(k).and_then(Json::as_f64).unwrap_or(f64::NAN);
                let mut j = r.clone();
                j.insert("kld_mean", g("kl_mean"));
                j.insert("top1_agreement", if vision { g("top1_agree") } else { g("frame_agree") });
                j.insert("logit_max_diff", Json::Null);
                j.insert("tokens", if vision { g("images") } else { g("frames") });
                j.insert("modality", if vision { "image" } else { "audio" });
                return Ok(parity_verdict(j, num(&a, "kl_tol", 0.1), num(&a, "top1_min", 0.85)));
            }
            let (base, tok) = load_model(&path(&a, "base")?)?;
            let (conv, _) = load_model(&path(&a, "converted")?)?;
            let (ids, label) = text_ids(&a, &tok)?;
            let opts = super::fidelity::Options { ctx: num(&a, "ctx", 256.0) as usize, max_chunks: num(&a, "chunks", 2.0) as usize };
            let r = super::fidelity::compare(&base, &conv, &ids, &opts, progress)?;
            let mut j = r.to_json();
            j.insert("text", label);
            j.insert("modality", "text");
            Ok(parity_verdict(j, num(&a, "kl_tol", 0.1), num(&a, "top1_min", 0.85)))
        }
        "tensor_errors" => {
            let im = match s(&a, "imatrix") {
                Some(p) => Some(super::imatrix::Imatrix::load(Path::new(p))?.weights()),
                None => None,
            };
            Ok(obj! { "tensors" => super::fidelity::tensor_errors(&path(&a, "base")?, &path(&a, "quant")?, im.as_ref(), progress)? })
        }
        "merge" => {
            let method = super::merge::Method::from_name(s(&a, "method").unwrap_or("linear")).ok_or_else(|| Error::new("method: linear, slerp, task_arithmetic, ties, dare_ties or dare_linear"))?;
            let mut models = Vec::new();
            match a.get("models") {
                Some(Json::Array(v)) => {
                    for m in v {
                        match m {
                            Json::Str(p) => models.push((p.clone(), 1.0)),
                            Json::Object(_) => models.push((m.get("path").and_then(Json::as_str).unwrap_or("").to_string(), m.get("weight").and_then(Json::as_f64).unwrap_or(1.0) as f32)),
                            _ => {}
                        }
                    }
                }
                _ => bail!("\"models\" is required (a list of paths or {{path, weight}})"),
            }
            let o = super::merge::Options {
                method,
                models,
                base: s(&a, "base").map(String::from),
                t: num(&a, "t", 0.5) as f32,
                density: num(&a, "density", 0.5) as f32,
                normalize: a.get("normalize").and_then(Json::as_bool).unwrap_or(true),
                seed: num(&a, "seed", 0.0) as u64,
                dtype: s(&a, "dtype").and_then(Dtype::from_name),
            };
            super::merge::run(&o, &path(&a, "output")?, progress)
        }
        "lora_merge" => super::lora::merge(&path(&a, "base")?, &path(&a, "adapter")?, &path(&a, "output")?, progress),
        "lora_extract" => {
            let mut t = strings(&a, "targets");
            if t.is_empty() {
                t = super::lora::DEFAULT_TARGETS.iter().map(|s| s.to_string()).collect();
            }
            super::lora::extract(&path(&a, "base")?, &path(&a, "tuned")?, &path(&a, "output")?, num(&a, "rank", 16.0) as usize, &t, progress)
        }
        "lora_resize" => super::lora::resize(&path(&a, "adapter")?, &path(&a, "output")?, num(&a, "rank", 8.0) as usize, progress),
        "cast" => {
            let edits = edits(&a);
            let input = path(&a, "input")?;
            let out = path(&a, "output")?;
            if out.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
                // GGUF → GGUF: a cast is a "quantisation" to F32/F16/BF16 (or any preset).
                let mut q = a.clone();
                if s(&a, "preset").is_none() {
                    q.insert("preset", s(&a, "dtype").unwrap_or("F16").to_ascii_uppercase());
                }
                q.insert("pure", true);
                return run("quantize", &q, progress);
            }
            super::tools::to_safetensors(&input, &out, s(&a, "dtype").and_then(Dtype::from_name), &edits, progress)
        }
        "mlx" => super::mlx_out::write(&path(&a, "input")?, &path(&a, "output")?, &mlx_options(&a)?, progress),
        "mlx_plan" => {
            let mut j = super::mlx_out::plan(&path(&a, "input")?, &mlx_options(&a)?)?;
            j.insert("estimate", estimate("mlx", &a).unwrap_or(Json::Null));
            Ok(j)
        }
        "hfquant" => super::hfquant::write(&path(&a, "input")?, &path(&a, "output")?, &super::hfquant::HqOptions::from_json(&a)?, progress),
        "hfquant_plan" => {
            let mut j = super::hfquant::plan(&path(&a, "input")?, &super::hfquant::HqOptions::from_json(&a)?)?;
            j.insert("estimate", estimate("hfquant", &a).unwrap_or(Json::Null));
            Ok(j)
        }
        "vision_fidelity" => {
            let mut images = Vec::new();
            for p in strings(&a, "images") {
                let p = PathBuf::from(p);
                if p.is_dir() {
                    let mut v: Vec<PathBuf> = std::fs::read_dir(&p)?.flatten().map(|e| e.path()).filter(|f| f.extension().is_some_and(|x| ["jpg", "jpeg", "png", "bmp", "webp"].contains(&x.to_string_lossy().to_ascii_lowercase().as_str()))).collect();
                    v.sort();
                    images.extend(v);
                } else {
                    images.push(p);
                }
            }
            if images.is_empty() {
                bail!("\"images\" is required (files or folders of pictures)");
            }
            let n = num(&a, "limit", 0.0) as usize;
            if n > 0 {
                images.truncate(n);
            }
            super::hfquant::vision_fidelity(&path(&a, "base")?, &path(&a, "quant")?, &images, progress)
        }
        "audio_fidelity" => {
            let clips: Vec<PathBuf> = strings(&a, "clips").iter().flat_map(|p| {
                let p = PathBuf::from(p);
                if p.is_dir() {
                    let mut v: Vec<PathBuf> = std::fs::read_dir(&p).map(|d| d.flatten().map(|e| e.path()).filter(|f| f.extension().is_some_and(|x| ["wav", "flac", "mp3", "ogg"].contains(&x.to_string_lossy().to_ascii_lowercase().as_str()))).collect()).unwrap_or_default();
                    v.sort();
                    v
                } else {
                    vec![p]
                }
            }).collect();
            if clips.is_empty() {
                bail!("\"clips\" is required (recordings or folders of them)");
            }
            super::hfquant::audio_fidelity(&path(&a, "base")?, &path(&a, "quant")?, &clips, progress)
        }
        "meta_read" => super::tools::read_metadata(&path(&a, "input")?),
        "meta_edit" => super::tools::edit(&path(&a, "input")?, &path(&a, "output")?, &edits(&a), progress),
        "spectra" => super::spectra::run(&path(&a, "model")?, s(&a, "filter"), progress),
        other => bail!("Unknown weights operation {other}; one of {}", OPS.join(", ")),
    }
}

/// MLX output options: `mode` (affine|mxfp4|mxfp8|nvfp4), `bits`, `group_size`, `recipe`
/// (mixed_2_6|mixed_3_4|mixed_3_6|mixed_4_6), `overrides` "glob:BITS[/GROUP][/MODE]" or
/// "glob:float", `dtype`, `shard_size` (default 5G as mlx-lm).
pub fn mlx_options(a: &Json) -> Result<super::mlx_out::MlxOptions> {
    use super::mlx_out::{Mode, Params};
    let mode = match s(a, "mode") {
        Some(m) => Mode::from_name(m).ok_or_else(|| Error::new(format!("Unknown MLX mode {m} (affine, mxfp4, mxfp8, nvfp4)")))?,
        None => Mode::Affine,
    };
    let (dg, db) = mode.defaults();
    let params = Params { mode, group: num(a, "group_size", dg as f64) as usize, bits: num(a, "bits", db as f64) as u32 };
    let mut overrides = Vec::new();
    for (pat, v) in pairs(a, "overrides") {
        let v = v.trim().to_ascii_lowercase();
        if matches!(v.as_str(), "float" | "none" | "keep" | "f16" | "bf16" | "f32") {
            overrides.push((pat, None));
            continue;
        }
        let mut p = params;
        for (i, part) in v.split('/').enumerate() {
            if let Some(m) = Mode::from_name(part) {
                p.mode = m;
                if i == 0 {
                    (p.group, p.bits) = m.defaults();
                }
            } else if let Some(g) = part.strip_prefix('g').and_then(|g| g.parse().ok()) {
                p.group = g;
            } else if let Ok(n) = part.trim_end_matches('b').parse::<u32>() {
                if i == 0 {
                    p.bits = n;
                } else {
                    p.group = n as usize;
                }
            } else {
                bail!("Cannot read MLX override {pat}:{v} (use BITS[/GROUP][/MODE] or float)");
            }
        }
        p.check()?;
        overrides.push((pat, Some(p)));
    }
    Ok(super::mlx_out::MlxOptions {
        params,
        recipe: s(a, "mlx_recipe").or_else(|| s(a, "mixed")).map(String::from),
        overrides,
        dtype: s(a, "dtype").and_then(Dtype::from_name),
        shard_bytes: a.get("shard_size").and_then(|v| v.as_i64().map(|i| i as u64).or_else(|| v.as_str().and_then(size))).unwrap_or(5 << 30),
    })
}

fn edits(a: &Json) -> super::tools::Edits {
    super::tools::Edits {
        rename: pairs(a, "rename"),
        strip: strings(a, "strip"),
        set: pairs(a, "set"),
        remove: strings(a, "remove"),
        shard_bytes: a.get("shard_size").and_then(|v| v.as_i64().map(|i| i as u64).or_else(|| v.as_str().and_then(size))).unwrap_or(0),
    }
}

/// Measured on this Mac (2026-11-18, Qwen2.5-1.5B from bf16 safetensors, machine shared):
/// parameters per second. Q8_0 13 s, Q6_K 18 s, Q5_K_M 29 s, Q4_K_M 33 s, Q3_K_M 27 s,
/// Q2_K 20 s, IQ4_XS 64 s for 1.54 B parameters.
fn throughput(op: &str, preset: &str) -> f64 {
    match op {
        "quantize" => match preset {
            "F32" | "F16" | "BF16" => 250e6,
            "Q8_0" | "Q4_0" | "Q4_1" | "Q5_0" | "Q5_1" => 120e6,
            "IQ4_NL" | "IQ4_XS" => 24e6,
            "Q6_K" => 85e6,
            "Q2_K" => 75e6,
            _ => 50e6,
        },
        "cast" | "meta_edit" => 250e6,
        "merge" | "lora_merge" => 100e6,
        "spectra" => 20e6,
        "mlx" => 150e6,
        // Qwen2.5-1.5B on this Mac (2026-11-19): see ROADMAP 6l part B.
        "hfquant" => match preset {
            "gptq" => 8e6,
            "awq" => 6e6,
            // Measurement (every option of every module) + quantisation: 4905 s on Qwen2.5-1.5B (part C).
            "exl2" => 0.3e6,
            "quip#" => 1e6,
            _ => 60e6,
        },
        _ => 100e6,
    }
}

/// Before a run: output size, peak memory, time.
pub fn estimate(op: &str, args: &Json) -> Result<Json> {
    let a = with_recipe(args)?;
    let input = s(&a, "input").or_else(|| s(&a, "model")).or_else(|| s(&a, "base")).ok_or_else(|| Error::new("no input"))?;
    let src = crate::gguf::open(Path::new(input))?;
    let params: u64 = src.tensors().iter().map(|t| t.numel()).sum();
    let in_bytes: u64 = src.tensors().iter().map(|t| t.nbytes).sum();
    let preset = s(&a, "preset").unwrap_or("Q4_K_M").to_ascii_uppercase();
    let (out_bytes, ram, secs) = match op {
        "quantize" | "plan" => {
            let o = quantize_options(&a)?;
            let input = super::input::Input::open(Path::new(input))?;
            let out: u64 = quantize::plan(&input, &o).iter().map(|t| t.bytes()).sum();
            let ram = o.chunk_bytes as u64 * 2;
            (out, ram, params as f64 / throughput("quantize", &preset))
        }
        "cast" => {
            let w = match s(&a, "dtype").and_then(Dtype::from_name) {
                Some(Dtype::F32) => 4,
                Some(_) => 2,
                None => 2,
            };
            (params * w, 64 << 20, params as f64 / throughput("cast", ""))
        }
        "imatrix" | "kld" | "parity" => {
            let tokens = num(&a, "chunks", 8.0).max(1.0) * num(&a, "chunk_size", num(&a, "ctx", 512.0));
            let runs = if op == "kld" { 2.0 } else { 1.0 };
            // ~2 flops per parameter per token; ~40 GFLOP/s sustained on CPU.
            (0, in_bytes * runs as u64, runs * 2.0 * params as f64 * tokens / 40e9)
        }
        "merge" => {
            let n = match a.get("models") {
                Some(Json::Array(v)) => v.len() as u64,
                _ => 2,
            };
            let biggest = src.tensors().iter().map(|t| t.numel()).max().unwrap_or(0);
            (in_bytes, biggest * 4 * (n + 2), params as f64 * n as f64 / throughput("merge", ""))
        }
        "spectra" => (0, 512 << 20, params as f64 / throughput("spectra", "")),
        "hfquant" | "hfquant_plan" => {
            let o = super::hfquant::HqOptions::from_json(&a)?;
            let p = super::hfquant::plan(Path::new(input), &o)?;
            // Measured: Qwen2.5-1.5B GPTQ peaked at 9.4 GB (weights in f32 + Hessians of one pass).
            let ram = if o.method.calibrated() { in_bytes * 2 + o.stats_budget.min(params * 4) } else { 512 << 20 };
            (p.get("out_bytes").and_then(Json::as_i64).unwrap_or(0) as u64, ram, params as f64 / throughput("hfquant", o.method.name()))
        }
        "mlx" | "mlx_plan" => {
            let o = mlx_options(&a)?;
            let p = super::mlx_out::plan(Path::new(input), &o)?;
            (p.get("out_bytes").and_then(Json::as_i64).unwrap_or(0) as u64, 96 << 20, params as f64 / throughput("mlx", ""))
        }
        _ => (in_bytes, 256 << 20, params as f64 / throughput(op, "")),
    };
    Ok(obj! { "params" => params as i64, "in_bytes" => in_bytes as i64, "out_bytes" => out_bytes as i64, "ram_bytes" => ram as i64, "seconds" => secs })
}

/// Recipes saved by the Convert tab: `<dir>/<name>.json`.
pub fn save_recipe(dir: &Path, name: &str, recipe: &Json) -> Result<PathBuf> {
    let clean: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' { c } else { '_' }).collect();
    if clean.trim().is_empty() {
        bail!("A recipe needs a name");
    }
    std::fs::create_dir_all(dir)?;
    let p = dir.join(format!("{}.json", clean.trim()));
    std::fs::write(&p, recipe.to_pretty())?;
    Ok(p)
}

pub fn list_recipes(dir: &Path) -> Vec<(String, Json)> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "json") {
                if let Some(j) = std::fs::read_to_string(&p).ok().and_then(|t| Json::parse(&t).ok()) {
                    out.push((p.file_stem().unwrap().to_string_lossy().to_string(), j));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

