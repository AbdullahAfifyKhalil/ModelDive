//! Keeping a changed model: as a real copy in its own format where that is possible, else as a
//! small file that opens the model changed. The original is never written to.
//!
//! * A folder or file of safetensors gets its weight files written again, tensor by tensor, with
//!   its configuration counting the blocks as they are now.
//! * Any other single file (ONNX, PyTorch, scikit-learn, GGUF, …) whose tensors keep their shapes
//!   is copied and the changed numbers written over the old ones, found by their bytes. The copy
//!   is then opened and compared with what was tried.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::edited::{self, Edits};
use modeldive_core::{bail, obj, Error, Json, Result, Source, TensorInfo};

use crate::weights::st_write::{Decl, Dtype, StWriter};

/// A file larger than this is not patched in memory.
const PATCH_MAX: u64 = 6 << 30;

fn changed(e: &Arc<Edits>) -> Result<Box<dyn Source>> {
    edited::with(Some(e.clone()), || modeldive_core::open(&e.path))
}

fn plain(e: &Arc<Edits>) -> Result<Box<dyn Source>> {
    edited::with(None, || modeldive_core::open(&e.path))
}

/// Whether a real copy can be written, or why only the small file can.
pub fn can_copy(e: &Arc<Edits>) -> std::result::Result<(), String> {
    let src = plain(e).map_err(|x| x.to_string())?;
    if src.format() == "safetensors" {
        // Packed numbers (GPTQ, AWQ…) are read but cannot be written in their own form again.
        return match src.tensors().iter().find(|t| t.readable && encode(&t.dtype, &[0.0]).is_none() && !KNOWN.contains(&code(t).as_str())) {
            Some(t) => Err(format!("The weights are packed as {}, which cannot be written again", t.dtype)),
            None => Ok(()),
        };
    }
    if e.moves() {
        return Err(format!("Blocks can be taken out or moved in a copy of safetensors models only; this one is {}", src.format()));
    }
    if e.path.is_dir() {
        return Err("The weights of this folder are not safetensors".into());
    }
    if e.path.metadata().map_or(0, |m| m.len()) > PATCH_MAX {
        return Err("This file is too large to be copied with changes in place".into());
    }
    Ok(())
}

/// Where the small file for `p` goes: beside what a copy would be called. Dots inside a name
/// (`Llama-3.1-8B`) are not an ending.
pub fn recipe_path(p: &Path) -> PathBuf {
    const FILES: [&str; 16] = ["onnx", "pt", "pth", "bin", "ckpt", "zip", "npy", "npz", "h5", "keras", "gguf", "safetensors", "pkl", "joblib", "json", "tflite"];
    let end = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if end == edited::recipe::EXTENSION {
        return p.to_path_buf();
    }
    let stem = if FILES.contains(&end.as_str()) { p.with_extension("") } else { p.to_path_buf() };
    let mut s = stem.into_os_string();
    s.push(".");
    s.push(edited::recipe::EXTENSION);
    s.into()
}

/// The same with a number behind it when there is such a file already.
pub fn free_recipe_path(p: &Path) -> PathBuf {
    let first = recipe_path(p);
    let stem = first.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut at = first.clone();
    let mut n = 2;
    while at.exists() {
        at = first.with_file_name(format!("{stem}-{n}.{}", edited::recipe::EXTENSION));
        n += 1;
    }
    at
}

/// The changes as a small file next to nothing else: it opens the model changed.
pub fn save_recipe(e: &Edits, out: &Path) -> Result<Json> {
    let text = e.to_json().to_compact();
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    // Written beside it first: a full disk leaves an earlier file as it was.
    let part = PathBuf::from(format!("{}.part", out.display()));
    std::fs::write(&part, &text)?;
    std::fs::rename(&part, out)?;
    Ok(obj! { "file" => out.to_string_lossy().to_string(), "bytes" => text.len(), "copy" => false })
}

/// A real copy at `out` (a folder for a model that is a folder or has a configuration beside it,
/// else a file).
pub fn save_copy(e: &Arc<Edits>, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    can_copy(e).map_err(Error::new)?;
    let clean = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    let src = plain(e)?;
    let folder = clean(&src.folder());
    let real = out.exists().then(|| clean(out));
    if real.as_ref().is_some_and(|o| *o == folder || *o == clean(&e.path)) {
        bail!("Changes always go to a copy; choose another place than the model's own");
    }
    let r = if src.format() == "safetensors" {
        if out.exists() && std::fs::read_dir(out).map_or(true, |mut d| d.next().is_some()) {
            bail!("{} already exists and is not an empty folder", out.display());
        }
        // The folder was empty or not there, so all that a failed try leaves in it is ours.
        safetensors(e, src.as_ref(), out, progress).inspect_err(|_| {
            std::fs::remove_dir_all(out).ok();
        })?
    } else {
        if out.exists() {
            bail!("{} already exists", out.display());
        }
        // A file that needs others beside it (a configuration, its data) is copied with them, into
        // a folder of its own.
        let beside = companions(&e.path);
        let to = if beside.is_empty() { out.to_path_buf() } else { out.with_extension("").join(e.path.file_name().unwrap_or(out.as_os_str())) };
        if to != out {
            let dir = to.parent().unwrap_or(out);
            if dir.exists() && std::fs::read_dir(dir).map_or(true, |mut d| d.next().is_some()) {
                bail!("{} already exists and is not an empty folder", dir.display());
            }
            std::fs::create_dir_all(to.parent().unwrap_or(out))?;
            for f in &beside {
                std::fs::copy(f, to.with_file_name(f.file_name().unwrap_or_default()))?;
            }
        }
        if let Err(x) = patch(e, src.as_ref(), &to, progress) {
            std::fs::remove_file(&to).ok();
            if let Some(d) = to.parent().filter(|_| to != out) {
                std::fs::remove_dir_all(d).ok();
            }
            return Err(x);
        }
        to
    };
    let bytes: u64 = files(if r.starts_with(out) { out } else { r.parent().filter(|_| r != out).unwrap_or(&r) }).iter().filter_map(|p| p.metadata().ok()).map(|m| m.len()).sum();
    Ok(obj! { "file" => r.to_string_lossy().to_string(), "bytes" => bytes as i64, "copy" => true })
}

fn files(p: &Path) -> Vec<PathBuf> {
    if p.is_file() {
        return vec![p.to_path_buf()];
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(p).into_iter().flatten().flatten().flat_map(|e| files(&e.path())).collect();
    v.sort();
    v
}

/// The files a single weight file cannot be read without.
fn companions(p: &Path) -> Vec<PathBuf> {
    let Some(d) = p.parent() else { return Vec::new() };
    let all: Vec<PathBuf> = std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).filter(|f| f.is_file()).collect();
    if !all.iter().any(|f| f.file_name().is_some_and(|n| n == "config.json" || n == "rec.json")) {
        // What tells of one model among several in a folder has that model's name (`karate.gnn.json`).
        let stem = p.file_stem().map(|s| format!("{}.", s.to_string_lossy())).unwrap_or_default();
        return all.into_iter().filter(|f| f.file_name().is_some_and(|n| n == "gnn.json" || n.to_string_lossy().starts_with(&stem) && n.to_string_lossy().ends_with(".json"))).collect();
    }
    let small = |f: &PathBuf| f.metadata().is_ok_and(|m| m.len() < 64 << 20);
    let hidden = |f: &PathBuf| f.file_name().is_none_or(|n| n.to_string_lossy().starts_with('.'));
    let mut v: Vec<PathBuf> = all.into_iter().filter(|f| f != p && !holds_weights(f) && small(f) && !hidden(f)).collect();
    v.sort();
    v
}

/// What a lone weight file needs from the files beside it. Everything else in that folder may be
/// anything at all, and a copy is made to be given away.
fn belongs(p: &Path) -> bool {
    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    let start = ["config", "generation_config", "tokenizer", "vocab", "merges", "special_tokens_map", "added_tokens", "preprocessor_config", "processor_config", "feature_extractor", "chat_template", "model_index", "scheduler_config", "spiece", "sentencepiece", "source.spm", "target.spm", "labels", "id2label", "rec.json", "gnn.json", "modules.json", "sentence_bert_config", "license", "licence", "notice"];
    start.iter().any(|s| n.starts_with(s)) && [".json", ".txt", ".model", ".spm", ".jinja", ".md", ".tiktoken"].iter().any(|x| n.ends_with(x)) || n == "license" || n == "notice"
}

/// Weight files, which are written again or left behind, never copied.
fn holds_weights(p: &Path) -> bool {
    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    n.ends_with(".index.json") || [".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".onnx", ".onnx_data", ".gguf", ".ot", ".part"].iter().any(|x| n.ends_with(x))
}

/// A configuration after every step of changes.
fn recount(e: &Arc<Edits>, src: &dyn Source, j: Json, part: &str) -> Result<Json> {
    match e.base.as_ref().filter(|b| !b.is_empty()) {
        None => Ok(e.recount(src.tensors(), j, part)),
        Some(b) => Ok(e.recount(changed(b)?.tensors(), recount(b, src, j, part)?, part)),
    }
}

/// The folder a tensor belongs to in a model of several parts (`unet/conv_in.weight`).
fn part_of(name: &str) -> &str {
    name.rfind('/').map_or("", |i| &name[..i + 1])
}

/// What the file says about itself, which goes with it.
fn said(src: &dyn Source) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = match src.metadata() {
        Json::Object(m) => m.into_iter().filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string()))).collect(),
        _ => Vec::new(),
    };
    if src.format() != "safetensors" {
        v.clear();
    }
    if !v.iter().any(|(k, _)| k == "format") {
        v.push(("format".into(), "pt".into()));
    }
    v
}

fn safetensors(e: &Arc<Edits>, src: &dyn Source, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<PathBuf> {
    let now = changed(e)?;
    let from = src.folder();
    std::fs::create_dir_all(out)?;
    // What is beside the weights: configurations, tokenizers, licences.
    let lone = !e.path.is_dir();
    let beside: Vec<PathBuf> = if lone { std::fs::read_dir(&from)?.flatten().map(|f| f.path()).filter(|f| f.is_file() && belongs(f)).collect() } else { files(&from) };
    for f in beside {
        let rel = f.strip_prefix(&from).unwrap_or(&f);
        let deep = rel.components().count();
        let hidden = rel.components().any(|c| c.as_os_str().to_string_lossy().starts_with('.'));
        let mine = !lone && deep <= 3 || deep == 1 && f.metadata().is_ok_and(|m| m.len() < 64 << 20);
        if hidden || !mine || holds_weights(&f) {
            continue;
        }
        let to = out.join(rel);
        if let Some(d) = to.parent() {
            std::fs::create_dir_all(d)?;
        }
        let counted = (f.extension().is_some_and(|x| x == "json") && f.metadata().is_ok_and(|m| m.len() < 1 << 20)).then(|| std::fs::read_to_string(&f).ok().and_then(|t| Json::parse(&t).ok())).flatten();
        match counted {
            Some(j) => {
                let part = rel.parent().map(|p| p.to_string_lossy().replace('\\', "/")).filter(|p| !p.is_empty()).map_or(String::new(), |p| format!("{p}/"));
                let new = recount(e, src, j.clone(), &part)?;
                if new == j { std::fs::copy(&f, &to)?; } else { std::fs::write(&to, new.to_pretty())?; }
            }
            None => {
                std::fs::copy(&f, &to)?;
            }
        }
    }
    let mut parts: Vec<(&str, Vec<&TensorInfo>)> = Vec::new();
    for t in now.tensors() {
        let p = part_of(&t.name);
        match parts.iter_mut().find(|x| x.0 == p) {
            Some(x) => x.1.push(t),
            None => parts.push((p, vec![t])),
        }
    }
    let total: u64 = now.tensors().iter().map(TensorInfo::numel).sum();
    let mut done = 0u64;
    let mut last = out.to_path_buf();
    for (p, tensors) in &parts {
        // A part keeps the name its weight file had, so its own library finds it.
        let was = std::fs::read_dir(from.join(p)).into_iter().flatten().flatten().map(|f| f.file_name().to_string_lossy().to_string()).find(|n| n.starts_with("diffusion_pytorch_model"));
        let name = if e.path.is_file() { e.path.file_name().map_or_else(|| "model.safetensors".into(), |n| n.to_string_lossy().to_string()) } else if was.is_some() { "diffusion_pytorch_model.safetensors".into() } else { "model.safetensors".to_string() };
        let dir = out.join(p);
        std::fs::create_dir_all(&dir)?;
        let decls: Vec<Decl> = tensors.iter().map(|t| Decl { name: t.name[p.len()..].to_string(), shape: t.shape.clone(), dtype: code(t), bytes: t.nbytes }).collect();
        let mut w = StWriter::create(&dir.join(&name), decls, &said(src))?;
        for t in tensors {
            modeldive_core::stop::check()?;
            write_one(&mut w, now.as_ref(), t)?;
            done += t.numel();
            progress(done as f64 / total.max(1) as f64, &t.name);
        }
        w.finish()?;
        last = dir.join(&name);
    }
    Ok(if e.path.is_dir() { out.to_path_buf() } else { last })
}

/// The types a safetensors file has names for.
const KNOWN: [&str; 13] = ["F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U8", "U16", "U32", "U64", "BOOL"];

/// The type of a tensor as a safetensors file names it.
fn code(t: &TensorInfo) -> String {
    match t.dtype.as_str() {
        "float64" => "F64",
        "float32" => "F32",
        "float16" => "F16",
        "bfloat16" => "BF16",
        "int64" => "I64",
        "int32" => "I32",
        "int16" => "I16",
        "int8" => "I8",
        "uint8" => "U8",
        "uint16" => "U16",
        "uint32" => "U32",
        "uint64" => "U64",
        "bool" => "BOOL",
        d => return d.to_ascii_uppercase(),
    }
    .to_string()
}

fn write_one(w: &mut StWriter, s: &dyn Source, t: &TensorInfo) -> Result<()> {
    let n = t.numel();
    let step = 4u64 << 20;
    let mut at = 0;
    while at < n {
        let c = step.min(n - at);
        // Bytes as they are stored where nothing changed (whole numbers stay exact).
        let bytes = match s.read_bytes(&t.name, at, c) {
            Ok(b) => b,
            Err(_) => encode(&t.dtype, &s.read_range(&t.name, at, c)?).ok_or_else(|| Error::new(format!("{} is stored as {}, which cannot be written with changes", t.name, t.dtype)))?,
        };
        w.part(&bytes)?;
        at += c;
    }
    w.end()
}

/// Values in the bytes of their stored type.
fn encode(dtype: &str, x: &[f32]) -> Option<Vec<u8>> {
    if matches!(dtype, "float64" | "F64") {
        return Some(x.iter().flat_map(|v| f64::from(*v).to_le_bytes()).collect());
    }
    let d = Dtype::from_name(dtype)?;
    let mut b = Vec::with_capacity(x.len() * d.size());
    d.encode(x, &mut b);
    Some(b)
}

/// A changed tensor and the bytes it may stand in the file as: (type, bytes).
struct Wanted {
    name: String,
    forms: Vec<(&'static str, Vec<u8>)>,
}

const FORMS: [&str; 4] = ["float32", "float64", "float16", "bfloat16"];

/// Copy the file and write the changed numbers over the old ones, wherever those stand.
fn patch(e: &Arc<Edits>, src: &dyn Source, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<()> {
    let now = changed(e)?;
    progress(0.05, "copy");
    let mut file = std::fs::read(&e.path)?;
    // Each changed tensor's old bytes, as this format says it stores them, or else as it may.
    let mut wanted: Vec<Wanted> = Vec::new();
    for name in e.names() {
        let old = src.read(&name)?.data;
        let new = now.read(&name)?.data;
        if old == new {
            continue;
        }
        let said = src.tensors().iter().find(|t| t.name == name).and_then(|t| FORMS.iter().find(|f| **f == t.dtype));
        let forms = said.map_or(&FORMS[..], std::slice::from_ref).iter().filter_map(|d| Some((*d, encode(d, &old)?))).collect();
        wanted.push(Wanted { name, forms });
    }
    progress(0.3, "find");
    let found = places(&file, &wanted);
    let mut touched: Vec<Range<usize>> = Vec::new();
    for (Wanted { name, forms }, at) in wanted.iter().zip(found) {
        let (form, at) = at.map_err(|n| Error::new(if n == 0 { format!("The numbers of {name} are packed in this file and cannot be changed in place") } else { format!("The numbers of {name} stand in {n} places of this file, so it is not clear which to change") }))?;
        let b = encode(forms[form].0, &now.read(name)?.data).unwrap_or_default();
        if b.len() != forms[form].1.len() {
            bail!("{name} changed its size and cannot be written in place");
        }
        file[at..at + b.len()].copy_from_slice(&b);
        touched.push(at..at + b.len());
    }
    if file.starts_with(b"PK\x03\x04") {
        modeldive_core::readers::zip::reseal(&mut file, &touched)?;
    }
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(out, &file)?;
    drop((file, wanted));
    // The copy is opened as anyone would open it and compared with what was tried.
    progress(0.8, "check");
    let copy = edited::with(None, || modeldive_core::open(out))?;
    if copy.tensors().len() != now.tensors().len() {
        bail!("The copy does not open as the same model");
    }
    for t in now.tensors().iter().filter(|t| t.readable) {
        let (a, b) = (now.read(&t.name)?.data, copy.read(&t.name)?.data);
        // Half precision has steps of 6e-8 near zero.
        let close = |x: f32, y: f32| x == y || (x - y).abs() <= (2e-3 * x.abs()).max(6e-8) || x.is_nan() && y.is_nan();
        if a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| !close(*x, *y)) {
            bail!("{} did not come out of the copy as it was tried", t.name);
        }
    }
    Ok(())
}

/// Where each byte string stands: (which form, offset) when it stands in one place only, else in
/// how many it does.
fn places(file: &[u8], wanted: &[Wanted]) -> Vec<std::result::Result<(usize, usize), usize>> {
    let mut by_start: HashMap<[u8; 4], Vec<(usize, usize, usize)>> = HashMap::new();
    // A first look through a table of 65536 places, as most of a file is no tensor's start.
    let mut maybe = vec![false; 1 << 16];
    for (i, w) in wanted.iter().enumerate() {
        for (k, f) in w.forms.iter().map(|f| &f.1).enumerate().filter(|(_, f)| f.len() >= 4) {
            // Zeros are everywhere: look for the first four bytes that are not.
            let skip = (0..f.len() - 3).find(|&j| f[j..j + 4].iter().all(|b| *b != 0)).unwrap_or(0);
            let key = [f[skip], f[skip + 1], f[skip + 2], f[skip + 3]];
            maybe[usize::from(u16::from_le_bytes([key[0], key[1]]))] = true;
            by_start.entry(key).or_default().push((i, k, skip));
        }
    }
    let mut hits: Vec<Vec<(usize, usize)>> = vec![Vec::new(); wanted.len()];
    for at in 0..file.len().saturating_sub(3) {
        if !maybe[usize::from(u16::from_le_bytes([file[at], file[at + 1]]))] {
            continue;
        }
        let Some(c) = by_start.get(&file[at..at + 4]) else { continue };
        for &(i, k, skip) in c {
            let f = &wanted[i].forms[k].1;
            if at >= skip && file.get(at - skip..at - skip + f.len()) == Some(f.as_slice()) {
                hits[i].push((k, at - skip));
            }
        }
    }
    hits.into_iter().map(|h| if h.len() == 1 { Ok(h[0]) } else { Err(h.len()) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_found_where_they_stand() {
        let (a, b) = (vec![0.0f32, 1.5, -2.25], vec![7.0f32, 8.0, 9.5]);
        let mut file = vec![0u8; 5];
        file.extend(encode("float32", &a).unwrap());
        file.extend([1, 2, 3]);
        file.extend(encode("float16", &b).unwrap());
        let forms = |x: &[f32]| ["float32", "float64", "float16"].iter().filter_map(|d| Some((*d, encode(d, x)?))).collect::<Vec<_>>();
        let w = [("a", forms(&a)), ("b", forms(&b)), ("c", forms(&[3.0, 4.0]))].map(|(n, forms)| Wanted { name: n.into(), forms });
        assert_eq!(places(&file, &w), [Ok((0, 5)), Ok((2, 20)), Err(0)]);
    }

    #[test]
    fn a_name_with_a_dot_in_it_keeps_all_of_itself() {
        let r = |p: &str| recipe_path(Path::new(p)).to_string_lossy().into_owned();
        assert_eq!(r("a/Llama-3.1-8B"), "a/Llama-3.1-8B.mindbreaker");
        assert_eq!(r("a/net-mindbreaker.onnx"), "a/net-mindbreaker.mindbreaker");
        assert_eq!(r("a/x.mindbreaker"), "a/x.mindbreaker");
    }

    #[test]
    fn a_copy_takes_nothing_that_is_not_the_models_and_writes_over_nothing() {
        let dir = std::env::temp_dir().join(format!("mindbreaker-keep-{}", std::process::id()));
        let from = dir.join("downloads");
        std::fs::create_dir_all(&from).unwrap();
        let mut w = StWriter::create(&from.join("m.safetensors"), vec![Decl { name: "a.weight".into(), shape: vec![2, 2], dtype: "F32".into(), bytes: 16 }], &[("trained_on".into(), "my words".into())]).unwrap();
        w.part(&encode("float32", &[1.0, 2.0, 3.0, 4.0]).unwrap()).unwrap();
        w.end().unwrap();
        w.finish().unwrap();
        for f in ["passwords.txt", "tax-return.pdf", "config.json", "tokenizer.json"] {
            std::fs::write(from.join(f), "{}").unwrap();
        }
        let mut e = Edits { path: from.join("m.safetensors"), ..Default::default() };
        e.changes.insert("a.weight".into(), vec![edited::Change::Scale(2.0)]);
        let e = Arc::new(e);
        let out = dir.join("copy");
        save_copy(&e, &out, &|_, _| {}).unwrap();
        let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().flatten().map(|f| f.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["config.json", "m.safetensors", "tokenizer.json"]);
        assert_eq!(modeldive_core::open(&out).unwrap().metadata().get("trained_on").and_then(Json::as_str), Some("my words"));
        // A folder with something in it is left alone.
        assert!(save_copy(&e, &out, &|_, _| {}).is_err());
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 3);
        // A small file that says it belongs to itself is refused, not followed for ever.
        let own = dir.join("self.mindbreaker");
        std::fs::write(&own, r#"{"mindbreaker":1,"model":"self.mindbreaker"}"#).unwrap();
        assert!(Edits::load(&own).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
