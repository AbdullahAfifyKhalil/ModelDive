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
        return Ok(());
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

/// The changes as a small file next to nothing else: it opens the model changed.
pub fn save_recipe(e: &Edits, out: &Path) -> Result<Json> {
    let text = e.to_json().to_compact();
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(out, &text)?;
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
        safetensors(e, src.as_ref(), out, progress)?
    } else {
        if out.exists() {
            bail!("{} already exists", out.display());
        }
        // A file that needs others beside it (a configuration, its data) is copied with them, into
        // a folder of its own.
        let beside = companions(&e.path);
        let to = if beside.is_empty() { out.to_path_buf() } else { out.with_extension("").join(e.path.file_name().unwrap_or(out.as_os_str())) };
        if to != out {
            if to.exists() {
                bail!("{} already exists", to.display());
            }
            std::fs::create_dir_all(to.parent().unwrap_or(out))?;
            for f in &beside {
                std::fs::copy(f, to.with_file_name(f.file_name().unwrap_or_default()))?;
            }
        }
        if let Err(x) = patch(e, src.as_ref(), &to, progress) {
            std::fs::remove_file(&to).ok();
            for f in beside.iter().filter(|_| to != out).filter_map(|f| f.file_name()) {
                std::fs::remove_file(to.with_file_name(f)).ok();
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

fn safetensors(e: &Arc<Edits>, src: &dyn Source, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<PathBuf> {
    let now = changed(e)?;
    let from = src.folder();
    std::fs::create_dir_all(out)?;
    // What is beside the weights: configurations, tokenizers, licences.
    for f in files(&from) {
        let rel = f.strip_prefix(&from).unwrap_or(&f);
        let deep = rel.components().count();
        let hidden = rel.components().any(|c| c.as_os_str().to_string_lossy().starts_with('.'));
        let mine = e.path.is_dir() && deep <= 3 || deep == 1 && f.metadata().is_ok_and(|m| m.len() < 64 << 20);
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
        let mut w = StWriter::create(&dir.join(&name), decls, &[("format".into(), "pt".into())])?;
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

/// Copy the file and write the changed numbers over the old ones, wherever those stand.
fn patch(e: &Arc<Edits>, src: &dyn Source, out: &Path, progress: &dyn Fn(f64, &str)) -> Result<()> {
    let now = changed(e)?;
    progress(0.05, "copy");
    let mut file = std::fs::read(&e.path)?;
    // (name, old bytes, new bytes), as this format may store them.
    let mut wanted: Vec<(String, Vec<Vec<u8>>, Vec<f32>)> = Vec::new();
    for name in e.names() {
        let old = src.read(&name)?.data;
        let new = now.read(&name)?.data;
        if old == new {
            continue;
        }
        let forms: Vec<Vec<u8>> = ["float32", "float64", "float16", "bfloat16"].iter().filter_map(|d| encode(d, &old)).collect();
        wanted.push((name.clone(), forms, new));
    }
    progress(0.3, "find");
    let found = places(&file, &wanted);
    let mut touched: Vec<Range<usize>> = Vec::new();
    for ((name, forms, new), at) in wanted.iter().zip(found) {
        let (form, at) = at.map_err(|n| Error::new(if n == 0 { format!("The numbers of {name} are packed in this file and cannot be changed in place") } else { format!("The numbers of {name} stand in {n} places of this file, so it is not clear which to change") }))?;
        let b = encode(["float32", "float64", "float16", "bfloat16"][form], new).unwrap_or_default();
        debug_assert_eq!(b.len(), forms[form].len());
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
    drop(file);
    // The copy is opened as anyone would open it and compared with what was tried.
    progress(0.8, "check");
    let copy = edited::with(None, || modeldive_core::open(out))?;
    if copy.tensors().len() != now.tensors().len() {
        bail!("The copy does not open as the same model");
    }
    for t in now.tensors().iter().filter(|t| t.readable) {
        let (a, b) = (now.read(&t.name)?.data, copy.read(&t.name)?.data);
        let close = |x: f32, y: f32| x == y || (x - y).abs() <= 2e-3 * x.abs().max(1e-6) || x.is_nan() && y.is_nan();
        if a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| !close(*x, *y)) {
            bail!("{} did not come out of the copy as it was tried", t.name);
        }
    }
    Ok(())
}

/// Where each byte string stands: (which form, offset) when it stands in one place only, else in
/// how many it does.
fn places(file: &[u8], wanted: &[(String, Vec<Vec<u8>>, Vec<f32>)]) -> Vec<std::result::Result<(usize, usize), usize>> {
    let mut by_start: HashMap<[u8; 4], Vec<(usize, usize, usize)>> = HashMap::new();
    // A first look through a table of 65536 places, as most of a file is no tensor's start.
    let mut maybe = vec![false; 1 << 16];
    for (i, (_, forms, _)) in wanted.iter().enumerate() {
        for (k, f) in forms.iter().enumerate().filter(|(_, f)| f.len() >= 4) {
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
            let f = &wanted[i].1[k];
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
        let forms = |x: &[f32]| ["float32", "float64", "float16"].iter().filter_map(|d| encode(d, x)).collect::<Vec<_>>();
        let w = vec![("a".to_string(), forms(&a), a.clone()), ("b".into(), forms(&b), b.clone()), ("c".into(), forms(&[3.0, 4.0]), vec![])];
        assert_eq!(places(&file, &w), [Ok((0, 5)), Ok((2, 20)), Err(0)]);
    }
}
