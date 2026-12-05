//! File tools: dequantise / dtype cast to safetensors, shard split and merge (safetensors and
//! llama.cpp's gguf-split layout), renaming and stripping tensors, and metadata edits (GGUF keys,
//! safetensors `__metadata__`), each validated and streamed a chunk at a time.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result, Source};

use super::gguf_file::{GgufFile, Value, Writer};
use super::quantize::glob;
use super::st_write::{Decl, Dtype, StWriter};

/// What to change while copying.
#[derive(Clone, Debug, Default)]
pub struct Edits {
    /// (old name or glob, new name). A glob rename takes a `{}` in the new name for the match.
    pub rename: Vec<(String, String)>,
    /// Globs of tensors to drop.
    pub strip: Vec<String>,
    /// Metadata to set (key, text value) — typed like the existing key for GGUF.
    pub set: Vec<(String, String)>,
    pub remove: Vec<String>,
    /// Largest output file (0 = one file).
    pub shard_bytes: u64,
}

impl Edits {
    pub(crate) fn new_name(&self, name: &str) -> String {
        for (from, to) in &self.rename {
            if from == name {
                return to.clone();
            }
            if from.contains('*') && glob(from, name) {
                let stem = from.trim_matches('*');
                return if to.contains("{}") { to.replace("{}", name) } else { name.replacen(stem, to, 1) };
            }
        }
        name.to_string()
    }
    pub(crate) fn stripped(&self, name: &str) -> bool {
        self.strip.iter().any(|p| glob(p, name))
    }
}

pub(crate) fn check_names(names: &[String], gguf: bool) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for n in names {
        if n.trim().is_empty() {
            bail!("A tensor name cannot be empty");
        }
        if gguf && n.len() >= 64 {
            bail!("{n:?} is {} bytes long; GGUF (ggml) tensor names must be shorter than 64", n.len());
        }
        if !seen.insert(n) {
            bail!("Two tensors would both be called {n:?}");
        }
    }
    Ok(())
}

pub(crate) fn shard_path(out: &Path, i: usize, n: usize, ext: &str) -> PathBuf {
    if n == 1 {
        return out.to_path_buf();
    }
    let stem = out.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    let dir = out.parent().unwrap_or(Path::new("."));
    if ext == "gguf" {
        dir.join(format!("{stem}-{:05}-of-{:05}.gguf", i + 1, n))
    } else {
        dir.join(format!("{stem}-{:05}-of-{:05}.safetensors", i + 1, n))
    }
}

/// Group consecutive sizes into shards of at most `max` bytes (a single larger tensor gets its own).
pub(crate) fn shard_groups(sizes: &[u64], max: u64) -> Vec<Vec<usize>> {
    if max == 0 {
        return vec![(0..sizes.len()).collect()];
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
    let mut used = 0u64;
    for (i, &s) in sizes.iter().enumerate() {
        if !groups.last().unwrap().is_empty() && used + s > max {
            groups.push(Vec::new());
            used = 0;
        }
        groups.last_mut().unwrap().push(i);
        used += s;
    }
    groups
}

const SIDECARS: &[&str] = &["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "tokenizer.model", "chat_template.jinja", "preprocessor_config.json"];

/// Copy the files that travel with safetensors weights.
pub fn copy_sidecars(from: &Path, to_dir: &Path) {
    for f in SIDECARS {
        let p = from.join(f);
        if p.is_file() && from != to_dir {
            std::fs::copy(&p, to_dir.join(f)).ok();
        }
    }
}

/// Any readable model (safetensors, shards, GGUF — dequantised, under Hugging Face names) to
/// safetensors in `dtype` (None keeps each tensor's float width). Also merges shards (the input
/// may be a sharded folder) and splits (`edits.shard_bytes`).
pub fn to_safetensors(src: &Path, out: &Path, dtype: Option<Dtype>, edits: &Edits, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    let source = crate::gguf::open(src)?;
    let out = if out.extension().is_none() { out.join("model.safetensors") } else { out.to_path_buf() };
    let mut decls = Vec::new();
    let mut picks = Vec::new();
    for t in source.tensors() {
        if edits.stripped(&t.name) || !t.readable {
            continue;
        }
        let name = edits.new_name(&t.name);
        let float = matches!(t.dtype.as_str(), "float32" | "float16" | "bfloat16" | "float64") || t.dtype.starts_with('Q') || t.dtype.starts_with("IQ") || t.dtype.starts_with("MLX") || t.dtype == "F32";
        if float {
            let d = dtype.unwrap_or_else(|| Dtype::like(&t.dtype));
            decls.push(Decl::new(&name, &t.shape, d));
            picks.push((t.name.clone(), Some(d)));
        } else {
            let code = match t.dtype.as_str() {
                "int64" => "I64",
                "int32" => "I32",
                "int16" => "I16",
                "int8" => "I8",
                "uint8" => "U8",
                "bool" => "BOOL",
                other => bail!("Tensor {} is stored as {other}, which cannot be written to safetensors", t.name),
            };
            decls.push(Decl { name: name.clone(), shape: t.shape.clone(), dtype: code.into(), bytes: t.nbytes });
            picks.push((t.name.clone(), None));
        }
    }
    check_names(&decls.iter().map(|d| d.name.clone()).collect::<Vec<_>>(), false)?;
    let mut metadata: Vec<(String, String)> = match source.metadata() {
        Json::Object(m) if source.format().contains("safetensors") => m.into_iter().filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string()))).collect(),
        _ => Vec::new(),
    };
    for k in &edits.remove {
        metadata.retain(|(m, _)| m != k);
    }
    for (k, v) in &edits.set {
        if k.is_empty() {
            bail!("A metadata key cannot be empty");
        }
        match metadata.iter_mut().find(|(m, _)| m == k) {
            Some(slot) => slot.1 = v.clone(),
            None => metadata.push((k.clone(), v.clone())),
        }
    }
    if !metadata.iter().any(|(k, _)| k == "format") {
        metadata.push(("format".into(), "pt".into()));
    }
    let groups = shard_groups(&decls.iter().map(|d| d.bytes).collect::<Vec<_>>(), edits.shard_bytes);
    let n = groups.len();
    let total: u64 = decls.iter().map(|d| d.bytes).sum();
    // GGUF files of Llama-like architectures keep q/k rows in llama.cpp's interleaved order (the
    // engine rotates them that way); safetensors wants Hugging Face's order back.
    let config = source.config();
    let interleaved = config.get("modeldive_interleaved_rope").and_then(Json::as_bool) == Some(true);
    let heads = config.get("num_attention_heads").and_then(Json::as_i64).unwrap_or(0) as usize;
    let kv_heads = config.get("num_key_value_heads").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(heads);
    let unpermute = |name: &str| -> Option<usize> {
        if !interleaved {
            return None;
        }
        if name.ends_with("self_attn.q_proj.weight") {
            Some(heads)
        } else if name.ends_with("self_attn.k_proj.weight") {
            Some(kv_heads)
        } else {
            None
        }
    };
    let tmp_dir = out.parent().unwrap_or(Path::new(".")).to_path_buf();
    std::fs::create_dir_all(&tmp_dir)?;
    let mut done = 0u64;
    let mut written = 0u64;
    let mut files = Vec::new();
    let mut weight_map = Vec::new();
    for (gi, group) in groups.iter().enumerate() {
        let path = shard_path(&out, gi, n, "safetensors");
        let part = path.with_extension("safetensors.part");
        let mut w = StWriter::create(&part, group.iter().map(|&i| decls[i].clone()).collect(), &metadata)?;
        let r = (|| -> Result<()> {
            for &i in group {
                let (src_name, d) = &picks[i];
                let info = source.info(src_name)?;
                let numel = info.numel();
                match d {
                    Some(d) if unpermute(src_name).is_some_and(|h| h > 0) => {
                        let h = unpermute(src_name).unwrap();
                        let (rows, cols) = info.matrix_shape();
                        let (rows, cols) = (rows as usize, cols as usize);
                        let x = source.read_range(src_name, 0, numel)?;
                        let hd = rows / h;
                        let y = if rows.is_multiple_of(h) && hd >= 2 && hd.is_multiple_of(2) && x.len() >= rows * cols {
                            let mut y = vec![0f32; x.len()];
                            for r in 0..rows {
                                // Hugging Face row (head, j, i) sits at llama.cpp row head·hd + 2i + j.
                                let (head, w) = (r / hd, r % hd);
                                let (j, i) = (w / (hd / 2), w % (hd / 2));
                                let src = head * hd + 2 * i + j;
                                y[r * cols..(r + 1) * cols].copy_from_slice(&x[src * cols..(src + 1) * cols]);
                            }
                            y
                        } else {
                            x
                        };
                        let mut b = Vec::with_capacity(y.len() * d.size());
                        d.encode(&y, &mut b);
                        w.part(&b)?;
                        done += numel * d.size() as u64;
                    }
                    Some(d) => {
                        let step = 4u64 << 20;
                        let mut at = 0;
                        while at < numel {
                            modeldive_core::stop::check()?;
                            let c = step.min(numel - at);
                            let x = source.read_range(src_name, at, c)?;
                            let mut b = Vec::with_capacity(x.len() * d.size());
                            d.encode(&x, &mut b);
                            w.part(&b)?;
                            at += c;
                            done += c * d.size() as u64;
                            progress(done as f64 / total.max(1) as f64, src_name);
                        }
                    }
                    None => w.part(&source.read_bytes(src_name, 0, numel)?)?,
                }
                w.end()?;
                let fname = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model.safetensors".into());
                weight_map.push((decls[i].name.clone(), fname));
            }
            Ok(())
        })();
        match r {
            Ok(()) => {
                written += w.finish()?;
                if let Err(e) = std::fs::rename(&part, &path) {
                    std::fs::remove_file(&part).ok();
                    return Err(e.into());
                }
                files.push(path.to_string_lossy().to_string());
            }
            Err(e) => {
                drop(w);
                std::fs::remove_file(&part).ok();
                return Err(e);
            }
        }
    }
    if n > 1 {
        let index = obj! {
            "metadata" => obj! { "total_size" => total as i64 },
            "weight_map" => Json::Object(weight_map.into_iter().map(|(k, v)| (k, Json::Str(v))).collect()),
        };
        let stem = out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
        crate::interp::write_atomic(&out.with_file_name(format!("{stem}.safetensors.index.json")), index.to_pretty().as_bytes())?;
    }
    let out_dir = out.parent().unwrap_or(Path::new("."));
    let src_dir = source.folder();
    copy_sidecars(&src_dir, out_dir);
    if !out_dir.join("config.json").exists() {
        let mut c = source.config();
        if !c.is_empty() {
            c.remove("modeldive_interleaved_rope");
            std::fs::write(out_dir.join("config.json"), c.to_pretty()).ok();
        }
    }
    Ok(obj! {
        "files" => Json::Array(files.into_iter().map(Json::Str).collect()),
        "tensors" => decls.len() as i64,
        "bytes" => written as i64,
        "in_bytes" => source.tensors().iter().map(|t| t.nbytes).sum::<u64>() as i64,
        "seconds" => started.elapsed().as_secs_f64(),
    })
}

/// The files of a GGUF that may be split (`name-00001-of-00003.gguf`), in order.
pub fn gguf_parts(path: &Path) -> Result<Vec<PathBuf>> {
    let g = GgufFile::open(path)?;
    let count = g.get("split.count").and_then(Value::as_i64).unwrap_or(1).max(1) as usize;
    if count == 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let Some(pos) = name.rfind("-of-") else { bail!("{name} says it is one of {count} parts but is not named like name-00001-of-{count:05}.gguf") };
    if pos < 5 || !name.is_char_boundary(pos - 5) {
        bail!("{name} says it is one of {count} parts but is not named like name-00001-of-{count:05}.gguf");
    }
    let prefix = &name[..pos - 5];
    let dir = path.parent().unwrap_or(Path::new("."));
    let parts: Vec<PathBuf> = (1..=count).map(|i| dir.join(format!("{prefix}{i:05}-of-{count:05}.gguf"))).collect();
    for p in &parts {
        if !p.exists() {
            bail!("Part {} of the split model is missing", p.display());
        }
    }
    Ok(parts)
}

/// Rewrite a GGUF: metadata edits, renames, strips, and split / merge (llama.cpp gguf-split layout).
pub fn gguf_rewrite(src: &Path, out: &Path, edits: &Edits, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    let parts = gguf_parts(src)?;
    let files: Vec<GgufFile> = parts.iter().map(|p| GgufFile::open(p)).collect::<Result<_>>()?;
    let mut head = GgufFile::open(&parts[0])?;
    for k in ["split.no", "split.count", "split.tensors.count"] {
        head.remove(k);
    }
    for k in &edits.remove {
        if !head.remove(k) {
            bail!("The file has no metadata key {k:?}");
        }
    }
    for (k, v) in &edits.set {
        if k.is_empty() || !k.is_ascii() || k.contains(char::is_whitespace) {
            bail!("{k:?} is not a valid GGUF key (ASCII, no spaces)");
        }
        let like = head.get(k).cloned();
        let value = Value::parse_like(like.as_ref(), v)?;
        if k == "general.alignment" {
            let a = value.as_i64().unwrap_or(0);
            if a <= 0 || a % 8 != 0 {
                bail!("general.alignment must be a positive multiple of 8");
            }
        }
        head.set(k, value);
    }
    // Every tensor, from whichever part holds it.
    let mut all = Vec::new();
    for (fi, f) in files.iter().enumerate() {
        for (ti, t) in f.tensors.iter().enumerate() {
            if !edits.stripped(&t.name) {
                all.push((fi, ti, edits.new_name(&t.name)));
            }
        }
    }
    check_names(&all.iter().map(|a| a.2.clone()).collect::<Vec<_>>(), true)?;
    let sizes: Vec<u64> = all.iter().map(|&(fi, ti, _)| files[fi].tensors[ti].nbytes()).collect();
    let groups = shard_groups(&sizes, edits.shard_bytes);
    let n = groups.len();
    let total: u64 = sizes.iter().sum();
    let mut handles: Vec<std::fs::File> = parts.iter().map(std::fs::File::open).collect::<std::io::Result<_>>()?;
    let mut done = 0u64;
    let mut out_files = Vec::new();
    let mut written = 0u64;
    for (gi, group) in groups.iter().enumerate() {
        let mut kvs = if gi == 0 { head.kvs.clone() } else { Vec::new() };
        if n > 1 {
            kvs.push(("split.no".into(), Value::U16(gi as u16)));
            kvs.push(("split.count".into(), Value::U16(n as u16)));
            kvs.push(("split.tensors.count".into(), Value::I32(all.len() as i32)));
        }
        let decl: Vec<(String, Vec<u64>, u32)> = group.iter().map(|&i| {
            let (fi, ti, ref name) = all[i];
            let t = &files[fi].tensors[ti];
            (name.clone(), t.dims.clone(), t.type_id)
        }).collect();
        let path = shard_path(out, gi, n, "gguf");
        let part = path.with_extension("gguf.part");
        let mut w = Writer::create(&part, &kvs, &decl)?;
        let r = (|| -> Result<()> {
            for &i in group {
                modeldive_core::stop::check()?;
                let (fi, ti, _) = all[i];
                let data = files[fi].read_tensor(&mut handles[fi], &files[fi].tensors[ti])?;
                w.write_tensor(&data)?;
                done += data.len() as u64;
                progress(done as f64 / total.max(1) as f64, &files[fi].tensors[ti].name);
            }
            Ok(())
        })();
        match r {
            Ok(()) => {
                written += w.finish()?;
                if let Err(e) = std::fs::rename(&part, &path) {
                    std::fs::remove_file(&part).ok();
                    return Err(e.into());
                }
                out_files.push(path.to_string_lossy().to_string());
            }
            Err(e) => {
                drop(w);
                std::fs::remove_file(&part).ok();
                return Err(e);
            }
        }
    }
    Ok(obj! {
        "files" => Json::Array(out_files.into_iter().map(Json::Str).collect()),
        "tensors" => all.len() as i64,
        "bytes" => written as i64,
        "seconds" => started.elapsed().as_secs_f64(),
    })
}

/// The metadata of a file for the editor: GGUF keys (with their types) or safetensors `__metadata__`.
pub fn read_metadata(path: &Path) -> Result<Json> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let g = GgufFile::open(path)?;
        let kind = |v: &Value| match v {
            Value::U8(_) => "u8",
            Value::I8(_) => "i8",
            Value::U16(_) => "u16",
            Value::I16(_) => "i16",
            Value::U32(_) => "u32",
            Value::I32(_) => "i32",
            Value::F32(_) => "f32",
            Value::Bool(_) => "bool",
            Value::Str(_) => "string",
            Value::Array(..) => "array",
            Value::U64(_) => "u64",
            Value::I64(_) => "i64",
            Value::F64(_) => "f64",
        };
        return Ok(obj! {
            "format" => "gguf",
            "keys" => Json::Array(g.kvs.iter().map(|(k, v)| obj! { "key" => k.as_str(), "type" => kind(v), "value" => v.to_json() }).collect()),
            "tensors" => g.tensors.len() as i64,
        });
    }
    let s = modeldive_core::open(path)?;
    Ok(obj! { "format" => s.format(), "keys" => match s.metadata() {
        Json::Object(m) => Json::Array(m.into_iter().map(|(k, v)| obj! { "key" => k, "type" => "string", "value" => v }).collect()),
        _ => Json::Array(Vec::new()),
    }, "tensors" => s.tensors().len() as i64 })
}

/// Edit a model file in place of a copy: GGUF → GGUF, safetensors → safetensors (dtype kept).
pub fn edit(src: &Path, out: &Path, edits: &Edits, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    if src.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        if out == src {
            return Err(Error::new("Write the edited GGUF to a new file"));
        }
        return gguf_rewrite(src, out, edits, progress);
    }
    to_safetensors(src, out, None, edits, progress)
}

pub fn source_of(path: &Path) -> Result<Box<dyn Source>> {
    crate::gguf::open(path)
}

/// `count` values from `start` of a tensor under its Hugging Face name, with q/k rows put back in
/// Hugging Face order when the source keeps llama.cpp's interleaved rope order (GGUF).
pub fn read_hf(source: &dyn Source, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
    let config = source.config();
    let interleaved = config.get("modeldive_interleaved_rope").and_then(Json::as_bool) == Some(true);
    let heads = config.get("num_attention_heads").and_then(Json::as_i64).unwrap_or(0) as usize;
    let kv_heads = config.get("num_key_value_heads").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(heads);
    let h = if !interleaved {
        0
    } else if name.ends_with("self_attn.q_proj.weight") {
        heads
    } else if name.ends_with("self_attn.k_proj.weight") {
        kv_heads
    } else {
        0
    };
    if h == 0 {
        return source.read_range(name, start, count);
    }
    let info = source.info(name)?;
    let (rows, cols) = info.matrix_shape();
    let (rows, cols) = (rows as usize, cols as usize);
    let x = source.read_range(name, 0, info.numel())?;
    let hd = rows / h;
    let y = if rows.is_multiple_of(h) && hd >= 2 && hd.is_multiple_of(2) && x.len() >= rows * cols {
        let mut y = vec![0f32; x.len()];
        for r in 0..rows {
            let (head, w) = (r / hd, r % hd);
            let (j, i) = (w / (hd / 2), w % (hd / 2));
            let src = head * hd + 2 * i + j;
            y[r * cols..(r + 1) * cols].copy_from_slice(&x[src * cols..(src + 1) * cols]);
        }
        y
    } else {
        x
    };
    let s = start as usize;
    let e = s.checked_add(count as usize).filter(|&end| end <= y.len()).ok_or_else(|| Error::new(format!("read_hf range {start}+{count} out of bounds for {name}")))?;
    Ok(y[s..e].to_vec())
}
