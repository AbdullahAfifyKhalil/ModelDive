//! The per-format structure parsers behind `layout::build`.

use std::path::{Path, PathBuf};

use super::{FileMap, Kind, Layout, Region};
use crate::blob::Blob;
use crate::{bail, Json, Result};

/// A window over a file that pulls in more as a parser walks past its end, so headers of any
/// size (a GGUF vocabulary, an ONNX graph) are read in pieces and tensor data is never read.
struct Win<'a> {
    blob: &'a Blob,
    base: u64,
    buf: Vec<u8>,
}

const STEP: usize = 1 << 20;

impl<'a> Win<'a> {
    fn new(blob: &'a Blob) -> Win<'a> {
        Win { blob, base: 0, buf: Vec::new() }
    }
    fn len(&self) -> u64 {
        self.blob.len()
    }
    fn bytes(&mut self, pos: u64, n: usize) -> Result<&[u8]> {
        if pos < self.base || pos + n as u64 > self.base + self.buf.len() as u64 {
            if pos.checked_add(n as u64).is_none_or(|e| e > self.blob.len()) {
                bail!("{} ends inside its header (wanted bytes {pos}..{})", self.blob.name(), pos + n as u64);
            }
            let want = (n.max(STEP) as u64).min(self.blob.len() - pos) as usize;
            self.buf = self.blob.read(pos, want)?;
            self.base = pos;
        }
        let at = (pos - self.base) as usize;
        Ok(&self.buf[at..at + n])
    }
    fn u8(&mut self, pos: &mut u64) -> Result<u8> {
        let v = self.bytes(*pos, 1)?[0];
        *pos += 1;
        Ok(v)
    }
    fn u32(&mut self, pos: &mut u64) -> Result<u32> {
        let v = u32::from_le_bytes(self.bytes(*pos, 4)?.try_into().unwrap());
        *pos += 4;
        Ok(v)
    }
    fn u64(&mut self, pos: &mut u64) -> Result<u64> {
        let v = u64::from_le_bytes(self.bytes(*pos, 8)?.try_into().unwrap());
        *pos += 8;
        Ok(v)
    }
    fn text(&mut self, pos: &mut u64, n: u64) -> Result<String> {
        if n > 1 << 24 {
            bail!("{}: a string of {n} bytes in the header", self.blob.name());
        }
        let s = String::from_utf8_lossy(self.bytes(*pos, n as usize)?).into_owned();
        *pos += n;
        Ok(s)
    }
    fn varint(&mut self, pos: &mut u64) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8(pos)?;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("{}: a malformed varint", self.blob.name())
    }
}

fn name_of(path: &Path) -> String {
    crate::source::display_name(path)
}

fn file_map(path: &Path, size: u64, role: &str) -> FileMap {
    FileMap { path: path.to_path_buf(), name: name_of(path), size, role: role.to_string(), regions: Vec::new() }
}

fn ext(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// One model file.
pub(super) fn file(l: &mut Layout, path: &Path) -> Result<()> {
    let blob = Blob::open(path)?;
    let head = blob.read(0, blob.len().min(16) as usize)?;
    let e = ext(path);
    let fmt = if head.starts_with(b"GGUF") {
        gguf(l, &blob)?;
        "gguf"
    } else if crate::readers::npy::is_npy(&head) {
        npy(l, &blob)?;
        "npy"
    } else if head.starts_with(b"PK\x03\x04") {
        zip(l, &blob)?
    } else if e == "safetensors" || head.len() >= 9 && head[8] == b'{' && u64::from_le_bytes(head[..8].try_into().unwrap()) < blob.len() {
        safetensors(l, &blob)?;
        "safetensors"
    } else if e == "onnx" {
        onnx(l, &blob)?;
        "onnx"
    } else if e == "json" || e == "txt" || e == "model" && name_of(path).contains("tokenizer") {
        let kind = side_kind(&name_of(path));
        let mut f = file_map(path, blob.len(), kind.id());
        f.regions.push(Region::new(0, blob.len(), kind, name_of(path), ""));
        l.push_file(f);
        "file"
    } else {
        return fallback(l, path, &blob);
    };
    if l.format.is_empty() {
        l.format = fmt.to_string();
    }
    Ok(())
}

/// What a file beside the weights is, by name.
fn side_kind(name: &str) -> Kind {
    let n = name.to_lowercase();
    if n.contains("tokenizer") || n.contains("vocab") || n.contains("merges") || n.ends_with(".tiktoken") || n.contains("spiece") || n == "tokenizer.model" {
        Kind::Tokenizer
    } else if n.ends_with(".index.json") {
        Kind::Index
    } else if n.ends_with(".json") || n.ends_with(".yaml") || n.ends_with(".yml") || n.ends_with(".txt") {
        Kind::Config
    } else {
        Kind::Other
    }
}

/// A model folder: every file mapped, weight files parsed.
pub(super) fn folder(l: &mut Layout, dir: &Path) -> Result<()> {
    let mut files = Vec::new();
    walk(dir, 0, &mut files);
    files.sort();
    if files.is_empty() {
        bail!("{} holds no files", name_of(dir));
    }
    // What the config says about quantisation, for the block layouts.
    let config = crate::readers::common::read_json(&dir.join("config.json"));
    let mut kind = "model folder".to_string();
    if let Some(q) = config.get("quantization").filter(|q| q.get("bits").is_some()) {
        let bits = q.get("bits").and_then(Json::as_i64).unwrap_or(4);
        let group = q.get("group_size").and_then(Json::as_i64).unwrap_or(64);
        l.notes.push(format!("quantization: bits={bits} group={group} method=mlx"));
        kind = "MLX folder".into();
    } else if let Some(q) = config.get("quantization_config") {
        let method = q.get("quant_method").and_then(Json::as_str).unwrap_or("?");
        let bits = q.get("bits").or_else(|| q.get("w_bit")).and_then(Json::as_i64).unwrap_or(4);
        let group = q.get("group_size").or_else(|| q.get("q_group_size")).and_then(Json::as_i64).unwrap_or(128);
        l.notes.push(format!("quantization: bits={bits} group={group} method={method}"));
        kind = format!("Hugging Face folder ({method})");
    } else if dir.join("model_index.json").exists() {
        kind = "diffusers folder".into();
    } else if files.iter().any(|p| ext(p) == "safetensors") {
        kind = "Hugging Face folder".into();
    }
    l.format = kind;
    let weights = ["safetensors", "gguf", "bin", "pt", "pth", "onnx", "npy", "npz", "ckpt", "data"];
    for p in &files {
        if l.files.iter().any(|f| f.path == *p) {
            continue;
        }
        let e = ext(p);
        let rel = p.strip_prefix(dir).map(Path::to_path_buf).unwrap_or_else(|_| p.clone());
        let before = l.files.len();
        // The optimiser's own numbers, saved to continue a run, are not the model's layers.
        let base = name_of(p).to_lowercase();
        let optimiser = base.contains(".optim.") || base.starts_with("optim");
        if !optimiser && weights.contains(&e.as_str()) && file(l, p).is_ok() {
            // Keep the folder's own format name, and show sub-folder paths in names.
        } else {
            l.files.truncate(before);
            let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let k = side_kind(&name_of(p));
            let mut f = file_map(p, size, k.id());
            f.regions.push(Region::new(0, size, k, rel.display().to_string(), ""));
            if k == Kind::Index {
                if let Some(n) = std::fs::read_to_string(p).ok().and_then(|t| Json::parse(&t).ok()).and_then(|j| j.get("weight_map").and_then(Json::as_object).map(<[_]>::len)) {
                    f.regions[0].detail = format!("weight_map: {n} tensors → shards");
                }
            }
            l.push_file(f);
        }
        for f in &mut l.files[before..] {
            f.name = rel.display().to_string();
        }
    }
    Ok(())
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if e.file_name().to_string_lossy().starts_with('.') || out.len() > 4000 {
            continue;
        }
        if p.is_dir() {
            if depth < 3 {
                walk(&p, depth + 1, out);
            }
        } else {
            out.push(p);
        }
    }
}

fn plain_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        _ => return None,
    })
}

fn bytes_of(dtype: &str, numel: u64) -> u64 {
    if let Some(s) = plain_size(dtype) {
        return s.saturating_mul(numel);
    }
    if let Some(q) = super::gguf_block(dtype) {
        return numel.div_ceil(q.weights as u64).saturating_mul(q.bytes as u64);
    }
    0
}

/// Padding regions between consecutive data regions (`ranges`: start, end), up to `end`.
fn padding_between(f: &mut FileMap, mut ranges: Vec<(u64, u64)>, why: &str) {
    ranges.sort();
    for w in ranges.windows(2) {
        if w[1].0 > w[0].1 {
            f.regions.push(Region::new(w[0].1, w[1].0 - w[0].1, Kind::Padding, "padding", why));
        }
    }
}

fn gguf(l: &mut Layout, blob: &Blob) -> Result<()> {
    let mut w = Win::new(blob);
    let mut f = file_map(blob.path(), blob.len(), "GGUF");
    let mut pos = 4u64;
    f.regions.push(Region::new(0, 4, Kind::Magic, "magic", "\"GGUF\""));
    let version = w.u32(&mut pos)?;
    f.role = format!("GGUF v{version}");
    f.regions.push(Region::new(4, 4, Kind::Header, "version", version.to_string()));
    let v1 = version == 1;
    let count = |w: &mut Win, pos: &mut u64| -> Result<u64> { if v1 { Ok(w.u32(pos)? as u64) } else { w.u64(pos) } };
    let n_tensors = count(&mut w, &mut pos)?;
    let n_kv = count(&mut w, &mut pos)?;
    f.regions.push(Region::new(8, pos - 8, Kind::Header, "counts", format!("{n_tensors} tensors, {n_kv} metadata entries")));
    if n_tensors > 1 << 24 || n_kv > 1 << 24 {
        bail!("{}: implausible GGUF counts", blob.name());
    }
    let mut alignment = 32u64;
    let mut arch = String::new();
    for _ in 0..n_kv {
        let start = pos;
        let klen = count(&mut w, &mut pos)?;
        let key = w.text(&mut pos, klen)?;
        let ty = w.u32(&mut pos)?;
        let detail = gguf_value(&mut w, &mut pos, ty, v1, 0)?;
        if key == "general.alignment" {
            alignment = detail.parse().unwrap_or(32).max(1);
        }
        if key == "general.architecture" {
            arch = detail.trim_matches('"').to_string();
        }
        let kind = if key.starts_with("tokenizer.") { Kind::Tokenizer } else { Kind::Metadata };
        f.regions.push(Region::new(start, pos - start, kind, key, detail));
    }
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let start = pos;
        let nlen = count(&mut w, &mut pos)?;
        let name = w.text(&mut pos, nlen)?;
        let nd = w.u32(&mut pos)?;
        if nd > 8 {
            bail!("{}: tensor {name} has {nd} dimensions", blob.name());
        }
        let mut dims = Vec::new();
        for _ in 0..nd {
            dims.push(count(&mut w, &mut pos)?);
        }
        let ty = w.u32(&mut pos)?;
        let off = w.u64(&mut pos)?;
        let dtype = crate::readers::gguf::type_name(ty);
        let shape: Vec<u64> = dims.iter().rev().copied().collect();
        f.regions.push(Region::new(start, pos - start, Kind::Table, format!("info: {name}"), format!("{dtype} {shape:?} at data+{off}")));
        infos.push((name, dtype, shape, off));
    }
    let data_start = pos.div_ceil(alignment) * alignment;
    if data_start > pos {
        f.regions.push(Region::new(pos, data_start - pos, Kind::Padding, "padding", format!("to the {alignment}-byte alignment of the data section")));
    }
    l.notes.push(format!("GGUF v{version}: data section at byte {data_start}, every tensor aligned to {alignment} bytes{}", if arch.is_empty() { String::new() } else { format!("; architecture {arch}") }));
    let fi = l.files.len();
    let mut ranges = Vec::new();
    for (name, dtype, shape, off) in infos {
        let numel = crate::readers::common::product(&shape);
        let len = bytes_of(&dtype, numel);
        let Some(start) = data_start.checked_add(off).filter(|s| *s <= blob.len()) else {
            bail!("{}: tensor {name} begins past the end of the file", blob.name());
        };
        let mut r = Region::new(start, len.min(blob.len() - start), Kind::Tensor, name.clone(), format!("{dtype} {shape:?}"));
        r.tensor = Some(name.clone());
        f.regions.push(r);
        ranges.push((start, start.saturating_add(len)));
        l.place(&name, &dtype, shape, Some(fi), start, len);
    }
    padding_between(&mut f, ranges, "alignment between tensors");
    l.push_file(f);
    Ok(())
}

/// A GGUF value, skipped over, with a short description.
fn gguf_value(w: &mut Win, pos: &mut u64, ty: u32, v1: bool, depth: usize) -> Result<String> {
    let fixed = |w: &mut Win, pos: &mut u64, n: usize| -> Result<Vec<u8>> {
        let b = w.bytes(*pos, n)?.to_vec();
        *pos += n as u64;
        Ok(b)
    };
    Ok(match ty {
        0 => fixed(w, pos, 1)?[0].to_string(),
        1 => (fixed(w, pos, 1)?[0] as i8).to_string(),
        2 => u16::from_le_bytes(fixed(w, pos, 2)?.try_into().unwrap()).to_string(),
        3 => i16::from_le_bytes(fixed(w, pos, 2)?.try_into().unwrap()).to_string(),
        4 => u32::from_le_bytes(fixed(w, pos, 4)?.try_into().unwrap()).to_string(),
        5 => i32::from_le_bytes(fixed(w, pos, 4)?.try_into().unwrap()).to_string(),
        6 => f32::from_le_bytes(fixed(w, pos, 4)?.try_into().unwrap()).to_string(),
        7 => (fixed(w, pos, 1)?[0] != 0).to_string(),
        10 => u64::from_le_bytes(fixed(w, pos, 8)?.try_into().unwrap()).to_string(),
        11 => i64::from_le_bytes(fixed(w, pos, 8)?.try_into().unwrap()).to_string(),
        12 => f64::from_le_bytes(fixed(w, pos, 8)?.try_into().unwrap()).to_string(),
        8 => {
            let n = if v1 { w.u32(pos)? as u64 } else { w.u64(pos)? };
            let s = w.text(pos, n)?;
            if s.chars().count() > 48 {
                format!("\"{}…\"", s.chars().take(48).collect::<String>())
            } else {
                format!("\"{s}\"")
            }
        }
        9 if depth < 2 => {
            let et = w.u32(pos)?;
            let n = if v1 { w.u32(pos)? as u64 } else { w.u64(pos)? };
            let size = match et {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            };
            match size {
                Some(s) => {
                    if n.checked_mul(s).is_none_or(|b| *pos + b > w.len()) {
                        bail!("{}: an array runs past the end of the file", w.blob.name());
                    }
                    *pos += n * s;
                }
                None => {
                    for _ in 0..n {
                        gguf_value(w, pos, et, v1, depth + 1)?;
                    }
                }
            }
            let names = ["u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64", "f64"];
            format!("array of {n} {}", names.get(et as usize).unwrap_or(&"?"))
        }
        other => bail!("{}: unknown GGUF value type {other}", w.blob.name()),
    })
}

fn safetensors(l: &mut Layout, blob: &Blob) -> Result<()> {
    let mut f = file_map(blob.path(), blob.len(), "safetensors");
    let n = u64::from_le_bytes(blob.read(0, 8)?.try_into().unwrap());
    if n + 8 > blob.len() || n > 1 << 30 {
        bail!("{} has an invalid safetensors header", blob.name());
    }
    let text = blob.read(8, n as usize)?;
    let trimmed = text.iter().rposition(|&b| b != b' ' && b != 0).map_or(0, |i| i + 1) as u64;
    let header = std::str::from_utf8(&text[..trimmed as usize]).ok().and_then(|t| Json::parse(t).ok()).ok_or_else(|| crate::Error::new(format!("{} has a corrupt safetensors header", blob.name())))?;
    f.regions.push(Region::new(0, 8, Kind::Header, "header length", format!("u64 little-endian = {n}")));
    let entries = header.as_object().unwrap_or(&[]);
    let meta = header.get("__metadata__").and_then(Json::as_object).map_or(0, <[_]>::len);
    f.regions.push(Region::new(8, trimmed, Kind::Metadata, "JSON header", format!("{} tensors; __metadata__: {meta} keys", entries.len() - usize::from(header.get("__metadata__").is_some()))));
    if trimmed < n {
        f.regions.push(Region::new(8 + trimmed, n - trimmed, Kind::Padding, "padding", "spaces, so the data starts on an 8-byte boundary"));
    }
    let data = 8 + n;
    let fi = l.files.len();
    let mut ranges = Vec::new();
    for (name, e) in entries {
        if name == "__metadata__" {
            continue;
        }
        let dtype = e.get("dtype").and_then(Json::as_str).unwrap_or("?").to_string();
        let shape: Vec<u64> = e.get("shape").and_then(Json::as_array).map(|d| d.iter().filter_map(Json::as_i64).map(|x| x as u64).collect()).unwrap_or_default();
        let off = e.get("data_offsets").and_then(Json::as_array).unwrap_or(&[]);
        let (b, en) = (off.first().and_then(Json::as_i64).unwrap_or(0) as u64, off.get(1).and_then(Json::as_i64).unwrap_or(0) as u64);
        let start = data + b;
        let mut r = Region::new(start, en.saturating_sub(b).min(blob.len().saturating_sub(start)), Kind::Tensor, name.clone(), format!("{dtype} {shape:?}"));
        r.tensor = Some(name.clone());
        f.regions.push(r);
        ranges.push((start, data + en));
        l.place(name, &dtype, shape, Some(fi), start, en.saturating_sub(b));
    }
    padding_between(&mut f, ranges, "");
    l.push_file(f);
    Ok(())
}

fn npy(l: &mut Layout, blob: &Blob) -> Result<()> {
    let mut f = file_map(blob.path(), blob.len(), "NumPy array");
    let head = blob.read(0, blob.len().min(12) as usize)?;
    if head.len() < 10 {
        bail!("{} is too short", blob.name());
    }
    let major = head[6];
    let (hl, at) = if major == 1 { (u16::from_le_bytes([head[8], head[9]]) as u64, 10u64) } else { (u32::from_le_bytes(head[8..12].try_into().unwrap()) as u64, 12u64) };
    f.regions.push(Region::new(0, 6, Kind::Magic, "magic", "\\x93NUMPY"));
    f.regions.push(Region::new(6, 2, Kind::Header, "version", format!("{}.{}", head[6], head[7])));
    f.regions.push(Region::new(8, at - 8, Kind::Header, "header length", hl.to_string()));
    let text = blob.read(at, hl.min(blob.len() - at) as usize)?;
    let dict = String::from_utf8_lossy(&text).to_string();
    let used = dict.trim_end().len() as u64;
    f.regions.push(Region::new(at, used, Kind::Metadata, "header dict", dict.trim().to_string()));
    if used < hl {
        f.regions.push(Region::new(at + used, hl - used, Kind::Padding, "padding", "spaces and a newline, so the data starts on a 64-byte boundary"));
    }
    let data = at + hl;
    let descr = dict.split("'descr':").nth(1).and_then(|s| s.split('\'').nth(1)).unwrap_or("?").to_string();
    let shape: Vec<u64> = dict.split("'shape':").nth(1).and_then(|s| s.split(['(', ')']).nth(1)).map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let name = blob.path().file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut r = Region::new(data, blob.len() - data, Kind::Tensor, name.clone(), format!("{descr} {shape:?}"));
    r.tensor = Some(name.clone());
    f.regions.push(r);
    let fi = l.files.len();
    l.place(&name, &descr, shape, Some(fi), data, blob.len() - data);
    l.push_file(f);
    Ok(())
}

/// Zip containers: PyTorch checkpoints, NumPy .npz, Keras 3. Returns the format id.
fn zip(l: &mut Layout, blob: &Blob) -> Result<&'static str> {
    let z = crate::readers::zip::Zip::open(blob)?;
    let torch = z.entries.iter().any(|e| e.name.ends_with("data.pkl"));
    let npz = z.entries.iter().all(|e| e.name.ends_with(".npy"));
    let fmt = if torch {
        "pytorch"
    } else if npz {
        "npz"
    } else if z.entries.iter().any(|e| e.name == "config.json" || e.name.ends_with(".weights.h5")) {
        "keras"
    } else {
        "zip"
    };
    let mut f = file_map(blob.path(), blob.len(), match fmt {
        "pytorch" => "PyTorch zip checkpoint",
        "npz" => "NumPy archive",
        "keras" => "Keras 3 archive",
        _ => "zip",
    });
    let fi = l.files.len();
    let mut last = 0u64;
    for e in &z.entries {
        let h = e.header_offset();
        let d = e.data_offset(blob)?;
        f.regions.push(Region::new(h, d - h, Kind::Container, "local header", e.name.clone()));
        let leaf = e.name.rsplit('/').next().unwrap_or(&e.name);
        let stored = if e.method == 0 { "stored" } else { "deflated" };
        let (kind, label, detail) = if leaf == "data.pkl" {
            (Kind::Graph, e.name.clone(), "pickle: the names, shapes and strides of every tensor and which storage holds it".to_string())
        } else if e.name.contains("/data/") && leaf.bytes().all(|b| b.is_ascii_digit()) {
            (Kind::Tensor, format!("storage {leaf}"), format!("{} bytes, {stored}", e.compressed))
        } else if e.name.ends_with(".npy") {
            (Kind::Tensor, leaf.trim_end_matches(".npy").to_string(), format!("{} bytes, {stored}", e.compressed))
        } else if leaf.ends_with(".json") || leaf == "version" || leaf == "byteorder" || leaf.starts_with(".") {
            (Kind::Metadata, e.name.clone(), stored.to_string())
        } else {
            (Kind::Other, e.name.clone(), stored.to_string())
        };
        let mut r = Region::new(d, e.compressed, kind, label.clone(), detail);
        if npz && kind == Kind::Tensor {
            r.tensor = Some(label.clone());
            l.place(&label, if e.method == 0 { "npy" } else { "npy (deflated)" }, Vec::new(), Some(fi), d, e.compressed);
        }
        f.regions.push(r);
        last = last.max(d + e.compressed);
    }
    if blob.len() > last {
        f.regions.push(Region::new(last, blob.len() - last, Kind::Table, "central directory", format!("{} entries, then the end record", z.entries.len())));
    }
    if torch {
        l.notes.push("PyTorch: data.pkl describes each tensor (shape, stride, offset) and names the storage under data/ that holds its bytes; several tensors may share one storage.".into());
        // The tensors, from our pickle reader, placed inside their storages.
        if let Ok(src) = crate::readers::torch::TorchSource::open(blob.path()) {
            use crate::Source;
            for t in src.tensors() {
                match src.placement(&t.name) {
                    Some((at, key)) => {
                        let mut r = Region::new(at, t.nbytes, Kind::Tensor, t.name.clone(), format!("{} {:?} in storage {key}", t.dtype, t.shape));
                        r.tensor = Some(t.name.clone());
                        f.regions.push(r);
                        l.place(&t.name, &t.dtype, t.shape.clone(), Some(fi), at, t.nbytes);
                    }
                    None => l.place(&t.name, &t.dtype, t.shape.clone(), None, 0, t.nbytes),
                }
            }
        }
    }
    l.push_file(f);
    Ok(fmt)
}

/// One protobuf field: (number, wire type, value start, value length; for varints the value).
fn pb_field(w: &mut Win, pos: &mut u64, end: u64) -> Result<Option<(u64, u8, u64, u64)>> {
    if *pos >= end {
        return Ok(None);
    }
    let key = w.varint(pos)?;
    let (num, wt) = (key >> 3, (key & 7) as u8);
    let start = *pos;
    let len = match wt {
        0 => {
            let v = w.varint(pos)?;
            return Ok(Some((num, wt, start, v)));
        }
        1 => 8,
        2 => w.varint(pos)?,
        5 => 4,
        _ => bail!("{}: protobuf wire type {wt} at byte {start}", w.blob.name()),
    };
    let vstart = *pos;
    if vstart.checked_add(len).is_none_or(|e| e > end) {
        bail!("{}: a protobuf field runs past its message at byte {start}", w.blob.name());
    }
    *pos = vstart + len;
    Ok(Some((num, wt, vstart, len)))
}

fn onnx_dtype(t: u64) -> &'static str {
    match t {
        1 => "F32",
        2 => "U8",
        3 => "I8",
        4 => "U16",
        5 => "I16",
        6 => "I32",
        7 => "I64",
        8 => "STRING",
        9 => "BOOL",
        10 => "F16",
        11 => "F64",
        12 => "U32",
        13 => "U64",
        16 => "BF16",
        _ => "?",
    }
}

fn onnx(l: &mut Layout, blob: &Blob) -> Result<()> {
    let mut w = Win::new(blob);
    let mut f = file_map(blob.path(), blob.len(), "ONNX protobuf");
    let fi = l.files.len();
    let mut externals: Vec<(String, String, u64, u64, String, Vec<u64>)> = Vec::new();
    let mut pos = 0u64;
    let end = blob.len();
    let names = ["", "ir_version", "producer_name", "producer_version", "domain", "model_version", "doc_string", "graph", "opset_import"];
    while let Some((num, wt, start, len)) = pb_field(&mut w, &mut pos, end)? {
        let label = names.get(num as usize).map_or_else(|| format!("field {num}"), |s| s.to_string());
        let span = if wt == 0 { pos - start } else { len };
        match num {
            7 => {
                f.regions.push(Region::new(start, len, Kind::Container, "graph", "GraphProto"));
                onnx_graph(l, &mut w, &mut f, fi, start, start + len, &mut externals)?;
            }
            8 | 14 => f.regions.push(Region::new(start, span, Kind::Metadata, if num == 8 { label } else { "metadata_props".into() }, "")),
            2..=6 if wt == 2 => {
                let t = w.text(&mut start.clone(), len.min(80))?;
                f.regions.push(Region::new(start, span, Kind::Header, label, t));
            }
            _ => f.regions.push(Region::new(start, span, Kind::Header, label, if wt == 0 { len.to_string() } else { String::new() })),
        }
    }
    l.push_file(f);
    // External data files: each initializer's bytes at its offset.
    let dir = blob.path().parent().map(Path::to_path_buf).unwrap_or_default();
    let mut ext_files: Vec<(String, usize)> = Vec::new();
    for (tensor, loc, off, len, dtype, shape) in externals {
        let fx = match ext_files.iter().find(|(n, _)| *n == loc) {
            Some((_, i)) => *i,
            None => {
                let p = dir.join(&loc);
                let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                let i = l.push_file(file_map(&p, size, "ONNX external data"));
                ext_files.push((loc.clone(), i));
                i
            }
        };
        let numel = crate::readers::common::product(&shape);
        let len = if len == 0 { plain_size(&dtype).unwrap_or(0).saturating_mul(numel) } else { len };
        let mut r = Region::new(off, len, Kind::Tensor, tensor.clone(), format!("{dtype} {shape:?}"));
        r.tensor = Some(tensor.clone());
        l.files[fx].regions.push(r);
        l.place(&tensor, &dtype, shape, Some(fx), off, len);
    }
    Ok(())
}

type External = (String, String, u64, u64, String, Vec<u64>);

fn onnx_graph(l: &mut Layout, w: &mut Win, f: &mut FileMap, fi: usize, from: u64, end: u64, externals: &mut Vec<External>) -> Result<()> {
    let mut pos = from;
    // Consecutive nodes are one region ("N nodes"), so a graph of 100,000 nodes stays readable.
    let mut nodes: Option<(u64, u64, usize)> = None;
    let flush = |f: &mut FileMap, nodes: &mut Option<(u64, u64, usize)>| {
        if let Some((s, e, n)) = nodes.take() {
            f.regions.push(Region::new(s, e - s, Kind::Graph, "nodes", format!("{n} operators")));
        }
    };
    while let Some((num, wt, start, len)) = pb_field(w, &mut pos, end)? {
        if num == 1 && wt == 2 {
            let n = nodes.get_or_insert((start, start, 0));
            n.1 = start + len;
            n.2 += 1;
            continue;
        }
        flush(f, &mut nodes);
        match num {
            5 | 15 if wt == 2 => {
                let (name, dtype, shape, raw, ext) = onnx_tensor(w, start, start + len)?;
                let detail = format!("{dtype} {shape:?}");
                if let Some((loc, off, elen)) = ext {
                    f.regions.push(Region::new(start, len, Kind::Table, format!("initializer: {name}"), format!("{detail}, data in {loc}")));
                    externals.push((name, loc, off, elen, dtype.to_string(), shape));
                } else {
                    let (rs, rl) = raw.unwrap_or((start, len));
                    if rs > start {
                        f.regions.push(Region::new(start, rs - start, Kind::Table, format!("initializer: {name}"), "TensorProto header: name, dims, data type"));
                    }
                    let mut r = Region::new(rs, rl, Kind::Tensor, name.clone(), detail);
                    r.tensor = Some(name.clone());
                    f.regions.push(r);
                    if rs + rl < start + len {
                        f.regions.push(Region::new(rs + rl, start + len - rs - rl, Kind::Table, format!("initializer: {name}"), "TensorProto fields after the data"));
                    }
                    l.place(&name, dtype, shape, Some(fi), rs, rl);
                }
            }
            2 if wt == 2 => {
                let t = w.text(&mut start.clone(), len.min(80))?;
                f.regions.push(Region::new(start, len, Kind::Header, "graph name", t));
            }
            11..=13 => f.regions.push(Region::new(start, len, Kind::Table, ["inputs", "outputs", "value_info"][(num - 11) as usize], "")),
            _ => f.regions.push(Region::new(start, if wt == 0 { pos - start } else { len }, Kind::Other, format!("graph field {num}"), "")),
        }
    }
    flush(f, &mut nodes);
    Ok(())
}

type Tensor = (String, &'static str, Vec<u64>, Option<(u64, u64)>, Option<(String, u64, u64)>);

/// An initializer: name, dtype, dims, where its values are (raw_data or a packed field), and its
/// external location (file, offset, length) when it keeps them outside.
fn onnx_tensor(w: &mut Win, from: u64, end: u64) -> Result<Tensor> {
    let (mut name, mut dtype, mut dims, mut raw) = (String::new(), "?", Vec::new(), None);
    let (mut loc, mut off, mut elen) = (None, 0u64, 0u64);
    let mut pos = from;
    while let Some((num, wt, start, len)) = pb_field(w, &mut pos, end)? {
        match (num, wt) {
            (1, 0) => dims.push(len),
            (1, 2) => {
                let mut p = start;
                while p < start + len {
                    dims.push(w.varint(&mut p)?);
                }
            }
            (2, 0) => dtype = onnx_dtype(len),
            (8, 2) => name = w.text(&mut start.clone(), len)?,
            (4..=7 | 9..=11, 2) => raw = Some((start, len)),
            (13, 2) => {
                let (mut k, mut v) = (String::new(), String::new());
                let mut p = start;
                while let Some((n2, _, s2, l2)) = pb_field(w, &mut p, start + len)? {
                    let t = w.text(&mut s2.clone(), l2)?;
                    if n2 == 1 {
                        k = t;
                    } else {
                        v = t;
                    }
                }
                match k.as_str() {
                    "location" => loc = Some(v),
                    "offset" => off = v.parse().unwrap_or(0),
                    "length" => elen = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok((name, dtype, dims, raw, loc.map(|l| (l, off, elen))))
}

/// Any other format the readers open: the whole file, and tensors placed by their memory-mapped
/// offsets where the reader exposes them.
fn fallback(l: &mut Layout, path: &Path, blob: &Blob) -> Result<()> {
    let src = crate::open(path)?;
    let fmt = src.format();
    let mut f = file_map(path, blob.len(), &fmt);
    f.regions.push(Region::new(0, blob.len(), Kind::Container, fmt.clone(), "structure not mapped byte by byte for this format"));
    let fi = l.files.len();
    let base = crate::map::Mapping::open(path).ok();
    let mut located = 0;
    for t in src.tensors() {
        let m = src.mapped(&t.name).or_else(|| src.quantized(&t.name).map(|q| q.1));
        // Only offsets into this very file count (a folder's sources map other files).
        let at = m.filter(|m| base.as_ref().is_some_and(|b| b.bytes().len() == m.mapping.bytes().len() && b.bytes().len() as u64 == blob.len())).map(|m| (m.offset as u64, m.len as u64));
        if let Some((s, n)) = at {
            let mut r = Region::new(s, n, Kind::Tensor, t.name.clone(), format!("{} {:?}", t.dtype, t.shape));
            r.tensor = Some(t.name.clone());
            f.regions.push(r);
            l.place(&t.name, &t.dtype, t.shape.clone(), Some(fi), s, n);
            located += 1;
        } else {
            l.place(&t.name, &t.dtype, t.shape.clone(), None, 0, t.nbytes);
        }
    }
    if located < src.tensors().len() {
        l.notes.push(format!("{fmt}: {} of {} tensors have no byte position here (this reader decodes them rather than mapping them)", src.tensors().len() - located, src.tensors().len()));
    }
    if l.format.is_empty() {
        l.format = fmt;
    }
    l.push_file(f);
    Ok(())
}
