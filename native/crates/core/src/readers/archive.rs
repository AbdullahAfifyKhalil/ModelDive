//! A model inside an archive: `.zip`, `.tar`, `.tar.gz`/`.tgz`, `.tar.bz2`, `.tar.xz`, a lone
//! `.gz`/`.bz2`/`.xz` file, and TorchServe `.mar` files (a zip whose `MAR-INF/MANIFEST.json`
//! names the weights).
//!
//! Nothing large is unpacked to disk. The archive's members become a stub folder (like a Hub
//! repository's): small members (configs, vocabularies) are written whole, large ones are
//! placeholders whose bytes are served from the archive itself (a stored zip member, a plain tar)
//! or from memory (deflated members, compressed tars), through `lookup`, which `Blob` and
//! `Mapping` consult before touching a file. The inner model then opens with its own reader.
//!
//! Expansion is capped: at most `MAX_EXPANDED` bytes decompressed in total, at most
//! `MAX_MEMBERS` members, member names that would escape the stub folder are skipped.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use super::zip::Zip;
use crate::blob::Blob;
use crate::{bail, obj, Error, Json, Result, Source, TensorInfo};

/// The most bytes decompressed out of one archive.
pub const MAX_EXPANDED: usize = super::memory::MAX_MEMORY_FILE as usize;
const MAX_MEMBERS: usize = 100_000;
/// Members up to this size are written whole into the stub folder.
const SMALL: u64 = 1 << 20;
/// Placeholders hold the member's first bytes, so content sniffers see the real header.
const HEAD: usize = 64 << 10;

/// Where a member's bytes live.
pub enum Member {
    /// A range of another file (a stored zip member, a plain tar member).
    Window { blob: Arc<Blob>, offset: u64, len: u64 },
    /// Decompressed bytes.
    Memory { bytes: Arc<Vec<u8>>, offset: usize, len: usize },
}

impl std::fmt::Debug for Member {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "archive member ({} bytes)", self.len())
    }
}

impl Member {
    pub fn len(&self) -> u64 {
        match self {
            Member::Window { len, .. } => *len,
            Member::Memory { len, .. } => *len as u64,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read_at(&self, at: u64, buf: &mut [u8]) -> Result<()> {
        if at.checked_add(buf.len() as u64).is_none_or(|e| e > self.len()) {
            bail!("An archive member is truncated: wanted bytes {at}..{} of {}", at.saturating_add(buf.len() as u64), self.len());
        }
        match self {
            Member::Window { blob, offset, .. } => {
                let off = offset.checked_add(at).ok_or_else(|| Error::new("archive member offset overflow"))?;
                blob.read_into(off, buf)
            }
            Member::Memory { bytes, offset, .. } => {
                let s = usize::try_from(at).ok().and_then(|a| offset.checked_add(a)).ok_or_else(|| Error::new("archive member out of range"))?;
                let end = s.checked_add(buf.len()).ok_or_else(|| Error::new("archive member out of range"))?;
                buf.copy_from_slice(bytes.get(s..end).ok_or_else(|| Error::new("archive member out of range"))?);
                Ok(())
            }
        }
    }

    pub fn read_all(&self) -> Result<Vec<u8>> {
        let mut v = vec![0u8; usize::try_from(self.len()).map_err(|_| Error::new("archive member too large"))?];
        self.read_at(0, &mut v)?;
        Ok(v)
    }
}

fn registry() -> &'static Mutex<HashMap<PathBuf, Arc<Member>>> {
    static R: OnceLock<Mutex<HashMap<PathBuf, Arc<Member>>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The archive member behind a placeholder path, if it is one.
pub fn lookup(path: &Path) -> Option<Arc<Member>> {
    let r = registry().lock().ok()?;
    if r.is_empty() {
        return None;
    }
    r.get(path).cloned()
}

/// What the name and first bytes say about an archive: "zip", "tar", "gz", "bz2", "xz", "mar".
pub fn sniff(head: &[u8], name: &str) -> Option<&'static str> {
    let lower = name.to_lowercase();
    let ext = lower.rsplit_once('.').map_or("", |(_, e)| e);
    if head.starts_with(b"PK\x03\x04") || head.starts_with(b"PK\x05\x06") {
        return match ext {
            "zip" => Some("zip"),
            "mar" => Some("mar"),
            _ => None,
        };
    }
    if is_tar(head) {
        return Some("tar");
    }
    if head.starts_with(&[0x1f, 0x8b, 8]) && (matches!(ext, "tgz" | "gz") && !lower.ends_with(".csv.gz") && !lower.ends_with(".jsonl.gz") && !lower.ends_with(".json.gz")) {
        return Some("gz");
    }
    if crate::codec::bzip2::sniff(head) && matches!(ext, "bz2" | "tbz" | "tbz2") {
        return Some("bz2");
    }
    if crate::codec::xz::sniff_xz(head) && matches!(ext, "xz" | "txz") {
        return Some("xz");
    }
    None
}

fn is_tar(head: &[u8]) -> bool {
    head.len() >= 512 && (&head[257..262] == b"ustar") && checksum_ok(&head[..512])
}

fn checksum_ok(h: &[u8]) -> bool {
    let stored = octal(&h[148..156]);
    let sum: u64 = h.iter().enumerate().map(|(i, &b)| if (148..156).contains(&i) { 32 } else { b as u64 }).sum();
    stored == Some(sum)
}

fn octal(field: &[u8]) -> Option<u64> {
    // GNU base-256 for large sizes.
    if field.first().is_some_and(|b| b & 0x80 != 0) {
        let mut v = 0u64;
        for &b in &field[1..] {
            v = v.checked_mul(256)?.checked_add(b as u64)?;
        }
        return Some(v);
    }
    let s = String::from_utf8_lossy(field);
    let t = s.trim_matches(|c: char| c == '\0' || c == ' ');
    if t.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(t, 8).ok()
}

/// An archive's members: (name, bytes).
fn members(path: &Path, kind: &str) -> Result<Vec<(String, Member)>> {
    let blob = Arc::new(Blob::open(path)?);
    match kind {
        "zip" | "mar" => zip_members(&blob),
        "tar" => tar_members(TarBytes::File(blob.clone())),
        _ => {
            if blob.len() > MAX_EXPANDED as u64 {
                bail!("{} is too large to decompress in memory", blob.name());
            }
            let raw = blob.read(0, blob.len() as usize)?;
            let out = match kind {
                "gz" => gunzip(&raw)?,
                "bz2" => crate::codec::bzip2::decompress(&raw, MAX_EXPANDED)?,
                _ => crate::codec::xz::decompress_xz(&raw, MAX_EXPANDED)?,
            };
            if out.len() >= 512 && is_tar(&out[..512]) {
                tar_members(TarBytes::Memory(Arc::new(out)))
            } else {
                // A single compressed file: its name without the compression suffix.
                let name = crate::source::display_name(path);
                let inner = name.rsplit_once('.').map_or(name.clone(), |(a, _)| a.to_string());
                let len = out.len();
                Ok(vec![(inner, Member::Memory { bytes: Arc::new(out), offset: 0, len })])
            }
        }
    }
}

/// All gzip members of a file, concatenated (capped).
fn gunzip(raw: &[u8]) -> Result<Vec<u8>> {
    // The trailer's ISIZE is the size mod 2^32: a hint for the buffer, never trusted as a bound.
    let hint = raw.len().checked_sub(4).and_then(|i| raw.get(i..)).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let out = crate::datasets::compress::gzip(raw, hint.min(MAX_EXPANDED))?;
    if out.len() > MAX_EXPANDED {
        bail!("Compressed archive expands past {MAX_EXPANDED} bytes");
    }
    Ok(out)
}

fn zip_members(blob: &Arc<Blob>) -> Result<Vec<(String, Member)>> {
    let zip = Zip::open(blob)?;
    let mut out = Vec::new();
    let mut expanded = 0usize;
    for e in zip.entries.iter().take(MAX_MEMBERS) {
        if e.name.ends_with('/') {
            continue;
        }
        let m = match e.method {
            0 => Member::Window { blob: blob.clone(), offset: e.data_offset(blob)?, len: e.size },
            8 => {
                expanded = expanded.saturating_add(e.size as usize);
                if expanded > MAX_EXPANDED || e.size > MAX_EXPANDED as u64 {
                    bail!("{} expands past {MAX_EXPANDED} bytes; not decompressing it", blob.name());
                }
                let start = e.data_offset(blob)?;
                let raw = blob.read(start, e.compressed as usize)?;
                let bytes = super::inflate::inflate_max(&raw, e.size as usize, e.size as usize)?;
                if bytes.len() as u64 != e.size {
                    bail!("{} in {} decompresses to the wrong size", e.name, blob.name());
                }
                let len = bytes.len();
                Member::Memory { bytes: Arc::new(bytes), offset: 0, len }
            }
            other => bail!("{} in {} uses zip compression method {other}, which is not supported", e.name, blob.name()),
        };
        out.push((e.name.clone(), m));
    }
    Ok(out)
}

enum TarBytes {
    File(Arc<Blob>),
    Memory(Arc<Vec<u8>>),
}

impl TarBytes {
    fn len(&self) -> u64 {
        match self {
            TarBytes::File(b) => b.len(),
            TarBytes::Memory(v) => v.len() as u64,
        }
    }

    fn read(&self, at: u64, n: usize) -> Result<Vec<u8>> {
        match self {
            TarBytes::File(b) => b.read(at, n),
            TarBytes::Memory(v) => v.get(at as usize..at as usize + n).map(<[u8]>::to_vec).ok_or_else(|| Error::new("tar archive ends early")),
        }
    }

    fn member(&self, at: u64, len: u64) -> Member {
        match self {
            TarBytes::File(b) => Member::Window { blob: b.clone(), offset: at, len },
            TarBytes::Memory(v) => Member::Memory { bytes: v.clone(), offset: at as usize, len: len as usize },
        }
    }
}

fn tar_members(t: TarBytes) -> Result<Vec<(String, Member)>> {
    let mut out = Vec::new();
    let mut at = 0u64;
    let mut long_name: Option<String> = None;
    while at + 512 <= t.len() && out.len() < MAX_MEMBERS {
        let h = t.read(at, 512)?;
        if h.iter().all(|&b| b == 0) {
            break;
        }
        if !checksum_ok(&h) {
            bail!("Corrupt tar header at byte {at}");
        }
        let size = octal(&h[124..136]).ok_or_else(|| Error::new("Corrupt tar header (size)"))?;
        let data = at + 512;
        if data.checked_add(size).is_none_or(|e| e > t.len()) {
            bail!("tar member at byte {at} runs past the end");
        }
        let cstr = |b: &[u8]| String::from_utf8_lossy(b.split(|&c| c == 0).next().unwrap_or(&[])).into_owned();
        let kind = h[156];
        let mut name = cstr(&h[..100]);
        let prefix = cstr(&h[345..500]);
        if &h[257..262] == b"ustar" && !prefix.is_empty() {
            name = format!("{prefix}/{name}");
        }
        match kind {
            b'L' if size < 1 << 16 => long_name = Some(cstr(&t.read(data, size as usize)?)),
            b'x' if size < 1 << 20 => {
                let text = String::from_utf8_lossy(&t.read(data, size as usize)?).into_owned();
                for rec in text.lines() {
                    if let Some(p) = rec.split_once(' ').and_then(|(_, kv)| kv.strip_prefix("path=")) {
                        long_name = Some(p.to_string());
                    }
                }
            }
            b'0' | 0 | b'7' => {
                out.push((long_name.take().unwrap_or(name), t.member(data, size)));
            }
            _ => long_name = None,
        }
        at = data + size.div_ceil(512) * 512;
    }
    Ok(out)
}

/// A relative path inside the stub folder, or None for names that would escape it.
fn safe_name(name: &str) -> Option<PathBuf> {
    let p = Path::new(name.trim_start_matches("./"));
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(s) => out.push(s),
            Component::CurDir => {}
            _ => return None,
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

fn stub_root(path: &Path) -> PathBuf {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut h);
    if let Ok(m) = std::fs::metadata(path) {
        m.len().hash(&mut h);
        m.modified().ok().hash(&mut h);
    }
    std::env::temp_dir().join("modeldive-archives").join(format!("{:016x}", h.finish()))
}

/// Unpack the archive's index into a stub folder; returns the folder and the member list.
fn stub(path: &Path, kind: &str) -> Result<(PathBuf, Vec<(PathBuf, u64)>)> {
    let list = members(path, kind)?;
    let root = stub_root(path);
    std::fs::create_dir_all(&root).map_err(|e| Error::new(format!("Could not create {}: {e}", root.display())))?;
    let root = root.canonicalize().unwrap_or(root);
    let mut files = Vec::new();
    for (name, m) in list {
        let Some(rel) = safe_name(&name) else { continue };
        let dest = root.join(&rel);
        if let Some(parent) = dest.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let len = m.len();
        let bytes = if len <= SMALL { m.read_all()? } else {
            let mut head = vec![0u8; HEAD];
            m.read_at(0, &mut head)?;
            head
        };
        if dest.is_dir() {
            continue;
        }
        std::fs::write(&dest, &bytes).map_err(|e| Error::new(format!("Could not write {}: {e}", dest.display())))?;
        if len > SMALL {
            if let Ok(mut r) = registry().lock() {
                r.insert(dest.clone(), Arc::new(m));
            }
        }
        files.push((rel, len));
    }
    Ok((root, files))
}

/// Open the model inside an archive.
pub fn open(path: &Path, kind: &str) -> Result<Box<dyn Source>> {
    let (root, files) = stub(path, kind)?;
    if files.is_empty() {
        bail!("{} holds no files", crate::source::display_name(path));
    }
    let mut meta = obj! { "archive" => kind, "members" => files.len() as u64 };
    let listing: Vec<Json> = files.iter().take(200).map(|(p, n)| obj! { "name" => p.to_string_lossy().to_string(), "size" => *n }).collect();
    meta.insert("member_list", Json::Array(listing));
    // A zip that is itself a PyTorch checkpoint (data.pkl inside), renamed .zip.
    if kind == "zip" && files.iter().any(|(p, _)| p.ends_with("data.pkl")) && files.iter().any(|(p, _)| p.components().any(|c| c.as_os_str() == "data")) {
        let inner = super::torch::TorchSource::open(path)?;
        return Ok(Box::new(Archived { inner: Box::new(inner), path: path.to_path_buf(), kind: kind.into(), meta }));
    }
    let target = if kind == "mar" { mar_target(&root, &mut meta)? } else { None };
    let target = match target {
        Some(t) => t,
        None => pick(&root, &files).ok_or_else(|| Error::new(format!("{} holds no model file ModelDive recognises", crate::source::display_name(path))))?,
    };
    meta.insert("archive_path", path.to_string_lossy().to_string());
    meta.insert("opened_member", target.strip_prefix(&root).unwrap_or(&target).to_string_lossy().to_string());
    let inner = super::open(&target)?;
    Ok(Box::new(Archived { inner, path: path.to_path_buf(), kind: kind.into(), meta }))
}

/// TorchServe: `MAR-INF/MANIFEST.json` → `model.serializedFile`.
fn mar_target(root: &Path, meta: &mut Json) -> Result<Option<PathBuf>> {
    let manifest = super::common::read_json(&root.join("MAR-INF/MANIFEST.json"));
    let model = manifest.get("model").cloned().unwrap_or_else(Json::object);
    for key in ["modelName", "handler", "modelVersion"] {
        if let Some(v) = model.get(key).and_then(Json::as_str) {
            meta.insert(format!("torchserve.{key}"), v.to_string());
        }
    }
    if let Some(v) = manifest.get("runtime").and_then(Json::as_str) {
        meta.insert("torchserve.runtime", v.to_string());
    }
    let Some(file) = model.get("serializedFile").and_then(Json::as_str) else { return Ok(None) };
    let Some(rel) = safe_name(file) else { bail!("The .mar manifest names an unsafe path {file:?}") };
    let p = root.join(rel);
    Ok(p.is_file().then_some(p))
}

/// The model in a stub folder: a model folder (configs next to weights) or the largest file
/// a reader recognises.
fn pick(root: &Path, files: &[(PathBuf, u64)]) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    for (rel, len) in files {
        let p = root.join(rel);
        if super::file_format(&p).is_some() && best.as_ref().is_none_or(|(n, _)| len > n) {
            best = Some((*len, p));
        }
    }
    // A folder that is one model in a format of its own (SavedModel, .mlpackage).
    for (rel, _) in files {
        for dir in root.join(rel).ancestors().skip(1) {
            if !dir.starts_with(root) || dir == root.parent().unwrap_or(root) {
                break;
            }
            if super::folder_format(dir).is_some() {
                return Some(dir.to_path_buf());
            }
        }
    }
    let (_, file) = best?;
    let dir = file.parent()?.to_path_buf();
    // Shards of one checkpoint (several safetensors / pytorch_model-*.bin files) form a folder.
    let format = super::file_format(&file);
    let weights = files.iter().filter(|(rel, _)| root.join(rel).parent() == Some(dir.as_path()) && matches!(format, Some("safetensors" | "pytorch" | "gguf")) && super::file_format(&root.join(rel)) == format).count();
    if dir.join("config.json").is_file() || weights > 1 {
        return Some(dir);
    }
    Some(file)
}

/// The inner model, reported as coming from the archive.
struct Archived {
    inner: Box<dyn Source>,
    path: PathBuf,
    kind: String,
    meta: Json,
}

impl Source for Archived {
    fn format(&self) -> String {
        // The inner format, unchanged: runners and views key on it. The archive is in metadata.
        let _ = (&self.kind, &self.path);
        self.inner.format()
    }
    fn path(&self) -> &Path {
        // The member's stub path: runners that look for sibling files (a prototxt, a .bin) find
        // them there. The archive itself is in metadata ("archive_path").
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        self.inner.tensors()
    }
    fn metadata(&self) -> Json {
        let mut m = self.inner.metadata();
        if !matches!(m, Json::Object(_)) {
            m = Json::object();
        }
        if let Json::Object(fields) = &self.meta {
            for (k, v) in fields {
                m.insert(k.clone(), v.clone());
            }
        }
        m
    }
    fn config(&self) -> Json {
        self.inner.config()
    }
    fn extras(&self) -> Json {
        self.inner.extras()
    }
    fn graph(&self) -> Option<Json> {
        self.inner.graph()
    }
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.inner.embedded_tokens()
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        self.inner.read_range(name, start, count)
    }
    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        self.inner.mapped(name)
    }
    fn first_group(&self, name: &str) -> Option<(u32, usize, f32, f32)> {
        self.inner.first_group(name)
    }
    fn quantized(&self, name: &str) -> Option<(u32, crate::map::Mapped)> {
        self.inner.quantized(name)
    }
    fn tokenizer_entries(&self) -> Option<Json> {
        self.inner.tokenizer_entries()
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        self.inner.read_bytes(name, start, count)
    }
    fn folder(&self) -> PathBuf {
        self.inner.folder()
    }
}
