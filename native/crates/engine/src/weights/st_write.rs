//! Writing safetensors: the JSON header (padded to 8 bytes) first, then each tensor's bytes in
//! header order, appended a chunk at a time.

use std::io::Write;
use std::path::{Path, PathBuf};

use modeldive_core::{bail, Error, Json, Result};

use super::f16::f16_bits;
use super::quants::bf16_bits;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

impl Dtype {
    pub fn from_name(s: &str) -> Option<Dtype> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "float32" | "fp32" => Some(Dtype::F32),
            "f16" | "float16" | "fp16" | "half" => Some(Dtype::F16),
            "bf16" | "bfloat16" => Some(Dtype::BF16),
            _ => None,
        }
    }
    pub fn code(self) -> &'static str {
        match self {
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
        }
    }
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            _ => 2,
        }
    }
    /// The closest output dtype for a stored dtype name ("bfloat16", "float16", …).
    pub fn like(stored: &str) -> Dtype {
        match stored {
            "bfloat16" | "BF16" => Dtype::BF16,
            "float16" | "F16" => Dtype::F16,
            _ => Dtype::F32,
        }
    }
    pub fn encode(self, x: &[f32], out: &mut Vec<u8>) {
        match self {
            Dtype::F32 => x.iter().for_each(|v| out.extend(v.to_le_bytes())),
            Dtype::F16 => x.iter().for_each(|v| out.extend(f16_bits(*v).to_le_bytes())),
            Dtype::BF16 => x.iter().for_each(|v| out.extend(bf16_bits(*v).to_le_bytes())),
        }
    }
}

/// A tensor to write: name, shape (row-major, as safetensors stores it), stored dtype code
/// ("BF16", "F32", "I64", …) and its byte size.
#[derive(Clone, Debug)]
pub struct Decl {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub bytes: u64,
}

impl Decl {
    pub fn new(name: &str, shape: &[u64], d: Dtype) -> Decl {
        Decl { name: name.to_string(), shape: shape.to_vec(), dtype: d.code().into(), bytes: shape.iter().product::<u64>() * d.size() as u64 }
    }
}

pub struct StWriter {
    file: Option<std::io::BufWriter<std::fs::File>>,
    path: PathBuf,
    finished: bool,
    decls: Vec<Decl>,
    next: usize,
    part: u64,
    pub written: u64,
}

pub fn header(decls: &[Decl], metadata: &[(String, String)]) -> Vec<u8> {
    let mut entries: Vec<(String, Json)> = Vec::new();
    if !metadata.is_empty() {
        entries.push(("__metadata__".into(), Json::Object(metadata.iter().map(|(k, v)| (k.clone(), Json::Str(v.clone()))).collect())));
    }
    let mut at = 0u64;
    for d in decls {
        entries.push((
            d.name.clone(),
            Json::Object(vec![
                ("dtype".into(), Json::Str(d.dtype.clone())),
                ("shape".into(), Json::Array(d.shape.iter().map(|&s| Json::Int(s as i64)).collect())),
                ("data_offsets".into(), Json::Array(vec![Json::Int(at as i64), Json::Int((at + d.bytes) as i64)])),
            ]),
        ));
        at += d.bytes;
    }
    let mut text = Json::Object(entries).to_compact().into_bytes();
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend(text);
    out
}

impl StWriter {
    pub fn create(path: &Path, decls: Vec<Decl>, metadata: &[(String, String)]) -> Result<StWriter> {
        let mut names = std::collections::HashSet::new();
        for d in &decls {
            if d.name.is_empty() || !names.insert(d.name.clone()) {
                bail!("Tensor names must be unique and not empty ({:?})", d.name);
            }
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).ok();
        }
        let f = std::fs::File::create(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let mut file = std::io::BufWriter::with_capacity(4 << 20, f);
        let h = header(&decls, metadata);
        if let Err(e) = file.write_all(&h) {
            drop(file);
            std::fs::remove_file(path).ok();
            return Err(e.into());
        }
        Ok(StWriter { file: Some(file), path: path.to_path_buf(), finished: false, decls, next: 0, part: 0, written: h.len() as u64 })
    }

    pub fn part(&mut self, data: &[u8]) -> Result<()> {
        if self.next >= self.decls.len() {
            bail!("more tensors written than declared");
        }
        let file = self.file.as_mut().ok_or_else(|| Error::new("safetensors writer already closed"))?;
        file.write_all(data)?;
        self.part += data.len() as u64;
        Ok(())
    }

    pub fn end(&mut self) -> Result<()> {
        if self.next >= self.decls.len() {
            bail!("more tensors finished than declared");
        }
        let d = &self.decls[self.next];
        if self.part != d.bytes {
            bail!("tensor {} has {} bytes, expected {}", d.name, self.part, d.bytes);
        }
        self.written += self.part;
        self.part = 0;
        self.next += 1;
        Ok(())
    }

    pub fn tensor(&mut self, data: &[u8]) -> Result<()> {
        self.part(data)?;
        self.end()
    }

    pub fn finish(mut self) -> Result<u64> {
        if self.next != self.decls.len() {
            bail!("only {} of {} tensors were written", self.next, self.decls.len());
        }
        let file = self.file.as_mut().ok_or_else(|| Error::new("safetensors writer already closed"))?;
        file.flush()?;
        file.get_ref().sync_all()?;
        self.finished = true;
        Ok(self.written)
    }
}

impl Drop for StWriter {
    fn drop(&mut self) {
        self.file.take();
        if !self.finished {
            std::fs::remove_file(&self.path).ok();
        }
    }
}

/// Default Hugging Face shard ceiling (~4.5 GB, matching `transformers` / `safetensors`).
pub const MAX_SHARD_BYTES: u64 = 4_500_000_000;

/// What a finished export put on disk.
#[derive(Debug, Default)]
pub struct Written {
    pub bytes: u64,
    pub files: Vec<String>,
    /// Shards and index of an earlier export of the same name, deleted because they no longer
    /// belong to the model.
    pub removed: Vec<String>,
}

/// Streaming sharded safetensors writer: partitions tensor groups into `<= max_shard_bytes`
/// files (`name.safetensors` when 1 shard, or `name-00001-of-0000N.safetensors` +
/// `name.safetensors.index.json` when > 1 shard). Every shard is streamed to a `.part` file and
/// they are renamed into place together in `finish`, so a cancelled or failed export leaves
/// whatever was at the destination as it was.
pub struct ShardedStWriter {
    /// The single-file name; shards and index are named after it.
    file: PathBuf,
    metadata: Vec<(String, String)>,
    shards: Vec<Vec<Decl>>,
    in_shard: usize,
    active: Option<(PathBuf, StWriter)>,
    /// Finished `.part` files, one per shard so far.
    parts: Vec<PathBuf>,
    total_tensor_bytes: u64,
    written_bytes: u64,
}

impl ShardedStWriter {
    /// Plans shards from `groups` (each group of `Decl`s stays together in one shard; a group
    /// larger than `max_shard_bytes` gets its own) for streaming to `file` or shards beside it.
    /// `max_shard_bytes` 0 means one file.
    pub fn create(file: &Path, groups: Vec<Vec<Decl>>, metadata: Vec<(String, String)>, max_shard_bytes: u64) -> Result<ShardedStWriter> {
        let mut names = std::collections::HashSet::new();
        for d in groups.iter().flatten() {
            if d.name.is_empty() || !names.insert(d.name.clone()) {
                bail!("Tensor names must be unique and not empty ({:?})", d.name);
            }
        }
        let groups: Vec<Vec<Decl>> = groups.into_iter().filter(|g| !g.is_empty()).collect();
        let sizes: Vec<u64> = groups.iter().map(|g| g.iter().map(|d| d.bytes).sum()).collect();
        let mut from = groups.into_iter();
        let shards: Vec<Vec<Decl>> = super::tools::shard_groups(&sizes, max_shard_bytes).iter().map(|s| from.by_ref().take(s.len()).flatten().collect()).collect();
        super::output::refuse_foreign_shards(file)?;
        if shards.len() > 1 && file.exists() {
            bail!(
                "{} already exists, and programs would read it instead of the {} shards this export writes beside it. Choose an empty folder, or delete that file first.",
                file.display(),
                shards.len()
            );
        }
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        Ok(ShardedStWriter { file: file.to_path_buf(), metadata, shards, in_shard: 0, active: None, parts: Vec::new(), total_tensor_bytes: sizes.iter().sum(), written_bytes: 0 })
    }

    fn shard_path(&self, idx: usize) -> PathBuf {
        super::tools::shard_path(&self.file, idx, self.shards.len(), "safetensors")
    }

    fn ensure_open(&mut self) -> Result<&mut StWriter> {
        if self.active.is_none() {
            let idx = self.parts.len();
            if idx >= self.shards.len() {
                bail!("more tensors written than declared across all shards");
            }
            let part = super::output::append(&self.shard_path(idx), &format!(".{}.part", std::process::id()));
            let w = StWriter::create(&part, self.shards[idx].clone(), &self.metadata)?;
            self.active = Some((part, w));
            self.in_shard = 0;
        }
        Ok(&mut self.active.as_mut().unwrap().1)
    }

    fn close_shard(&mut self) -> Result<()> {
        let Some((part, w)) = self.active.take() else { return Ok(()) };
        self.written_bytes += w.finish()?;
        self.parts.push(part);
        self.in_shard = 0;
        Ok(())
    }

    pub fn part(&mut self, data: &[u8]) -> Result<()> {
        self.ensure_open()?.part(data)
    }

    pub fn end(&mut self) -> Result<()> {
        self.ensure_open()?.end()?;
        self.in_shard += 1;
        if self.in_shard == self.shards[self.parts.len()].len() {
            self.close_shard()?;
        }
        Ok(())
    }

    pub fn tensor(&mut self, data: &[u8]) -> Result<()> {
        self.part(data)?;
        self.end()
    }

    /// Puts every shard in place, writes the index when there are several, and clears what an
    /// earlier export of the same name left behind.
    pub fn finish(mut self) -> Result<Written> {
        if self.shards.len() == 1 && self.shards[0].is_empty() && self.parts.is_empty() {
            self.ensure_open()?;
            self.close_shard()?;
        }
        let n = self.shards.len();
        if self.active.is_some() || self.parts.len() != n {
            bail!("not all declared safetensors shards were written ({} of {n})", self.parts.len());
        }
        let earlier = super::output::Earlier::read(&self.file);
        let paths: Vec<PathBuf> = (0..n).map(|i| self.shard_path(i)).collect();
        for path in &paths {
            // On failure the parts not yet renamed are dropped; what is in place stays.
            modeldive_core::map::atomic_replace(&self.parts[0], path)?;
            self.parts.remove(0);
        }
        if n > 1 {
            let map = self.shards.iter().zip(&paths).flat_map(|(shard, path)| {
                let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                shard.iter().map(move |d| (d.name.clone(), Json::Str(name.clone())))
            });
            let index = modeldive_core::obj! {
                "metadata" => modeldive_core::obj! { "total_size" => self.total_tensor_bytes as i64, super::output::INDEX_MARK.0 => super::output::INDEX_MARK.1 },
                "weight_map" => Json::Object(map.collect()),
            };
            modeldive_core::map::atomic_write(&super::output::index_path(&self.file), index.to_pretty().as_bytes())?;
        }
        let removed = earlier.map(|e| e.clear(&paths, n > 1)).unwrap_or_default();
        Ok(Written { bytes: self.written_bytes, files: paths.iter().map(|p| p.to_string_lossy().into_owned()).collect(), removed })
    }
}

impl Drop for ShardedStWriter {
    /// Only this writer's own unfinished `.part` files: never a file at a final name, which may be
    /// a shard already published or one that was there before.
    fn drop(&mut self) {
        self.active.take();
        for p in &self.parts {
            std::fs::remove_file(p).ok();
        }
    }
}
