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

/// Streaming sharded safetensors writer: partitions tensor groups into `<= max_shard_bytes`
/// files (`model.safetensors` when 1 shard, or `model-00001-of-0000N.safetensors` +
/// `model.safetensors.index.json` when > 1 shard). Each shard is written atomically through a
/// `.part` file and replaced via `modeldive_core::map::atomic_replace`.
pub struct ShardedStWriter {
    dir: PathBuf,
    single_path: Option<PathBuf>,
    metadata: Vec<(String, String)>,
    shards: Vec<Vec<Decl>>,
    shard_idx: usize,
    in_shard: usize,
    active: Option<(PathBuf, PathBuf, StWriter)>,
    files: Vec<String>,
    weight_map: Vec<(String, String)>,
    total_tensor_bytes: u64,
    written_bytes: u64,
    finished: bool,
}

impl ShardedStWriter {
    /// Plans shards from `groups` (each group of `Decl`s stays together in one shard) and
    /// prepares streaming writes into `out_dir` (or `single_file` when only 1 shard is needed).
    pub fn create(out_dir: &Path, single_file: Option<&Path>, groups: Vec<Vec<Decl>>, metadata: Vec<(String, String)>, max_shard_bytes: u64) -> Result<ShardedStWriter> {
        let cap = max_shard_bytes.max(1);
        let mut names = std::collections::HashSet::new();
        let mut total_tensor_bytes = 0u64;
        for g in &groups {
            for d in g {
                if d.name.is_empty() || !names.insert(d.name.clone()) {
                    bail!("Tensor names must be unique and not empty ({:?})", d.name);
                }
                total_tensor_bytes = total_tensor_bytes.saturating_add(d.bytes);
            }
        }
        let mut shards: Vec<Vec<Decl>> = Vec::new();
        let mut cur: Vec<Decl> = Vec::new();
        let mut cur_bytes = 0u64;
        for g in groups {
            if g.is_empty() {
                continue;
            }
            let gb: u64 = g.iter().map(|d| d.bytes).sum();
            if !cur.is_empty() && cur_bytes.saturating_add(gb) > cap {
                shards.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
            cur.extend(g);
            cur_bytes = cur_bytes.saturating_add(gb);
        }
        if !cur.is_empty() || shards.is_empty() {
            shards.push(cur);
        }
        std::fs::create_dir_all(out_dir)?;
        Ok(ShardedStWriter {
            dir: out_dir.to_path_buf(),
            single_path: single_file.map(Path::to_path_buf),
            metadata,
            shards,
            shard_idx: 0,
            in_shard: 0,
            active: None,
            files: Vec::new(),
            weight_map: Vec::new(),
            total_tensor_bytes,
            written_bytes: 0,
            finished: false,
        })
    }

    fn shard_path(&self, idx: usize) -> PathBuf {
        if self.shards.len() == 1 {
            self.single_path.clone().unwrap_or_else(|| self.dir.join("model.safetensors"))
        } else {
            self.dir.join(format!("model-{:05}-of-{:05}.safetensors", idx + 1, self.shards.len()))
        }
    }

    fn ensure_open(&mut self) -> Result<&mut StWriter> {
        if self.active.is_none() {
            if self.shard_idx >= self.shards.len() {
                bail!("more tensors written than declared across all shards");
            }
            let final_path = self.shard_path(self.shard_idx);
            let part_path = final_path.with_extension(format!("safetensors.{}.part", std::process::id()));
            let w = StWriter::create(&part_path, self.shards[self.shard_idx].clone(), &self.metadata)?;
            self.active = Some((final_path, part_path, w));
            self.in_shard = 0;
        }
        Ok(&mut self.active.as_mut().unwrap().2)
    }

    fn close_shard(&mut self) -> Result<()> {
        let Some((final_path, part_path, w)) = self.active.take() else { return Ok(()) };
        let written = w.finish()?;
        if let Err(e) = modeldive_core::map::atomic_replace(&part_path, &final_path) {
            std::fs::remove_file(&part_path).ok();
            return Err(e.into());
        }
        let fname = final_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model.safetensors".into());
        for d in &self.shards[self.shard_idx] {
            self.weight_map.push((d.name.clone(), fname.clone()));
        }
        self.files.push(final_path.to_string_lossy().to_string());
        self.written_bytes += written;
        self.shard_idx += 1;
        self.in_shard = 0;
        Ok(())
    }

    pub fn part(&mut self, data: &[u8]) -> Result<()> {
        self.ensure_open()?.part(data)
    }

    pub fn end(&mut self) -> Result<()> {
        self.ensure_open()?.end()?;
        self.in_shard += 1;
        if self.in_shard == self.shards[self.shard_idx].len() {
            self.close_shard()?;
        }
        Ok(())
    }

    pub fn tensor(&mut self, data: &[u8]) -> Result<()> {
        self.part(data)?;
        self.end()
    }

    /// Finishes all shards, writes `model.safetensors.index.json` when multi-shard, and returns
    /// `(written_bytes, written_file_paths)`.
    pub fn finish(mut self) -> Result<(u64, Vec<String>)> {
        if self.shards.len() == 1 && self.shards[0].is_empty() && self.shard_idx == 0 {
            self.ensure_open()?;
            self.close_shard()?;
        }
        if self.active.is_some() || self.shard_idx != self.shards.len() {
            bail!("not all declared safetensors shards were written ({} of {})", self.shard_idx, self.shards.len());
        }
        if self.shards.len() > 1 {
            let index = modeldive_core::obj! {
                "metadata" => modeldive_core::obj! { "total_size" => self.total_tensor_bytes as i64 },
                "weight_map" => Json::Object(self.weight_map.iter().map(|(k, v)| (k.clone(), Json::Str(v.clone()))).collect()),
            };
            modeldive_core::map::atomic_write(&self.dir.join("model.safetensors.index.json"), index.to_pretty().as_bytes())?;
        }
        self.finished = true;
        Ok((self.written_bytes, std::mem::take(&mut self.files)))
    }
}

impl Drop for ShardedStWriter {
    fn drop(&mut self) {
        if let Some((_, part_path, w)) = self.active.take() {
            drop(w);
            std::fs::remove_file(part_path).ok();
        }
        if !self.finished {
            for f in &self.files {
                std::fs::remove_file(f).ok();
            }
        }
    }
}
