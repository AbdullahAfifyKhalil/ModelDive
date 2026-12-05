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
