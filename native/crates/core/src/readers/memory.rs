//! A source whose tensors are decoded up front and held in memory.
//!
//! The readers for small, structured formats (TensorFlow Lite, Keras/HDF5, MATLAB, tree models)
//! decode everything when the file opens, then hand this source over. Each tensor keeps its
//! values as f32 plus the name of the type it was stored as.

use std::path::{Path, PathBuf};

use crate::source::check_range;
use crate::{Error, Json, Result, Source, TensorInfo};

/// Files larger than this are refused by the in-memory readers.
pub const MAX_MEMORY_FILE: u64 = 2 << 30;

pub struct MemorySource {
    pub path: PathBuf,
    pub format: String,
    pub tensors: Vec<TensorInfo>,
    pub values: Vec<Vec<f32>>,
    pub metadata: Json,
    pub config: Json,
    pub extras: Json,
    pub graph: Option<Json>,
}

impl MemorySource {
    pub fn new(path: &Path, format: &str) -> MemorySource {
        MemorySource {
            path: path.to_path_buf(),
            format: format.into(),
            tensors: Vec::new(),
            values: Vec::new(),
            metadata: Json::object(),
            config: Json::object(),
            extras: Json::object(),
            graph: None,
        }
    }

    /// Add a tensor. `values` must hold one f32 per element (fewer marks it unreadable).
    pub fn push(&mut self, name: impl Into<String>, shape: Vec<u64>, dtype: &str, nbytes: u64, values: Vec<f32>) {
        let name = name.into();
        let exact = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
        let mut info = TensorInfo::new(name, shape, dtype, nbytes);
        if exact != Some(values.len() as u64) {
            info = info.unreadable(format!("The values of this {dtype} tensor are not stored in a form ModelDive reads"));
        }
        self.tensors.push(info);
        self.values.push(values);
    }

    pub fn push_unreadable(&mut self, name: impl Into<String>, shape: Vec<u64>, dtype: &str, nbytes: u64, note: &str) {
        self.tensors.push(TensorInfo::new(name, shape, dtype, nbytes).unreadable(note));
        self.values.push(Vec::new());
    }

    /// A tensor's values by name.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        let i = self.tensors.iter().position(|t| t.name == name)?;
        Some(&self.values[i])
    }
}

/// Read a whole (small) file, refusing anything over the in-memory limit.
pub fn read_file(path: &Path) -> Result<Vec<u8>> {
    let len = std::fs::metadata(path)?.len();
    if len > MAX_MEMORY_FILE {
        return Err(Error::new(format!("{} is too large for this reader ({len} bytes)", crate::source::display_name(path))));
    }
    Ok(std::fs::read(path)?)
}

impl Source for MemorySource {
    fn format(&self) -> String {
        self.format.clone()
    }
    fn path(&self) -> &Path {
        &self.path
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        self.metadata.clone()
    }
    fn config(&self) -> Json {
        self.config.clone()
    }
    fn extras(&self) -> Json {
        self.extras.clone()
    }
    fn graph(&self) -> Option<Json> {
        self.graph.clone()
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let i = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        let info = &self.tensors[i];
        if !info.readable {
            return Err(Error::new(info.note.clone().unwrap_or_else(|| format!("Cannot read {name}"))));
        }
        check_range(info, start, count)?;
        let v = &self.values[i];
        v.get(start as usize..(start + count) as usize).map(<[f32]>::to_vec).ok_or_else(|| Error::new(format!("{name}: range out of bounds")))
    }
}

/// Decode little-endian values of a storage type, or nothing when the byte count is wrong.
pub fn decode_exact(storage: crate::Storage, bytes: &[u8], numel: u64) -> Vec<f32> {
    if (bytes.len() as u64) != numel.saturating_mul(storage.size() as u64) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(numel as usize);
    if storage.decode(bytes, &mut out).is_err() {
        return Vec::new();
    }
    out
}
