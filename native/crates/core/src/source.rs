//! An opened model: a catalogue of tensors whose values are read on demand.

use std::path::{Path, PathBuf};

use crate::{obj, Error, Json, Result};

/// Description of one stored tensor. Never holds the values themselves.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    /// The storage type as shown to the user: "bfloat16", "Q4_K", "MLX_Q4"...
    pub dtype: String,
    pub nbytes: u64,
    /// False when the values cannot be read; `note` then says why.
    pub readable: bool,
    pub note: Option<String>,
}

impl TensorInfo {
    pub fn new(name: impl Into<String>, shape: Vec<u64>, dtype: impl Into<String>, nbytes: u64) -> Self {
        TensorInfo { name: name.into(), shape, dtype: dtype.into(), nbytes, readable: true, note: None }
    }

    pub fn unreadable(mut self, note: impl Into<String>) -> Self {
        self.readable = false;
        self.note = Some(note.into());
        self
    }

    pub fn numel(&self) -> u64 {
        self.shape.iter().fold(1u64, |a, &d| a.saturating_mul(d))
    }

    /// The tensor seen as a matrix: (first dimension, everything else). 1-D is one row.
    pub fn matrix_shape(&self) -> (u64, u64) {
        match self.shape.len() {
            0 => (1, 1),
            1 => (1, self.shape[0]),
            _ => (self.shape[0], self.shape[1..].iter().fold(1u64, |a, &d| a.saturating_mul(d))),
        }
    }

    pub fn to_json(&self) -> Json {
        obj! {
            "name" => self.name.clone(),
            "shape" => self.shape.clone(),
            "dtype" => self.dtype.clone(),
            "nbytes" => self.nbytes,
            "numel" => self.numel(),
            "readable" => self.readable,
            "note" => self.note.clone(),
        }
    }
}

/// Values of a tensor, decoded to f32, flattened in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct Values {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Values {
    /// (rows, columns) of the tensor seen as a matrix.
    pub fn matrix(&self) -> (usize, usize) {
        match self.shape.len() {
            0 => (1, 1),
            1 => (1, self.shape[0]),
            _ => (self.shape[0], self.shape[1..].iter().product()),
        }
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let (_, cols) = self.matrix();
        &self.data[i * cols..(i + 1) * cols]
    }
}

/// Elements read per step when a tensor is streamed: 16 MB of f32.
pub const CHUNK: u64 = 1 << 22;
/// Tensors larger than this are never decoded whole into memory.
pub const MAX_WHOLE: u64 = 600_000_000;

pub trait Source: Send + Sync {
    /// "safetensors", "gguf", "onnx", "pytorch", "npz", "mlx", or several joined with "+".
    fn format(&self) -> String;
    fn path(&self) -> &Path;
    fn tensors(&self) -> &[TensorInfo];

    /// Metadata stored by the file format itself.
    fn metadata(&self) -> Json {
        Json::object()
    }

    /// The model configuration (a Hugging Face `config.json`), if known.
    fn config(&self) -> Json {
        Json::object()
    }

    /// Format-specific summary, such as an ONNX operator census.
    fn extras(&self) -> Json {
        Json::object()
    }

    /// The computation graph, for formats that store one.
    fn graph(&self) -> Option<Json> {
        None
    }

    /// A vocabulary stored inside the weights file itself (GGUF keeps one).
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        None
    }

    /// Elements `start..start + count` of a tensor, flattened in row-major order, as f32.
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>>;

    /// The tensor's stored bytes, memory-mapped from its file, when it is kept as plain values.
    /// Lets a model larger than memory run: only the pages used are read in.
    fn mapped(&self, _name: &str) -> Option<crate::map::Mapped> {
        None
    }

    /// For a tensor quantised in affine groups (MLX: `w = q · scale + bias`): its bits, the group
    /// size, and the first group's scale and bias.
    fn first_group(&self, _name: &str) -> Option<(u32, usize, f32, f32)> {
        None
    }

    /// A block-quantised tensor's raw blocks, memory-mapped, with its ggml type id.
    fn quantized(&self, _name: &str) -> Option<(u32, crate::map::Mapped)> {
        None
    }

    /// Every `tokenizer.*` entry of a file that carries its own tokenizer (GGUF), arrays in full.
    fn tokenizer_entries(&self) -> Option<Json> {
        None
    }

    /// The stored bytes of elements `start..start + count`, for tensors kept as plain values.
    /// Used where exact integers matter (packed quantised words), which f32 cannot hold.
    fn read_bytes(&self, name: &str, _start: u64, _count: u64) -> Result<Vec<u8>> {
        Err(Error::new(format!("{name}: raw bytes are not available for this format")))
    }

    fn folder(&self) -> PathBuf {
        let path = self.path();
        if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().map(Path::to_path_buf).unwrap_or_default()
        }
    }

    fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors()
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::new(format!("No tensor named {name:?} in {}", display_name(self.path()))))
    }

    /// The whole tensor. Refuses tensors too large to hold in memory.
    fn read(&self, name: &str) -> Result<Values> {
        // Every runner loads its weights through here: a cancelled job stops at the next tensor.
        crate::stop::check()?;
        let info = self.info(name)?;
        if !info.readable {
            return Err(Error::new(info.note.clone().unwrap_or_else(|| format!("Cannot read {name}"))));
        }
        let numel = info.numel();
        if numel > MAX_WHOLE {
            return Err(Error::new(format!("{name} is too large to load whole ({numel} values)")));
        }
        let shape = info.shape.iter().map(|&d| d as usize).collect();
        let data = self.read_range(name, 0, numel)?;
        Ok(Values { shape, data })
    }

    /// Rows `first..first + count` of the tensor seen as a matrix.
    fn read_rows(&self, name: &str, first: u64, count: u64) -> Result<Vec<f32>> {
        let (_, cols) = self.info(name)?.matrix_shape();
        self.read_range(name, first * cols, count * cols)
    }

    /// Call `visit` with consecutive pieces of the flattened tensor, at most `CHUNK` values each.
    fn for_each_chunk(&self, name: &str, visit: &mut dyn FnMut(&[f32])) -> Result<()> {
        let info = self.info(name)?;
        let numel = info.numel();
        if numel == 0 {
            return Ok(());
        }
        // A large tensor kept on a server (and not streamed): statistics from evenly spaced
        // chunks (about 16 MB), so a view never pulls the whole tensor over the network.
        if info.nbytes > crate::remote::SAMPLE_ABOVE && crate::remote::sampling(self.path()) {
            crate::remote::mark_sampled();
            let pieces = 16u64.min(numel);
            let count = (CHUNK / 4).min(numel / pieces).max(1);
            let span = numel.saturating_sub(count);
            for i in 0..pieces {
                let start = if pieces > 1 { span / (pieces - 1) * i } else { 0 };
                visit(&self.read_range(name, start, count)?);
            }
            return Ok(());
        }
        let mut start = 0;
        while start < numel {
            let count = CHUNK.min(numel - start);
            visit(&self.read_range(name, start, count)?);
            start += count;
        }
        Ok(())
    }
}

/// The last component of a path, for messages.
pub fn display_name(path: &Path) -> String {
    // A Hugging Face stub folder is named by its commit; the repository says more. Looked up
    // once per path (the welcome screen asks every frame).
    static NAMES: std::sync::Mutex<Option<std::collections::HashMap<std::path::PathBuf, Option<String>>>> = std::sync::Mutex::new(None);
    if path.starts_with(crate::remote::root()) || path.components().any(|c| c.as_os_str() == "hub") {
        let mut g = NAMES.lock().ok();
        let map = g.as_mut().map(|g| g.get_or_insert_with(Default::default));
        let repo = match map {
            Some(m) => m.entry(path.to_path_buf()).or_insert_with(|| crate::remote::manifest_of(path).and_then(|m| m.get("repo").and_then(crate::Json::as_str).map(str::to_string)).filter(|r| !r.is_empty())).clone(),
            None => None,
        };
        if let Some(r) = repo {
            return r;
        }
    }
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// Check a requested range against a tensor's size.
pub fn check_range(info: &TensorInfo, start: u64, count: u64) -> Result<()> {
    if start.checked_add(count).is_none_or(|end| end > info.numel()) {
        return Err(Error::new(format!("Range {start}..{} is outside {} ({} values)", start.saturating_add(count), info.name, info.numel())));
    }
    if !info.readable {
        return Err(Error::new(info.note.clone().unwrap_or_else(|| format!("Cannot read {}", info.name))));
    }
    Ok(())
}
