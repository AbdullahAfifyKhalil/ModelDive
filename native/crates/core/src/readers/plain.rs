//! A source over one file whose tensors sit at known offsets: plain values (any `Storage`) or
//! ggml blocks. Shared by the readers that only need to find tensors (Flax msgpack, MATLAB,
//! ExecuTorch, legacy GGML, llama2.c, ONNX Runtime .ort).

use std::path::{Path, PathBuf};

use crate::blob::Blob;
use crate::source::check_range;
use crate::{Error, Json, Result, Source, Storage, TensorInfo};

/// How one tensor's bytes are encoded.
#[derive(Clone, Copy, Debug)]
pub enum Enc {
    Plain(Storage),
    /// Big-endian plain values (MATLAB, big-endian GGUF/HDF5).
    PlainBe(Storage),
    /// ggml blocks of this type id (decoded by `quant`, or `ggml_legacy` for the old types).
    Ggml(u32),
    /// Legacy ggml Q4_2 / Q4_3 blocks (removed from llama.cpp in May 2023).
    GgmlLegacy(u32),
}

pub struct Entry {
    pub offset: u64,
    pub enc: Enc,
}

pub struct PlainSource {
    pub path: PathBuf,
    pub blob: Blob,
    pub format: String,
    pub tensors: Vec<TensorInfo>,
    pub entries: Vec<Option<Entry>>,
    pub metadata: Json,
    pub config: Json,
    pub extras: Json,
    pub graph: Option<Json>,
    pub tokens: Option<Vec<String>>,
}

impl PlainSource {
    pub fn new(path: &Path, format: &str) -> Result<PlainSource> {
        Ok(PlainSource {
            path: path.to_path_buf(),
            blob: Blob::open(path)?,
            format: format.into(),
            tensors: Vec::new(),
            entries: Vec::new(),
            metadata: Json::object(),
            config: super::common::sibling_config(path),
            extras: Json::object(),
            graph: None,
            tokens: None,
        })
    }

    /// Add a tensor of plain values; marked unreadable if it runs past the end of the file.
    pub fn add(&mut self, name: String, shape: Vec<u64>, enc: Enc, offset: u64) {
        let numel = crate::readers::common::product(&shape);
        let (nbytes, dtype) = match enc {
            Enc::Plain(s) | Enc::PlainBe(s) => (numel.saturating_mul(s.size() as u64), s.name().to_string()),
            Enc::Ggml(t) | Enc::GgmlLegacy(t) => {
                let (per, bytes) = layout(enc).unwrap_or((1, 0));
                (numel.div_ceil(per as u64).saturating_mul(bytes as u64), super::ggml_legacy::type_name(t).to_string())
            }
        };
        let info = TensorInfo::new(name, shape, dtype, nbytes);
        let fits = offset.checked_add(nbytes).is_some_and(|e| e <= self.blob.len());
        let decodable = match enc {
            Enc::Ggml(t) => t <= 1 || super::quant::can_decode(t) && numel.is_multiple_of(layout(enc).map_or(1, |l| l.0 as u64)),
            Enc::GgmlLegacy(_) => numel.is_multiple_of(layout(enc).map_or(32, |l| l.0 as u64)),
            _ => true,
        };
        if !fits {
            self.tensors.push(info.unreadable("This tensor ends past the end of the file (truncated?)"));
            self.entries.push(None);
        } else if !decodable {
            self.tensors.push(info.unreadable("This quantisation type is listed but not decoded"));
            self.entries.push(None);
        } else {
            self.tensors.push(info);
            self.entries.push(Some(Entry { offset, enc }));
        }
    }

    /// A tensor that is listed but cannot be read, with the reason.
    pub fn add_note(&mut self, name: String, shape: Vec<u64>, dtype: &str, nbytes: u64, note: &str) {
        self.tensors.push(TensorInfo::new(name, shape, dtype, nbytes).unreadable(note));
        self.entries.push(None);
    }
}

fn layout(enc: Enc) -> Option<(usize, usize)> {
    match enc {
        Enc::Ggml(0) => Some((1, 4)),
        Enc::Ggml(1) => Some((1, 2)),
        Enc::Ggml(t) => super::quant::block_layout(t),
        Enc::GgmlLegacy(t) => super::ggml_legacy::legacy_layout(t),
        _ => None,
    }
}

impl Source for PlainSource {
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
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.tokens.clone()
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let i = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        let info = &self.tensors[i];
        check_range(info, start, count)?;
        let Some(e) = &self.entries[i] else {
            return Err(Error::new(info.note.clone().unwrap_or_else(|| format!("Cannot read {name}"))));
        };
        match e.enc {
            Enc::Plain(s) => super::common::read_plain(&self.blob, e.offset, s, start, count),
            Enc::PlainBe(s) => {
                let size = s.size();
                let mut bytes = self.blob.read(e.offset + start * size as u64, count as usize * size)?;
                for c in bytes.chunks_exact_mut(size) {
                    c.reverse();
                }
                let mut out = Vec::with_capacity(count as usize);
                s.decode(&bytes, &mut out)?;
                Ok(out)
            }
            Enc::Ggml(0) => super::common::read_plain(&self.blob, e.offset, Storage::F32, start, count),
            Enc::Ggml(1) => super::common::read_plain(&self.blob, e.offset, Storage::F16, start, count),
            enc @ (Enc::Ggml(_) | Enc::GgmlLegacy(_)) => {
                let (per, bytes) = layout(enc).ok_or_else(|| Error::new("unknown block layout"))?;
                let (per, bytes) = (per as u64, bytes as u64);
                let first = start / per;
                let last = (start + count).div_ceil(per);
                let raw = self.blob.read(e.offset + first * bytes, ((last - first) * bytes) as usize)?;
                let mut out = Vec::with_capacity(((last - first) * per) as usize);
                match enc {
                    Enc::Ggml(t) => super::quant::decode(t, &raw, &mut out),
                    Enc::GgmlLegacy(t) => super::ggml_legacy::decode_legacy(t, &raw, &mut out),
                    _ => {}
                }
                let skip = (start - first * per) as usize;
                Ok(out.get(skip..skip + count as usize).map(<[f32]>::to_vec).unwrap_or_default())
            }
        }
    }
}
