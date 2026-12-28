//! CTranslate2 `model.bin` (faster-whisper, converted OPUS-MT and NLLB models).
//!
//! The file is a flat list of variables: a format version, the model spec's name and revision,
//! then for each variable its name, rank, dimensions, element type, byte count and raw bytes, and
//! finally a list of aliases (one variable shared under a second name, such as a decoder's output
//! projection that is its embedding). Values are little-endian and packed with no padding, so
//! 16-bit tensors may sit at odd offsets.
//!
//! Quantised models keep `int8` weights with a float `weight_scale` per output row beside them;
//! both are shown as stored. The configuration lives beside the file in `config.json`
//! (CTranslate2's own settings, such as a Whisper model's language token ids).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::common::{read_json, read_plain};
use crate::blob::Blob;
use crate::source::check_range;
use crate::{bail, Error, Json, Result, Source, Storage, TensorInfo};

/// Element types, numbered as CTranslate2's `DataType`.
fn storage(type_id: u8) -> Option<Storage> {
    Some(match type_id {
        0 => Storage::F32,
        1 => Storage::I8,
        2 => Storage::I16,
        3 => Storage::I32,
        4 => Storage::F16,
        5 => Storage::BF16,
        6 => Storage::F8E4M3,
        7 => Storage::F8E5M2,
        _ => return None,
    })
}

/// Files before format version 4 stored an item size instead of a type.
fn storage_of_size(size: u8) -> Option<Storage> {
    Some(match size {
        4 => Storage::F32,
        2 => Storage::I16,
        1 => Storage::I8,
        _ => return None,
    })
}

pub struct CTranslate2Source {
    path: PathBuf,
    blob: Blob,
    tensors: Vec<TensorInfo>,
    /// For each tensor in `tensors`: its storage and byte offset in the file.
    storage: Vec<(Storage, u64)>,
    index: HashMap<String, usize>,
    metadata: Json,
    config: Json,
    mapping: std::sync::OnceLock<Option<std::sync::Arc<crate::map::Mapping>>>,
}

/// Reads the header a few bytes at a time; tensor data is skipped over, never read.
struct Header<'a> {
    blob: &'a Blob,
    pos: u64,
}

impl Header<'_> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let bytes = self.blob.read(self.pos, n).map_err(|_| Error::new(format!("{} ends in the middle of its header", self.blob.name())))?;
        self.pos += n as u64;
        Ok(bytes)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    /// A u16 byte count (including a final NUL), then the bytes.
    fn string(&mut self) -> Result<String> {
        let n = u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as usize;
        let bytes = self.bytes(n)?;
        Ok(String::from_utf8_lossy(bytes.strip_suffix(&[0]).unwrap_or(&bytes)).into_owned())
    }
}

impl CTranslate2Source {
    /// Whether a file looks like a CTranslate2 model: a small format version followed by a model
    /// spec name ending in "Spec".
    pub fn is_ctranslate2(path: &Path) -> bool {
        let Ok(blob) = Blob::open(path) else { return false };
        let mut h = Header { blob: &blob, pos: 0 };
        match h.u32() {
            Ok(v) if (2..=10).contains(&v) => h.string().is_ok_and(|name| name.ends_with("Spec")),
            _ => false,
        }
    }

    pub fn open(path: &Path) -> Result<CTranslate2Source> {
        let blob = Blob::open(path)?;
        let name = blob.name();
        let len = blob.len();
        let mut h = Header { blob: &blob, pos: 0 };
        let version = h.u32()?;
        if !(1..=10).contains(&version) {
            bail!("{name} is not a CTranslate2 model (format version {version})");
        }
        let (spec, revision) = if version >= 2 { (h.string()?, h.u32()?) } else { (String::new(), 0) };
        let count = h.u32()? as usize;
        if count > 1_000_000 {
            bail!("{name} has an implausible number of variables ({count})");
        }
        let mut tensors = Vec::with_capacity(count);
        let mut storages = Vec::with_capacity(count);
        let mut index = HashMap::new();
        let mut settings = Json::object();
        for _ in 0..count {
            let variable = h.string()?;
            let rank = h.u8()? as usize;
            let shape: Vec<u64> = (0..rank).map(|_| h.u32().map(|d| d as u64)).collect::<Result<_>>()?;
            let (storage, nbytes) = if version >= 4 {
                let type_id = h.u8()?;
                let nbytes = h.u32()? as u64;
                (storage(type_id).ok_or_else(|| Error::new(format!("{name}: {variable} has unknown element type {type_id}")))?, nbytes)
            } else {
                let size = h.u8()?;
                let items = h.u32()? as u64;
                (storage_of_size(size).ok_or_else(|| Error::new(format!("{name}: {variable} has unknown item size {size}")))?, items * size as u64)
            };
            let numel = crate::readers::common::product(&shape);
            if numel.saturating_mul(storage.size() as u64) != nbytes || h.pos + nbytes > len {
                bail!("{name}: variable {variable} has {nbytes} bytes for shape {shape:?}");
            }
            // Rank-0 variables are settings (an activation number, a flag): also shown as metadata.
            if rank == 0 {
                let mut v = Vec::new();
                storage.decode(&blob.read(h.pos, nbytes as usize)?, &mut v)?;
                settings.insert(variable.clone(), v.first().map_or(Json::Null, |&x| Json::from(x as f64)));
            }
            index.insert(variable.clone(), tensors.len());
            tensors.push(TensorInfo::new(variable, shape, storage.name(), nbytes));
            storages.push((storage, h.pos));
            h.pos += nbytes;
        }
        // Aliases: a second name for an existing variable.
        let mut aliases = Json::object();
        if h.pos + 4 <= len {
            let n = h.u32()? as usize;
            for _ in 0..n.min(100_000) {
                let alias = h.string()?;
                let target = h.string()?;
                if let Some(&i) = index.get(&target) {
                    let mut info = tensors[i].clone();
                    info.name = alias.clone();
                    index.insert(alias.clone(), tensors.len());
                    tensors.push(info);
                    storages.push(storages[i]);
                }
                aliases.insert(alias, target);
            }
        }
        let config = path.parent().map_or_else(Json::object, |dir| read_json(&dir.join("config.json")));
        let metadata = crate::obj! {
            "format_version" => version as i64,
            "spec" => spec,
            "spec_revision" => revision as i64,
            "settings" => settings,
            "aliases" => aliases,
        };
        Ok(CTranslate2Source { path: path.to_path_buf(), blob, tensors, storage: storages, index, metadata, config, mapping: std::sync::OnceLock::new() })
    }

    fn entry(&self, name: &str) -> Result<usize> {
        self.index.get(name).copied().ok_or_else(|| Error::new(format!("No tensor named {name:?}")))
    }
}

impl Source for CTranslate2Source {
    fn format(&self) -> String {
        "ctranslate2".into()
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
    /// CTranslate2's own `config.json` (not a Hugging Face configuration).
    fn config(&self) -> Json {
        self.config.clone()
    }

    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        let index = *self.index.get(name)?;
        let (_, offset) = self.storage[index];
        let mapping = self.mapping.get_or_init(|| crate::map::Mapping::open(&self.path).ok()).clone()?;
        let len = self.tensors[index].nbytes as usize;
        let start = offset as usize;
        (start + len <= mapping.bytes().len()).then(|| crate::map::Mapped { mapping, offset: start, len })
    }

    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let index = self.entry(name)?;
        check_range(&self.tensors[index], start, count)?;
        let (storage, offset) = self.storage[index];
        let size = storage.size() as u64;
        self.blob.read(offset + start * size, (count * size) as usize)
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let index = self.entry(name)?;
        check_range(&self.tensors[index], start, count)?;
        let (storage, offset) = self.storage[index];
        read_plain(&self.blob, offset, storage, start, count)
    }
}
