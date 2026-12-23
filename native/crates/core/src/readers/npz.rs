//! NumPy `.npy` arrays and `.npz` archives (a zip with one `.npy` per array).

use std::path::{Path, PathBuf};

use super::common::sibling_config;
use super::zip::{Entry, Zip};
use crate::blob::Blob;
use crate::source::check_range;
use crate::{bail, Error, Json, Result, Source, Storage, TensorInfo};

/// The header of a `.npy` array: storage, shape, column-major or not, and its length in bytes.
pub struct NpyHeader {
    pub storage: Option<Storage>,
    pub descr: String,
    pub shape: Vec<u64>,
    pub fortran: bool,
    pub len: usize,
}

/// The number of elements of a shape whose bytes, at `width` each, can be counted at all.
pub(crate) fn npy_numel(shape: &[u64], width: u64) -> Result<u64> {
    let numel = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
    numel.filter(|n| n.checked_mul(width.max(1)).is_some()).ok_or_else(|| Error::new(format!("A .npy header has an impossible shape {shape:?}")))
}

pub fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("Not a .npy array");
    }
    let (start, len) = match bytes[6] {
        1 => (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("Truncated .npy header");
            }
            (12, u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize)
        }
        v => bail!("Unsupported .npy version {v}"),
    };
    let text = bytes.get(start..start + len).ok_or_else(|| Error::new("Truncated .npy header"))?;
    let text = String::from_utf8_lossy(text);
    let field = |key: &str| -> Option<String> {
        let at = text.find(&format!("'{key}'"))? + key.len() + 2;
        let rest = text[at..].trim_start().strip_prefix(':')?.trim_start();
        Some(rest.to_string())
    };
    let descr = field("descr")
        .and_then(|r| r.strip_prefix('\'').and_then(|r| r.split('\'').next()).map(str::to_string))
        .ok_or_else(|| Error::new("A .npy header has no descr"))?;
    let fortran = field("fortran_order").is_some_and(|r| r.starts_with("True"));
    let shape_text = field("shape").ok_or_else(|| Error::new("A .npy header has no shape"))?;
    let inner = shape_text.strip_prefix('(').and_then(|r| r.split(')').next()).unwrap_or("");
    let shape = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('L').parse::<u64>().map_err(|_| Error::new("Bad shape in a .npy header")))
        .collect::<Result<Vec<_>>>()?;
    let little = !descr.starts_with('>');
    let code = descr.trim_start_matches(['<', '>', '|', '=']);
    let storage = if !little && code != "u1" && code != "i1" && code != "b1" {
        None
    } else {
        match code {
            "f8" => Some(Storage::F64),
            "f4" => Some(Storage::F32),
            "f2" => Some(Storage::F16),
            "i8" => Some(Storage::I64),
            "i4" => Some(Storage::I32),
            "i2" => Some(Storage::I16),
            "i1" => Some(Storage::I8),
            "u8" => Some(Storage::U64),
            "u4" => Some(Storage::U32),
            "u2" => Some(Storage::U16),
            "u1" => Some(Storage::U8),
            "b1" => Some(Storage::Bool),
            _ => None,
        }
    };
    Ok(NpyHeader { storage, descr, shape, fortran, len: start + len })
}

struct Array {
    entry: Entry,
    storage: Storage,
    data_offset: Option<u64>,
    header_len: usize,
    fortran: bool,
}

pub struct NpzSource {
    path: PathBuf,
    blob: Blob,
    tensors: Vec<TensorInfo>,
    arrays: Vec<Option<Array>>,
    config: Json,
}

impl NpzSource {
    pub fn open(path: &Path) -> Result<NpzSource> {
        let blob = Blob::open(path)?;
        let zip = Zip::open(&blob)?;
        let mut tensors = Vec::new();
        let mut arrays = Vec::new();
        for entry in &zip.entries {
            let Some(name) = entry.name.strip_suffix(".npy") else { continue };
            let head = if entry.method == 0 {
                let at = entry.data_offset(&blob)?;
                blob.read(at, entry.size.min(4096) as usize)?
            } else {
                let all = entry.read_all(&blob)?;
                all[..all.len().min(4096)].to_vec()
            };
            let header = parse_npy_header(&head).map_err(|e| Error::new(format!("{name} in {}: {e}", blob.name())))?;
            match header.storage {
                Some(storage) => {
                    let numel = npy_numel(&header.shape, storage.size() as u64)?;
                    tensors.push(TensorInfo::new(name, header.shape.clone(), storage.name(), numel * storage.size() as u64));
                    let data_offset = if entry.method == 0 { Some(entry.data_offset(&blob)? + header.len as u64) } else { None };
                    arrays.push(Some(Array { entry: entry.clone(), storage, data_offset, header_len: header.len, fortran: header.fortran }));
                }
                None => {
                    // Text and object arrays: named as NumPy names them, but not read as numbers.
                    let code = header.descr.trim_start_matches(['<', '>', '|', '=']);
                    let width: u64 = code.get(1..).and_then(|w| w.parse().ok()).unwrap_or(0);
                    let numel = npy_numel(&header.shape, 1)?;
                    let (shown, nbytes) = match code.chars().next() {
                        Some('U') => (format!("str{}", width.saturating_mul(32)), numel.saturating_mul(width).saturating_mul(4)),
                        Some('S') => (format!("bytes{}", width.saturating_mul(8)), numel.saturating_mul(width)),
                        Some('O') => ("object".to_string(), 0),
                        _ => (header.descr.clone(), 0),
                    };
                    let note = if header.descr.contains('O') {
                        "Holds Python objects, which are not loaded.".to_string()
                    } else {
                        format!("Unsupported NumPy dtype {}", header.descr)
                    };
                    let note = if code.starts_with(['U', 'S']) { "Holds text, which is not read as numbers.".to_string() } else { note };
                    tensors.push(TensorInfo::new(name, header.shape, shown, nbytes).unreadable(note));
                    arrays.push(None);
                }
            }
        }
        Ok(NpzSource { config: sibling_config(path), path: path.to_path_buf(), blob, tensors, arrays })
    }
}

/// Transpose a column-major array to row-major.
pub fn from_fortran(values: &[f32], shape: &[u64]) -> Vec<f32> {
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let n = values.len();
    // An empty array, or values that are not the whole array, have nothing to reorder.
    if n == 0 || dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) != Some(n) {
        return values.to_vec();
    }
    let mut out = vec![0f32; n];
    let mut index = vec![0usize; dims.len()];
    for (flat_c, slot) in out.iter_mut().enumerate() {
        // Row-major position -> column-major offset.
        let mut rest = flat_c;
        for d in (0..dims.len()).rev() {
            index[d] = rest % dims[d];
            rest /= dims[d];
        }
        let mut offset = 0;
        let mut stride = 1;
        for d in 0..dims.len() {
            offset += index[d] * stride;
            stride *= dims[d];
        }
        *slot = values[offset];
    }
    out
}

impl Source for NpzSource {
    fn format(&self) -> String {
        "npz".into()
    }
    fn path(&self) -> &Path {
        &self.path
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn config(&self) -> Json {
        self.config.clone()
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let index = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        check_range(&self.tensors[index], start, count)?;
        let array = self.arrays[index].as_ref().expect("readable");
        let size = array.storage.size() as u64;
        match (array.data_offset, array.fortran) {
            (Some(offset), false) => self.blob.read(offset + start * size, (count * size) as usize),
            _ => {
                let raw = array.entry.read_all(&self.blob)?;
                let from = array.header_len + (start * size) as usize;
                Ok(raw.get(from..from + (count * size) as usize).ok_or_else(|| Error::new(format!("{name} is truncated")))?.to_vec())
            }
        }
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let index = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        let info = &self.tensors[index];
        check_range(info, start, count)?;
        let array = self.arrays[index].as_ref().expect("readable");
        let size = array.storage.size() as u64;
        if let (Some(offset), false) = (array.data_offset, array.fortran) {
            return super::common::read_plain(&self.blob, offset, array.storage, start, count);
        }
        let all = if array.entry.method == 0 {
            let offset = array.entry.data_offset(&self.blob)? + array.header_len as u64;
            self.blob.read(offset, (info.numel() * size) as usize)?
        } else {
            let raw = array.entry.read_all(&self.blob)?;
            raw.get(array.header_len..array.header_len + (info.numel() * size) as usize)
                .ok_or_else(|| Error::new(format!("{name} is truncated")))?
                .to_vec()
        };
        let mut values = Vec::new();
        array.storage.decode(&all, &mut values)?;
        if array.fortran {
            values = from_fortran(&values, &info.shape);
        }
        values.get(start as usize..(start + count) as usize).map(<[f32]>::to_vec).ok_or_else(|| Error::new(format!("{name} is truncated")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy(shape: &str, fortran: &str, data: &[u8]) -> Vec<u8> {
        let h = format!("{{'descr': '<f4', 'fortran_order': {fortran}, 'shape': {shape}, }}\n");
        [b"\x93NUMPY\x01\x00", &(h.len() as u16).to_le_bytes()[..], h.as_bytes(), data].concat()
    }

    fn open_npy(name: &str, bytes: &[u8]) -> Result<super::super::memory::MemorySource> {
        let p = std::env::temp_dir().join(format!("modeldive-npy-{}-{name}.npy", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        let r = super::super::npy::open(&p);
        std::fs::remove_file(&p).ok();
        r
    }

    #[test]
    fn shapes_that_wrap_are_errors() {
        for (i, shape) in ["(4294967296, 4294967296)", "(4611686018427387904,)", "(4294967296, 4294967296, 0)", "(18446744073709551615, 2)"].iter().enumerate() {
            for fortran in ["True", "False"] {
                assert!(open_npy(&format!("wrap{i}{fortran}"), &npy(shape, fortran, &[0; 16])).is_err(), "{shape}");
            }
        }
    }

    #[test]
    fn empty_and_column_major_arrays_are_read() {
        assert!(open_npy("zero", &npy("(0, 3)", "True", &[])).unwrap().values[0].is_empty());
        let data: Vec<u8> = [1f32, 4.0, 2.0, 5.0, 3.0, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(open_npy("cols", &npy("(2, 3)", "True", &data)).unwrap().values[0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(from_fortran(&[1.0, 2.0], &[0, 3]), [1.0, 2.0]);
    }
}
