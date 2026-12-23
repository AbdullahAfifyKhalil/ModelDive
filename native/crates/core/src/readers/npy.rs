//! A single NumPy array file (`.npy`): one tensor named after the file.

use std::path::Path;

use super::memory::{decode_exact, read_file, MemorySource};
use super::npz::{from_fortran, npy_numel, parse_npy_header};
use crate::{bail, Result};

pub fn is_npy(head: &[u8]) -> bool {
    head.starts_with(b"\x93NUMPY")
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let header = parse_npy_header(&bytes)?;
    let numel = npy_numel(&header.shape, header.storage.map_or(1, |s| s.size() as u64))?;
    let Some(data) = bytes.get(header.len..) else { bail!("Truncated .npy file") };
    let mut source = MemorySource::new(path, "npy");
    let name = path.file_stem().map_or_else(|| "array".into(), |s| s.to_string_lossy().into_owned());
    match header.storage {
        Some(s) => {
            let used = numel.saturating_mul(s.size() as u64) as usize;
            let mut values = decode_exact(s, data.get(..used).unwrap_or(&[]), numel);
            if header.fortran && !values.is_empty() {
                values = from_fortran(&values, &header.shape);
            }
            source.push(name, header.shape, s.name(), used as u64, values);
        }
        None => source.push_unreadable(name, header.shape, &header.descr, data.len() as u64, "This NumPy dtype is not read (objects, strings, big-endian or structured arrays)"),
    }
    source.metadata = crate::obj! { "descr" => header.descr, "fortran_order" => header.fortran };
    Ok(source)
}
