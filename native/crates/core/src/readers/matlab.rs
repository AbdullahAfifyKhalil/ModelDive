//! MATLAB `.mat` files.
//!
//! * Level 5 (v5, v6, v7): a 128-byte header, then tagged data elements. `miMATRIX` elements hold
//!   numeric arrays (any storage type), logical and char arrays, structs and cells (walked, their
//!   numeric leaves become tensors named `s.field`, `c{2}`), sparse matrices (listed). v7 wraps
//!   elements in `miCOMPRESSED` zlib streams. MATLAB stores arrays column-major; values are
//!   reordered to row-major with the same shape, as `scipy.io.loadmat` shows them.
//! * v7.3: an HDF5 file behind a 512-byte header, opened with the HDF5 reader (dimensions there
//!   are reversed, as MATLAB writes them).

use std::path::Path;

use super::memory::{MemorySource, MAX_MEMORY_FILE};
use crate::blob::Blob;
use crate::{bail, obj, Error, Json, Result};

pub fn sniff(head: &[u8]) -> bool {
    head.len() >= 128 && head.starts_with(b"MATLAB 5.0 MAT-file") && (&head[126..128] == b"IM" || &head[126..128] == b"MI")
}

pub fn sniff_v73(head: &[u8]) -> bool {
    head.starts_with(b"MATLAB 7.3 MAT-file")
}

struct Reader {
    big: bool,
    src: MemorySource,
    strings: Json,
    budget: usize,
}

const CLASS: [&str; 16] = ["?", "cell", "struct", "object", "char", "sparse", "double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"];

impl Reader {
    fn u32(&self, b: &[u8]) -> u32 {
        let a = [b[0], b[1], b[2], b[3]];
        if self.big { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) }
    }

    /// One data element at the start of `b`: (type, payload, total length with padding).
    fn element<'a>(&self, b: &'a [u8]) -> Result<(u32, &'a [u8], usize)> {
        if b.len() < 8 {
            bail!("MAT-file element ends early");
        }
        let first = self.u32(&b[..4]);
        let (small_len, small_ty) = (first >> 16, first & 0xffff);
        if small_len != 0 {
            // Small element: type and length packed into 4 bytes, data in the next 4.
            if small_len > 4 {
                bail!("Corrupt MAT-file small element");
            }
            return Ok((small_ty, &b[4..4 + small_len as usize], 8));
        }
        let ty = first;
        let n = self.u32(&b[4..8]) as usize;
        let payload = b.get(8..8usize.checked_add(n).ok_or_else(|| Error::new("bad length"))?).ok_or_else(|| Error::new("MAT-file element runs past the end"))?;
        let total = if ty == 15 { 8 + n } else { 8 + n.div_ceil(8) * 8 };
        Ok((ty, payload, total.min(b.len())))
    }

    fn numbers(&self, ty: u32, b: &[u8]) -> Result<Vec<f64>> {
        let size = match ty {
            1 | 2 => 1,
            3 | 4 => 2,
            5..=7 => 4,
            9 | 12 | 13 => 8,
            _ => bail!("MAT-file numeric data of type {ty} is not supported"),
        };
        let mut out = Vec::with_capacity(b.len() / size);
        for c in b.chunks_exact(size) {
            let mut a = [0u8; 8];
            if self.big {
                for (i, &x) in c.iter().rev().enumerate() {
                    a[i] = x;
                }
            } else {
                a[..size].copy_from_slice(c);
            }
            out.push(match ty {
                1 => a[0] as i8 as f64,
                2 => a[0] as f64,
                3 => i16::from_le_bytes([a[0], a[1]]) as f64,
                4 => u16::from_le_bytes([a[0], a[1]]) as f64,
                5 => i32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
                6 => u32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
                7 => f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
                9 => f64::from_le_bytes(a),
                12 => i64::from_le_bytes(a) as f64,
                _ => u64::from_le_bytes(a) as f64,
            });
        }
        Ok(out)
    }

    fn top(&mut self, data: &[u8], depth: usize) -> Result<()> {
        let mut at = 0;
        while at + 8 <= data.len() {
            let (ty, payload, total) = self.element(&data[at..])?;
            match ty {
                15 => {
                    if depth > 2 {
                        bail!("Nested MAT-file compression");
                    }
                    if payload.len() < 2 {
                        bail!("Corrupt MAT-file compressed element");
                    }
                    let out = super::inflate::inflate_max(&payload[2..], payload.len() * 4, self.budget)?;
                    self.budget = self.budget.saturating_sub(out.len());
                    self.top(&out, depth + 1)?;
                }
                14 => self.matrix(payload, None, 0)?,
                _ => {}
            }
            at += total.max(8);
        }
        Ok(())
    }

    fn matrix(&mut self, b: &[u8], outer: Option<&str>, depth: usize) -> Result<()> {
        if depth > 32 || self.src.tensors.len() > 1_000_000 {
            bail!("MAT-file structure is too deep");
        }
        if b.is_empty() {
            return Ok(());
        }
        let mut at = 0;
        let mut next = |r: &Reader| -> Result<(u32, Vec<u8>)> {
            let (ty, p, total) = r.element(b.get(at..).unwrap_or(&[]))?;
            at += total;
            Ok((ty, p.to_vec()))
        };
        let (_, flags) = next(self)?;
        if flags.len() < 8 {
            bail!("Corrupt MAT-file array flags");
        }
        let f = self.u32(&flags[..4]);
        let class = (f & 0xff) as usize;
        let complex = f & 0x0800 != 0;
        let logical = f & 0x0200 != 0;
        let (dty, dims) = next(self)?;
        let dims: Vec<u64> = self.numbers(dty, &dims)?.iter().map(|&d| d.max(0.0) as u64).collect();
        let (_, name) = next(self)?;
        let own = String::from_utf8_lossy(&name).into_owned();
        let name = match outer {
            Some(o) if own.is_empty() => o.to_string(),
            Some(o) => format!("{o}.{own}"),
            None => own,
        };
        let numel: u64 = dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).ok_or_else(|| Error::new("MAT-file dimensions overflow"))?;
        let cname = CLASS.get(class).copied().unwrap_or("?");
        let elem_bytes: u64 = if logical {
            1
        } else {
            match class {
                6 | 14 | 15 => 8,
                7 | 12 | 13 => 4,
                10 | 11 => 2,
                8 | 9 => 1,
                _ => 8,
            }
        };
        match class {
            1 => {
                for i in 0..numel.min(100_000) {
                    let (ty, p) = next(self)?;
                    if ty == 14 {
                        self.matrix(&p, Some(&format!("{name}{{{}}}", i + 1)), depth + 1)?;
                    }
                }
            }
            2 | 3 => {
                if class == 3 {
                    next(self)?;
                }
                let (lty, l) = next(self)?;
                let width = self.numbers(lty, &l)?.first().copied().unwrap_or(0.0) as usize;
                let (_, names) = next(self)?;
                if width == 0 {
                    return Ok(());
                }
                let fields: Vec<String> = names.chunks(width).map(|c| String::from_utf8_lossy(c.split(|&x| x == 0).next().unwrap_or(&[])).into_owned()).collect();
                for i in 0..numel.min(100_000) {
                    for field in &fields {
                        let (ty, p) = next(self)?;
                        let base = if numel > 1 { format!("{name}({})", i + 1) } else { name.clone() };
                        if ty == 14 {
                            self.matrix(&p, Some(&format!("{base}.{field}")), depth + 1)?;
                        }
                    }
                }
            }
            4 => {
                let (ty, p) = next(self)?;
                let chars = self.numbers(ty, &p).unwrap_or_default();
                let text: String = chars.iter().filter_map(|&c| char::from_u32(c as u32)).collect();
                self.strings.insert(name, text);
            }
            5 => {
                self.src.push_unreadable(name, dims, "sparse", 0, "A sparse matrix: listed, not decoded");
            }
            6..=15 => {
                let (ty, p) = next(self)?;
                let real = self.numbers(ty, &p)?;
                if real.len() as u64 != numel {
                    bail!("{name}: {} values for dimensions {dims:?}", real.len());
                }
                let dtype = if logical { "bool" } else { cname };
                let nbytes = numel.saturating_mul(elem_bytes);
                if complex {
                    self.src.push_unreadable(name.clone(), dims.clone(), &format!("complex {dtype}"), nbytes.saturating_mul(2), "Complex values: the real part is shown as NAME.real");
                    let values = row_major(&real, &dims);
                    self.src.push(format!("{name}.real"), dims, dtype, nbytes, values);
                } else {
                    let values = row_major(&real, &dims);
                    self.src.push(name, dims, dtype, nbytes, values);
                }
            }
            _ => self.src.push_unreadable(name, dims, cname, 0, "This MATLAB class is not decoded"),
        }
        Ok(())
    }
}

/// Column-major values to row-major, same shape.
fn row_major(v: &[f64], dims: &[u64]) -> Vec<f32> {
    let n = v.len();
    let d: Vec<usize> = dims.iter().map(|&x| x as usize).collect();
    let mut out = vec![0f32; n];
    if d.len() < 2 {
        return v.iter().map(|&x| x as f32).collect();
    }
    let mut idx = vec![0usize; d.len()];
    for item in out.iter_mut() {
        // Column-major offset of the row-major index `idx`.
        let mut off = 0;
        let mut stride = 1;
        for (k, &i) in idx.iter().enumerate() {
            off += i * stride;
            stride = usize::saturating_mul(stride, d[k]);
        }
        *item = v.get(off).copied().unwrap_or(0.0) as f32;
        for k in (0..d.len()).rev() {
            idx[k] += 1;
            if idx[k] < d[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    out
}

/// Open a MATLAB v7.3 (HDF5-backed) file, reversing HDF5's Fortran-ordered dimensions and
/// transposing values back to row-major MATLAB shape.
fn open_v73(path: &Path, bytes: &[u8]) -> Result<MemorySource> {
    let file = crate::codec::hdf5::File::open(bytes)?;
    let mut source = MemorySource::new(path, "matlab");
    let header = String::from_utf8_lossy(&bytes[..bytes.len().min(116)]).trim_end().to_string();
    source.metadata = obj! {
        "header" => header,
        "version" => "Level 7.3 MAT-file (HDF5)",
    };
    let mut budget = crate::codec::hdf5::ReadBudget::new(bytes.len());
    for (name, obj) in file.datasets(100_000)? {
        if name.starts_with("#refs#/") || name.starts_with("#subsystem#/") {
            continue;
        }
        let mut shape = obj.shape.clone().unwrap_or_default();
        // MATLAB stores v7.3 datasets in HDF5 with reversed dimensions (column-major).
        shape.reverse();
        let dtype = obj.dtype.as_ref().map_or("?".into(), crate::codec::hdf5::Dtype::name);
        let size = obj.dtype.as_ref().map_or(0, |d| d.size) as u64;
        let numel: u64 = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(u64::MAX);
        let nbytes = numel.saturating_mul(size);
        match budget.values(&file, &obj) {
            Ok(v) => {
                let values = if shape.len() >= 2 && v.len() as u64 == numel {
                    let f64s: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
                    row_major(&f64s, &shape)
                } else {
                    v
                };
                source.push(name, shape, &dtype, nbytes, values);
            }
            Err(e) => source.push_unreadable(name, shape, &dtype, nbytes, &e.0),
        }
    }
    Ok(source)
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let blob = Blob::open(path)?;
    if blob.len() > MAX_MEMORY_FILE {
        bail!("{} is too large to read in memory", blob.name());
    }
    let bytes = blob.read(0, blob.len() as usize)?;
    if sniff_v73(&bytes) {
        return open_v73(path, &bytes);
    }
    if !sniff(&bytes) {
        bail!("{} is not a MATLAB level 5 MAT-file", blob.name());
    }
    let header = String::from_utf8_lossy(&bytes[..116]).trim_end().to_string();
    let mut r = Reader { big: &bytes[126..128] == b"MI", src: MemorySource::new(path, "matlab"), strings: Json::object(), budget: MAX_MEMORY_FILE as usize };
    r.top(&bytes[128..], 0)?;
    let mut meta = obj! { "header" => header, "version" => "Level 5 MAT-file", "byte_order" => if r.big { "big-endian" } else { "little-endian" } };
    if !r.strings.is_empty() {
        meta.insert("strings", r.strings);
    }
    r.src.metadata = meta;
    Ok(r.src)
}
