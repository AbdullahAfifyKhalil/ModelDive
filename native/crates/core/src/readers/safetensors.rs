//! Safetensors: an 8-byte header length, a JSON header, then raw tensor bytes.

use std::path::{Path, PathBuf};

use super::common::{read_plain, sibling_config};
use crate::blob::{Blob, Cursor};
use crate::dtype::{decode_f4_packed, decode_f6_packed};
use crate::source::check_range;
use crate::{bail, Json, Result, Source, Storage, TensorInfo};

const MAX_HEADER: u64 = 100 << 20;

/// The safetensors dtype codes this reader decodes (the upstream tracker compares this with
/// safetensors' `Dtype` enum).
pub const DTYPES: &[&str] = &[
    "F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ", "F8_E8M0",
    "F6_E2M3", "F6_E3M2", "F4", "C64", "I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8",
    "BOOL",
];

#[derive(Clone, Copy)]
enum Encoding {
    Plain(Storage),
    F4,
    F6E2M3,
    F6E3M2,
}

impl Encoding {
    fn bits(self) -> u64 {
        match self {
            Encoding::Plain(s) => s.size() as u64 * 8,
            Encoding::F4 => 4,
            Encoding::F6E2M3 | Encoding::F6E3M2 => 6,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Encoding::Plain(s) => s.name(),
            Encoding::F4 => "float4_e2m1",
            Encoding::F6E2M3 => "float6_e2m3",
            Encoding::F6E3M2 => "float6_e3m2",
        }
    }

    fn note(self) -> Option<&'static str> {
        match self {
            Encoding::Plain(Storage::C64) => Some("Complex64 (re + im f32 pairs); values shown are real parts, raw bytes hold interleaved [re, im]."),
            Encoding::F4 => Some("Packed OCP FP4 E2M1 (4 bits per element, 2 values per byte, low nibble first)."),
            Encoding::F6E2M3 => Some("Packed OCP FP6 E2M3 (6 bits per element, LSB-first bitstream, 4 values per 3 bytes)."),
            Encoding::F6E3M2 => Some("Packed OCP FP6 E3M2 (6 bits per element, LSB-first bitstream, 4 values per 3 bytes)."),
            _ => None,
        }
    }
}

fn encoding(code: &str) -> Option<Encoding> {
    use Encoding::*;
    Some(match code {
        "F64" => Plain(Storage::F64),
        "F32" => Plain(Storage::F32),
        "F16" => Plain(Storage::F16),
        "BF16" => Plain(Storage::BF16),
        "F8_E4M3" => Plain(Storage::F8E4M3),
        "F8_E5M2" => Plain(Storage::F8E5M2),
        "F8_E4M3FNUZ" => Plain(Storage::F8E4M3FNUZ),
        "F8_E5M2FNUZ" => Plain(Storage::F8E5M2FNUZ),
        "F8_E8M0" => Plain(Storage::F8E8M0),
        "C64" => Plain(Storage::C64),
        "F4" => F4,
        "F6_E2M3" => F6E2M3,
        "F6_E3M2" => F6E3M2,
        "I64" => Plain(Storage::I64),
        "I32" => Plain(Storage::I32),
        "I16" => Plain(Storage::I16),
        "I8" => Plain(Storage::I8),
        "U64" => Plain(Storage::U64),
        "U32" => Plain(Storage::U32),
        "U16" => Plain(Storage::U16),
        "U8" => Plain(Storage::U8),
        "BOOL" => Plain(Storage::Bool),
        _ => return None,
    })
}

pub struct SafetensorsSource {
    path: PathBuf,
    blob: Blob,
    data_start: u64,
    tensors: Vec<TensorInfo>,
    /// For each tensor in `tensors`: its encoding and offset within the data section.
    storage: Vec<Option<(Encoding, u64)>>,
    metadata: Json,
    config: Json,
    mapping: std::sync::OnceLock<Option<std::sync::Arc<crate::map::Mapping>>>,
}

impl SafetensorsSource {
    pub fn open(path: &Path) -> Result<SafetensorsSource> {
        let blob = Blob::open(path)?;
        let name = blob.name();
        if blob.len() < 8 {
            bail!("{name} is too small to be a safetensors file");
        }
        let header_len = Cursor::new(&blob.read(0, 8)?).u64()?;
        if header_len > MAX_HEADER || header_len + 8 > blob.len() {
            bail!("{name} has an invalid safetensors header");
        }
        let text = blob.read(8, header_len as usize)?;
        let mut header = std::str::from_utf8(&text)
            .ok()
            .and_then(|t| Json::parse(t.trim_end_matches([' ', '\0'])).ok())
            .ok_or_else(|| crate::Error::new(format!("{name} has a corrupt safetensors header")))?;
        let metadata = header.remove("__metadata__").filter(|m| !m.is_null()).unwrap_or_else(Json::object);
        let mut entries: Vec<(String, Vec<u64>, String, u64, u64)> = Vec::new();
        for (tensor, entry) in header.as_object().unwrap_or(&[]) {
            let mut shape = Vec::new();
            if let Some(dims) = entry.get("shape").and_then(Json::as_array) {
                for dim in dims {
                    match dim.as_i64() {
                        Some(d) if d >= 0 => shape.push(d as u64),
                        _ => bail!("{name}: tensor {tensor} has an invalid negative or non-integer dimension"),
                    }
                }
            }
            let dtype = entry.get("dtype").and_then(Json::as_str).unwrap_or("?").to_string();
            let offsets = entry.get("data_offsets").and_then(Json::as_array).unwrap_or(&[]);
            let (begin, end) = match (offsets.first().and_then(Json::as_i64), offsets.get(1).and_then(Json::as_i64)) {
                (Some(b), Some(e)) if b >= 0 && e >= b => (b as u64, e as u64),
                _ => bail!("{name}: tensor {tensor} has invalid data offsets"),
            };
            entries.push((tensor.clone(), shape, dtype, begin, end));
        }
        entries.sort_by_key(|e| e.3);
        let data_start = 8 + header_len;
        let mut tensors = Vec::with_capacity(entries.len());
        let mut storages = Vec::with_capacity(entries.len());
        for (tensor, shape, code, begin, end) in entries {
            let truncated = data_start.checked_add(end).is_none_or(|e| e > blob.len());
            match encoding(&code).filter(|_| !truncated) {
                Some(enc) => {
                    let expected = shape
                        .iter()
                        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                        .and_then(|n| n.checked_mul(enc.bits()))
                        .filter(|b| b.is_multiple_of(8))
                        .map(|b| b / 8);
                    if expected != Some(end - begin) {
                        bail!("{name}: tensor {tensor} has {} bytes for shape {shape:?}", end - begin);
                    }
                    let mut info = TensorInfo::new(tensor, shape, enc.name(), end - begin);
                    if let Some(note) = enc.note() {
                        info.note = Some(note.to_string());
                    }
                    tensors.push(info);
                    storages.push(Some((enc, begin)));
                }
                None => {
                    let shown = encoding(&code).map_or_else(|| code.to_lowercase(), |e| e.name().to_string());
                    let note = if truncated {
                        format!("{name} is incomplete: this tensor ends past the end of the file, so the download probably stopped early.")
                    } else {
                        format!("dtype {code} is newer than this ModelDive's table. Shape, offsets and bytes are shown; values cannot be decoded. See App → Upstream.")
                    };
                    tensors.push(TensorInfo::new(tensor, shape, shown, end - begin).unreadable(note));
                    storages.push(None);
                }
            }
        }
        Ok(SafetensorsSource {
            config: sibling_config(path),
            path: path.to_path_buf(),
            blob,
            data_start,
            tensors,
            storage: storages,
            metadata,
            mapping: std::sync::OnceLock::new(),
        })
    }
}

impl Source for SafetensorsSource {
    fn format(&self) -> String {
        "safetensors".into()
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
    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        let index = self.tensors.iter().position(|t| t.name == name)?;
        let (enc, offset) = self.storage[index]?;
        if !matches!(enc, Encoding::Plain(_)) {
            return None;
        }
        let mapping = self.mapping.get_or_init(|| crate::map::Mapping::open(&self.path).ok()).clone()?;
        let start = (self.data_start + offset) as usize;
        let len = self.tensors[index].nbytes as usize;
        (start + len <= mapping.bytes().len()).then(|| crate::map::Mapped { mapping, offset: start, len })
    }

    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let index = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| crate::Error::new(format!("No tensor named {name:?}")))?;
        check_range(&self.tensors[index], start, count)?;
        let (enc, offset) = self.storage[index].expect("readable tensors have an encoding");
        let bits = enc.bits();
        let bit_start = start.checked_mul(bits).ok_or_else(|| crate::Error::new("range overflow"))?;
        let bit_len = count.checked_mul(bits).ok_or_else(|| crate::Error::new("range overflow"))?;
        if !bit_start.is_multiple_of(8) || !bit_len.is_multiple_of(8) {
            bail!("{name}: sub-byte slice ({start}..+{count} at {bits} bits) is not byte-aligned");
        }
        self.blob.read(self.data_start + offset + bit_start / 8, (bit_len / 8) as usize)
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let index = self
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| crate::Error::new(format!("No tensor named {name:?}")))?;
        check_range(&self.tensors[index], start, count)?;
        let (enc, offset) = self.storage[index].expect("readable tensors have an encoding");
        match enc {
            Encoding::Plain(storage) => read_plain(&self.blob, self.data_start + offset, storage, start, count),
            Encoding::F4 => {
                if count == 0 {
                    return Ok(Vec::new());
                }
                let byte_start = start / 2;
                let byte_end = (start + count).div_ceil(2);
                let raw = self.blob.read(self.data_start + offset + byte_start, (byte_end - byte_start) as usize)?;
                let mut out = Vec::with_capacity(count as usize);
                decode_f4_packed(&raw, (start & 1) as usize, count as usize, &mut out);
                Ok(out)
            }
            Encoding::F6E2M3 | Encoding::F6E3M2 => {
                if count == 0 {
                    return Ok(Vec::new());
                }
                let bit_start = start.checked_mul(6).ok_or_else(|| crate::Error::new("range overflow"))?;
                let bit_end = (start + count).checked_mul(6).ok_or_else(|| crate::Error::new("range overflow"))?;
                let byte_start = bit_start / 8;
                let byte_end = bit_end.div_ceil(8);
                let raw = self.blob.read(self.data_start + offset + byte_start, (byte_end - byte_start) as usize)?;
                let mut out = Vec::with_capacity(count as usize);
                decode_f6_packed(&raw, (bit_start % 8) as usize, count as usize, matches!(enc, Encoding::F6E2M3), &mut out);
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_safetensors(path: &Path, specs: &[(&str, &str, &[u64], &[u8])]) {
        let mut header = Json::object();
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in specs {
            let begin = payload.len() as u64;
            payload.extend_from_slice(bytes);
            let end = payload.len() as u64;
            header.insert(
                name,
                crate::obj! {
                    "dtype" => dtype,
                    "shape" => shape.iter().map(|&d| Json::Int(d as i64)).collect::<Vec<_>>(),
                    "data_offsets" => vec![Json::Int(begin as i64), Json::Int(end as i64)],
                },
            );
        }
        let hbytes = header.to_compact().into_bytes();
        let mut file = Vec::with_capacity(8 + hbytes.len() + payload.len());
        file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&hbytes);
        file.extend_from_slice(&payload);
        std::fs::write(path, file).unwrap();
    }

    #[test]
    fn decodes_extended_ocp_and_complex_dtypes() {
        let path = std::env::temp_dir().join(format!("modeldive_st_ext_{}.safetensors", std::process::id()));
        let mut c64 = Vec::new();
        for &(re, im) in &[(1.5f32, 2.5f32), (-3.0f32, 4.0f32)] {
            c64.extend_from_slice(&re.to_le_bytes());
            c64.extend_from_slice(&im.to_le_bytes());
        }
        let f4 = [0x21u8, 0x97u8]; // [0.5, 1.0, 6.0, -0.5]
        let word: u32 = 1 | (8 << 6) | (31 << 12) | (63 << 18);
        let f6 = [word as u8, (word >> 8) as u8, (word >> 16) as u8];
        let fnuz = [0x00u8, 0x40, 0x7F, 0x80, 0xFF];
        let e8m0 = [0x00u8, 0x7F, 0x80, 0xFE, 0xFF];
        write_safetensors(
            &path,
            &[
                ("c64", "C64", &[2], &c64),
                ("f4", "F4", &[2, 2], &f4),
                ("f6_23", "F6_E2M3", &[4], &f6),
                ("f6_32", "F6_E3M2", &[4], &f6),
                ("e4m3fnuz", "F8_E4M3FNUZ", &[5], &fnuz),
                ("e5m2fnuz", "F8_E5M2FNUZ", &[5], &fnuz),
                ("e8m0", "F8_E8M0", &[5], &e8m0),
            ],
        );
        let src = SafetensorsSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(src.tensors().iter().all(|t| t.readable));
        assert_eq!(src.read_range("c64", 0, 2).unwrap(), vec![1.5, -3.0]);
        assert_eq!(src.read_bytes("c64", 0, 2).unwrap(), c64);

        assert_eq!(src.read_range("f4", 0, 4).unwrap(), vec![0.5, 1.0, 6.0, -0.5]);
        assert_eq!(src.read_range("f4", 1, 2).unwrap(), vec![1.0, 6.0]);
        assert_eq!(src.read_bytes("f4", 0, 4).unwrap(), f4);
        assert!(src.read_bytes("f4", 1, 2).is_err());

        assert_eq!(src.read_range("f6_23", 0, 4).unwrap(), vec![0.125, 1.0, 7.5, -7.5]);
        assert_eq!(src.read_range("f6_23", 1, 2).unwrap(), vec![1.0, 7.5]);
        assert_eq!(src.read_range("f6_32", 0, 4).unwrap(), vec![0.0625, 0.5, 28.0, -28.0]);
        assert_eq!(src.read_range("f6_32", 2, 2).unwrap(), vec![28.0, -28.0]);

        let v = src.read_range("e4m3fnuz", 0, 5).unwrap();
        assert_eq!((v[0], v[1], v[2], v[4]), (0.0, 1.0, 240.0, -240.0));
        assert!(v[3].is_nan());

        let v = src.read_range("e5m2fnuz", 0, 5).unwrap();
        assert_eq!((v[0], v[1], v[2], v[4]), (0.0, 1.0, 57344.0, -57344.0));
        assert!(v[3].is_nan());

        let v = src.read_range("e8m0", 0, 5).unwrap();
        assert_eq!((v[0], v[1], v[2], v[3]), (2f32.powi(-127), 1.0, 2.0, 2f32.powi(127)));
        assert!(v[4].is_nan());
    }
}
