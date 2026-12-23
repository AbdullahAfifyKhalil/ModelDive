//! GGUF (llama.cpp): key/value metadata, a tensor table, then aligned tensor data.
//!
//! Plain tensors are read as stored; quantised ones are decoded block by block by our own decoders.

use std::path::{Path, PathBuf};

use super::common::read_plain;
use super::quant;
use crate::blob::Blob;
use crate::source::check_range;
use crate::{bail, Error, Json, Result, Source, Storage, TensorInfo};

const MAGIC_LE: &[u8; 4] = b"GGUF";
const MAGIC_BE: &[u8; 4] = b"FUGG";
const PREVIEW: usize = 16;
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
/// Headers are read in pieces of this size until the tensor table has been parsed.
const HEADER_STEP: usize = 8 << 20;

pub fn type_name(type_id: u32) -> String {
    let name = match type_id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        43 => "F8_E4M3",
        other => return format!("type{other}"),
    };
    name.to_string()
}

fn plain(type_id: u32) -> Option<Storage> {
    Some(match type_id {
        0 => Storage::F32,
        1 => Storage::F16,
        28 => Storage::F64,
        30 => Storage::BF16,
        24 => Storage::I8,
        25 => Storage::I16,
        26 => Storage::I32,
        27 => Storage::I64,
        // ggml's F8_E4M3 is one OCP E4M3FN byte per weight (block of 1, 1 byte).
        43 => Storage::F8E4M3,
        _ => return None,
    })
}

/// A cursor over the header that pulls more of the file in when it runs out.
struct Header<'a> {
    blob: &'a Blob,
    buf: Vec<u8>,
    /// File offset of `buf[0]`.
    base: u64,
    pos: usize,
    big_endian: bool,
    /// A metadata value type this build does not know (newer GGUF), met while reading.
    unknown: Option<u32>,
}

impl Header<'_> {
    fn remaining_file(&self) -> u64 {
        self.blob.len().saturating_sub(self.base.saturating_add(self.pos as u64))
    }

    fn need(&mut self, n: usize) -> Result<()> {
        if self.pos.checked_add(n).is_some_and(|e| e <= self.buf.len()) {
            return Ok(());
        }
        let have = self.base.saturating_add(self.buf.len() as u64);
        let want = (n.max(HEADER_STEP) as u64).min(self.blob.len().saturating_sub(have));
        let end = self.pos.checked_add(n).ok_or_else(|| Error::new(format!("{} header length overflow", self.blob.name())))?;
        let new_len = self.buf.len().checked_add(want as usize).ok_or_else(|| Error::new(format!("{} header length overflow", self.blob.name())))?;
        if end > new_len {
            bail!("{} ends in the middle of its header", self.blob.name());
        }
        let more = self.blob.read(have, want as usize)?;
        self.buf.extend_from_slice(&more);
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<&[u8]> {
        self.need(n)?;
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u16(&mut self) -> Result<u16> {
        let b: [u8; 2] = self.take(2)?.try_into().unwrap();
        Ok(if self.big_endian { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }

    fn u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(if self.big_endian { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }

    fn u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(if self.big_endian { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > 1 << 30 {
            bail!("{} has an impossible string length in its header", self.blob.name());
        }
        Ok(String::from_utf8_lossy(self.take(len as usize)?).into_owned())
    }

    fn scalar(&mut self, kind: u32) -> Result<Json> {
        Ok(match kind {
            0 => Json::Int(self.take(1)?[0] as i64),
            1 => Json::Int(self.take(1)?[0] as i8 as i64),
            2 => Json::Int(self.u16()? as i64),
            3 => Json::Int(self.u16()? as i16 as i64),
            4 => Json::Int(self.u32()? as i64),
            5 => Json::Int(self.u32()? as i32 as i64),
            6 => Json::Float(self.f32()? as f64),
            7 => Json::Bool(self.take(1)?[0] != 0),
            10 => Json::Int(self.u64()? as i64),
            11 => Json::Int(self.u64()? as i64),
            12 => Json::Float(self.f64()?),
            8 => Json::Str(self.string()?),
            other => {
                self.unknown = Some(other);
                bail!("Unknown GGUF metadata type {other}")
            }
        })
    }

    /// A value; long arrays are kept as a preview unless `whole`.
    fn value(&mut self, kind: u32, whole: bool) -> Result<Json> {
        self.value_depth(kind, whole, 0)
    }

    fn value_depth(&mut self, kind: u32, whole: bool, depth: usize) -> Result<Json> {
        if kind != 9 {
            return self.scalar(kind);
        }
        if depth >= 16 {
            bail!("{} has GGUF arrays nested too deeply", self.blob.name());
        }
        let item = self.u32()?;
        let count_u64 = self.u64()?;
        // Every element consumes at least 1 byte in the file.
        if count_u64 > self.remaining_file() || (whole && count_u64 > (1 << 24)) {
            bail!("{} has an impossible GGUF array length ({count_u64})", self.blob.name());
        }
        let count = count_u64 as usize;
        let mut head = Vec::with_capacity(count.min(PREVIEW));
        for i in 0..count {
            let v = self.value_depth(item, false, depth + 1)?;
            if whole || i < PREVIEW {
                head.push(v);
            }
        }
        if whole || count <= PREVIEW {
            Ok(Json::Array(head))
        } else {
            Ok(crate::obj! { "array_length" => count, "first" => Json::Array(head) })
        }
    }
}

/// An object under construction, with an index of its keys: a header may hold a million of them.
struct Keyed {
    json: Json,
    index: std::collections::HashMap<String, usize>,
}

impl Keyed {
    fn new() -> Keyed {
        Keyed { json: Json::object(), index: Default::default() }
    }

    fn insert(&mut self, key: impl Into<String>, value: impl Into<Json>) {
        self.json.insert_indexed(&mut self.index, key.into(), value.into());
    }
}

/// One key/value pair of the header into `metadata` (tokenizer keys also into `tokenizer`).
fn read_kv(h: &mut Header, key: &str, kind: u32, metadata: &mut Keyed, tokenizer: &mut Keyed, vocabulary: &mut Option<Vec<String>>) -> Result<()> {
    let key = key.to_string();
    if key == TOKENS_KEY && kind == 9 {
        let tokens: Vec<String> = match h.value(kind, true)? {
            Json::Array(items) => items.into_iter().map(|t| t.as_str().unwrap_or("").to_string()).collect(),
            _ => Vec::new(),
        };
        let preview: Vec<Json> = tokens.iter().take(PREVIEW).map(|t| Json::from(t.as_str())).collect();
        let shown = if tokens.len() <= PREVIEW {
            Json::Array(preview)
        } else {
            crate::obj! { "array_length" => tokens.len(), "first" => Json::Array(preview) }
        };
        metadata.insert(key.clone(), shown);
        tokenizer.insert(key, Json::Array(tokens.iter().map(|t| Json::from(t.as_str())).collect()));
        *vocabulary = Some(tokens);
    } else if key.starts_with("tokenizer.") {
        let value = h.value(kind, true)?;
        let shown = match &value {
            Json::Array(items) if items.len() > PREVIEW => crate::obj! { "array_length" => items.len(), "first" => Json::Array(items[..PREVIEW].to_vec()) },
            other => other.clone(),
        };
        metadata.insert(key.clone(), shown);
        tokenizer.insert(key, value);
    } else {
        let value = h.value(kind, false)?;
        metadata.insert(key, value);
    }
    Ok(())
}

pub struct GgufSource {
    path: PathBuf,
    blob: Blob,
    data_start: u64,
    big_endian: bool,
    tensors: Vec<TensorInfo>,
    /// For each tensor: (ggml type id, offset in the data section).
    entries: Vec<(u32, u64)>,
    metadata: Json,
    vocabulary: Option<Vec<String>>,
    tokenizer: Json,
    mapping: std::sync::OnceLock<Option<std::sync::Arc<crate::map::Mapping>>>,
}

impl GgufSource {
    pub fn is_gguf(path: &Path) -> bool {
        Blob::open(path)
            .and_then(|b| b.read(0, 4))
            .map(|m| m.as_slice() == MAGIC_LE || m.as_slice() == MAGIC_BE)
            .unwrap_or(false)
    }

    pub fn open(path: &Path) -> Result<GgufSource> {
        let blob = Blob::open(path)?;
        let name = blob.name();
        let first = blob.read(0, (blob.len() as usize).min(HEADER_STEP))?;
        if first.len() < 24 || (&first[..4] != MAGIC_LE && &first[..4] != MAGIC_BE) {
            bail!("{name} is not a GGUF file");
        }
        let magic_be = &first[..4] == MAGIC_BE;
        let raw_ver = u32::from_le_bytes(first[4..8].try_into().unwrap());
        let (big_endian, version) = if magic_be {
            (true, raw_ver.swap_bytes())
        } else if (2..=16).contains(&raw_ver) {
            (false, raw_ver)
        } else if (2..=16).contains(&raw_ver.swap_bytes()) {
            // llama.cpp --bigendian keeps "GGUF" magic and writes header/tensor fields big-endian.
            (true, raw_ver.swap_bytes())
        } else {
            bail!("Unsupported GGUF version {raw_ver} in {name}");
        };
        // Versions after 3 are read with the version-3 layout (each so far only added value
        // types), with a note; anything absurd is refused.
        if !(2..=16).contains(&version) {
            bail!("Unsupported GGUF version {version} in {name}");
        }
        let mut h = Header { blob: &blob, buf: first, base: 0, pos: 8, big_endian, unknown: None };
        let tensor_count = h.u64()?;
        let kv_count = h.u64()?;
        // Each KV pair is at least 13 bytes (8B key len + 4B type + 1B val); each tensor entry is at least 24 bytes.
        if kv_count > h.remaining_file() / 12 + 1 || tensor_count > h.remaining_file() / 20 + 1 {
            bail!("{name} has an impossible GGUF header table count");
        }
        let mut metadata = Keyed::new();
        metadata.insert("gguf.version", version);
        if big_endian {
            metadata.insert("gguf.endianness", "big");
        }
        if version > 3 {
            metadata.insert("modeldive.newer_version", format!("GGUF version {version} is newer than this ModelDive (versions 2 and 3 are known); it is read with the version-3 layout, so check what follows. See App → Upstream."));
        }
        let mut vocabulary = None;
        let mut tokenizer = Keyed::new();
        // A value type newer than this build cannot be skipped (its size is unknown), so reading
        // stops there: the keys before it are shown and the tensors cannot be located.
        let mut stopped: Option<(String, u32)> = None;
        for _ in 0..kv_count {
            let key = h.string()?;
            let kind = h.u32()?;
            match read_kv(&mut h, &key, kind, &mut metadata, &mut tokenizer, &mut vocabulary) {
                Ok(()) => {}
                Err(_) if h.unknown.is_some() => {
                    stopped = Some((key, h.unknown.unwrap_or(kind)));
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        if let Some((key, kind)) = &stopped {
            metadata.insert(
                "modeldive.unknown_value_type",
                format!("Metadata key {key} has value type {kind}, which is newer than this ModelDive (GGUF value types 0-12 are known). The keys before it are shown; the tensor table after it cannot be located, so no tensors are listed. See App → Upstream."),
            );
        }
        let tensor_count = if stopped.is_some() { 0 } else { tensor_count };
        let mut raw = Vec::with_capacity(tensor_count.min(1 << 20) as usize);
        for _ in 0..tensor_count {
            let tensor = h.string()?;
            let dims = h.u32()?;
            if dims > 8 {
                bail!("{name}: tensor {tensor} has {dims} dimensions");
            }
            let mut shape: Vec<u64> = (0..dims).map(|_| h.u64()).collect::<Result<_>>()?;
            shape.reverse();
            let type_id = h.u32()?;
            let offset = h.u64()?;
            raw.push((tensor, shape, type_id, offset));
        }
        let header_end = h.base.saturating_add(h.pos as u64);
        let alignment = metadata.json.get("general.alignment").and_then(Json::as_i64).filter(|&a| a > 0 && a <= (1 << 20)).unwrap_or(32) as u64;
        let data_start = header_end.div_ceil(alignment).checked_mul(alignment).ok_or_else(|| Error::new(format!("{name}: header alignment overflow")))?;

        // For a type we have no table entry for, the size is the gap to the next tensor.
        let mut offsets: Vec<u64> = raw.iter().map(|r| r.3).collect();
        offsets.sort_unstable();
        offsets.dedup();
        let file_data = blob.len().saturating_sub(data_start);
        let next_offset = |offset: u64| {
            let idx = offsets.partition_point(|&o| o <= offset);
            offsets.get(idx).copied().unwrap_or(file_data).min(file_data)
        };

        let mut tensors = Vec::with_capacity(raw.len());
        let mut entries = Vec::with_capacity(raw.len());
        for (tensor, shape, type_id, offset) in raw {
            let numel_opt = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
            let numel = numel_opt.unwrap_or(0);
            let mut size_overflow = numel_opt.is_none() || offset > file_data;
            let info = if let Some(storage) = plain(type_id) {
                let nbytes = match numel.checked_mul(storage.size() as u64) {
                    Some(b) => b,
                    None => {
                        size_overflow = true;
                        0
                    }
                };
                TensorInfo::new(&tensor, shape, storage.name(), nbytes)
            } else {
                let nbytes = match quant::block_layout(type_id) {
                    Some((per, bytes)) => match numel.div_ceil(per as u64).checked_mul(bytes as u64) {
                        Some(b) => b,
                        None => {
                            size_overflow = true;
                            0
                        }
                    },
                    None => next_offset(offset).saturating_sub(offset),
                };
                let bits = nbytes as f64 * 8.0 / numel.max(1) as f64;
                let mut info = TensorInfo::new(&tensor, shape, type_name(type_id), nbytes);
                if quant::can_decode(type_id) {
                    info.note = Some(format!("Quantised ({bits:.2} bits per weight). Values shown are dequantised."));
                } else {
                    let why = if type_name(type_id).starts_with("type") {
                        format!("Stored with ggml type {type_id}, which is newer than this ModelDive's table ({bits:.2} bits per weight, size taken from the gap to the next tensor). Shape, offset and bytes are shown; values cannot be decoded. See App → Upstream.")
                    } else {
                        format!("Quantised ({bits:.2} bits per weight) with {}, which ModelDive cannot decode yet.", type_name(type_id))
                    };
                    info = info.unreadable(why);
                }
                info
            };
            let ends_past = size_overflow || data_start.checked_add(offset).and_then(|a| a.checked_add(info.nbytes)).is_none_or(|e| e > blob.len());
            let info = if ends_past {
                info.unreadable(format!("{name} is incomplete: this tensor ends past the end of the file, so the download probably stopped early."))
            } else {
                info
            };
            tensors.push(info);
            entries.push((type_id, offset));
        }
        Ok(GgufSource { path: path.to_path_buf(), blob, data_start, big_endian, tensors, entries, metadata: metadata.json, vocabulary, tokenizer: tokenizer.json, mapping: std::sync::OnceLock::new() })
    }
}

/// Byte-swap multi-byte header/scale fields inside big-endian ggml quantised blocks so they match
/// the little-endian layout expected by `quant::decode`.
pub fn swap_quant_blocks(type_id: u32, raw: &mut [u8]) {
    let Some((_, block_bytes)) = quant::block_layout(type_id) else { return };
    let swap2 = |b: &mut [u8], at: usize| b[at..at + 2].reverse();
    let swap4 = |b: &mut [u8], at: usize| b[at..at + 4].reverse();
    for b in raw.chunks_exact_mut(block_bytes) {
        match type_id {
            // Q4_0, Q8_0, IQ4_NL, IQ3_S, IQ2_S, Q1_0, Q2_0: leading f16 scale d.
            2 | 8 | 20 | 21 | 22 | 41 | 42 => swap2(b, 0),
            // Q4_1, Q8_1, Q4_K, Q5_K: leading (f16 d, f16 m/s/dmin).
            3 | 9 | 12 | 13 => {
                swap2(b, 0);
                swap2(b, 2);
            }
            // Q5_0: f16 d [0..2], u32 qh [2..6].
            6 => {
                swap2(b, 0);
                swap4(b, 2);
            }
            // Q5_1: f16 d [0..2], f16 m [2..4], u32 qh [4..8].
            7 => {
                swap2(b, 0);
                swap2(b, 2);
                swap4(b, 4);
            }
            // Q2_K: trailing (f16 d [80..82], f16 dmin [82..84]).
            10 => {
                swap2(b, 80);
                swap2(b, 82);
            }
            // Q3_K: trailing f16 d [108..110].
            11 => swap2(b, 108),
            // Q6_K: trailing f16 d [208..210].
            14 => swap2(b, 208),
            // Q8_K: f32 d [0..4], int16 bsums[16] [260..292].
            15 => {
                swap4(b, 0);
                for k in 0..16 {
                    swap2(b, 260 + 2 * k);
                }
            }
            // IQ2_XXS: f16 d [0..2], u16 qs[32] [2..66] (`block_iq2_xxs`).
            16 => {
                swap2(b, 0);
                for k in 0..32 {
                    swap2(b, 2 + 2 * k);
                }
            }
            // IQ2_XS: f16 d [0..2], u16 qs[32] [2..66].
            17 => {
                swap2(b, 0);
                for k in 0..32 {
                    swap2(b, 2 + 2 * k);
                }
            }
            // IQ3_XXS: f16 d [0..2], u32 scales_and_signs[8] [66..98].
            18 => {
                swap2(b, 0);
                for ib in 0..8 {
                    swap4(b, 66 + 4 * ib);
                }
            }
            // IQ1_S: f16 d [0..2], u16 qh[8] [34..50].
            19 => {
                swap2(b, 0);
                for ib in 0..8 {
                    swap2(b, 34 + 2 * ib);
                }
            }
            // IQ4_XS: f16 d [0..2], u16 scales_h [2..4].
            23 => {
                swap2(b, 0);
                swap2(b, 2);
            }
            // IQ1_M: u16 scales[4] [48..56].
            29 => {
                for k in 0..4 {
                    swap2(b, 48 + 2 * k);
                }
            }
            // TQ1_0: trailing f16 d [52..54].
            34 => swap2(b, 52),
            // TQ2_0: trailing f16 d [64..66].
            35 => swap2(b, 64),
            // MXFP4 (39), NVFP4 (40): single-byte fields only.
            _ => {}
        }
    }
}

impl GgufSource {
    fn map_entry(&self, index: usize) -> Option<crate::map::Mapped> {
        if !self.tensors.get(index)?.readable {
            return None;
        }
        let mapping = self.mapping.get_or_init(|| crate::map::Mapping::open(&self.path).ok()).clone()?;
        let offset = usize::try_from(self.data_start.checked_add(self.entries[index].1)?).ok()?;
        let len = usize::try_from(self.tensors[index].nbytes).ok()?;
        offset.checked_add(len).filter(|&end| end <= mapping.bytes().len())?;
        Some(crate::map::Mapped { mapping, offset, len })
    }
}

impl Source for GgufSource {
    fn format(&self) -> String {
        "gguf".into()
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
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.vocabulary.clone()
    }

    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        let index = self.tensors.iter().position(|t| t.name == name)?;
        let (type_id, _) = self.entries[index];
        let st = plain(type_id)?;
        if self.big_endian && st.size() > 1 {
            return None;
        }
        self.map_entry(index)
    }

    fn quantized(&self, name: &str) -> Option<(u32, crate::map::Mapped)> {
        if self.big_endian {
            return None;
        }
        let index = self.tensors.iter().position(|t| t.name == name)?;
        let (type_id, _) = self.entries[index];
        if plain(type_id).is_some() || !quant::can_decode(type_id) {
            return None;
        }
        Some((type_id, self.map_entry(index)?))
    }

    fn tokenizer_entries(&self) -> Option<Json> {
        self.tokenizer.as_object().is_some_and(|o| !o.is_empty()).then(|| self.tokenizer.clone())
    }

    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let index = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        check_range(&self.tensors[index], start, count)?;
        let (type_id, offset) = self.entries[index];
        let storage = plain(type_id).ok_or_else(|| Error::new(format!("{name} is quantised; its raw bytes are blocks, not values")))?;
        let size = storage.size() as u64;
        let byte_start = self
            .data_start
            .checked_add(offset)
            .and_then(|b| start.checked_mul(size).and_then(|s| b.checked_add(s)))
            .ok_or_else(|| Error::new(format!("{name}: offset overflow")))?;
        let byte_len = count.checked_mul(size).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| Error::new(format!("{name}: range size overflow")))?;
        let mut bytes = self.blob.read(byte_start, byte_len)?;
        if self.big_endian && storage.size() > 1 {
            for chunk in bytes.chunks_exact_mut(storage.size()) {
                chunk.reverse();
            }
        }
        Ok(bytes)
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let index = self
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        let info = &self.tensors[index];
        check_range(info, start, count)?;
        let (type_id, offset) = self.entries[index];
        let begin = self.data_start.checked_add(offset).ok_or_else(|| Error::new(format!("{name}: offset overflow")))?;
        if let Some(storage) = plain(type_id) {
            if self.big_endian && storage.size() > 1 {
                let sz = storage.size();
                let byte_start = start.checked_mul(sz as u64).and_then(|s| begin.checked_add(s)).ok_or_else(|| Error::new(format!("{name}: offset overflow")))?;
                let byte_len = count.checked_mul(sz as u64).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| Error::new(format!("{name}: range size overflow")))?;
                let mut bytes = self.blob.read(byte_start, byte_len)?;
                for chunk in bytes.chunks_exact_mut(sz) {
                    chunk.reverse();
                }
                let mut out = Vec::with_capacity(count as usize);
                storage.decode(&bytes, &mut out)?;
                return Ok(out);
            }
            return read_plain(&self.blob, begin, storage, start, count);
        }
        if !quant::can_decode(type_id) {
            bail!("{name} uses unsupported GGUF quantisation type {}", type_name(type_id));
        }
        let Some((per, bytes)) = quant::block_layout(type_id) else {
            bail!("{name} uses unsupported GGUF quantisation type {}", type_name(type_id));
        };
        let first_block = start / per as u64;
        let last_block = start.checked_add(count).ok_or_else(|| Error::new(format!("{name}: range overflow")))?.div_ceil(per as u64);
        let blocks = last_block.saturating_sub(first_block);
        let raw_start = first_block.checked_mul(bytes as u64).and_then(|s| begin.checked_add(s)).ok_or_else(|| Error::new(format!("{name}: block offset overflow")))?;
        let raw_len = blocks.checked_mul(bytes as u64).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| Error::new(format!("{name}: block length overflow")))?;
        let mut raw = self.blob.read(raw_start, raw_len)?;
        if self.big_endian {
            swap_quant_blocks(type_id, &mut raw);
        }
        let decoded_cap = blocks.checked_mul(per as u64).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| Error::new(format!("{name}: decoded size overflow")))?;
        let mut values = Vec::with_capacity(decoded_cap);
        quant::decode(type_id, &raw, &mut values);
        let skip = (start - first_block * per as u64) as usize;
        let end = skip.checked_add(count as usize).ok_or_else(|| Error::new(format!("{name}: range overflow")))?;
        values.get(skip..end).map(<[f32]>::to_vec).ok_or_else(|| Error::new(format!("{name}: decoded quantised block shorter than expected")))
    }
}
