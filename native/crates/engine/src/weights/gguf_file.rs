//! A GGUF file as data: every key/value kept whole (long arrays too) and the tensor table, plus
//! a writer that streams tensor data after the header. Used to quantise, cast, split/merge and
//! edit metadata without going through the read-only viewer reader.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use modeldive_core::{bail, Error, Json, Result};

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Element type id and the elements.
    Array(u32, Vec<Value>),
}

impl Value {
    fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::Str(_) => 8,
            Value::Array(..) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::U8(v) => v as i64,
            Value::I8(v) => v as i64,
            Value::U16(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::U32(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::U64(v) => v as i64,
            Value::I64(v) => v,
            Value::Bool(v) => v as i64,
            _ => return None,
        })
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    /// A short JSON form for display (arrays longer than 16 are shown by length).
    pub fn to_json(&self) -> Json {
        match self {
            Value::Str(s) => Json::Str(s.clone()),
            Value::Bool(b) => Json::Bool(*b),
            Value::F32(_) | Value::F64(_) => Json::Float(self.as_f64().unwrap_or(0.0)),
            Value::Array(_, items) if items.len() > 16 => Json::Str(format!("[{} items]", items.len())),
            Value::Array(_, items) => Json::Array(items.iter().map(Value::to_json).collect()),
            _ => Json::Int(self.as_i64().unwrap_or(0)),
        }
    }

    /// Parse user text into a value of the same type as `like` (metadata editing).
    pub fn parse_like(like: Option<&Value>, text: &str) -> Result<Value> {
        let bad = || Error::new(format!("\"{text}\" is not a valid value for this key"));
        Ok(match like {
            Some(Value::U8(_)) => Value::U8(text.trim().parse().map_err(|_| bad())?),
            Some(Value::I8(_)) => Value::I8(text.trim().parse().map_err(|_| bad())?),
            Some(Value::U16(_)) => Value::U16(text.trim().parse().map_err(|_| bad())?),
            Some(Value::I16(_)) => Value::I16(text.trim().parse().map_err(|_| bad())?),
            Some(Value::U32(_)) => Value::U32(text.trim().parse().map_err(|_| bad())?),
            Some(Value::I32(_)) => Value::I32(text.trim().parse().map_err(|_| bad())?),
            Some(Value::U64(_)) => Value::U64(text.trim().parse().map_err(|_| bad())?),
            Some(Value::I64(_)) => Value::I64(text.trim().parse().map_err(|_| bad())?),
            Some(Value::F32(_)) => Value::F32(text.trim().parse().map_err(|_| bad())?),
            Some(Value::F64(_)) => Value::F64(text.trim().parse().map_err(|_| bad())?),
            Some(Value::Bool(_)) => Value::Bool(match text.trim() {
                "true" | "1" => true,
                "false" | "0" => false,
                _ => return Err(bad()),
            }),
            Some(Value::Array(..)) => bail!("Arrays cannot be edited as text"),
            Some(Value::Str(_)) | None => Value::Str(text.to_string()),
        })
    }
}

#[derive(Clone, Debug)]
pub struct TensorEntry {
    pub name: String,
    /// ggml order: dims[0] is the row length (columns).
    pub dims: Vec<u64>,
    pub type_id: u32,
    /// Relative to the start of the data section.
    pub offset: u64,
}

impl TensorEntry {
    pub fn numel(&self) -> u64 {
        self.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(0)
    }

    pub fn checked_numel(&self) -> Option<u64> {
        self.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }

    pub fn nbytes(&self) -> u64 {
        type_bytes(self.type_id, self.numel())
    }

    pub fn checked_nbytes(&self) -> Option<u64> {
        try_type_bytes(self.type_id, self.checked_numel()?)
    }

    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(1) as usize
    }
}

/// Checked byte size of `numel` values of a ggml type; `None` for unknown `type_id` or overflow.
pub fn try_type_bytes(type_id: u32, numel: u64) -> Option<u64> {
    match type_id {
        0 | 26 => numel.checked_mul(4),
        1 | 30 | 25 => numel.checked_mul(2),
        24 => Some(numel),
        27 | 28 => numel.checked_mul(8),
        t => {
            let (n, b) = modeldive_core::readers::quant::block_layout(t)?;
            if n == 0 || !numel.is_multiple_of(n as u64) {
                return None;
            }
            (numel / n as u64).checked_mul(b as u64)
        }
    }
}

/// Bytes of `numel` values of a ggml type.
pub fn type_bytes(type_id: u32, numel: u64) -> u64 {
    try_type_bytes(type_id, numel).unwrap_or(0)
}

pub struct GgufFile {
    pub version: u32,
    pub kvs: Vec<(String, Value)>,
    pub tensors: Vec<TensorEntry>,
    pub alignment: u64,
    /// Absolute file offset of the data section.
    pub data_start: u64,
}

struct Rd<R: Read> {
    r: R,
    pos: u64,
    limit: u64,
}

impl<R: Read> Rd<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        if (n as u64) > self.limit.saturating_sub(self.pos) {
            bail!("The GGUF header ends early");
        }
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b).map_err(|_| Error::new("The GGUF header ends early"))?;
        self.pos += n as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 1 << 30 || n > self.limit.saturating_sub(self.pos) {
            bail!("Impossible string length in the GGUF header");
        }
        Ok(String::from_utf8_lossy(&self.bytes(n as usize)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U8(self.bytes(1)?[0]),
            1 => Value::I8(self.bytes(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.bytes(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 1 << 28 || n > self.limit.saturating_sub(self.pos) {
                    bail!("Impossible array length in the GGUF header");
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Array(et, v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => bail!("Unknown GGUF value type {other}"),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<GgufFile> {
        let f = std::fs::File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let mut r = Rd { r: std::io::BufReader::with_capacity(1 << 20, f), pos: 0, limit: file_len };
        if r.bytes(4)? != b"GGUF" {
            bail!("{} is not a GGUF file", path.display());
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("GGUF version {version} is not supported");
        }
        let (nt, nkv) = (r.u64()?, r.u64()?);
        let remaining = file_len.saturating_sub(r.pos);
        if nkv > remaining / 8 || nkv > 1_000_000 {
            bail!("Impossible metadata count ({nkv}) in GGUF header");
        }
        if nt > remaining / 16 || nt > 1_000_000 {
            bail!("Impossible tensor count ({nt}) in GGUF header");
        }
        let mut kvs = Vec::with_capacity(nkv.min(4096) as usize);
        for _ in 0..nkv {
            let k = r.string()?;
            let t = r.u32()?;
            kvs.push((k, r.value(t)?));
        }
        let mut tensors = Vec::with_capacity(nt.min(4096) as usize);
        for _ in 0..nt {
            let name = r.string()?;
            let nd = r.u32()?;
            if nd > 64 {
                bail!("Impossible tensor rank ({nd}) in GGUF header");
            }
            let dims = (0..nd).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let type_id = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorEntry { name, dims, type_id, offset });
        }
        let alignment = kvs.iter().find(|(k, _)| k == "general.alignment").and_then(|(_, v)| v.as_i64()).unwrap_or(32).max(1) as u64;
        let data_start = r.pos.checked_next_multiple_of(alignment).ok_or_else(|| Error::new("GGUF alignment overflow"))?;
        Ok(GgufFile { version, kvs, tensors, alignment, data_start })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn set(&mut self, key: &str, v: Value) {
        match self.kvs.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = v,
            None => self.kvs.push((key.to_string(), v)),
        }
    }

    pub fn remove(&mut self, key: &str) -> bool {
        let before = self.kvs.len();
        self.kvs.retain(|(k, _)| k != key);
        before != self.kvs.len()
    }

    pub fn arch(&self) -> String {
        self.get("general.architecture").and_then(Value::as_str).unwrap_or("llama").to_string()
    }

    /// Read one tensor's stored bytes.
    pub fn read_tensor(&self, file: &mut std::fs::File, t: &TensorEntry) -> Result<Vec<u8>> {
        let nbytes = t.checked_nbytes().ok_or_else(|| Error::new(format!("Unknown GGUF type_id {} or invalid shape for tensor {}", t.type_id, t.name)))?;
        let len = usize::try_from(nbytes).map_err(|_| Error::new(format!("Tensor {} is too large to read", t.name)))?;
        let pos = self.data_start.checked_add(t.offset).ok_or_else(|| Error::new(format!("Offset overflow for tensor {}", t.name)))?;
        let mut b = vec![0u8; len];
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut b).map_err(|_| Error::new(format!("{} ends inside tensor {}", "the file", t.name)))?;
        Ok(b)
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend(x.to_le_bytes()),
        Value::I16(x) => out.extend(x.to_le_bytes()),
        Value::U32(x) => out.extend(x.to_le_bytes()),
        Value::I32(x) => out.extend(x.to_le_bytes()),
        Value::F32(x) => out.extend(x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::Str(s) => put_str(out, s),
        Value::U64(x) => out.extend(x.to_le_bytes()),
        Value::I64(x) => out.extend(x.to_le_bytes()),
        Value::F64(x) => out.extend(x.to_le_bytes()),
        Value::Array(et, items) => {
            out.extend(et.to_le_bytes());
            out.extend((items.len() as u64).to_le_bytes());
            for i in items {
                put_value(out, i);
            }
        }
    }
}

/// Writes a GGUF file: the header first (all tensor sizes must be known), then each tensor's
/// data in table order through `write_tensor`.
pub struct Writer {
    file: Option<std::io::BufWriter<std::fs::File>>,
    path: PathBuf,
    finished: bool,
    tensors: Vec<TensorEntry>,
    next: usize,
    alignment: u64,
    written: u64,
    part: u64,
}

impl Writer {
    pub fn create(path: &Path, kvs: &[(String, Value)], tensors: &[(String, Vec<u64>, u32)]) -> Result<Writer> {
        let alignment = kvs.iter().find(|(k, _)| k == "general.alignment").and_then(|(_, v)| v.as_i64()).unwrap_or(32).max(1) as u64;
        let mut head = Vec::new();
        head.extend(b"GGUF");
        head.extend(3u32.to_le_bytes());
        head.extend((tensors.len() as u64).to_le_bytes());
        head.extend((kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            put_str(&mut head, k);
            head.extend(v.type_id().to_le_bytes());
            put_value(&mut head, v);
        }
        let mut entries = Vec::new();
        let mut offset = 0u64;
        for (name, dims, t) in tensors {
            let e = TensorEntry { name: name.clone(), dims: dims.clone(), type_id: *t, offset };
            let nbytes = e.checked_nbytes().ok_or_else(|| Error::new(format!("Unknown GGUF type_id {t} or invalid shape for tensor {name}")))?;
            offset = offset.checked_add(nbytes).and_then(|v| v.checked_next_multiple_of(alignment)).ok_or_else(|| Error::new(format!("GGUF offset overflow at tensor {name}")))?;
            put_str(&mut head, name);
            head.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                head.extend(d.to_le_bytes());
            }
            head.extend(t.to_le_bytes());
            head.extend(e.offset.to_le_bytes());
            entries.push(e);
        }
        while !(head.len() as u64).is_multiple_of(alignment) {
            head.push(0);
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).ok();
        }
        let f = std::fs::File::create(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let mut file = std::io::BufWriter::with_capacity(4 << 20, f);
        if let Err(e) = file.write_all(&head) {
            drop(file);
            std::fs::remove_file(path).ok();
            return Err(e.into());
        }
        Ok(Writer { file: Some(file), path: path.to_path_buf(), finished: false, tensors: entries, next: 0, alignment, written: head.len() as u64, part: 0 })
    }

    pub fn write_tensor(&mut self, data: &[u8]) -> Result<()> {
        self.write_tensor_part(data)?;
        self.end_tensor()
    }

    /// Append bytes to the current tensor (tensors may be written a chunk at a time).
    pub fn write_tensor_part(&mut self, data: &[u8]) -> Result<()> {
        if self.next >= self.tensors.len() {
            bail!("more tensors written than declared");
        }
        let file = self.file.as_mut().ok_or_else(|| Error::new("GGUF writer already closed"))?;
        file.write_all(data)?;
        self.part += data.len() as u64;
        Ok(())
    }

    /// Close the current tensor: check its size and pad to the alignment.
    pub fn end_tensor(&mut self) -> Result<()> {
        if self.next >= self.tensors.len() {
            bail!("more tensors finished than declared");
        }
        let e = &self.tensors[self.next];
        let expected = e.checked_nbytes().ok_or_else(|| Error::new(format!("Unknown GGUF type_id {} for tensor {}", e.type_id, e.name)))?;
        if self.part != expected {
            bail!("tensor {} has {} bytes, expected {}", e.name, self.part, expected);
        }
        let padded = self.part.checked_next_multiple_of(self.alignment).ok_or_else(|| Error::new("GGUF padding overflow"))?;
        let pad = padded - self.part;
        let file = self.file.as_mut().ok_or_else(|| Error::new("GGUF writer already closed"))?;
        file.write_all(&vec![0u8; pad as usize])?;
        self.written += self.part + pad;
        self.part = 0;
        self.next += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        if self.next != self.tensors.len() {
            bail!("only {} of {} tensors were written", self.next, self.tensors.len());
        }
        let file = self.file.as_mut().ok_or_else(|| Error::new("GGUF writer already closed"))?;
        file.flush()?;
        file.get_ref().sync_all()?;
        self.finished = true;
        Ok(self.written)
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.file.take();
        if !self.finished {
            std::fs::remove_file(&self.path).ok();
        }
    }
}
