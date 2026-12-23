//! Arrow IPC files and streams (.arrow, .feather v2, Hugging Face's cache files).
//!
//! The schema and record batches are FlatBuffers; a small generic reader walks them. Primitive,
//! boolean, string/binary, list, fixed-size list, struct, map and dictionary-encoded columns are
//! turned into rows; LZ4-compressed bodies are decompressed.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::budget::Budget;
use super::compress;
use crate::{bail, Json, Result};

// ---------------------------------------------------------------------------------------------
// FlatBuffers

struct Fb<'a> {
    data: &'a [u8],
}

#[derive(Clone, Copy)]
struct Table {
    pos: usize,
    vtable: usize,
    vsize: usize,
}

impl<'a> Fb<'a> {
    fn u16(&self, p: usize) -> u16 {
        p.checked_add(2).and_then(|e| self.data.get(p..e)).map(|b| u16::from_le_bytes([b[0], b[1]])).unwrap_or(0)
    }
    fn u32(&self, p: usize) -> u32 {
        p.checked_add(4).and_then(|e| self.data.get(p..e)).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(0)
    }
    fn i32(&self, p: usize) -> i32 {
        self.u32(p) as i32
    }
    fn i64(&self, p: usize) -> i64 {
        p.checked_add(8).and_then(|e| self.data.get(p..e)).map(|b| i64::from_le_bytes(b.try_into().unwrap())).unwrap_or(0)
    }
    fn root(&self) -> Option<Table> {
        self.table_at(self.u32(0) as usize)
    }
    fn table_at(&self, pos: usize) -> Option<Table> {
        if pos.checked_add(4).is_none_or(|e| e > self.data.len()) {
            return None;
        }
        let vtable = usize::try_from((pos as i64).checked_sub(self.i32(pos) as i64)?).ok()?;
        if vtable.checked_add(4).is_none_or(|e| e > self.data.len()) {
            return None;
        }
        let vsize = self.u16(vtable) as usize;
        if vtable.checked_add(vsize).is_none_or(|e| e > self.data.len()) {
            return None;
        }
        Some(Table { pos, vtable, vsize })
    }
    /// Byte position of field `i`'s value, if present.
    fn field(&self, t: Table, i: usize) -> Option<usize> {
        let slot = 4usize.checked_add(i.checked_mul(2)?)?;
        if slot.checked_add(2).is_none_or(|e| e > t.vsize) {
            return None;
        }
        let off = self.u16(t.vtable.checked_add(slot)?) as usize;
        (off != 0).then(|| t.pos.checked_add(off)).flatten()
    }
    fn offset(&self, t: Table, i: usize) -> Option<usize> {
        let p = self.field(t, i)?;
        p.checked_add(self.u32(p) as usize)
    }
    fn sub_table(&self, t: Table, i: usize) -> Option<Table> {
        self.table_at(self.offset(t, i)?)
    }
    fn string(&self, t: Table, i: usize) -> String {
        let Some(p) = self.offset(t, i) else { return String::new() };
        let n = self.u32(p) as usize;
        let Some(start) = p.checked_add(4) else { return String::new() };
        let Some(end) = start.checked_add(n) else { return String::new() };
        self.data.get(start..end).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default()
    }
    fn byte(&self, t: Table, i: usize, default: u8) -> u8 {
        self.field(t, i).and_then(|p| self.data.get(p).copied()).unwrap_or(default)
    }
    fn short(&self, t: Table, i: usize, default: i16) -> i16 {
        self.field(t, i).map(|p| self.u16(p) as i16).unwrap_or(default)
    }
    fn int(&self, t: Table, i: usize, default: i32) -> i32 {
        self.field(t, i).map(|p| self.i32(p)).unwrap_or(default)
    }
    fn long(&self, t: Table, i: usize, default: i64) -> i64 {
        self.field(t, i).map(|p| self.i64(p)).unwrap_or(default)
    }
    /// A vector of tables.
    fn tables(&self, t: Table, i: usize) -> Vec<Table> {
        let Some(p) = self.offset(t, i) else { return Vec::new() };
        let n = (self.u32(p) as usize).min(self.data.len().saturating_sub(p.saturating_add(4)) / 4).min(1 << 20);
        (0..n).filter_map(|k| {
            let q = p.checked_add(4)?.checked_add(k.checked_mul(4)?)?;
            self.table_at(q.checked_add(self.u32(q) as usize)?)
        }).collect()
    }
    /// A vector of 16-byte structs: (start, count), no more than fit in the metadata.
    fn structs(&self, t: Table, i: usize) -> (usize, usize) {
        let Some(p) = self.offset(t, i) else { return (0, 0) };
        let start = p.saturating_add(4);
        (start, (self.u32(p) as usize).min(self.data.len().saturating_sub(start) / 16))
    }
}

// ---------------------------------------------------------------------------------------------
// Schema

#[derive(Debug, Clone)]
pub enum Kind {
    Null,
    Int { bits: u32, signed: bool },
    Float { bits: u32 },
    Bool,
    Utf8 { large: bool },
    Binary { large: bool },
    FixedBinary(usize),
    Decimal { scale: i32, bits: u32 },
    Date { ms: bool },
    Time { bits: u32 },
    Timestamp,
    Duration,
    List { large: bool },
    FixedList(usize),
    Struct,
    Map,
    Other(String),
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub nullable: bool,
    pub kind: Kind,
    pub children: Vec<Field>,
    /// Dictionary id and the index type, for dictionary-encoded columns.
    pub dictionary: Option<(i64, Kind)>,
}

impl Field {
    pub fn type_name(&self) -> String {
        match &self.kind {
            Kind::Null => "null".into(),
            Kind::Int { bits, signed } => format!("{}int{bits}", if *signed { "" } else { "u" }),
            Kind::Float { bits } => match bits {
                16 => "float16".into(),
                32 => "float".into(),
                _ => "double".into(),
            },
            Kind::Bool => "bool".into(),
            Kind::Utf8 { .. } => "string".into(),
            Kind::Binary { .. } | Kind::FixedBinary(_) => "bytes".into(),
            Kind::Decimal { .. } => "decimal".into(),
            Kind::Date { .. } => "date".into(),
            Kind::Time { .. } => "time".into(),
            Kind::Timestamp => "timestamp".into(),
            Kind::Duration => "duration".into(),
            Kind::List { .. } | Kind::FixedList(_) => "list".into(),
            Kind::Struct => "struct".into(),
            Kind::Map => "map".into(),
            Kind::Other(s) => s.clone(),
        }
    }
}

/// `left` bounds the whole schema: FlatBuffers tables may share children, so a small file can
/// describe a tree that doubles at every level.
fn read_field(fb: &Fb, t: Table, depth: usize, left: &mut usize) -> Result<Field> {
    let name = fb.string(t, 0);
    let nullable = fb.byte(t, 1, 1) != 0;
    let type_type = fb.byte(t, 2, 0);
    let tt = fb.sub_table(t, 3);
    let kind = match (type_type, tt) {
        (1, _) => Kind::Null,
        (2, Some(x)) => Kind::Int { bits: fb.int(x, 0, 32) as u32, signed: fb.byte(x, 1, 1) != 0 },
        (3, Some(x)) => Kind::Float { bits: match fb.short(x, 0, 1) { 0 => 16, 1 => 32, _ => 64 } },
        (4, _) => Kind::Binary { large: false },
        (5, _) => Kind::Utf8 { large: false },
        (6, _) => Kind::Bool,
        (7, Some(x)) => Kind::Decimal { scale: fb.int(x, 1, 0), bits: fb.int(x, 2, 128) as u32 },
        (8, Some(x)) => Kind::Date { ms: fb.short(x, 0, 1) == 1 },
        (9, Some(x)) => Kind::Time { bits: fb.int(x, 1, 32) as u32 },
        (10, _) => Kind::Timestamp,
        (12, _) => Kind::List { large: false },
        (13, _) => Kind::Struct,
        (15, Some(x)) => Kind::FixedBinary(fb.int(x, 0, 0).max(0) as usize),
        (16, Some(x)) => Kind::FixedList(fb.int(x, 0, 0).max(0) as usize),
        (17, _) => Kind::Map,
        (18, _) => Kind::Duration,
        (19, _) => Kind::Binary { large: true },
        (20, _) => Kind::Utf8 { large: true },
        (21, _) => Kind::List { large: true },
        (11, _) => Kind::Other("interval".into()),
        (14, _) => Kind::Other("union".into()),
        (22, _) => Kind::Other("run-end encoded".into()),
        (k, _) => Kind::Other(format!("type {k}")),
    };
    let dictionary = fb.sub_table(t, 4).map(|d| {
        let id = fb.long(d, 0, 0);
        let idx = fb.sub_table(d, 1).map(|x| Kind::Int { bits: fb.int(x, 0, 32) as u32, signed: fb.byte(x, 1, 1) != 0 }).unwrap_or(Kind::Int { bits: 32, signed: true });
        (id, idx)
    });
    let tables = if depth >= 32 { Vec::new() } else { fb.tables(t, 5) };
    let cost = name.len() + tables.len() * std::mem::size_of::<Field>();
    *left = left.checked_sub(cost).ok_or_else(|| crate::Error::new("The Arrow schema describes too many fields"))?;
    let children = tables.into_iter().map(|c| read_field(fb, c, depth + 1, left)).collect::<Result<_>>()?;
    Ok(Field { name, nullable, kind, children, dictionary })
}

// ---------------------------------------------------------------------------------------------
// Batches

struct Batch<'a> {
    length: usize,
    nodes: Vec<(i64, i64)>,
    buffers: Vec<(usize, usize)>,
    body: &'a [u8],
    node_i: usize,
    buf_i: usize,
}

impl Batch<'_> {
    fn node(&mut self) -> (usize, usize) {
        let n = self.nodes.get(self.node_i).copied().unwrap_or((0, 0));
        self.node_i += 1;
        (n.0.max(0) as usize, n.1.max(0) as usize)
    }
    fn buffer(&mut self) -> &[u8] {
        let (off, len) = self.buffers.get(self.buf_i).copied().unwrap_or((0, 0));
        self.buf_i += 1;
        off.checked_add(len).and_then(|e| self.body.get(off..e)).unwrap_or(&[])
    }
}

fn bit(bits: &[u8], i: usize) -> bool {
    bits.get(i / 8).is_some_and(|b| b >> (i % 8) & 1 == 1)
}

fn validity(buf: &[u8], n: usize) -> Vec<bool> {
    if buf.is_empty() {
        vec![true; n]
    } else {
        (0..n).map(|i| bit(buf, i)).collect()
    }
}

fn offsets(buf: &[u8], large: bool, n: usize) -> Vec<usize> {
    (0..=n)
        .map(|i| if large { buf.get(i * 8..i * 8 + 8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize).unwrap_or(0) } else { buf.get(i * 4..i * 4 + 4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as usize).unwrap_or(0) })
        .collect()
}

/// About how many bytes a copy of `v` takes.
fn size_of(v: &Json) -> usize {
    32 + match v {
        Json::Str(s) => s.len(),
        Json::Array(items) => items.iter().map(size_of).sum(),
        Json::Object(entries) => entries.iter().map(|(k, v)| 24 + k.len() + size_of(v)).sum(),
        _ => 0,
    }
}

/// The items `from..to` of a list's child column, moved out of it. The format has every offset at
/// or after the one before (`done` is the furthest so far), so no item is wanted twice.
fn list_items(inner: &mut [Json], from: usize, to: usize, done: &mut usize) -> Result<Vec<Json>> {
    let to = to.min(inner.len());
    if from >= *done {
        *done = to.max(from);
        return Ok(inner.get_mut(from..to).unwrap_or(&mut []).iter_mut().map(std::mem::take).collect());
    }
    bail!("Arrow list offsets overlap or go backwards")
}

/// Decode one column (and its children) of a batch into `n` values.
fn column(field: &Field, b: &mut Batch, dicts: &[(i64, Vec<Json>)], depth: usize, budget: &mut Budget) -> Result<Vec<Json>> {
    if depth > 32 {
        bail!("Arrow schema is nested too deeply");
    }
    let (n, _nulls) = b.node();
    if n > 10_000_000 {
        bail!("Arrow column length {n} is unreasonably large");
    }
    budget.take(n, Budget::CELL)?;
    if let Some((id, idx)) = &field.dictionary {
        let valid = validity(b.buffer(), n);
        let data = b.buffer();
        let Kind::Int { bits, .. } = idx else { bail!("Bad dictionary index type") };
        let values = dicts.iter().find(|(k, _)| k == id).map(|(_, v)| v.as_slice()).unwrap_or(&[]);
        return (0..n)
            .map(|i| {
                if !valid[i] {
                    return Ok(Json::Null);
                }
                let k = int_at(data, *bits as usize, true, i) as usize;
                let Some(v) = values.get(k) else { return Ok(Json::Null) };
                if matches!(v, Json::Str(_) | Json::Array(_) | Json::Object(_)) {
                    budget.take(1, size_of(v))?;
                }
                Ok(v.clone())
            })
            .collect();
    }
    match &field.kind {
        Kind::Null => Ok(vec![Json::Null; n]),
        Kind::Bool => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            Ok((0..n).map(|i| if valid[i] { Json::Bool(bit(data, i)) } else { Json::Null }).collect())
        }
        Kind::Int { bits, signed } => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            Ok((0..n).map(|i| if valid[i] { Json::Int(int_at(data, *bits as usize, *signed, i)) } else { Json::Null }).collect())
        }
        Kind::Date { ms } => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            Ok((0..n)
                .map(|i| {
                    if !valid[i] {
                        return Json::Null;
                    }
                    let v = if *ms { int_at(data, 64, true, i) / 86_400_000 } else { int_at(data, 32, true, i) };
                    Json::Str(super::date_string(v))
                })
                .collect())
        }
        Kind::Time { bits } | Kind::Decimal { bits, .. } => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            let scale = if let Kind::Decimal { scale, .. } = field.kind { scale } else { 0 };
            Ok((0..n)
                .map(|i| {
                    if !valid[i] {
                        return Json::Null;
                    }
                    if *bits > 64 {
                        let w = (*bits / 8) as usize;
                        let lo = data.get(i * w..i * w + 8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).unwrap_or(0);
                        Json::Float(lo as f64 / 10f64.powi(scale))
                    } else {
                        let v = int_at(data, *bits as usize, true, i);
                        if scale != 0 {
                            Json::Float(v as f64 / 10f64.powi(scale))
                        } else {
                            Json::Int(v)
                        }
                    }
                })
                .collect())
        }
        Kind::Timestamp | Kind::Duration => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            Ok((0..n).map(|i| if valid[i] { Json::Int(int_at(data, 64, true, i)) } else { Json::Null }).collect())
        }
        Kind::Float { bits } => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            Ok((0..n)
                .map(|i| {
                    if !valid[i] {
                        return Json::Null;
                    }
                    let v = match bits {
                        16 => half(u16::from_le_bytes(data.get(i * 2..i * 2 + 2).map(|x| [x[0], x[1]]).unwrap_or([0, 0]))) as f64,
                        32 => data.get(i * 4..i * 4 + 4).map(|x| f32::from_le_bytes(x.try_into().unwrap()) as f64).unwrap_or(0.0),
                        _ => data.get(i * 8..i * 8 + 8).map(|x| f64::from_le_bytes(x.try_into().unwrap())).unwrap_or(0.0),
                    };
                    Json::Float(v)
                })
                .collect())
        }
        Kind::Utf8 { large } | Kind::Binary { large } => {
            let text = matches!(field.kind, Kind::Utf8 { .. });
            let valid = validity(b.buffer(), n);
            let offs = offsets(b.buffer(), *large, n);
            let data = b.buffer();
            (0..n)
                .map(|i| {
                    if !valid[i] {
                        return Ok(Json::Null);
                    }
                    let raw = data.get(offs[i]..offs[i + 1]).unwrap_or(&[]);
                    budget.take(1, raw.len())?;
                    Ok(if text {
                        Json::Str(String::from_utf8_lossy(raw).into_owned())
                    } else {
                        super::binary(raw)
                    })
                })
                .collect()
        }
        Kind::FixedBinary(w) => {
            let valid = validity(b.buffer(), n);
            let data = b.buffer();
            Ok((0..n).map(|i| if valid[i] { super::binary(data.get(i * w..(i + 1) * w).unwrap_or(&[])) } else { Json::Null }).collect())
        }
        Kind::List { .. } | Kind::Map => {
            let large = matches!(field.kind, Kind::List { large: true });
            let valid = validity(b.buffer(), n);
            let offs = offsets(b.buffer(), large, n);
            let Some(child) = field.children.first() else { bail!("A list column has no child") };
            let mut inner = column(child, b, dicts, depth + 1, budget)?;
            let mut done = 0;
            (0..n)
                .map(|i| {
                    if !valid[i] {
                        return Ok(Json::Null);
                    }
                    let items = list_items(&mut inner, offs[i], offs[i + 1], &mut done)?;
                    if matches!(field.kind, Kind::Map) {
                        // Entries are {key, value} structs; string keys become an object.
                        if items.iter().all(|e| e.get("key").and_then(Json::as_str).is_some()) {
                            return Ok(Json::Object(items.into_iter().map(|mut e| (e.get("key").and_then(Json::as_str).unwrap_or("").to_string(), e.remove("value").unwrap_or(Json::Null))).collect()));
                        }
                    }
                    Ok(Json::Array(items))
                })
                .collect()
        }
        Kind::FixedList(w) => {
            let valid = validity(b.buffer(), n);
            let Some(child) = field.children.first() else { bail!("A list column has no child") };
            let mut inner = column(child, b, dicts, depth + 1, budget)?;
            Ok((0..n).map(|i| if valid[i] { Json::Array(inner.get_mut(i * w..(i + 1) * w).unwrap_or(&mut []).iter_mut().map(std::mem::take).collect()) } else { Json::Null }).collect())
        }
        Kind::Struct => {
            let valid = validity(b.buffer(), n);
            let mut cols = Vec::new();
            for c in &field.children {
                budget.take(n, c.name.len())?;
                cols.push((c.name.clone(), column(c, b, dicts, depth + 1, budget)?));
            }
            Ok((0..n).map(|i| if valid[i] { row_of(&mut cols, i) } else { Json::Null }).collect())
        }
        Kind::Other(what) => bail!("Arrow columns of type {what} are not supported"),
    }
}

/// Row `i` of some columns, moved out of them.
fn row_of(cols: &mut [(String, Vec<Json>)], i: usize) -> Json {
    Json::Object(cols.iter_mut().map(|(k, v)| (k.clone(), v.get_mut(i).map(std::mem::take).unwrap_or(Json::Null))).collect())
}

fn int_at(data: &[u8], bits: usize, signed: bool, i: usize) -> i64 {
    let w = bits / 8;
    let Some(b) = data.get(i * w..(i + 1) * w) else { return 0 };
    match (bits, signed) {
        (8, true) => b[0] as i8 as i64,
        (8, false) => b[0] as i64,
        (16, true) => i16::from_le_bytes([b[0], b[1]]) as i64,
        (16, false) => u16::from_le_bytes([b[0], b[1]]) as i64,
        (32, true) => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64,
        (32, false) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64,
        (64, _) => i64::from_le_bytes(b.try_into().unwrap()),
        _ => 0,
    }
}

fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp as i32 - 15),
    }
}

// ---------------------------------------------------------------------------------------------
// File

pub struct ArrowFile {
    file: File,
    pub path: std::path::PathBuf,
    pub size: u64,
    pub fields: Vec<Field>,
    /// (metadata offset, metadata length, body length) of each record batch.
    pub batches: Vec<(u64, usize, usize)>,
    pub metadata: Vec<(String, String)>,
    dictionaries: Vec<(i64, Vec<Json>)>,
    /// Row counts per batch, known after a scan of the batch headers.
    pub batch_rows: Vec<usize>,
}

fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    if offset.checked_add(len as u64).is_none_or(|end| file.metadata().is_ok_and(|m| end > m.len())) {
        bail!("The Arrow file ends early");
    }
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buf).map_err(|_| crate::Error::new("The Arrow file ends early"))?;
    Ok(buf)
}

/// One IPC message at `pos`: (metadata bytes, body length, position after the body).
fn message(file: &mut File, pos: u64, size: u64) -> Result<Option<(Vec<u8>, usize, u64)>> {
    if pos + 8 > size {
        return Ok(None);
    }
    let head = read_at(file, pos, 8)?;
    let mut p = pos;
    let mut len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    if len == 0xffff_ffff {
        len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        p += 8;
    } else {
        p += 4;
    }
    if len == 0 {
        return Ok(None);
    }
    let meta = read_at(file, p, len as usize)?;
    p += len as u64;
    let fb = Fb { data: &meta };
    let Some(root) = fb.root() else { bail!("Bad Arrow message") };
    let body = fb.long(root, 3, 0).max(0) as usize;
    Ok(Some((meta, body, p + body as u64)))
}

impl ArrowFile {
    pub fn open(path: &Path) -> Result<ArrowFile> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        if size < 8 {
            bail!("Too small to be an Arrow file");
        }
        let head = read_at(&mut file, 0, 8)?;
        if &head[..4] == b"FEA1" {
            bail!("This is a Feather v1 file; save it as Feather v2 (Arrow IPC) to open it here");
        }
        let mut pos = if &head[..6] == b"ARROW1" { 8 } else { 0 };
        let mut fields = Vec::new();
        let mut metadata = Vec::new();
        let mut batches = Vec::new();
        let mut dictionaries = Vec::new();
        let mut dict_messages = Vec::new();
        while let Some((meta, body, next)) = message(&mut file, pos, size)? {
            let fb = Fb { data: &meta };
            let Some(root) = fb.root() else { break };
            let kind = fb.byte(root, 1, 0);
            match kind {
                1 => {
                    if let Some(schema) = fb.sub_table(root, 2) {
                        // 256 MB of field descriptions, plus a share for schemas that really are that large.
                        let mut left = (256usize << 20).saturating_add(meta.len().saturating_mul(16));
                        fields = fb.tables(schema, 1).into_iter().map(|t| read_field(&fb, t, 0, &mut left)).collect::<Result<_>>()?;
                        metadata = fb.tables(schema, 2).into_iter().map(|kv| (fb.string(kv, 0), fb.string(kv, 1))).collect();
                    }
                }
                2 => dict_messages.push((meta.clone(), next - body as u64, body)),
                3 => batches.push((pos, meta.len(), body)),
                _ => {}
            }
            pos = next;
            if pos >= size {
                break;
            }
        }
        if fields.is_empty() {
            bail!("No Arrow schema found");
        }
        // Dictionaries: each holds the values for one field id.
        let mut budget = Budget::new(size);
        for (meta, body_pos, body_len) in dict_messages {
            let fb = Fb { data: &meta };
            let Some(root) = fb.root() else { continue };
            let Some(d) = fb.sub_table(root, 2) else { continue };
            let id = fb.long(d, 0, 0);
            let Some(rb) = fb.sub_table(d, 1) else { continue };
            let Some(field) = find_dict_field(&fields, id) else { continue };
            let plain = Field { dictionary: None, ..field.clone() };
            let (body, buffers) = read_body(&mut file, body_pos, body_len, &fb, rb)?;
            let mut batch = make_batch(&fb, rb, &body, buffers);
            let values = column(&plain, &mut batch, &dictionaries, 0, &mut budget)?;
            if fb.byte(d, 2, 0) != 0 {
                if let Some(slot) = dictionaries.iter_mut().find(|(k, _)| *k == id) {
                    slot.1.extend(values);
                    continue;
                }
            }
            dictionaries.retain(|(k, _)| *k != id);
            dictionaries.push((id, values));
        }
        let mut out = ArrowFile { file, path: path.to_path_buf(), size, fields, batches, metadata, dictionaries, batch_rows: Vec::new() };
        out.batch_rows = (0..out.batches.len()).map(|i| out.batch_length(i).unwrap_or(0)).collect();
        Ok(out)
    }

    pub fn num_rows(&self) -> usize {
        self.batch_rows.iter().fold(0, |a, &n| a.saturating_add(n))
    }

    fn batch_length(&mut self, i: usize) -> Result<usize> {
        let (pos, _, _) = self.batches[i];
        let Some((meta, _, _)) = message(&mut self.file, pos, self.size)? else { return Ok(0) };
        let fb = Fb { data: &meta };
        let Some(root) = fb.root() else { return Ok(0) };
        let Some(rb) = fb.sub_table(root, 2) else { return Ok(0) };
        Ok(fb.long(rb, 0, 0).max(0) as usize)
    }

    /// Read every row of one record batch.
    pub fn read_batch(&mut self, i: usize) -> Result<Vec<Json>> {
        let Some(&(pos, _, _)) = self.batches.get(i) else { bail!("No batch {i}") };
        let Some((meta, body_len, next)) = message(&mut self.file, pos, self.size)? else { bail!("Batch {i} is missing") };
        let fb = Fb { data: &meta };
        let Some(root) = fb.root() else { bail!("Bad batch") };
        let Some(rb) = fb.sub_table(root, 2) else { bail!("Bad batch") };
        let (body, buffers) = read_body(&mut self.file, next - body_len as u64, body_len, &fb, rb)?;
        let mut batch = make_batch(&fb, rb, &body, buffers);
        let n = batch.length;
        let mut budget = Budget::new(body_len as u64);
        let mut cols = Vec::new();
        for f in &self.fields {
            // Rows repeat every name, also of columns shorter than the batch says it is.
            budget.take(n, 64 + f.name.len())?;
            cols.push((f.name.clone(), column(f, &mut batch, &self.dictionaries, 0, &mut budget)?));
        }
        Ok((0..n).map(|r| row_of(&mut cols, r)).collect())
    }
}

fn find_dict_field(fields: &[Field], id: i64) -> Option<&Field> {
    for f in fields {
        if f.dictionary.as_ref().is_some_and(|(k, _)| *k == id) {
            return Some(f);
        }
        if let Some(c) = find_dict_field(&f.children, id) {
            return Some(c);
        }
    }
    None
}

/// The body bytes of a batch and its buffers as (offset, length), with compressed buffers
/// expanded (LZ4) and laid out back to back.
fn read_body(file: &mut File, pos: u64, len: usize, fb: &Fb, rb: Table) -> Result<(Vec<u8>, Vec<(usize, usize)>)> {
    let raw = read_at(file, pos, len)?;
    let (start, n) = fb.structs(rb, 2);
    let stored: Vec<(usize, usize)> = (0..n).map(|k| (fb.i64(start + k * 16).max(0) as usize, fb.i64(start + k * 16 + 8).max(0) as usize)).collect();
    let Some(comp) = fb.sub_table(rb, 3) else { return Ok((raw, stored)) };
    if fb.byte(comp, 0, 0) == 1 {
        bail!("This Arrow file is compressed with ZSTD, which ModelDive cannot read yet. Re-save it uncompressed or with LZ4.");
    }
    // Each buffer: int64 uncompressed length (-1 = stored as is) then an LZ4 frame.
    let mut out = Vec::new();
    let mut buffers = Vec::with_capacity(n.min(1 << 16));
    let limit = (2usize << 30).saturating_add(raw.len().saturating_mul(16));
    for (off, blen) in stored {
        let Some(buf) = raw.get(off..off.saturating_add(blen)) else { bail!("A buffer runs past the body") };
        let data = if buf.len() < 8 {
            buf.to_vec()
        } else {
            let un = i64::from_le_bytes(buf[..8].try_into().unwrap());
            if un < 0 { buf[8..].to_vec() } else { compress::lz4_frame_max(&buf[8..], limit.saturating_sub(out.len()))? }
        };
        if data.len() > limit.saturating_sub(out.len()) {
            bail!("This Arrow batch decompresses to more than ModelDive holds in memory at once");
        }
        buffers.push((out.len(), data.len()));
        out.extend_from_slice(&data);
        while out.len() % 8 != 0 {
            out.push(0);
        }
    }
    Ok((out, buffers))
}

fn make_batch<'a>(fb: &Fb, rb: Table, body: &'a [u8], buffers: Vec<(usize, usize)>) -> Batch<'a> {
    let length = fb.long(rb, 0, 0).max(0) as usize;
    let (ns, nn) = fb.structs(rb, 1);
    let nodes = (0..nn).map(|k| (fb.i64(ns + k * 16), fb.i64(ns + k * 16 + 8))).collect();
    Batch { length, nodes, buffers, body, node_i: 0, buf_i: 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, kind: Kind, children: Vec<Field>) -> Field {
        Field { name: name.into(), nullable: true, kind, children, dictionary: None }
    }

    fn i32s(v: &[i32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// A list<int32> column with these offsets over ten child values.
    fn list(offs: &[i32]) -> Result<Vec<Json>> {
        let (o, c) = (i32s(offs), i32s(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]));
        let body = [o.clone(), c.clone()].concat();
        let mut b = Batch { length: offs.len() - 1, nodes: vec![(offs.len() as i64 - 1, 0), (10, 0)], buffers: vec![(0, 0), (0, o.len()), (0, 0), (o.len(), c.len())], body: &body, node_i: 0, buf_i: 0 };
        let f = field("l", Kind::List { large: false }, vec![field("item", Kind::Int { bits: 32, signed: true }, vec![])]);
        column(&f, &mut b, &[], 0, &mut Budget::new(0))
    }

    #[test]
    fn list_offsets_are_followed_once() {
        let v = list(&[0, 2, 2, 5]).unwrap();
        assert_eq!(v.iter().map(Json::to_compact).collect::<Vec<_>>(), ["[0,1]", "[]", "[2,3,4]"]);
        // Every row asking for the whole child again.
        assert!(list(&[0, 10, 0, 10, 0, 10]).is_err());
    }

    #[test]
    fn columns_without_data_are_bounded() {
        // 100 null columns of 10 million rows each: 40 GB of cells from no bytes at all.
        let f = field("s", Kind::Struct, (0..100).map(|i| field(&format!("c{i}"), Kind::Null, vec![])).collect());
        let mut b = Batch { length: 10_000_000, nodes: vec![(10_000_000, 0); 101], buffers: vec![], body: &[], node_i: 0, buf_i: 0 };
        assert!(column(&f, &mut b, &[], 0, &mut Budget::new(0)).unwrap_err().to_string().contains("expands"));
        let mut b = Batch { length: 1000, nodes: vec![(1000, 0); 101], buffers: vec![], body: &[], node_i: 0, buf_i: 0 };
        assert_eq!(column(&f, &mut b, &[], 0, &mut Budget::new(0)).unwrap().len(), 1000);
    }

    #[test]
    fn a_schema_that_shares_children_is_refused() {
        // Each table is a struct field whose two children are both the next table: 2^30 fields.
        // vtable: size 16, table 12, fields: name -, nullable -, type_type at 4, type -, dict -, children at 8.
        let mut data = vec![0u8; 0];
        data.extend([16u16, 12, 0, 0, 4, 0, 0, 8].iter().flat_map(|v| v.to_le_bytes()));
        let table = |k: usize| 16 + k * 24;
        for k in 0..31 {
            let at = table(k);
            data.extend((at as i32).to_le_bytes()); // vtable at 0
            data.extend([13, 0, 0, 0]);
            data.extend(4u32.to_le_bytes()); // vector right after the table
            data.extend(if k == 30 { 0u32 } else { 2 }.to_le_bytes());
            data.extend((table(k + 1) - (at + 16)).to_le_bytes()[..4].iter());
            data.extend((table(k + 1) - (at + 20)).to_le_bytes()[..4].iter());
        }
        let fb = Fb { data: &data };
        assert!(read_field(&fb, fb.table_at(table(0)).unwrap(), 0, &mut (16 << 20)).is_err());
        assert_eq!(read_field(&fb, fb.table_at(table(20)).unwrap(), 0, &mut (16 << 20)).unwrap().children.len(), 2);
    }
}
