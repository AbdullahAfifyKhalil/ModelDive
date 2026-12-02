//! Writers for training-ready files: Parquet (one row group per chunk, PLAIN, uncompressed,
//! optional columns with definition levels), the Arrow IPC file format (Feather v2; one record
//! batch per chunk), and WebDataset tar shards (`key.json` per row plus each file column's file).
//! Every writer appends chunk by chunk, so a streamed recipe never holds the whole output.

use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

use super::frame::{Data, Frame};
use crate::{bail, Error, Json, Result};

// ---------------------------------------------------------------- thrift compact

#[derive(Default)]
struct Thrift {
    out: Vec<u8>,
    last: Vec<i16>,
}

impl Thrift {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.out.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.out.push(v as u8);
    }
    fn zigzag(&mut self, v: i64) {
        self.varint(((v << 1) ^ (v >> 63)) as u64);
    }
    fn field(&mut self, id: i16, ty: u8) {
        let last = *self.last.last().expect("in a struct");
        let d = id - last;
        if d > 0 && d <= 15 {
            self.out.push(((d as u8) << 4) | ty);
        } else {
            self.out.push(ty);
            self.zigzag(id as i64);
        }
        *self.last.last_mut().expect("in a struct") = id;
    }
    fn begin(&mut self) {
        self.last.push(0);
    }
    fn end(&mut self) {
        self.out.push(0);
        self.last.pop();
    }
    fn i32(&mut self, id: i16, v: i32) {
        self.field(id, 5);
        self.zigzag(v as i64);
    }
    fn i64(&mut self, id: i16, v: i64) {
        self.field(id, 6);
        self.zigzag(v);
    }
    fn bool(&mut self, id: i16, v: bool) {
        self.field(id, if v { 1 } else { 2 });
    }
    fn bin(&mut self, id: i16, v: &[u8]) {
        self.field(id, 8);
        self.varint(v.len() as u64);
        self.out.extend_from_slice(v);
    }
    fn strukt(&mut self, id: i16) {
        self.field(id, 12);
        self.begin();
    }
    fn list(&mut self, id: i16, elem: u8, n: usize) {
        self.field(id, 9);
        if n < 15 {
            self.out.push(((n as u8) << 4) | elem);
        } else {
            self.out.push(0xf0 | elem);
            self.varint(n as u64);
        }
    }
}

// ---------------------------------------------------------------- parquet

#[derive(Clone, Copy, PartialEq)]
enum PType {
    Double,
    Text,
    Bool,
    Micros,
}

fn ptype(d: &Data) -> PType {
    match d {
        Data::Num(_) => PType::Double,
        Data::Str(_) => PType::Text,
        Data::Bool(_) => PType::Bool,
        Data::Time(_) => PType::Micros,
    }
}

struct ChunkMeta {
    offset: u64,
    size: u64,
    values: u64,
}

pub struct ParquetSink {
    file: std::io::BufWriter<std::fs::File>,
    pos: u64,
    schema: Option<Vec<(String, PType)>>,
    groups: Vec<(u64, Vec<ChunkMeta>)>,
    pub rows: u64,
}

fn def_levels(valid: &[bool]) -> Vec<u8> {
    // RLE / bit-packed hybrid, one bit-packed run of bit width 1, with its 4-byte length.
    let groups = valid.len().div_ceil(8);
    let mut body = Vec::new();
    let mut h = ((groups as u64) << 1) | 1;
    while h >= 0x80 {
        body.push((h as u8) | 0x80);
        h >>= 7;
    }
    body.push(h as u8);
    for g in 0..groups {
        let mut b = 0u8;
        for k in 0..8 {
            if valid.get(g * 8 + k).copied().unwrap_or(false) {
                b |= 1 << k;
            }
        }
        body.push(b);
    }
    let mut out = (body.len() as u32).to_le_bytes().to_vec();
    out.extend(body);
    out
}

fn page_values(d: &Data) -> (Vec<bool>, Vec<u8>) {
    let n = d.len();
    let valid: Vec<bool> = (0..n).map(|i| !d.is_null(i)).collect();
    let mut v = Vec::new();
    match d {
        Data::Num(x) => x.iter().filter(|a| !a.is_nan()).for_each(|a| v.extend_from_slice(&a.to_le_bytes())),
        Data::Time(x) => x.iter().filter(|a| !a.is_nan()).for_each(|a| v.extend_from_slice(&((a * 1e6).round() as i64).to_le_bytes())),
        Data::Str(x) => x.iter().flatten().for_each(|s| {
            v.extend_from_slice(&(s.len() as u32).to_le_bytes());
            v.extend_from_slice(s.as_bytes());
        }),
        Data::Bool(x) => {
            let b: Vec<bool> = x.iter().flatten().copied().collect();
            for g in b.chunks(8) {
                v.push(g.iter().enumerate().fold(0u8, |a, (k, &t)| a | (u8::from(t) << k)));
            }
        }
    }
    (valid, v)
}

impl ParquetSink {
    pub fn create(path: &Path) -> Result<ParquetSink> {
        let f = std::fs::File::create(path).map_err(|e| Error::new(format!("Could not create {}: {e}", path.display())))?;
        let mut file = std::io::BufWriter::with_capacity(1 << 20, f);
        file.write_all(b"PAR1")?;
        Ok(ParquetSink { file, pos: 4, schema: None, groups: Vec::new(), rows: 0 })
    }

    pub fn write(&mut self, f: &Frame) -> Result<()> {
        let sch: Vec<(String, PType)> = f.cols.iter().map(|c| (c.name.clone(), ptype(&c.data))).collect();
        match &self.schema {
            None => self.schema = Some(sch.clone()),
            Some(s) if s.iter().map(|x| &x.0).ne(sch.iter().map(|x| &x.0)) => bail!("The columns changed between chunks; Parquet needs one schema"),
            _ => {}
        }
        let want = self.schema.clone().unwrap_or_default();
        let mut metas = Vec::new();
        for (c, (_, t)) in f.cols.iter().zip(&want) {
            // A chunk whose type differs from the file's (all-missing text, say) is written as
            // the file's type.
            let data = if ptype(&c.data) == *t { c.data.clone() } else { coerce(&c.data, *t) };
            let (valid, vals) = page_values(&data);
            let mut page = def_levels(&valid);
            page.extend(vals);
            let mut h = Thrift::default();
            h.begin();
            h.i32(1, 0);
            h.i32(2, page.len() as i32);
            h.i32(3, page.len() as i32);
            h.strukt(5);
            h.i32(1, valid.len() as i32);
            h.i32(2, 0);
            h.i32(3, 3);
            h.i32(4, 3);
            h.end();
            h.end();
            let offset = self.pos;
            self.file.write_all(&h.out)?;
            self.file.write_all(&page)?;
            let size = (h.out.len() + page.len()) as u64;
            self.pos += size;
            metas.push(ChunkMeta { offset, size, values: valid.len() as u64 });
        }
        self.groups.push((f.rows() as u64, metas));
        self.rows += f.rows() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        let schema = self.schema.clone().unwrap_or_default();
        let mut t = Thrift::default();
        t.begin();
        t.i32(1, 1);
        t.list(2, 12, schema.len() + 1);
        t.begin();
        t.bin(4, b"schema");
        t.i32(5, schema.len() as i32);
        t.end();
        for (name, ty) in &schema {
            t.begin();
            t.i32(1, match ty { PType::Double => 5, PType::Text => 6, PType::Bool => 0, PType::Micros => 2 });
            t.i32(3, 1);
            t.bin(4, name.as_bytes());
            match ty {
                PType::Text => {
                    t.i32(6, 0);
                    t.strukt(10);
                    t.strukt(1);
                    t.end();
                    t.end();
                }
                PType::Micros => {
                    t.i32(6, 10);
                    t.strukt(10);
                    t.strukt(8);
                    t.bool(1, true);
                    t.strukt(2);
                    t.strukt(2);
                    t.end();
                    t.end();
                    t.end();
                    t.end();
                }
                _ => {}
            }
            t.end();
        }
        t.i64(3, self.rows as i64);
        t.list(4, 12, self.groups.len());
        for (rows, metas) in &self.groups {
            t.begin();
            t.list(1, 12, metas.len());
            for (m, (name, ty)) in metas.iter().zip(&schema) {
                t.begin();
                t.i64(2, m.offset as i64);
                t.strukt(3);
                t.i32(1, match ty { PType::Double => 5, PType::Text => 6, PType::Bool => 0, PType::Micros => 2 });
                t.list(2, 5, 2);
                t.zigzag(0);
                t.zigzag(3);
                t.list(3, 8, 1);
                t.varint(name.len() as u64);
                t.out.extend_from_slice(name.as_bytes());
                t.i32(4, 0);
                t.i64(5, m.values as i64);
                t.i64(6, m.size as i64);
                t.i64(7, m.size as i64);
                t.i64(9, m.offset as i64);
                t.end();
                t.end();
            }
            t.i64(2, metas.iter().map(|m| m.size).sum::<u64>() as i64);
            t.i64(3, *rows as i64);
            t.end();
        }
        t.bin(6, b"ModelDive data toolkit");
        t.end();
        self.file.write_all(&t.out)?;
        self.file.write_all(&(t.out.len() as u32).to_le_bytes())?;
        self.file.write_all(b"PAR1")?;
        self.file.flush()?;
        Ok(self.rows)
    }
}

fn coerce(d: &Data, t: PType) -> Data {
    let n = d.len();
    match t {
        PType::Double => Data::Num(d.to_f64()),
        PType::Micros => Data::Time(d.to_f64()),
        PType::Text => Data::Str(d.to_text()),
        PType::Bool => Data::Bool((0..n).map(|i| d.cell(i).text().parse().ok()).collect()),
    }
}

// ---------------------------------------------------------------- flatbuffers (forward builder)

/// A flatbuffer value laid out front to back: children always follow the offset to them.
enum Fb {
    /// Fields by slot: `None` absent.
    Table(Vec<Option<Fb>>),
    Str(String),
    /// Vector of tables (or strings).
    Vec(Vec<Fb>),
    /// Vector of fixed-size structs (`align`, raw bytes of each).
    Structs(usize, Vec<Vec<u8>>),
    /// Inline scalars.
    U8(u8),
    Bool(bool),
    I16(i16),
    I64(i64),
}

impl Fb {
    fn inline_size(&self) -> usize {
        match self {
            Fb::U8(_) | Fb::Bool(_) => 1,
            Fb::I16(_) => 2,
            Fb::I64(_) => 8,
            _ => 4,
        }
    }
}

fn pad_to(b: &mut Vec<u8>, a: usize) {
    while !b.len().is_multiple_of(a) {
        b.push(0);
    }
}

fn put(b: &mut Vec<u8>, v: Fb) -> usize {
    match v {
        Fb::Table(fields) => {
            // vtable, then the table (vtable before → positive soffset).
            let mut layout = Vec::new(); // (slot, offset in table)
            let mut size = 4usize;
            for (slot, f) in fields.iter().enumerate() {
                if let Some(f) = f {
                    let s = f.inline_size();
                    size = size.div_ceil(s) * s;
                    layout.push((slot, size));
                    size += s;
                }
            }
            let tsize = size.div_ceil(8) * 8;
            pad_to(b, 2);
            let vt = b.len();
            b.extend_from_slice(&((4 + 2 * fields.len()) as u16).to_le_bytes());
            b.extend_from_slice(&(tsize as u16).to_le_bytes());
            for slot in 0..fields.len() {
                let off = layout.iter().find(|l| l.0 == slot).map_or(0, |l| l.1);
                b.extend_from_slice(&(off as u16).to_le_bytes());
            }
            pad_to(b, 8);
            let tp = b.len();
            b.extend_from_slice(&((tp - vt) as i32).to_le_bytes());
            b.resize(tp + tsize, 0);
            let mut later = Vec::new();
            for (slot, f) in fields.into_iter().enumerate() {
                let Some(f) = f else { continue };
                let at = tp + layout.iter().find(|l| l.0 == slot).map_or(0, |l| l.1);
                match f {
                    Fb::U8(v) => b[at] = v,
                    Fb::Bool(v) => b[at] = u8::from(v),
                    Fb::I16(v) => b[at..at + 2].copy_from_slice(&v.to_le_bytes()),
                    Fb::I64(v) => b[at..at + 8].copy_from_slice(&v.to_le_bytes()),
                    child => later.push((at, child)),
                }
            }
            for (at, child) in later {
                let cp = put(b, child);
                b[at..at + 4].copy_from_slice(&((cp - at) as u32).to_le_bytes());
            }
            tp
        }
        Fb::Str(s) => {
            pad_to(b, 4);
            let p = b.len();
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
            b.push(0);
            p
        }
        Fb::Vec(items) => {
            pad_to(b, 4);
            let p = b.len();
            b.extend_from_slice(&(items.len() as u32).to_le_bytes());
            let slots: Vec<usize> = (0..items.len()).map(|i| p + 4 + 4 * i).collect();
            b.resize(p + 4 + 4 * items.len(), 0);
            for (at, it) in slots.into_iter().zip(items) {
                let cp = put(b, it);
                b[at..at + 4].copy_from_slice(&((cp - at) as u32).to_le_bytes());
            }
            p
        }
        Fb::Structs(align, items) => {
            while !(b.len() + 4).is_multiple_of(align.max(4)) {
                b.push(0);
            }
            let p = b.len();
            b.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for it in items {
                b.extend_from_slice(&it);
            }
            p
        }
        _ => unreachable!("scalars are inline"),
    }
}

/// A finished buffer: root offset, then the root table.
fn finish_fb(root: Fb) -> Vec<u8> {
    let mut b = vec![0u8; 8];
    let p = put(&mut b, root);
    b[0..4].copy_from_slice(&(p as u32).to_le_bytes());
    pad_to(&mut b, 8);
    b
}

// ---------------------------------------------------------------- arrow IPC

fn arrow_field(name: &str, t: PType) -> Fb {
    let (tt, ty) = match t {
        PType::Double => (3u8, Fb::Table(vec![Some(Fb::I16(2))])),
        PType::Text => (5, Fb::Table(vec![])),
        PType::Bool => (6, Fb::Table(vec![])),
        PType::Micros => (10, Fb::Table(vec![Some(Fb::I16(2)), Some(Fb::Str("UTC".into()))])),
    };
    Fb::Table(vec![Some(Fb::Str(name.into())), Some(Fb::Bool(true)), Some(Fb::U8(tt)), Some(ty), None, Some(Fb::Vec(vec![]))])
}

fn arrow_schema(s: &[(String, PType)]) -> Fb {
    Fb::Table(vec![Some(Fb::I16(0)), Some(Fb::Vec(s.iter().map(|(n, t)| arrow_field(n, *t)).collect()))])
}

pub struct ArrowSink {
    file: std::io::BufWriter<std::fs::File>,
    pos: u64,
    schema: Option<Vec<(String, PType)>>,
    blocks: Vec<(u64, u32, u64)>,
    pub rows: u64,
}

fn bitmap(bits: &[bool]) -> Vec<u8> {
    let mut v = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            v[i / 8] |= 1 << (i % 8);
        }
    }
    v
}

impl ArrowSink {
    pub fn create(path: &Path) -> Result<ArrowSink> {
        let f = std::fs::File::create(path).map_err(|e| Error::new(format!("Could not create {}: {e}", path.display())))?;
        let mut file = std::io::BufWriter::with_capacity(1 << 20, f);
        file.write_all(b"ARROW1\0\0")?;
        Ok(ArrowSink { file, pos: 8, schema: None, blocks: Vec::new(), rows: 0 })
    }

    fn message(&mut self, header_type: u8, header: Fb, body: &[u8]) -> Result<(u64, u32)> {
        let meta = finish_fb(Fb::Table(vec![Some(Fb::I16(4)), Some(Fb::U8(header_type)), Some(header), Some(Fb::I64(body.len() as i64))]));
        let start = self.pos;
        self.file.write_all(&0xffff_ffffu32.to_le_bytes())?;
        self.file.write_all(&(meta.len() as u32).to_le_bytes())?;
        self.file.write_all(&meta)?;
        self.file.write_all(body)?;
        let mlen = 8 + meta.len() as u32;
        self.pos += mlen as u64 + body.len() as u64;
        Ok((start, mlen))
    }

    pub fn write(&mut self, f: &Frame) -> Result<()> {
        if self.schema.is_none() {
            let s: Vec<(String, PType)> = f.cols.iter().map(|c| (c.name.clone(), ptype(&c.data))).collect();
            self.message(1, arrow_schema(&s), &[])?;
            self.schema = Some(s);
        }
        let schema = self.schema.clone().unwrap_or_default();
        if schema.len() != f.cols.len() {
            bail!("The columns changed between chunks; Arrow needs one schema");
        }
        let n = f.rows();
        let mut body = Vec::new();
        let mut nodes = Vec::new();
        let mut bufs = Vec::new();
        let mut push = |body: &mut Vec<u8>, data: &[u8]| {
            let off = body.len();
            body.extend_from_slice(data);
            pad_to(body, 8);
            let mut s = (off as i64).to_le_bytes().to_vec();
            s.extend_from_slice(&(data.len() as i64).to_le_bytes());
            bufs.push(s);
        };
        for (c, (_, t)) in f.cols.iter().zip(&schema) {
            let data = if ptype(&c.data) == *t { c.data.clone() } else { coerce(&c.data, *t) };
            let valid: Vec<bool> = (0..n).map(|i| !data.is_null(i)).collect();
            let nulls = valid.iter().filter(|v| !**v).count();
            let mut node = (n as i64).to_le_bytes().to_vec();
            node.extend_from_slice(&(nulls as i64).to_le_bytes());
            nodes.push(node);
            push(&mut body, &bitmap(&valid));
            match &data {
                Data::Num(x) => push(&mut body, &x.iter().flat_map(|a| if a.is_nan() { 0f64 } else { *a }.to_le_bytes()).collect::<Vec<u8>>()),
                Data::Time(x) => push(&mut body, &x.iter().flat_map(|a| if a.is_nan() { 0i64 } else { (a * 1e6).round() as i64 }.to_le_bytes()).collect::<Vec<u8>>()),
                Data::Bool(x) => push(&mut body, &bitmap(&x.iter().map(|v| v.unwrap_or(false)).collect::<Vec<_>>())),
                Data::Str(x) => {
                    let mut offs = vec![0i32];
                    let mut bytes = Vec::new();
                    for s in x {
                        if let Some(s) = s {
                            bytes.extend_from_slice(s.as_bytes());
                        }
                        offs.push(bytes.len() as i32);
                    }
                    push(&mut body, &offs.iter().flat_map(|o| o.to_le_bytes()).collect::<Vec<u8>>());
                    push(&mut body, &bytes);
                }
            }
        }
        let header = Fb::Table(vec![Some(Fb::I64(n as i64)), Some(Fb::Structs(8, nodes)), Some(Fb::Structs(8, bufs))]);
        let (start, mlen) = self.message(3, header, &body)?;
        self.blocks.push((start, mlen, body.len() as u64));
        self.rows += n as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        if self.schema.is_none() {
            self.message(1, arrow_schema(&[]), &[])?;
            self.schema = Some(Vec::new());
        }
        // End-of-stream marker, then the footer.
        self.file.write_all(&0xffff_ffffu32.to_le_bytes())?;
        self.file.write_all(&0u32.to_le_bytes())?;
        let blocks: Vec<Vec<u8>> = self.blocks.iter().map(|(o, m, b)| {
            let mut s = (*o as i64).to_le_bytes().to_vec();
            s.extend_from_slice(&(*m as i32).to_le_bytes());
            s.extend_from_slice(&[0; 4]);
            s.extend_from_slice(&(*b as i64).to_le_bytes());
            s
        }).collect();
        let footer = finish_fb(Fb::Table(vec![Some(Fb::I16(4)), Some(arrow_schema(self.schema.as_deref().unwrap_or(&[]))), Some(Fb::Structs(8, vec![])), Some(Fb::Structs(8, blocks))]));
        self.file.write_all(&footer)?;
        self.file.write_all(&(footer.len() as u32).to_le_bytes())?;
        self.file.write_all(b"ARROW1")?;
        self.file.flush()?;
        Ok(self.rows)
    }
}

// ---------------------------------------------------------------- webdataset

fn tar_header(name: &str, size: u64) -> [u8; 512] {
    let mut h = [0u8; 512];
    let nb = name.as_bytes();
    h[..nb.len().min(100)].copy_from_slice(&nb[..nb.len().min(100)]);
    let oct = |h: &mut [u8; 512], at: usize, len: usize, v: u64| {
        let s = format!("{:0w$o}", v, w = len - 1);
        h[at..at + len - 1].copy_from_slice(s.as_bytes());
    };
    oct(&mut h, 100, 8, 0o644);
    oct(&mut h, 108, 8, 0);
    oct(&mut h, 116, 8, 0);
    oct(&mut h, 124, 12, size);
    oct(&mut h, 136, 12, 0);
    h[148..156].copy_from_slice(b"        ");
    h[156] = b'0';
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    let sum: u32 = h.iter().map(|&b| b as u32).sum();
    let s = format!("{:06o}\0 ", sum);
    h[148..156].copy_from_slice(s.as_bytes());
    h
}

/// WebDataset shards `stem-000000.tar`, … of at most `per_shard` samples: each row is
/// `{key}.json`, plus `{key}.{ext}` for every column in `files` (paths, read relative to `base`).
pub struct WdsSink {
    dir: PathBuf,
    stem: String,
    per_shard: usize,
    files: Vec<String>,
    base: Option<PathBuf>,
    cur: Option<std::io::BufWriter<std::fs::File>>,
    in_shard: usize,
    pub shards: Vec<PathBuf>,
    pub rows: u64,
}

impl WdsSink {
    pub fn create(path: &Path, per_shard: usize, files: Vec<String>, base: Option<PathBuf>) -> Result<WdsSink> {
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("data");
        let stem = name.trim_end_matches(".tar").trim_end_matches("-%06d").trim_end_matches("{000000}").to_string();
        Ok(WdsSink { dir, stem, per_shard: per_shard.max(1), files, base, cur: None, in_shard: 0, shards: Vec::new(), rows: 0 })
    }

    fn entry(&mut self, name: &str, data: &[u8]) -> Result<()> {
        if self.cur.is_none() {
            let p = self.dir.join(format!("{}-{:06}.tar", self.stem, self.shards.len()));
            let f = std::fs::File::create(&p).map_err(|e| Error::new(format!("Could not create {}: {e}", p.display())))?;
            self.cur = Some(std::io::BufWriter::new(f));
            self.shards.push(p);
        }
        let w = self.cur.as_mut().expect("open");
        w.write_all(&tar_header(name, data.len() as u64))?;
        w.write_all(data)?;
        let pad = (512 - data.len() % 512) % 512;
        w.write_all(&vec![0u8; pad])?;
        Ok(())
    }

    fn close_shard(&mut self) -> Result<()> {
        if let Some(mut w) = self.cur.take() {
            w.write_all(&[0u8; 1024])?;
            w.flush()?;
            let _ = w.get_mut().stream_position();
        }
        self.in_shard = 0;
        Ok(())
    }

    pub fn write(&mut self, f: &Frame) -> Result<()> {
        let rows = f.to_rows(usize::MAX);
        for (i, row) in rows.iter().enumerate() {
            let key = format!("{:09}", self.rows);
            let mut meta = Json::object();
            if let Some(o) = row.as_object() {
                for (k, v) in o {
                    if !self.files.contains(k) {
                        meta.insert(k.clone(), v.clone());
                    }
                }
            }
            self.entry(&format!("{key}.json"), meta.to_compact().as_bytes())?;
            for c in self.files.clone() {
                let cell = f.col(&c)?.data.cell(i);
                if cell.is_null() {
                    continue;
                }
                let p = PathBuf::from(cell.text());
                let p = if p.is_relative() { self.base.as_ref().map_or(p.clone(), |b| b.join(&p)) } else { p };
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("bin").to_ascii_lowercase();
                let bytes = std::fs::read(&p).map_err(|e| Error::new(format!("Could not read {}: {e}", p.display())))?;
                self.entry(&format!("{key}.{ext}"), &bytes)?;
            }
            self.rows += 1;
            self.in_shard += 1;
            if self.in_shard >= self.per_shard {
                self.close_shard()?;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.close_shard()?;
        Ok(self.rows)
    }
}

/// Write a whole frame by extension: .parquet, .arrow / .feather / .ipc, .tar (WebDataset).
pub fn save(f: &Frame, path: &Path, files: &[String], per_shard: usize) -> Result<Vec<PathBuf>> {
    let e = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match e.as_str() {
        "parquet" | "pq" => {
            let mut s = ParquetSink::create(path)?;
            s.write(f)?;
            s.finish()?;
        }
        "arrow" | "feather" | "ipc" => {
            let mut s = ArrowSink::create(path)?;
            s.write(f)?;
            s.finish()?;
        }
        "tar" => {
            let mut s = WdsSink::create(path, per_shard, files.to_vec(), None)?;
            s.write(f)?;
            let shards = s.shards.clone();
            s.finish()?;
            return Ok(shards);
        }
        _ => {
            f.save(path)?;
        }
    }
    Ok(vec![path.to_path_buf()])
}
