//! A reader for the subset of HDF5 that weight files use (Keras `.h5`, `model.weights.h5`,
//! MATLAB v7.3, generic weight dumps), written from the HDF5 File Format Specification.
//!
//! Supported: superblock versions 0–3; version 1 and 2 object headers with continuations; old
//! style groups (symbol table, v1 B-tree, local heap) and compact link messages; dataspaces;
//! fixed-point, floating-point, string, enum (h5py bools) and variable-length string types;
//! compact, contiguous and chunked (v1 B-tree index) layouts; deflate, shuffle and fletcher32
//! filters; attributes, with variable-length strings read from the global heap. Dense
//! (fractal-heap) groups and attributes and the newer chunk indexes are reported as unsupported.
//!
//! Every read is bounds-checked; recursion and loop counts are capped.

use crate::{Error, Result};

pub const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
const UNDEF: u64 = u64::MAX;
const MAX_DEPTH: usize = 64;
const MAX_ELEMENTS: u64 = 1 << 30;
const MAX_CHUNK: usize = 1 << 28; // 256 MiB per chunk cap

fn err(what: &str) -> Error {
    Error::new(format!("HDF5: {what}"))
}

pub fn is_hdf5(head: &[u8]) -> bool {
    head.starts_with(SIGNATURE)
}

/// A datatype: class (0 int, 1 float, 3 string, 6 compound, 8 enum, 9 variable length), size in
/// bytes, and the bits that matter.
#[derive(Debug, Clone, Default)]
pub struct Dtype {
    pub class: u8,
    pub size: usize,
    pub signed: bool,
    pub big_endian: bool,
    /// True for 16-bit BFloat16 floating-point types (8-bit exponent, 7-bit mantissa).
    pub is_bf16: bool,
    /// For variable-length types: true for strings.
    pub vlen_string: bool,
    /// For enums: the base type.
    pub base: Option<Box<Dtype>>,
}

impl Dtype {
    pub fn name(&self) -> String {
        match (self.class, self.size, self.signed) {
            (1, 2, _) if self.is_bf16 => "bfloat16".into(),
            (1, 2, _) => "float16".into(),
            (1, 4, _) => "float32".into(),
            (1, 8, _) => "float64".into(),
            (0, n, true) => format!("int{}", n * 8),
            (0, n, false) => format!("uint{}", n * 8),
            (8, _, _) => self.base.as_ref().map_or("enum".into(), |b| if b.size == 1 { "bool".into() } else { b.name() }),
            (3, _, _) => "string".into(),
            (9, _, _) if self.vlen_string => "string".into(),
            (6, _, _) => "compound".into(),
            _ => format!("class{}", self.class),
        }
    }
    fn numeric(&self) -> Option<&Dtype> {
        match self.class {
            0 | 1 => Some(self),
            8 => self.base.as_deref().filter(|b| b.class == 0),
            _ => None,
        }
    }
}

/// An attribute's value.
#[derive(Debug, Clone)]
pub enum Value {
    Numbers(Vec<f64>),
    Strings(Vec<String>),
    Other(String),
}

impl Value {
    pub fn text(&self) -> Option<String> {
        match self {
            Value::Strings(s) if s.len() == 1 => Some(s[0].clone()),
            _ => None,
        }
    }
    pub fn strings(&self) -> Vec<String> {
        match self {
            Value::Strings(s) => s.clone(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Layout {
    Compact(Vec<u8>),
    Contiguous { address: u64, size: u64 },
    /// v1 B-tree address and chunk dimensions (the last is the element size).
    Chunked { btree: u64, dims: Vec<u64> },
    /// Layout message v4: chunk dimensions (the last is the element size) and the chunk index.
    Chunked4 { dims: Vec<u64>, index: Index, filtered: bool },
    Unsupported(String),
}

/// The v4 chunk indexes.
#[derive(Debug, Clone, PartialEq)]
pub enum Index {
    /// One chunk: (address, filtered size, filter mask).
    Single(u64, u64, u32),
    /// Chunks back to back in row-major order, never filtered.
    Implicit(u64),
    FixedArray(u64),
    ExtensibleArray(u64),
    BTree2(u64),
}

#[derive(Debug, Clone, Default)]
pub struct Object {
    pub address: u64,
    pub attributes: Vec<(String, Value)>,
    pub links: Vec<(String, u64)>,
    pub symbol_table: Option<(u64, u64)>,
    pub shape: Option<Vec<u64>>,
    pub dtype: Option<Dtype>,
    pub layout: Option<Layout>,
    /// What elements that were never written read as: one element's bytes. Empty for zeros.
    pub fill: Vec<u8>,
    pub filters: Vec<(u16, Vec<u32>)>,
    pub dense_links: bool,
    /// Dense link storage: (fractal heap, name index v2 B-tree).
    pub dense: Option<(u64, u64)>,
    /// Dense attribute storage (`0x15` AINFO): (fractal heap, name index v2 B-tree).
    pub dense_attrs: Option<(u64, u64)>,
}

impl Object {
    pub fn is_dataset(&self) -> bool {
        self.layout.is_some()
    }
    pub fn attr(&self, name: &str) -> Option<&Value> {
        self.attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }
}

pub struct File<'a> {
    b: &'a [u8],
    so: usize,
    sl: usize,
    base: u64,
    root: u64,
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8], p: usize) -> Cur<'a> {
        Cur { b, p }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or_else(|| err("offset overflow"))?;
        let s = self.b.get(self.p..end).ok_or_else(|| err("truncated"))?;
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn uint(&mut self, n: usize) -> Result<u64> {
        let s = self.take(n)?;
        let mut v = 0u64;
        for (i, &byte) in s.iter().enumerate().take(8) {
            v |= (byte as u64) << (8 * i);
        }
        if n == 8 && v == u64::MAX || n == 4 && v == u32::MAX as u64 {
            return Ok(UNDEF);
        }
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(self.uint(2)? as u16)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }
}

fn product(dims: &[u64]) -> Result<u64> {
    dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).filter(|&n| n <= MAX_ELEMENTS).ok_or_else(|| err("dataset too large"))
}

impl<'a> File<'a> {
    pub fn open(b: &'a [u8]) -> Result<File<'a>> {
        let mut start = None;
        let mut at = 0usize;
        while at + 8 <= b.len() && at <= 1 << 20 {
            if &b[at..at + 8] == SIGNATURE {
                start = Some(at);
                break;
            }
            at = if at == 0 { 512 } else { at * 2 };
        }
        let at = start.ok_or_else(|| err("no superblock signature"))?;
        let mut c = Cur::new(b, at + 8);
        let version = c.u8()?;
        let (so, sl, base, root);
        match version {
            0 | 1 => {
                c.skip(4)?;
                so = c.u8()? as usize;
                sl = c.u8()? as usize;
                c.skip(1 + 4 + 4)?;
                if version == 1 {
                    c.skip(4)?;
                }
                check_sizes(so, sl)?;
                base = c.uint(so)?;
                c.skip(3 * so)?;
                // Root group symbol table entry.
                c.skip(so)?;
                root = c.uint(so)?;
            }
            2 | 3 => {
                so = c.u8()? as usize;
                sl = c.u8()? as usize;
                check_sizes(so, sl)?;
                c.skip(1)?;
                base = c.uint(so)?;
                c.skip(2 * so)?;
                root = c.uint(so)?;
            }
            v => return Err(err(&format!("superblock version {v} is not supported"))),
        }
        let base = if base == UNDEF { 0 } else { base };
        Ok(File { b, so, sl, base, root })
    }

    pub fn root(&self) -> u64 {
        self.root
    }

    fn pos(&self, address: u64) -> Result<usize> {
        let p = self.base.checked_add(address).ok_or_else(|| err("bad address"))?;
        if address == UNDEF || p as usize >= self.b.len() {
            return Err(err("address outside the file"));
        }
        Ok(p as usize)
    }

    /// Read an object header and its messages.
    pub fn object(&self, address: u64) -> Result<Object> {
        let mut obj = Object { address, ..Default::default() };
        let p = self.pos(address)?;
        let mut blocks: Vec<(usize, usize, u8)> = Vec::new();
        if self.b.get(p..p + 4) == Some(b"OHDR") {
            let mut c = Cur::new(self.b, p + 4);
            let _version = c.u8()?;
            let flags = c.u8()?;
            if flags & 0x20 != 0 {
                c.skip(16)?;
            }
            if flags & 0x10 != 0 {
                c.skip(4)?;
            }
            let size = c.uint(1 << (flags & 3))? as usize;
            blocks.push((c.p, size, 2 | (flags & 4) << 4));
        } else {
            let mut c = Cur::new(self.b, p);
            let version = c.u8()?;
            if version != 1 {
                return Err(err(&format!("object header version {version} at {address}")));
            }
            c.skip(1 + 2 + 4)?;
            let size = c.u32()? as usize;
            c.skip(4)?;
            blocks.push((c.p, size, 1));
        }
        let mut done = 0;
        while let Some((start, size, kind)) = blocks.pop() {
            done += 1;
            if done > 256 {
                return Err(err("too many header continuation blocks"));
            }
            let end = start.checked_add(size).filter(|&e| e <= self.b.len()).ok_or_else(|| err("object header past end of file"))?;
            let mut c = Cur::new(&self.b[..end], start);
            let v2 = kind & 3 == 2;
            let order = kind & 0x40 != 0;
            let limit = if v2 { end.saturating_sub(4) } else { end };
            while c.p + if v2 { 4 } else { 8 } <= limit {
                let (mtype, msize) = if v2 {
                    let t = c.u8()? as u16;
                    let s = c.u16()? as usize;
                    c.skip(1)?;
                    if order {
                        c.skip(2)?;
                    }
                    (t, s)
                } else {
                    let t = c.u16()?;
                    let s = c.u16()? as usize;
                    c.skip(4)?;
                    (t, s)
                };
                let data = c.take(msize)?;
                if mtype == 0x10 {
                    let mut m = Cur::new(data, 0);
                    let at = m.uint(self.so)?;
                    let len = m.uint(self.sl)? as usize;
                    let q = self.pos(at)?;
                    if v2 {
                        if self.b.get(q..q + 4) != Some(b"OCHK") {
                            return Err(err("bad continuation block"));
                        }
                        blocks.push((q + 4, len.saturating_sub(4), kind));
                    } else {
                        blocks.push((q, len, 1));
                    }
                } else {
                    // A broken message is skipped, not fatal.
                    let _ = self.message(&mut obj, mtype, data);
                }
            }
        }
        if let Some((heap, names)) = obj.dense_attrs {
            if let Ok(extra) = self.dense_attributes(heap, names) {
                obj.attributes.extend(extra);
            }
        }
        Ok(obj)
    }

    fn message(&self, obj: &mut Object, mtype: u16, data: &[u8]) -> Result<()> {
        let mut c = Cur::new(data, 0);
        match mtype {
            0x01 => obj.shape = Some(self.dataspace(&mut c)?),
            0x03 => obj.dtype = Some(self.datatype(&mut c)?),
            0x08 => obj.layout = Some(self.layout(&mut c)?),
            0x05 => {
                let version = c.u8()?;
                let defined = if version >= 3 {
                    c.u8()? & 0x20 != 0
                } else {
                    c.skip(2)?;
                    c.u8()? != 0
                };
                obj.fill = if defined { fill_value(&mut c)? } else { Vec::new() };
            }
            // The older message; files that have both mean the newer one.
            0x04 if obj.fill.is_empty() => obj.fill = fill_value(&mut c)?,
            0x0B => obj.filters = filters(&mut c)?,
            0x0C => {
                let (name, value) = self.attribute(&mut c)?;
                obj.attributes.push((name, value));
            }
            0x15 => {
                // Attribute Info (`AINFO`): dense attribute storage in fractal heap + B-tree v2.
                let _version = c.u8()?;
                let flags = c.u8()?;
                if flags & 1 != 0 {
                    c.skip(2)?; // max creation index
                }
                let heap = c.uint(self.so)?;
                let names = c.uint(self.so)?;
                if heap != UNDEF && names != UNDEF {
                    obj.dense_attrs = Some((heap, names));
                }
            }
            0x11 => {
                let bt = c.uint(self.so)?;
                let heap = c.uint(self.so)?;
                obj.symbol_table = Some((bt, heap));
            }
            0x06 => {
                if let Some(l) = self.link(&mut c)? {
                    obj.links.push(l);
                }
            }
            0x02 => {
                // Link info: dense storage when the fractal heap address is defined.
                c.skip(1)?;
                let flags = c.u8()?;
                if flags & 1 != 0 {
                    c.skip(8)?;
                }
                let heap = c.uint(self.so)?;
                let names = c.uint(self.so)?;
                if heap != UNDEF {
                    obj.dense_links = true;
                    obj.dense = Some((heap, names));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn dataspace(&self, c: &mut Cur) -> Result<Vec<u64>> {
        let version = c.u8()?;
        let rank = c.u8()? as usize;
        let _flags = c.u8()?;
        if version == 1 {
            c.skip(5)?;
        } else {
            let kind = c.u8()?;
            if kind == 0 {
                return Ok(Vec::new());
            }
        }
        if rank > 32 {
            return Err(err("dataspace rank too large"));
        }
        (0..rank).map(|_| c.uint(self.sl)).collect()
    }

    fn datatype(&self, c: &mut Cur) -> Result<Dtype> {
        self.datatype_at(c, 0)
    }

    /// An enumeration holds its base type; real files nest one level.
    fn datatype_at(&self, c: &mut Cur, depth: usize) -> Result<Dtype> {
        if depth > 32 {
            return Err(err("datatype nested too deeply"));
        }
        let cv = c.u8()?;
        let class = cv & 0x0f;
        let bits = [c.u8()?, c.u8()?, c.u8()?];
        let size = c.u32()? as usize;
        let mut t = Dtype { class, size, ..Default::default() };
        match class {
            0 => {
                t.big_endian = bits[0] & 1 != 0;
                t.signed = bits[0] & 8 != 0;
                c.skip(4)?;
            }
            1 => {
                t.big_endian = bits[0] & 1 != 0;
                let props = c.take(12)?;
                // Float properties: bit_offset(2), bit_precision(2), exp_loc(1), exp_size(1), mant_loc(1), mant_size(1), exp_bias(4).
                let exp_size = props[5];
                let mant_size = props[7];
                t.is_bf16 = size == 2 && exp_size == 8 && mant_size == 7;
            }
            8 => {
                t.base = Some(Box::new(self.datatype_at(c, depth + 1)?));
            }
            9 => {
                t.vlen_string = bits[0] & 0x0f == 1;
            }
            _ => {}
        }
        Ok(t)
    }

    fn layout(&self, c: &mut Cur) -> Result<Layout> {
        let version = c.u8()?;
        if !(3..=5).contains(&version) {
            return Ok(Layout::Unsupported(format!("data layout version {version}")));
        }
        let class = c.u8()?;
        if version >= 4 && class == 2 {
            let flags = c.u8()?;
            let rank = c.u8()? as usize;
            let width = c.u8()? as usize;
            if !(1..=8).contains(&width) || rank > 33 {
                return Ok(Layout::Unsupported("corrupt chunk dimensions".into()));
            }
            let dims = (0..rank).map(|_| c.uint(width)).collect::<Result<Vec<_>>>()?;
            let index = match c.u8()? {
                1 => {
                    let (size, mask) = if flags & 2 != 0 { (c.uint(self.sl)?, c.u32()?) } else { (0, 0) };
                    Index::Single(c.uint(self.so)?, size, mask)
                }
                2 => Index::Implicit(c.uint(self.so)?),
                3 => {
                    c.skip(1)?;
                    Index::FixedArray(c.uint(self.so)?)
                }
                4 => {
                    c.skip(5)?;
                    Index::ExtensibleArray(c.uint(self.so)?)
                }
                5 => {
                    c.skip(6)?;
                    Index::BTree2(c.uint(self.so)?)
                }
                k => return Ok(Layout::Unsupported(format!("chunk index type {k}"))),
            };
            return Ok(Layout::Chunked4 { dims, index, filtered: flags & 2 != 0 });
        }
        Ok(match class {
            0 => {
                let n = c.u16()? as usize;
                Layout::Compact(c.take(n)?.to_vec())
            }
            1 => Layout::Contiguous { address: c.uint(self.so)?, size: c.uint(self.sl)? },
            2 => {
                let rank = c.u8()? as usize;
                let btree = c.uint(self.so)?;
                let dims = (0..rank).map(|_| c.u32().map(u64::from)).collect::<Result<Vec<_>>>()?;
                Layout::Chunked { btree, dims }
            }
            k => Layout::Unsupported(format!("layout class {k}")),
        })
    }

    fn attribute(&self, c: &mut Cur) -> Result<(String, Value)> {
        let version = c.u8()?;
        c.skip(1)?;
        let name_len = c.u16()? as usize;
        let type_len = c.u16()? as usize;
        let space_len = c.u16()? as usize;
        if version == 3 {
            c.skip(1)?;
        }
        let pad = |n: usize| if version == 1 { n.div_ceil(8) * 8 } else { n };
        let name_raw = c.take(pad(name_len))?;
        let name = String::from_utf8_lossy(&name_raw[..name_len.min(name_raw.len())]).trim_end_matches('\0').to_string();
        let tstart = c.p;
        let dtype = self.datatype(c)?;
        c.p = tstart + pad(type_len);
        let sstart = c.p;
        let shape = self.dataspace(c)?;
        c.p = sstart + pad(space_len);
        let n = product(&shape)? as usize;
        let rest = c.b.get(c.p..).unwrap_or(&[]);
        Ok((name, self.value(&dtype, n, rest)?))
    }

    /// Decode `n` elements of `dtype` from `raw`.
    fn value(&self, dtype: &Dtype, n: usize, raw: &[u8]) -> Result<Value> {
        if dtype.class == 9 && dtype.vlen_string {
            let mut out = Vec::new();
            let mut c = Cur::new(raw, 0);
            for _ in 0..n.min(1 << 20) {
                let len = c.u32()? as usize;
                let heap = c.uint(self.so)?;
                let index = c.u32()?;
                out.push(self.global(heap, index, len).unwrap_or_default());
            }
            return Ok(Value::Strings(out));
        }
        if dtype.class == 3 {
            let size = dtype.size.max(1);
            let strings = raw.chunks(size).take(n).map(|s| String::from_utf8_lossy(s).trim_end_matches(['\0', ' ']).to_string()).collect();
            return Ok(Value::Strings(strings));
        }
        if let Some(t) = dtype.numeric() {
            let need = n.checked_mul(t.size).ok_or_else(|| err("attribute too large"))?;
            let raw = raw.get(..need).ok_or_else(|| err("attribute data truncated"))?;
            return Ok(Value::Numbers(decode(t, raw)?.into_iter().map(f64::from).collect()));
        }
        Ok(Value::Other(dtype.name()))
    }

    /// An object from a global heap collection, as text.
    fn global(&self, collection: u64, index: u32, len: usize) -> Result<String> {
        let p = self.pos(collection)?;
        if self.b.get(p..p + 4) != Some(b"GCOL") {
            return Err(err("bad global heap"));
        }
        let mut c = Cur::new(self.b, p + 8);
        let size = c.uint(self.sl)? as usize;
        let end = p.saturating_add(size).min(self.b.len());
        while c.p + 8 + self.sl <= end {
            let id = c.u16()?;
            c.skip(6)?;
            let osize = c.uint(self.sl)? as usize;
            if id == 0 {
                break;
            }
            let start = c.p;
            if id as u32 == index {
                let data = c.take(osize.min(len.max(osize)))?;
                return Ok(String::from_utf8_lossy(&data[..len.min(data.len())]).into_owned());
            }
            let aligned = osize.div_ceil(8).checked_mul(8).ok_or_else(|| err("bad heap object"))?;
            c.p = start.checked_add(aligned).ok_or_else(|| err("bad heap object"))?;
        }
        Err(err("global heap object not found"))
    }

    fn link(&self, c: &mut Cur) -> Result<Option<(String, u64)>> {
        let _version = c.u8()?;
        let flags = c.u8()?;
        let kind = if flags & 0x08 != 0 { c.u8()? } else { 0 };
        if flags & 0x04 != 0 {
            c.skip(8)?;
        }
        if flags & 0x10 != 0 {
            c.skip(1)?;
        }
        let len = c.uint(1 << (flags & 3))? as usize;
        let name = String::from_utf8_lossy(c.take(len)?).into_owned();
        if kind != 0 {
            return Ok(None);
        }
        Ok(Some((name, c.uint(self.so)?)))
    }

    /// The members of a group: (name, object header address).
    pub fn children(&self, obj: &Object) -> Result<Vec<(String, u64)>> {
        let mut out = obj.links.clone();
        if let Some((btree, heap)) = obj.symbol_table {
            let hp = self.pos(heap)?;
            if self.b.get(hp..hp + 4) != Some(b"HEAP") {
                return Err(err("bad local heap"));
            }
            let mut c = Cur::new(self.b, hp + 8);
            c.skip(2 * self.sl)?;
            let data = self.pos(c.uint(self.so)?)?;
            let mut nodes = Vec::new();
            self.btree(btree, 0, 0, &mut nodes, &mut 0)?;
            for snod in nodes {
                let p = self.pos(snod.1)?;
                if self.b.get(p..p + 4) != Some(b"SNOD") {
                    continue;
                }
                let mut c = Cur::new(self.b, p + 6);
                let count = c.u16()?;
                for _ in 0..count {
                    let name_off = c.uint(self.so)? as usize;
                    let header = c.uint(self.so)?;
                    c.skip(8 + 16)?;
                    let start = data.checked_add(name_off).ok_or_else(|| err("bad name"))?;
                    let raw = self.b.get(start..).unwrap_or(&[]);
                    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len().min(1024));
                    out.push((String::from_utf8_lossy(&raw[..end]).into_owned(), header));
                }
            }
        }
        if let Some((heap, names)) = obj.dense {
            out.extend(self.dense_links(heap, names)?);
        }
        Ok(out)
    }

    /// Walk a v1 B-tree, collecting (key bytes, child address) of leaf entries. For chunk trees
    /// (`rank` > 0) the key holds the chunk size, filter mask and offsets.
    fn btree(&self, address: u64, rank: usize, depth: usize, out: &mut Vec<(Vec<u8>, u64)>, visited: &mut usize) -> Result<()> {
        *visited += 1;
        if depth > MAX_DEPTH || *visited > 1 << 20 {
            return Err(err("B-tree too deep"));
        }
        let p = self.pos(address)?;
        if self.b.get(p..p + 4) != Some(b"TREE") {
            return Err(err("bad B-tree node"));
        }
        let mut c = Cur::new(self.b, p + 4);
        let _kind = c.u8()?;
        let level = c.u8()?;
        let entries = c.u16()? as usize;
        c.skip(2 * self.so)?;
        let key_len = if rank == 0 { self.sl } else { 8 + 8 * (rank + 1) };
        for _ in 0..entries {
            let key = c.take(key_len)?.to_vec();
            let child = c.uint(self.so)?;
            if level == 0 {
                out.push((key, child));
            } else {
                self.btree(child, rank, depth + 1, out, visited)?;
            }
        }
        Ok(())
    }

    /// `total` bytes of a dataset nothing was written to yet.
    fn unwritten(obj: &Object, esize: usize, total: usize) -> Result<Vec<u8>> {
        if obj.fill.iter().all(|&b| b == 0) {
            return Ok(vec![0; total]);
        }
        if obj.fill.len() != esize {
            return Err(err(&format!("a fill value of {} bytes for elements of {esize}", obj.fill.len())));
        }
        Ok(obj.fill.repeat(total / esize))
    }

    /// The raw (unfiltered, row-major) bytes of a dataset.
    pub fn dataset_bytes(&self, obj: &Object) -> Result<Vec<u8>> {
        let dtype = obj.dtype.as_ref().ok_or_else(|| err("dataset without a datatype"))?;
        let shape = obj.shape.clone().unwrap_or_default();
        let n = product(&shape)?;
        let total = n.checked_mul(dtype.size as u64).filter(|&t| t <= 1 << 32).ok_or_else(|| err("dataset too large"))? as usize;
        match obj.layout.as_ref().ok_or_else(|| err("not a dataset"))? {
            Layout::Compact(d) => d.get(..total).map(<[u8]>::to_vec).ok_or_else(|| err("compact data truncated")),
            Layout::Contiguous { address, .. } => {
                if *address == UNDEF {
                    return Self::unwritten(obj, dtype.size, total);
                }
                let p = self.pos(*address)?;
                self.b.get(p..p.checked_add(total).ok_or_else(|| err("bad size"))?).map(<[u8]>::to_vec).ok_or_else(|| err("dataset data past the end of the file"))
            }
            Layout::Chunked { btree, dims } => {
                let rank = shape.len();
                if dims.len() != rank + 1 || dims.contains(&0) {
                    return Err(err("bad chunk dimensions"));
                }
                let mut out = Self::unwritten(obj, dtype.size, total)?;
                if *btree == UNDEF {
                    return Ok(out);
                }
                let mut leaves = Vec::new();
                self.btree(*btree, rank, 0, &mut leaves, &mut 0)?;
                let esize = dtype.size;
                let chunk_elems = product(&dims[..rank])? as usize;
                let chunk_bytes = chunk_elems.checked_mul(esize).ok_or_else(|| err("chunk too large"))?;
                // Each chunk covers its own part of the dataset, so there are no more than fit.
                if leaves.len() as u64 > product(&shape.iter().zip(dims).map(|(&d, &c)| d.div_ceil(c)).collect::<Vec<_>>())? {
                    return Err(err("more chunks than the dataset has room for"));
                }
                for (key, addr) in leaves {
                    let mut k = Cur::new(&key, 0);
                    let stored = k.u32()? as usize;
                    let mask = k.u32()?;
                    let offsets: Vec<u64> = (0..rank).map(|_| k.uint(8)).collect::<Result<_>>()?;
                    let p = self.pos(addr)?;
                    let raw = self.b.get(p..p.checked_add(stored).ok_or_else(|| err("bad chunk"))?).ok_or_else(|| err("chunk past the end of the file"))?;
                    let data = unfilter(raw, &obj.filters, mask, chunk_bytes)?;
                    if data.len() < chunk_bytes {
                        return Err(err("chunk smaller than expected"));
                    }
                    copy_chunk(&mut out, &data, &shape, &dims[..rank], &offsets, esize);
                }
                Ok(out)
            }
            Layout::Chunked4 { dims, index, filtered } => {
                let rank = shape.len();
                if dims.len() != rank + 1 || dims.contains(&0) {
                    return Err(err("bad chunk dimensions"));
                }
                let mut out = Self::unwritten(obj, dtype.size, total)?;
                // No chunk was ever written: there is no index either.
                if matches!(index, Index::Single(UNDEF, ..) | Index::Implicit(UNDEF) | Index::FixedArray(UNDEF) | Index::ExtensibleArray(UNDEF) | Index::BTree2(UNDEF)) {
                    return Ok(out);
                }
                let esize = dtype.size;
                let cdims = &dims[..rank];
                let chunk_bytes = (product(cdims)? as usize).checked_mul(esize).ok_or_else(|| err("chunk too large"))?;
                let grid: Vec<u64> = shape.iter().zip(cdims).map(|(&d, &c)| d.div_ceil(c)).collect();
                let nchunks = product(&grid)? as usize;
                // (address, stored size, filter mask, chunk offsets in elements)
                let mut chunks: Vec<(u64, u64, u32, Vec<u64>)> = Vec::new();
                let coords = |i: usize| -> Vec<u64> {
                    let mut rest = i as u64;
                    let mut v = vec![0u64; rank];
                    for k in (0..rank).rev() {
                        v[k] = (rest % grid[k].max(1)).saturating_mul(cdims[k]);
                        rest /= grid[k].max(1);
                    }
                    v
                };
                match index {
                    Index::Single(a, size, mask) => chunks.push((*a, if *filtered && *size > 0 { *size } else { chunk_bytes as u64 }, *mask, vec![0; rank])),
                    Index::Implicit(a) => {
                        for i in 0..nchunks {
                            let off = (i as u64).saturating_mul(chunk_bytes as u64);
                            chunks.push((a.saturating_add(off), chunk_bytes as u64, 0, coords(i)));
                        }
                    }
                    Index::FixedArray(a) => {
                        for (i, (addr, size, mask)) in self.fixed_array(*a, *filtered, chunk_bytes as u64)?.into_iter().enumerate().take(nchunks) {
                            chunks.push((addr, size, mask, coords(i)));
                        }
                    }
                    Index::ExtensibleArray(a) => {
                        for (i, (addr, size, mask)) in self.extensible_array(*a, *filtered, chunk_bytes as u64, nchunks)?.into_iter().enumerate() {
                            chunks.push((addr, size, mask, coords(i)));
                        }
                    }
                    Index::BTree2(a) => {
                        // Record type 11 = filtered chunks, 10 = plain.
                        let filtered = &(*filtered || self.pos(*a).ok().and_then(|p| self.b.get(p + 5)) == Some(&11));
                        for rec in self.btree2(*a)? {
                            let mut r = Cur::new(&rec, 0);
                            let addr = r.uint(self.so)?;
                            let (size, mask) = if *filtered {
                                let w = rec.len().checked_sub(self.so + 4 + 8 * rank).ok_or_else(|| err("bad chunk record"))?;
                                (r.uint(w)?, r.u32()?)
                            } else {
                                (chunk_bytes as u64, 0)
                            };
                            let offs: Vec<u64> = (0..rank).map(|k| r.uint(8).map(|v| v.saturating_mul(cdims[k]))).collect::<Result<_>>()?;
                            chunks.push((addr, size, mask, offs));
                        }
                    }
                }
                if chunks.len() > nchunks {
                    return Err(err("more chunks than the dataset has room for"));
                }
                for (addr, stored, mask, offsets) in chunks {
                    if addr == UNDEF {
                        continue;
                    }
                    let p = self.pos(addr)?;
                    let raw = self.b.get(p..p.checked_add(stored as usize).ok_or_else(|| err("bad chunk"))?).ok_or_else(|| err("chunk past the end of the file"))?;
                    let data = unfilter(raw, &obj.filters, mask, chunk_bytes)?;
                    if data.len() < chunk_bytes {
                        return Err(err("chunk smaller than expected"));
                    }
                    copy_chunk(&mut out, &data, &shape, cdims, &offsets, esize);
                }
                Ok(out)
            }
            Layout::Unsupported(what) => Err(err(&format!("{what} is not supported"))),
        }
    }

    /// Chunk entries of a fixed array index (unpaged or paged): (address, stored size, filter mask).
    fn fixed_array(&self, address: u64, filtered: bool, chunk_bytes: u64) -> Result<Vec<(u64, u64, u32)>> {
        let p = self.pos(address)?;
        if self.b.get(p..p + 4) != Some(b"FAHD") {
            return Err(err("bad fixed array header"));
        }
        let mut c = Cur::new(self.b, p + 4);
        c.skip(1)?;
        // The index says whether its chunks are filtered (client 1), whatever the layout says.
        let filtered = c.u8()? == 1 || filtered;
        let entry = c.u8()? as usize;
        let page_bits = c.u8()?;
        let count = c.uint(self.sl)? as usize;
        let block = c.uint(self.so)?;
        if count > 1 << 24 {
            return Err(err("fixed array too large"));
        }
        let q = self.pos(block)?;
        if self.b.get(q..q + 4) != Some(b"FADB") {
            return Err(err("bad fixed array data block"));
        }
        let mut d = Cur::new(self.b, q + 4 + 2 + self.so);
        let page_size = if page_bits < 31 { 1usize << page_bits } else { usize::MAX };
        if count <= page_size {
            return (0..count).map(|_| self.chunk_entry(&mut d, entry, filtered, chunk_bytes)).collect();
        }
        // Paged data block: page-init bitmap, 4-byte header checksum, then pages each with a 4-byte checksum.
        let npages = count.div_ceil(page_size);
        let bitmap = d.take(npages.div_ceil(8))?;
        d.skip(4)?; // data block header checksum
        let mut out = Vec::with_capacity(count.min(1 << 16));
        for page in 0..npages {
            let nel = if page + 1 == npages { count - page * page_size } else { page_size };
            // HDF5 H5VM_bit_set stores page-init bitmap MSB-first (bit 7 = page 0).
            let init = (bitmap[page / 8] >> (7 - (page % 8))) & 1 != 0;
            if init {
                for _ in 0..nel {
                    out.push(self.chunk_entry(&mut d, entry, filtered, chunk_bytes)?);
                }
            } else {
                d.skip(nel.checked_mul(entry).ok_or_else(|| err("fixed array page overflow"))?)?;
                out.extend(std::iter::repeat_n((UNDEF, 0, 0), nel));
            }
            d.skip(4)?; // page checksum
        }
        Ok(out)
    }

    fn chunk_entry(&self, d: &mut Cur, entry: usize, filtered: bool, chunk_bytes: u64) -> Result<(u64, u64, u32)> {
        let addr = d.uint(self.so)?;
        if filtered {
            let w = entry.checked_sub(self.so + 4).filter(|&w| (1..=8).contains(&w)).ok_or_else(|| err("bad chunk entry"))?;
            Ok((addr, d.uint(w)?, d.u32()?))
        } else {
            Ok((addr, chunk_bytes, 0))
        }
    }

    /// Read one Extensible Array data block (`EADB`), unpaged or paged.
    #[allow(clippy::too_many_arguments)]
    fn ea_data_block(
        &self,
        addr: u64,
        nel: usize,
        entry: usize,
        filtered: bool,
        chunk_bytes: u64,
        off_bytes: usize,
        page_size: usize,
        page_bitmap: Option<(&[u8], usize)>,
        out: &mut Vec<(u64, u64, u32)>,
    ) -> Result<()> {
        if addr == UNDEF {
            out.extend(std::iter::repeat_n((UNDEF, 0, 0), nel));
            return Ok(());
        }
        let r = self.pos(addr)?;
        if self.b.get(r..r + 4) != Some(b"EADB") {
            return Err(err("bad extensible array data block"));
        }
        let mut e = Cur::new(self.b, r + 4 + 2 + self.so + off_bytes);
        if nel <= page_size {
            for _ in 0..nel {
                out.push(self.chunk_entry(&mut e, entry, filtered, chunk_bytes)?);
            }
            return Ok(());
        }
        // Paged EADB: 4-byte header checksum, then `npages` pages each of `page_size * entry + 4` bytes.
        e.skip(4)?;
        let npages = nel.div_ceil(page_size);
        for pg in 0..npages {
            let page_nel = if pg + 1 == npages { nel - pg * page_size } else { page_size };
            let init = match page_bitmap {
                Some((bm, bit_base)) => {
                    let bit = bit_base + pg;
                    bm.get(bit / 8).is_some_and(|&byte| (byte >> (7 - (bit % 8))) & 1 != 0)
                }
                None => true,
            };
            if init {
                for _ in 0..page_nel {
                    out.push(self.chunk_entry(&mut e, entry, filtered, chunk_bytes)?);
                }
            } else {
                e.skip(page_nel.checked_mul(entry).ok_or_else(|| err("extensible array page overflow"))?)?;
                out.extend(std::iter::repeat_n((UNDEF, 0, 0), page_nel));
            }
            e.skip(4)?; // page checksum
        }
        Ok(())
    }

    /// Chunk entries of an extensible array index (index block elements, direct data blocks,
    /// super blocks `EASB`, and both unpaged and paged secondary data blocks `EADB`).
    fn extensible_array(&self, address: u64, filtered: bool, chunk_bytes: u64, n: usize) -> Result<Vec<(u64, u64, u32)>> {
        let p = self.pos(address)?;
        if self.b.get(p..p + 4) != Some(b"EAHD") {
            return Err(err("bad extensible array header"));
        }
        let mut c = Cur::new(self.b, p + 4);
        c.skip(1)?;
        let filtered = c.u8()? == 1 || filtered;
        let entry = c.u8()? as usize;
        let max_bits = c.u8()? as usize;
        let iblk = c.u8()? as usize;
        let dmin = c.u8()? as usize;
        let smin = c.u8()? as usize;
        let page_bits = c.u8()? as u32;
        c.skip(6 * self.sl)?;
        let ib = c.uint(self.so)?;
        if ib == UNDEF {
            return Ok(Vec::new());
        }
        if dmin == 0 || smin == 0 || max_bits > 64 {
            return Err(err("bad extensible array parameters"));
        }
        let off_bytes = max_bits.div_ceil(8);
        let page_size = if page_bits < 31 { 1usize << page_bits } else { usize::MAX };

        let q = self.pos(ib)?;
        if self.b.get(q..q + 4) != Some(b"EAIB") {
            return Err(err("bad extensible array index block"));
        }
        let mut d = Cur::new(self.b, q + 4 + 2 + self.so);
        let mut out = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..iblk {
            out.push(self.chunk_entry(&mut d, entry, filtered, chunk_bytes)?);
        }

        // Direct data block pointers in EAIB: all super-block levels `s` with `ndblks(s) < smin`.
        let ndblk = 2 * smin.saturating_sub(1);
        let dblks: Vec<u64> = (0..ndblk).map(|_| d.uint(self.so)).collect::<Result<_>>()?;
        let mut sizes = Vec::new();
        let mut s = 0u32;
        while sizes.len() < ndblk && s < 64 {
            for _ in 0..(1usize << (s / 2)) {
                sizes.push(dmin << s.div_ceil(2));
            }
            s += 1;
        }
        for (addr, nel) in dblks.into_iter().zip(sizes) {
            if out.len() >= n {
                break;
            }
            self.ea_data_block(addr, nel, entry, filtered, chunk_bytes, off_bytes, page_size, None, &mut out)?;
        }

        // Super block pointers (`EASB`) immediately follow direct data block pointers in `EAIB`.
        // Level `s` starts at the first level where `ndblks(s) = 1 << (s / 2) >= smin`.
        while out.len() < n && s < 64 {
            let sb_addr = d.uint(self.so)?;
            let nd = 1usize << (s / 2);
            let nel = dmin.checked_shl(s.div_ceil(2)).ok_or_else(|| err("extensible array super block overflow"))?;
            if sb_addr == UNDEF {
                let skip = nd.saturating_mul(nel).min(n.saturating_sub(out.len()));
                out.extend(std::iter::repeat_n((UNDEF, 0, 0), skip));
                s += 1;
                continue;
            }
            let sp = self.pos(sb_addr)?;
            if self.b.get(sp..sp + 4) != Some(b"EASB") {
                return Err(err("bad extensible array super block"));
            }
            let mut sc = Cur::new(self.b, sp + 4 + 2 + self.so + off_bytes);
            let npages = if nel > page_size { nel.div_ceil(page_size) } else { 0 };
            // In HDF5 H5EAsblock.c, the on-disk page-init bitmap occupies `nd * ceil(npages / 8)` bytes,
            // while bits are packed contiguously at `bit = dblk_idx * npages + page_idx` (MSB-first).
            let bm: Option<&[u8]> = if npages > 0 {
                let bm_len = nd.checked_mul(npages.div_ceil(8)).ok_or_else(|| err("EASB bitmap overflow"))?;
                Some(sc.take(bm_len)?)
            } else {
                None
            };
            for di in 0..nd {
                let db_addr = sc.uint(self.so)?;
                if out.len() >= n {
                    break;
                }
                let pbm = bm.map(|b| (b, di * npages));
                self.ea_data_block(db_addr, nel, entry, filtered, chunk_bytes, off_bytes, page_size, pbm, &mut out)?;
            }
            s += 1;
        }
        out.truncate(n);
        Ok(out)
    }

    /// Every record of a version 2 B-tree, as raw bytes (arbitrary depth up to 16).
    fn btree2(&self, address: u64) -> Result<Vec<Vec<u8>>> {
        let p = self.pos(address)?;
        if self.b.get(p..p + 4) != Some(b"BTHD") {
            return Err(err("bad v2 B-tree header"));
        }
        let mut c = Cur::new(self.b, p + 4);
        c.skip(2)?;
        let node_size = c.u32()? as usize;
        let rec = c.u16()? as usize;
        let depth = c.u16()? as usize;
        c.skip(2)?;
        let root = c.uint(self.so)?;
        let nroot = c.u16()? as usize;
        if rec == 0 || rec > 4096 || depth > 16 {
            return Err(err("bad v2 B-tree parameters"));
        }
        let mut out = Vec::new();
        if root == UNDEF || nroot == 0 {
            return Ok(out);
        }
        // Per-level maximum record counts and child pointer field widths (HDF5 v3.0 §III.A.2).
        let byte_width = |max_val: u64| -> usize { ((u64::BITS - max_val.leading_zeros()) as usize).div_ceil(8).max(1) };
        let max_leaf = node_size.saturating_sub(10) / rec;
        let mut max_nrec = vec![0usize; depth + 1];
        let mut max_tot = vec![0u64; depth + 1];
        let mut w_nrec = vec![0usize; depth + 1];
        let mut w_tot = vec![0usize; depth + 1];
        max_nrec[0] = max_leaf;
        max_tot[0] = max_leaf as u64;
        for d in 1..=depth {
            w_nrec[d] = byte_width(max_nrec[d - 1] as u64);
            w_tot[d] = if d >= 2 { byte_width(max_tot[d - 1]) } else { 0 };
            let child_sz = self.so + w_nrec[d] + w_tot[d];
            let overhead = 10 + child_sz;
            max_nrec[d] = node_size.saturating_sub(overhead) / (rec + child_sz).max(1);
            max_tot[d] = (max_nrec[d] as u64).saturating_add((max_nrec[d] as u64 + 1).saturating_mul(max_tot[d - 1]));
        }
        let mut visited = 0usize;
        self.btree2_walk(root, nroot, depth, rec, &w_nrec, &w_tot, &mut visited, &mut out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn btree2_walk(
        &self,
        at: u64,
        nrec: usize,
        depth: usize,
        rec: usize,
        w_nrec: &[usize],
        w_tot: &[usize],
        visited: &mut usize,
        out: &mut Vec<Vec<u8>>,
    ) -> Result<()> {
        *visited += 1;
        if *visited > 1 << 18 || out.len() > 1 << 22 {
            return Err(err("v2 B-tree too large"));
        }
        let q = self.pos(at)?;
        if depth == 0 {
            if self.b.get(q..q + 4) != Some(b"BTLF") {
                return Err(err("bad v2 B-tree leaf"));
            }
            let mut l = Cur::new(self.b, q + 6);
            for _ in 0..nrec {
                out.push(l.take(rec)?.to_vec());
            }
            return Ok(());
        }
        if self.b.get(q..q + 4) != Some(b"BTIN") {
            return Err(err("bad v2 B-tree internal node"));
        }
        let mut l = Cur::new(self.b, q + 6);
        if nrec > 1 << 16 {
            return Err(err("v2 B-tree node has too many records"));
        }
        let mut records = Vec::with_capacity(nrec.min(4096));
        for _ in 0..nrec {
            records.push(l.take(rec)?.to_vec());
        }
        let wn = w_nrec[depth];
        let wt = w_tot[depth];
        for i in 0..=nrec {
            let child = l.uint(self.so)?;
            let cn = l.uint(wn)? as usize;
            if wt > 0 {
                l.skip(wt)?;
            }
            self.btree2_walk(child, cn, depth - 1, rec, w_nrec, w_tot, visited, out)?;
            if i < nrec {
                out.push(records[i].clone());
            }
        }
        Ok(())
    }

    /// Resolve heap-ID records from a v2 B-tree inside a fractal heap (`id_offset` is 4 for
    /// dense link records and 0 for dense attribute records). Supports both managed and tiny objects.
    fn fractal_heap_objects(&self, heap: u64, names: u64, id_offset: usize) -> Result<Vec<Vec<u8>>> {
        let p = self.pos(heap)?;
        if self.b.get(p..p + 4) != Some(b"FRHP") {
            return Err(err("bad fractal heap header"));
        }
        let mut c = Cur::new(self.b, p + 4);
        c.skip(1)?;
        let id_len = c.u16()? as usize;
        let filter_len = c.u16()?;
        let flags = c.u8()?;
        c.skip(4)?;
        c.skip(self.sl + self.so + self.sl + self.so)?;
        c.skip(8 * self.sl)?;
        let width = c.u16()? as usize;
        let start = c.uint(self.sl)? as usize;
        let max_direct = c.uint(self.sl)? as usize;
        let max_heap_bits = c.u16()? as usize;
        c.skip(2)?;
        let root = c.uint(self.so)?;
        let rows = c.u16()? as usize;
        if filter_len != 0 {
            return Err(err("filtered fractal heaps are not supported"));
        }
        if id_len == 0 || id_len > 64 || width == 0 || start == 0 || !start.is_power_of_two() || width > 1 << 16 || max_heap_bits > 64 {
            return Err(err("bad fractal heap table"));
        }
        let off_bytes = max_heap_bits.div_ceil(8);
        let block_header = 5 + self.so + off_bytes + if flags & 2 != 0 { 4 } else { 0 };
        // Direct blocks of the root: (block start offset in the heap, address, size).
        let mut blocks: Vec<(usize, u64, usize)> = Vec::new();
        if rows == 0 {
            if root != UNDEF {
                blocks.push((0, root, start));
            }
        } else {
            let q = self.pos(root)?;
            if self.b.get(q..q + 4) != Some(b"FHIB") {
                return Err(err("bad fractal heap indirect block"));
            }
            let mut ib = Cur::new(self.b, q + 5 + self.so + off_bytes);
            let max_direct_rows = (max_direct.max(start).ilog2().saturating_sub(start.ilog2())) as usize + 2;
            let mut offset = 0usize;
            for r in 0..rows.min(max_direct_rows).min(64) {
                let Some(size) = (if r < 2 { Some(start) } else { start.checked_shl((r - 1) as u32) }) else { break };
                for _ in 0..width {
                    if blocks.len() >= 1 << 16 {
                        break;
                    }
                    let a = ib.uint(self.so)?;
                    if a != UNDEF {
                        blocks.push((offset, a, size));
                    }
                    offset = offset.saturating_add(size);
                }
            }
        }
        let mut out = Vec::new();
        for rec in self.btree2(names)? {
            let Some(id_end) = id_offset.checked_add(id_len) else { continue };
            let Some(id) = rec.get(id_offset..id_end) else { continue };
            let Some(&hdr) = id.first() else { continue };
            match (hdr >> 4) & 3 {
                0 => {
                    // Managed object in a direct block.
                    let mut ic = Cur::new(id, 1);
                    let off = ic.uint(off_bytes)? as usize;
                    let len_bytes = id_len.saturating_sub(1 + off_bytes).min(8);
                    let len = ic.uint(len_bytes)? as usize;
                    let Some(&(bstart, baddr, bsize)) = blocks.iter().find(|(s, _, n)| off >= *s && off < s.saturating_add(*n)) else { continue };
                    let within = off - bstart;
                    if within < block_header || within.checked_add(len).is_none_or(|e| e > bsize) {
                        continue;
                    }
                    let q = self.pos(baddr)?;
                    let Some(m_start) = q.checked_add(within) else { continue };
                    let Some(m_end) = m_start.checked_add(len) else { continue };
                    let msg = self.b.get(m_start..m_end).ok_or_else(|| err("fractal heap object past end of file"))?;
                    out.push(msg.to_vec());
                }
                2 => {
                    // Tiny object stored inline in the heap ID itself.
                    let tlen = (hdr & 0x0f) as usize + 1;
                    if let Some(msg) = id.get(1..1 + tlen) {
                        out.push(msg.to_vec());
                    }
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// Links kept in dense storage: the name-index v2 B-tree's heap IDs, resolved in the
    /// fractal heap and parsed as link messages.
    fn dense_links(&self, heap: u64, names: u64) -> Result<Vec<(String, u64)>> {
        let mut out = Vec::new();
        for msg in self.fractal_heap_objects(heap, names, 4)? {
            if let Some(l) = self.link(&mut Cur::new(&msg, 0))? {
                out.push(l);
            }
        }
        Ok(out)
    }

    /// Attributes kept in dense storage (`0x15` AINFO): B-tree v2 type 8 records (heap ID at byte 0).
    fn dense_attributes(&self, heap: u64, names: u64) -> Result<Vec<(String, Value)>> {
        let mut out = Vec::new();
        for msg in self.fractal_heap_objects(heap, names, 0)? {
            if let Ok(attr) = self.attribute(&mut Cur::new(&msg, 0)) {
                out.push(attr);
            }
        }
        Ok(out)
    }

    /// A numeric dataset's values as f32, and its type name.
    pub fn dataset_values(&self, obj: &Object) -> Result<Vec<f32>> {
        let dtype = obj.dtype.as_ref().ok_or_else(|| err("dataset without a datatype"))?;
        let t = dtype.numeric().ok_or_else(|| err(&format!("{} datasets are not numeric", dtype.name())))?;
        decode(t, &self.dataset_bytes(obj)?)
    }

    /// An integer or numeric dataset's values as exact `i64` (preserving full precision for indices > 2^24).
    pub fn dataset_i64(&self, obj: &Object) -> Result<Vec<i64>> {
        let dtype = obj.dtype.as_ref().ok_or_else(|| err("dataset without a datatype"))?;
        let t = dtype.numeric().ok_or_else(|| err(&format!("{} datasets are not numeric", dtype.name())))?;
        decode_i64(t, &self.dataset_bytes(obj)?)
    }

    /// A string dataset's values.
    pub fn dataset_strings(&self, obj: &Object) -> Result<Vec<String>> {
        let dtype = obj.dtype.as_ref().ok_or_else(|| err("dataset without a datatype"))?;
        let n = product(obj.shape.as_deref().unwrap_or(&[]))? as usize;
        match self.value(dtype, n, &self.dataset_bytes(obj)?)? {
            Value::Strings(s) => Ok(s),
            _ => Err(err("not a string dataset")),
        }
    }

    /// Every dataset under the root: (path, object), depth-first, at most `limit`.
    pub fn datasets(&self, limit: usize) -> Result<Vec<(String, Object)>> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        self.walk(self.root, String::new(), 0, &mut out, &mut seen, limit)?;
        Ok(out)
    }

    /// The object at a '/'-separated path from the root.
    pub fn lookup(&self, path: &str) -> Result<Object> {
        let mut obj = self.object(self.root)?;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            let kids = self.children(&obj)?;
            let (_, at) = kids.into_iter().find(|(n, _)| n == part).ok_or_else(|| err(&format!("no member {part}")))?;
            obj = self.object(at)?;
        }
        Ok(obj)
    }

    fn walk(&self, at: u64, path: String, depth: usize, out: &mut Vec<(String, Object)>, seen: &mut std::collections::HashSet<u64>, limit: usize) -> Result<()> {
        if depth > MAX_DEPTH || !seen.insert(at) || out.len() >= limit {
            return Ok(());
        }
        let obj = self.object(at)?;
        if obj.is_dataset() {
            out.push((path, obj));
            return Ok(());
        }
        let mut kids = self.children(&obj)?;
        kids.sort();
        for (name, child) in kids {
            let p = if path.is_empty() { name } else { format!("{path}/{name}") };
            // One unreadable member does not hide the rest.
            let _ = self.walk(child, p, depth + 1, out, seen, limit);
        }
        Ok(())
    }
}

/// A fill value as both messages store it: its size, then one element.
fn fill_value(c: &mut Cur) -> Result<Vec<u8>> {
    let n = c.u32()? as usize;
    Ok(c.take(n)?.to_vec())
}

fn check_sizes(so: usize, sl: usize) -> Result<()> {
    if matches!(so, 2 | 4 | 8) && matches!(sl, 2 | 4 | 8) {
        Ok(())
    } else {
        Err(err("unusual offset/length sizes"))
    }
}

fn filters(c: &mut Cur) -> Result<Vec<(u16, Vec<u32>)>> {
    let version = c.u8()?;
    let n = c.u8()? as usize;
    if version == 1 {
        c.skip(6)?;
    }
    let mut out = Vec::new();
    for _ in 0..n.min(32) {
        let id = c.u16()?;
        let name_len = if version == 1 || id >= 256 { c.u16()? as usize } else { 0 };
        let _flags = c.u16()?;
        let nvals = c.u16()? as usize;
        let name_bytes = if version == 1 { name_len.div_ceil(8) * 8 } else { name_len };
        c.skip(name_bytes)?;
        let vals = (0..nvals.min(64)).map(|_| c.u32()).collect::<Result<Vec<_>>>()?;
        if version == 1 && nvals % 2 == 1 {
            c.skip(4)?;
        }
        out.push((id, vals));
    }
    Ok(out)
}

/// HDF5 `H5_checksum_fletcher32` (big-endian 16-bit words, one's-complement reduction).
fn fletcher32(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let mut i = 0usize;
    let words = data.len() / 2;
    let mut rem_words = words;
    while rem_words > 0 {
        let tlen = rem_words.min(360);
        rem_words -= tlen;
        for _ in 0..tlen {
            sum1 += ((data[i] as u32) << 8) | (data[i + 1] as u32);
            sum2 += sum1;
            i += 2;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    if i < data.len() {
        sum1 += (data[i] as u32) << 8;
        sum2 += sum1;
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    (sum2 << 16) | sum1
}

/// Undo the filter pipeline (applied in reverse order), skipping filters masked off.
fn unfilter(raw: &[u8], filters: &[(u16, Vec<u32>)], mask: u32, expected: usize) -> Result<Vec<u8>> {
    let cap = expected.min(MAX_CHUNK);
    let mut data = raw.to_vec();
    for (i, (id, vals)) in filters.iter().enumerate().rev() {
        if mask & (1 << i) != 0 {
            continue;
        }
        data = match id {
            1 => {
                // zlib: 2-byte header, deflate stream, 4-byte Adler-32.
                let body = data.get(2..).ok_or_else(|| err("short deflate chunk"))?;
                crate::readers::inflate::inflate_max(body, cap, cap)?
            }
            2 => {
                let size = vals.first().copied().unwrap_or(1).max(1) as usize;
                unshuffle(&data, size)
            }
            3 => {
                if data.len() < 4 {
                    return Err(err("fletcher32 chunk shorter than 4-byte checksum"));
                }
                let n = data.len() - 4;
                let stored = u32::from_le_bytes([data[n], data[n + 1], data[n + 2], data[n + 3]]);
                let actual = fletcher32(&data[..n]);
                if stored != actual {
                    return Err(err("fletcher32 checksum mismatch"));
                }
                data.truncate(n);
                data
            }
            32000 => lzf(&data, cap)?,
            32015 => crate::codec::zstd::decompress(&data, cap.saturating_add(64).min(MAX_CHUNK))?,
            4 => crate::codec::szip::decompress_hdf5(&data, vals, cap)?,
            32001 => crate::codec::blosc::decompress(&data, cap.saturating_add(64).min(MAX_CHUNK))?,
            32004 => return Err(err("LZ4-compressed (filter 32004): not decoded")),
            other => return Err(err(&format!("filter {other} is not supported"))),
        };
    }
    Ok(data)
}

/// LZF (h5py's `compression="lzf"`, filter 32000).
pub fn lzf(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected.min(1 << 28));
    let mut i = 0;
    while i < data.len() {
        let ctrl = data[i] as usize;
        i += 1;
        if ctrl < 32 {
            let n = ctrl + 1;
            out.extend_from_slice(data.get(i..i + n).ok_or_else(|| err("LZF data ends early"))?);
            i += n;
        } else {
            let mut len = ctrl >> 5;
            if len == 7 {
                len += *data.get(i).ok_or_else(|| err("LZF data ends early"))? as usize;
                i += 1;
            }
            let lo = *data.get(i).ok_or_else(|| err("LZF data ends early"))? as usize;
            i += 1;
            let back = ((ctrl & 0x1f) << 8) + lo + 1;
            if back > out.len() {
                return Err(err("corrupt LZF data"));
            }
            let from = out.len() - back;
            for k in 0..len + 2 {
                let b = out[from + k];
                out.push(b);
            }
        }
        if out.len() > expected {
            return Err(err("LZF data expands past the chunk size"));
        }
    }
    Ok(out)
}

fn unshuffle(data: &[u8], size: usize) -> Vec<u8> {
    let n = data.len() / size;
    let mut out = data.to_vec();
    for b in 0..size {
        for i in 0..n {
            out[i * size + b] = data[b * n + i];
        }
    }
    out
}

/// Copy one chunk into the full array, clipping at the edges.
fn copy_chunk(out: &mut [u8], chunk: &[u8], shape: &[u64], cdims: &[u64], offsets: &[u64], esize: usize) {
    let rank = shape.len();
    if rank == 0 {
        let n = esize.min(out.len()).min(chunk.len());
        out[..n].copy_from_slice(&chunk[..n]);
        return;
    }
    if cdims.len() < rank || offsets.len() < rank || esize == 0 {
        return;
    }
    let cd: Vec<usize> = cdims[..rank].iter().map(|&d| d as usize).collect();
    let sh: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    if cd.contains(&0) || sh.contains(&0) {
        return;
    }
    let Some(total) = cd.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) else { return };
    let max_chunk_elems = chunk.len() / esize;
    let total = total.min(max_chunk_elems);
    let mut idx = vec![0usize; rank];
    for k in 0..total {
        let mut rest = k;
        for d in (0..rank).rev() {
            idx[d] = rest % cd[d];
            rest /= cd[d];
        }
        let mut flat = 0usize;
        let mut inside = true;
        for d in 0..rank {
            let Some(g) = (offsets[d] as usize).checked_add(idx[d]) else {
                inside = false;
                break;
            };
            if g >= sh[d] {
                inside = false;
                break;
            }
            let Some(next) = flat.checked_mul(sh[d]).and_then(|v| v.checked_add(g)) else {
                inside = false;
                break;
            };
            flat = next;
        }
        if inside {
            let (Some(src), Some(dst)) = (k.checked_mul(esize), flat.checked_mul(esize)) else { continue };
            let (Some(src_end), Some(dst_end)) = (src.checked_add(esize), dst.checked_add(esize)) else { continue };
            if let (Some(s), true) = (chunk.get(src..src_end), dst_end <= out.len()) {
                out[dst..dst_end].copy_from_slice(s);
            }
        }
    }
}

/// Numbers of an integer or float type as f32.
pub fn decode(t: &Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    let size = t.size;
    if !matches!(size, 1 | 2 | 4 | 8) {
        return Err(err("unsupported number size"));
    }
    Ok(raw
        .chunks_exact(size)
        .map(|s| {
            let mut b = [0u8; 8];
            b[..size].copy_from_slice(s);
            if t.big_endian {
                b[..size].reverse();
            }
            let u = u64::from_le_bytes(b);
            match (t.class, size, t.signed) {
                (1, 2, _) if t.is_bf16 => crate::dtype::bf16_to_f32(u as u16),
                (1, 2, _) => crate::dtype::f16_to_f32(u as u16),
                (1, 4, _) => f32::from_bits(u as u32),
                (1, 8, _) => f64::from_bits(u) as f32,
                (_, 1, true) => u as u8 as i8 as f32,
                (_, 2, true) => u as u16 as i16 as f32,
                (_, 4, true) => u as u32 as i32 as f32,
                (_, 8, true) => u as i64 as f32,
                _ => u as f32,
            }
        })
        .collect())
}

/// Exact integer decoding (or rounded float fallback) to `i64` without 24-bit `f32` precision loss.
pub fn decode_i64(t: &Dtype, raw: &[u8]) -> Result<Vec<i64>> {
    let size = t.size;
    if !matches!(size, 1 | 2 | 4 | 8) {
        return Err(err("unsupported number size"));
    }
    Ok(raw
        .chunks_exact(size)
        .map(|s| {
            let mut b = [0u8; 8];
            b[..size].copy_from_slice(s);
            if t.big_endian {
                b[..size].reverse();
            }
            let u = u64::from_le_bytes(b);
            match (t.class, size, t.signed) {
                (1, 2, _) if t.is_bf16 => crate::dtype::bf16_to_f32(u as u16) as i64,
                (1, 2, _) => crate::dtype::f16_to_f32(u as u16) as i64,
                (1, 4, _) => f32::from_bits(u as u32) as i64,
                (1, 8, _) => f64::from_bits(u) as i64,
                (_, 1, true) => u as u8 as i8 as i64,
                (_, 2, true) => u as u16 as i16 as i64,
                (_, 4, true) => u as u32 as i32 as i64,
                (_, 8, true) => u as i64,
                (_, 8, false) => i64::try_from(u).unwrap_or(i64::MAX),
                _ => u as i64,
            }
        })
        .collect())
}

/// How much decoding every dataset of one file may take in memory. A dataset can be gigabytes with
/// nothing stored (its chunks were never written), so sizes are counted before they are read:
/// 2 GB, plus 16 bytes for each byte of the file.
pub struct ReadBudget(u64);

impl ReadBudget {
    pub fn new(file_len: usize) -> ReadBudget {
        ReadBudget((2u64 << 30).saturating_add((file_len as u64).saturating_mul(16)))
    }

    /// The values of a dataset, if they fit in what is left.
    pub fn values(&mut self, file: &File, obj: &Object) -> Result<Vec<f32>> {
        let shape = obj.shape.as_deref().unwrap_or(&[]);
        let need = product(shape)?.saturating_mul(4);
        let left = self.0.checked_sub(need).ok_or_else(|| Error::new("Not read: the datasets of this file expand to far more than it stores (more than ModelDive holds in memory)"))?;
        let v = file.dataset_values(obj)?;
        self.0 = left;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_datatypes_are_capped() {
        let f = File { b: &[], so: 8, sl: 8, base: 0, root: 0 };
        // Class 8 (enumeration), size 4, over and over; then an int32.
        let nest = |n: usize| [[0x18u8, 0, 0, 0, 4, 0, 0, 0].repeat(n), vec![0x10, 8, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0]].concat();
        assert!(f.datatype(&mut Cur::new(&nest(1), 0)).is_ok());
        assert!(f.datatype(&mut Cur::new(&nest(8000), 0)).is_err());
    }

    #[test]
    fn datasets_without_stored_chunks_share_one_budget() {
        let f = File { b: &[], so: 8, sl: 8, base: 0, root: 0 };
        let sparse = |n: u64| Object { shape: Some(vec![n]), dtype: Some(Dtype { class: 0, size: 1, ..Default::default() }), layout: Some(Layout::Chunked { btree: UNDEF, dims: vec![1024, 1] }), ..Default::default() };
        let mut left = ReadBudget::new(1000);
        assert!(left.values(&f, &sparse(1 << 30)).is_err());
        // One that fits is still read as zeros, and what it took is counted.
        assert_eq!(left.values(&f, &sparse(1000)).unwrap(), vec![0.0; 1000]);
        assert_eq!(left.0, (2 << 30) + 16_000 - 4000);
    }

    const F32: [u8; 20] = [0x11, 0x20, 31, 0, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0];
    const I16: [u8; 12] = [0x10, 8, 0, 0, 2, 0, 0, 0, 0, 0, 16, 0];

    /// A fill value message of version 3 holding `value`.
    fn fill3(value: &[u8]) -> Vec<u8> {
        [&[3, 0x29][..], &(value.len() as u32).to_le_bytes(), value].concat()
    }

    fn dataset(f: &File, dtype: &[u8], shape: &[u64], layout: Layout, messages: &[(u16, Vec<u8>)]) -> Object {
        let mut obj = Object { shape: Some(shape.to_vec()), layout: Some(layout), ..Default::default() };
        f.message(&mut obj, 3, dtype).unwrap();
        for (kind, data) in messages {
            let _ = f.message(&mut obj, *kind, data);
        }
        obj
    }

    #[test]
    fn unwritten_data_reads_as_the_fill_value() {
        let nothing = File { b: &[0; 64], so: 8, sl: 8, base: 0, root: 0 };
        let contiguous = || Layout::Contiguous { address: UNDEF, size: 0 };
        let f32s = |messages: &[(u16, Vec<u8>)]| nothing.dataset_values(&dataset(&nothing, &F32, &[3], contiguous(), messages));
        let value = 2.5f32.to_le_bytes();
        let old = |v: &[u8]| [&(v.len() as u32).to_le_bytes()[..], v].concat();
        // Every version of the message, and none.
        assert_eq!(f32s(&[(5, fill3(&value))]).unwrap(), [2.5; 3]);
        assert_eq!(f32s(&[(5, [&[2, 2, 2, 1, 4, 0, 0, 0][..], &value].concat())]).unwrap(), [2.5; 3]);
        assert_eq!(f32s(&[(4, old(&value))]).unwrap(), [2.5; 3]);
        assert_eq!(f32s(&[]).unwrap(), [0.0; 3]);
        assert_eq!(f32s(&[(5, vec![3, 0x09])]).unwrap(), [0.0; 3]);
        assert_eq!(f32s(&[(5, vec![2, 2, 2, 0])]).unwrap(), [0.0; 3]);
        // With both, the newer one counts in either order.
        assert_eq!(f32s(&[(4, old(&[1; 4])), (5, fill3(&value))]).unwrap(), [2.5; 3]);
        assert_eq!(f32s(&[(5, fill3(&value)), (4, old(&[1; 4]))]).unwrap(), [2.5; 3]);
        // An integer type, in every layout without a chunk.
        let minus = (-7i16).to_le_bytes();
        for layout in [contiguous(), Layout::Chunked { btree: UNDEF, dims: vec![4, 2] }, Layout::Chunked4 { dims: vec![4, 2], index: Index::FixedArray(UNDEF), filtered: false }] {
            let obj = dataset(&nothing, &I16, &[6], layout, &[(5, fill3(&minus))]);
            assert_eq!(nothing.dataset_i64(&obj).unwrap(), [-7; 6]);
        }
        // A value of another size than the elements, or cut short: an error or zeros, no panic.
        assert!(f32s(&[(5, fill3(&[1, 2]))]).is_err());
        assert!(f32s(&[(5, fill3(&[1; 400]))]).is_err());
        assert_eq!(f32s(&[(5, vec![3, 0x20, 255, 255, 255, 255, 1])]).unwrap(), [0.0; 3]);
    }

    #[test]
    fn chunks_that_were_not_written_read_as_the_fill_value() {
        // Six int16 in chunks of four; only the second chunk (elements 4 and 5) is stored.
        let mut b = b"TREE\x01\0\x01\0".to_vec();
        b.extend([0xff; 16]);
        let key = |stored: u32, at: u64| [&stored.to_le_bytes()[..], &[0; 4], &at.to_le_bytes(), &[0; 8]].concat();
        b.extend(key(8, 4));
        let child = b.len();
        b.extend([0; 8]);
        b.extend(key(0, 8));
        let data = b.len() as u64;
        b[child..child + 8].copy_from_slice(&data.to_le_bytes());
        for v in [40i16, 50, 60, 70] {
            b.extend(v.to_le_bytes());
        }
        let f = File { b: &b, so: 8, sl: 8, base: 0, root: 0 };
        let obj = dataset(&f, &I16, &[6], Layout::Chunked { btree: 0, dims: vec![4, 2] }, &[(5, fill3(&(-7i16).to_le_bytes()))]);
        assert_eq!(f.dataset_i64(&obj).unwrap(), [-7, -7, -7, -7, 40, 50]);
    }
}
