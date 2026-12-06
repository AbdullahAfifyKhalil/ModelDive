//! A bounds-checked reader for FlatBuffers (TensorFlow Lite, ExecuTorch, MNN headers).
//!
//! Every access returns `None` instead of reading outside the buffer, so a corrupt file can only
//! produce missing fields, never a panic.

#[derive(Clone, Copy)]
pub struct Table<'a> {
    buf: &'a [u8],
    pos: usize,
    vtable: usize,
    vt_len: usize,
}

fn u16_at(b: &[u8], p: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(p..p.checked_add(2)?)?.try_into().ok()?))
}
fn u32_at(b: &[u8], p: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(p..p.checked_add(4)?)?.try_into().ok()?))
}
fn u64_at(b: &[u8], p: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(p..p.checked_add(8)?)?.try_into().ok()?))
}

/// Follow a uoffset stored at `p`.
fn deref(b: &[u8], p: usize) -> Option<usize> {
    let target = p.checked_add(u32_at(b, p)? as usize)?;
    (target < b.len()).then_some(target)
}

/// The root table of a buffer.
pub fn root(buf: &[u8]) -> Option<Table<'_>> {
    Table::at(buf, deref(buf, 0)?)
}

/// The 4-byte file identifier after the root offset (e.g. "TFL3").
pub fn identifier(buf: &[u8]) -> Option<&[u8]> {
    buf.get(4..8)
}

impl<'a> Table<'a> {
    pub fn at(buf: &'a [u8], pos: usize) -> Option<Table<'a>> {
        let soff = u32_at(buf, pos)? as i32 as i64;
        let vtable = usize::try_from(pos as i64 - soff).ok()?;
        let vt_len = u16_at(buf, vtable)? as usize;
        if vt_len < 4 || vtable.checked_add(vt_len)? > buf.len() {
            return None;
        }
        Some(Table { buf, pos, vtable, vt_len })
    }

    /// Absolute position of field `i`, when present.
    fn field(&self, i: usize) -> Option<usize> {
        let slot = 4 + 2 * i;
        if slot + 2 > self.vt_len {
            return None;
        }
        let off = u16_at(self.buf, self.vtable + slot)? as usize;
        (off != 0).then(|| self.pos + off)
    }

    pub fn has(&self, i: usize) -> bool {
        self.field(i).is_some()
    }
    pub fn u8(&self, i: usize, default: u8) -> u8 {
        self.field(i).and_then(|p| self.buf.get(p).copied()).unwrap_or(default)
    }
    pub fn bool(&self, i: usize) -> bool {
        self.u8(i, 0) != 0
    }
    pub fn i32(&self, i: usize, default: i32) -> i32 {
        self.field(i).and_then(|p| u32_at(self.buf, p)).map_or(default, |v| v as i32)
    }
    pub fn u32(&self, i: usize, default: u32) -> u32 {
        self.field(i).and_then(|p| u32_at(self.buf, p)).unwrap_or(default)
    }
    pub fn u64(&self, i: usize, default: u64) -> u64 {
        self.field(i).and_then(|p| u64_at(self.buf, p)).unwrap_or(default)
    }
    pub fn i64(&self, i: usize, default: i64) -> i64 {
        self.field(i).and_then(|p| u64_at(self.buf, p)).map_or(default, |v| v as i64)
    }
    pub fn bools(&self, i: usize) -> Vec<bool> {
        self.bytes(i).map(|b| b.iter().map(|&v| v != 0).collect()).unwrap_or_default()
    }
    pub fn f32(&self, i: usize, default: f32) -> f32 {
        self.field(i).and_then(|p| u32_at(self.buf, p)).map_or(default, f32::from_bits)
    }
    pub fn table(&self, i: usize) -> Option<Table<'a>> {
        Table::at(self.buf, deref(self.buf, self.field(i)?)?)
    }
    pub fn string(&self, i: usize) -> Option<String> {
        self.bytes(i).map(|b| String::from_utf8_lossy(b).into_owned())
    }
    /// A vector of bytes (also strings).
    pub fn bytes(&self, i: usize) -> Option<&'a [u8]> {
        let v = deref(self.buf, self.field(i)?)?;
        let n = u32_at(self.buf, v)? as usize;
        self.buf.get(v + 4..(v + 4).checked_add(n)?)
    }
    /// Raw bytes of a vector of fixed-size inline structs of `width` bytes each.
    pub fn structs(&self, i: usize, width: usize) -> Option<&'a [u8]> {
        let (s, n) = self.vector(i, width)?;
        self.buf.get(s..s.checked_add(n.checked_mul(width)?)?)
    }
    /// A vector of scalars of `width` bytes: (start, count).
    fn vector(&self, i: usize, width: usize) -> Option<(usize, usize)> {
        let v = deref(self.buf, self.field(i)?)?;
        let n = u32_at(self.buf, v)? as usize;
        let end = (v + 4).checked_add(n.checked_mul(width)?)?;
        (end <= self.buf.len()).then_some((v + 4, n))
    }
    pub fn i32s(&self, i: usize) -> Vec<i32> {
        self.vector(i, 4).map(|(s, n)| (0..n).filter_map(|k| u32_at(self.buf, s + 4 * k)).map(|v| v as i32).collect()).unwrap_or_default()
    }
    pub fn i64s(&self, i: usize) -> Vec<i64> {
        self.vector(i, 8).map(|(s, n)| (0..n).filter_map(|k| u64_at(self.buf, s + 8 * k)).map(|v| v as i64).collect()).unwrap_or_default()
    }
    pub fn f64(&self, i: usize, default: f64) -> f64 {
        self.field(i).and_then(|p| u64_at(self.buf, p)).map_or(default, f64::from_bits)
    }
    pub fn f64s(&self, i: usize) -> Vec<f64> {
        self.vector(i, 8).map(|(s, n)| (0..n).filter_map(|k| u64_at(self.buf, s + 8 * k)).map(f64::from_bits).collect()).unwrap_or_default()
    }
    pub fn f32s(&self, i: usize) -> Vec<f32> {
        self.vector(i, 4).map(|(s, n)| (0..n).filter_map(|k| u32_at(self.buf, s + 4 * k)).map(f32::from_bits).collect()).unwrap_or_default()
    }
    /// A vector of tables.
    pub fn tables(&self, i: usize) -> Vec<Table<'a>> {
        self.vector(i, 4).map(|(s, n)| (0..n).filter_map(|k| Table::at(self.buf, deref(self.buf, s + 4 * k)?)).collect()).unwrap_or_default()
    }
    /// A vector of strings.
    pub fn strings(&self, i: usize) -> Vec<String> {
        self.vector(i, 4)
            .map(|(s, n)| {
                (0..n)
                    .filter_map(|k| {
                        let p = deref(self.buf, s + 4 * k)?;
                        let len = u32_at(self.buf, p)? as usize;
                        self.buf.get(p + 4..(p + 4).checked_add(len)?).map(|b| String::from_utf8_lossy(b).into_owned())
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}
