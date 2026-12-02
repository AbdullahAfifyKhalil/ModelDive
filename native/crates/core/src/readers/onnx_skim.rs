//! Reading an ONNX file that sits on a server without fetching its weights: the protobuf is
//! walked with small range reads, every initializer's `raw_data` is skipped and replaced by an
//! external-data reference to the same file (offset + length), and the rest is copied. The
//! result is a small "skeleton" ModelProto that the normal reader parses; tensor values are then
//! read from the remote file only when asked for.

use crate::blob::Blob;
use crate::{bail, Result};

/// Raw data longer than this is left on the server (all of it: offsets into the skeleton would
/// not point into the remote file).
const KEEP: u64 = 0;
/// Fields longer than this are copied with block reads, shorter ones with small pages.
const BIG: u64 = 256 << 10;

struct Reader<'a> {
    blob: &'a Blob,
    /// The last aligned span read (start, bytes): most field reads land in it, so the walk does
    /// not go back to the block cache for every few bytes.
    win: std::cell::RefCell<(u64, Vec<u8>)>,
}

const SPAN: u64 = 16 << 10;

impl Reader<'_> {
    fn small(&self, at: u64, len: usize) -> Result<Vec<u8>> {
        let end = at.checked_add(len as u64).filter(|&e| e <= self.blob.len()).ok_or_else(|| crate::Error::new("The ONNX file is truncated"))?;
        {
            let w = self.win.borrow();
            if at >= w.0 && end <= w.0 + w.1.len() as u64 {
                return Ok(w.1[(at - w.0) as usize..(end - w.0) as usize].to_vec());
            }
        }
        let a = at / SPAN * SPAN;
        let b = end.div_ceil(SPAN).saturating_mul(SPAN).min(self.blob.len());
        let data = self.blob.peek(a, (b - a) as usize)?;
        let out = data.get((at - a) as usize..(end - a) as usize).map(<[u8]>::to_vec).ok_or_else(|| crate::Error::new("The ONNX file is truncated"))?;
        *self.win.borrow_mut() = (a, data);
        Ok(out)
    }

    fn varint(&self, pos: &mut u64) -> Result<u64> {
        let bytes = self.small(*pos, 10.min((self.blob.len() - *pos) as usize))?;
        let mut value = 0u64;
        for (i, &b) in bytes.iter().enumerate() {
            value |= ((b & 0x7F) as u64) << (7 * i);
            if b & 0x80 == 0 {
                *pos += i as u64 + 1;
                return Ok(value);
            }
        }
        bail!("The ONNX file has a malformed number")
    }

    fn bytes(&self, at: u64, len: u64) -> Result<Vec<u8>> {
        if at.checked_add(len).is_none_or(|e| e > self.blob.len()) {
            bail!("The ONNX file is truncated");
        }
        if len > BIG { self.blob.read(at, len as usize) } else { self.small(at, len as usize) }
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn put_bytes(out: &mut Vec<u8>, number: u32, data: &[u8]) {
    put_varint(out, ((number as u64) << 3) | 2);
    put_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// Walk the fields of the message at `start..end`; `visit(number, wire, value_start, len)` gets
/// each length-delimited field, others are copied as they are.
fn walk(r: &Reader, start: u64, end: u64, out: &mut Vec<u8>, visit: &mut dyn FnMut(&Reader, u32, u64, u64, &mut Vec<u8>) -> Result<()>) -> Result<()> {
    let mut pos = start;
    while pos < end {
        let key_at = pos;
        let key = r.varint(&mut pos)?;
        let number = (key >> 3) as u32;
        match key & 7 {
            0 => {
                r.varint(&mut pos)?;
                out.extend_from_slice(&r.bytes(key_at, pos - key_at)?);
            }
            1 => {
                pos += 8;
                out.extend_from_slice(&r.bytes(key_at, pos - key_at)?);
            }
            5 => {
                pos += 4;
                out.extend_from_slice(&r.bytes(key_at, pos - key_at)?);
            }
            2 => {
                let len = r.varint(&mut pos)?;
                if pos.checked_add(len).is_none_or(|e| e > end) {
                    bail!("The ONNX file is truncated");
                }
                visit(r, number, pos, len, out)?;
                pos += len;
            }
            w => bail!("The ONNX file uses protobuf wire type {w}, which is not supported"),
        }
    }
    if pos != end {
        bail!("The ONNX file is truncated");
    }
    Ok(())
}

fn copy(r: &Reader, number: u32, at: u64, len: u64, out: &mut Vec<u8>) -> Result<()> {
    let data = r.bytes(at, len)?;
    put_bytes(out, number, &data);
    Ok(())
}

/// Attribute tensors with more raw data than this lose it in the skeleton (the reader keeps
/// Constant values only up to about a million anyway).
const CONSTANT_KEEP: u64 = 4 << 20;

/// A NodeProto (field 1 of the graph) copied with its large Constant tensor values left out.
fn node(r: &Reader, at: u64, len: u64, out: &mut Vec<u8>) -> Result<()> {
    let mut node = Vec::new();
    walk(r, at, at + len, &mut node, &mut |r, n, at, len, out| {
        if n != 5 {
            return copy(r, n, at, len, out);
        }
        let mut attr = Vec::new();
        walk(r, at, at + len, &mut attr, &mut |r, n, at, len, out| {
            if n != 5 {
                return copy(r, n, at, len, out);
            }
            let mut t = Vec::new();
            walk(r, at, at + len, &mut t, &mut |r, n, at, len, out| if n == 9 && len > CONSTANT_KEEP { Ok(()) } else { copy(r, n, at, len, out) })?;
            put_bytes(out, 5, &t);
            Ok(())
        })?;
        put_bytes(out, 5, &attr);
        Ok(())
    })?;
    put_bytes(out, 1, &node);
    Ok(())
}

/// The skeleton of a remote ONNX file named `file_name` (referenced by its own initializers).
pub fn skeleton(blob: &Blob, file_name: &str) -> Result<Vec<u8>> {
    let r = Reader { blob, win: std::cell::RefCell::new((0, Vec::new())) };
    let mut model = Vec::new();
    walk(&r, 0, blob.len(), &mut model, &mut |r, n, at, len, out| {
        if n != 7 {
            return copy(r, n, at, len, out);
        }
        let mut graph = Vec::new();
        walk(r, at, at + len, &mut graph, &mut |r, n, at, len, out| {
            if n == 1 && len > BIG {
                // A node holding a large Constant: keep the node, drop big attribute values.
                return node(r, at, len, out);
            }
            if n != 5 {
                return copy(r, n, at, len, out);
            }
            let mut tensor = Vec::new();
            let mut external = None;
            walk(r, at, at + len, &mut tensor, &mut |r, n, at, len, out| {
                if n == 9 && len > KEEP {
                    external = Some((at, len));
                    Ok(())
                } else {
                    copy(r, n, at, len, out)
                }
            })?;
            if let Some((offset, length)) = external {
                for (k, v) in [("location", file_name.to_string()), ("offset", offset.to_string()), ("length", length.to_string())] {
                    let mut kv = Vec::new();
                    put_bytes(&mut kv, 1, k.as_bytes());
                    put_bytes(&mut kv, 2, v.as_bytes());
                    put_bytes(&mut tensor, 13, &kv);
                }
                put_varint(&mut tensor, 14 << 3);
                put_varint(&mut tensor, 1);
            }
            put_bytes(out, 5, &tensor);
            Ok(())
        })?;
        put_bytes(out, 7, &graph);
        Ok(())
    })?;
    Ok(model)
}
