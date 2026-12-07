//! A bounds-checked protocol-buffer wire reader (TensorFlow GraphDef / SavedModel / checkpoints,
//! Core ML specs). Messages are decoded one level at a time: `Msg::parse` splits a message into
//! fields, sub-messages are parsed only when asked for. Malformed input gives empty results or
//! errors, never a panic.

use crate::{bail, Result};

#[derive(Clone, Copy, Debug)]
pub enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

#[derive(Clone, Default, Debug)]
pub struct Msg<'a> {
    pub fields: Vec<(u32, Value<'a>)>,
}

pub fn varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&byte) = b.get(*pos) else { bail!("protobuf data ends inside a number") };
        *pos += 1;
        value |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("protobuf number is too long")
}

fn take<'a>(b: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos.checked_add(n).filter(|&e| e <= b.len());
    let Some(end) = end else { bail!("protobuf field runs past the end") };
    let out = &b[*pos..end];
    *pos = end;
    Ok(out)
}

impl<'a> Msg<'a> {
    /// Split a message into its fields.
    pub fn parse(b: &'a [u8]) -> Result<Msg<'a>> {
        let mut fields = Vec::new();
        let mut pos = 0;
        while pos < b.len() {
            let key = varint(b, &mut pos)?;
            let raw_num = key >> 3;
            if raw_num == 0 || raw_num > 536_870_911 {
                bail!("protobuf field number out of range");
            }
            let number = raw_num as u32;
            let value = match key & 7 {
                0 => Value::Varint(varint(b, &mut pos)?),
                1 => Value::Fixed64(u64::from_le_bytes(take(b, &mut pos, 8)?.try_into().unwrap_or([0; 8]))),
                5 => Value::Fixed32(u32::from_le_bytes(take(b, &mut pos, 4)?.try_into().unwrap_or([0; 4]))),
                2 => {
                    let n = varint(b, &mut pos)?;
                    let n = usize::try_from(n).unwrap_or(usize::MAX);
                    Value::Bytes(take(b, &mut pos, n)?)
                }
                w => bail!("protobuf wire type {w} is not supported"),
            };
            fields.push((number, value));
        }
        Ok(Msg { fields })
    }

    /// Parse, or an empty message when the bytes are malformed.
    pub fn lenient(b: &'a [u8]) -> Msg<'a> {
        Msg::parse(b).unwrap_or_default()
    }

    fn last(&self, n: u32) -> Option<Value<'a>> {
        self.fields.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| *v)
    }

    pub fn has(&self, n: u32) -> bool {
        self.fields.iter().any(|(k, _)| *k == n)
    }

    pub fn uint(&self, n: u32) -> u64 {
        match self.last(n) {
            Some(Value::Varint(v) | Value::Fixed64(v)) => v,
            Some(Value::Fixed32(v)) => v as u64,
            _ => 0,
        }
    }
    pub fn int(&self, n: u32) -> i64 {
        self.uint(n) as i64
    }
    pub fn bool(&self, n: u32) -> bool {
        self.uint(n) != 0
    }
    pub fn f32(&self, n: u32) -> Option<f32> {
        match self.last(n) {
            Some(Value::Fixed32(v)) => Some(f32::from_bits(v)),
            Some(Value::Fixed64(v)) => Some(f64::from_bits(v) as f32),
            _ => None,
        }
    }
    pub fn f64(&self, n: u32) -> Option<f64> {
        match self.last(n) {
            Some(Value::Fixed64(v)) => Some(f64::from_bits(v)),
            Some(Value::Fixed32(v)) => Some(f32::from_bits(v) as f64),
            _ => None,
        }
    }
    pub fn bytes(&self, n: u32) -> Option<&'a [u8]> {
        match self.last(n) {
            Some(Value::Bytes(b)) => Some(b),
            _ => None,
        }
    }
    pub fn string(&self, n: u32) -> String {
        self.bytes(n).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default()
    }
    pub fn msg(&self, n: u32) -> Option<Msg<'a>> {
        self.bytes(n).and_then(|b| Msg::parse(b).ok())
    }
    pub fn all_bytes(&self, n: u32) -> Vec<&'a [u8]> {
        self.fields.iter().filter(|(k, _)| *k == n).filter_map(|(_, v)| if let Value::Bytes(b) = v { Some(*b) } else { None }).collect()
    }
    pub fn msgs(&self, n: u32) -> Vec<Msg<'a>> {
        self.all_bytes(n).into_iter().filter_map(|b| Msg::parse(b).ok()).collect()
    }
    pub fn strings(&self, n: u32) -> Vec<String> {
        self.all_bytes(n).into_iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect()
    }
    /// A repeated integer field, packed or not.
    pub fn uints(&self, n: u32) -> Vec<u64> {
        let mut out = Vec::new();
        for (k, v) in &self.fields {
            if *k != n {
                continue;
            }
            match v {
                Value::Varint(x) | Value::Fixed64(x) => out.push(*x),
                Value::Fixed32(x) => out.push(*x as u64),
                Value::Bytes(b) => {
                    let mut pos = 0;
                    while pos < b.len() {
                        match varint(b, &mut pos) {
                            Ok(x) => out.push(x),
                            Err(_) => break,
                        }
                    }
                }
            }
        }
        out
    }
    pub fn ints(&self, n: u32) -> Vec<i64> {
        self.uints(n).into_iter().map(|v| v as i64).collect()
    }
    /// A repeated float field, packed or not.
    pub fn f32s(&self, n: u32) -> Vec<f32> {
        let mut out = Vec::new();
        for (k, v) in &self.fields {
            if *k != n {
                continue;
            }
            match v {
                Value::Fixed32(x) => out.push(f32::from_bits(*x)),
                Value::Bytes(b) => out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
                _ => {}
            }
        }
        out
    }
    /// A repeated double field, packed or not.
    pub fn f64s(&self, n: u32) -> Vec<f64> {
        let mut out = Vec::new();
        for (k, v) in &self.fields {
            if *k != n {
                continue;
            }
            match v {
                Value::Fixed64(x) => out.push(f64::from_bits(*x)),
                Value::Bytes(b) => out.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8])))),
                _ => {}
            }
        }
        out
    }
    /// A `map<string, Message>` field: (key, value message) pairs.
    pub fn map(&self, n: u32) -> Vec<(String, Msg<'a>)> {
        self.msgs(n).into_iter().map(|e| (e.string(1), e.msg(2).unwrap_or_default())).collect()
    }
    /// A `map<string, string>` field.
    pub fn string_map(&self, n: u32) -> Vec<(String, String)> {
        self.msgs(n).into_iter().map(|e| (e.string(1), e.string(2))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_fields_and_rejects_garbage() {
        // field 1 varint 150, field 2 bytes "hi", field 3 packed [1, 2, 300]
        let b = [0x08, 0x96, 0x01, 0x12, 0x02, b'h', b'i', 0x1a, 0x04, 0x01, 0x02, 0xac, 0x02];
        let m = Msg::parse(&b).unwrap();
        assert_eq!(m.uint(1), 150);
        assert_eq!(m.string(2), "hi");
        assert_eq!(m.uints(3), vec![1, 2, 300]);
        assert!(Msg::parse(&[0x12, 0x7f]).is_err());
        assert!(Msg::parse(&[0x0b]).is_err());
    }
}
