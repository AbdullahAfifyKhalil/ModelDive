//! MessagePack, parsed into a tree whose binary payloads stay as offsets into the input (so a
//! multi-gigabyte Flax checkpoint is walked without copying its weights).
//!
//! Untrusted input: lengths are checked against the remaining bytes, nesting is capped.

use crate::{bail, Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    /// Bytes at `offset..offset + len` of the input.
    Bin { offset: usize, len: usize },
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
    /// An extension value: its type and payload position.
    Ext { kind: i8, offset: usize, len: usize },
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::UInt(v) => Some(v),
            Value::Int(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    /// A map key as text (Flax keys are strings; integers appear for list indices).
    pub fn key_text(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::UInt(v) => v.to_string(),
            Value::Int(v) => v.to_string(),
            Value::Bool(b) => b.to_string(),
            other => format!("{other:?}"),
        }
    }
}

const MAX_DEPTH: usize = 128;
const MAX_ITEMS: usize = 50_000_000;

pub struct Parser<'a> {
    data: &'a [u8],
    pub pos: usize,
    /// Base added to every offset (when `data` is a slice of a larger input).
    base: usize,
    items: usize,
}

impl<'a> Parser<'a> {
    pub fn new(data: &'a [u8], base: usize) -> Parser<'a> {
        Parser { data, pos: 0, base, items: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or_else(|| Error::new("MessagePack data ends early"))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn be(&mut self, n: usize) -> Result<u64> {
        Ok(self.take(n)?.iter().fold(0u64, |a, &b| (a << 8) | b as u64))
    }

    fn span(&mut self, n: usize) -> Result<(usize, usize)> {
        let at = self.pos;
        self.take(n)?;
        Ok((self.base + at, n))
    }

    fn text(&mut self, n: usize) -> Result<Value> {
        Ok(Value::Str(String::from_utf8_lossy(self.take(n)?).into_owned()))
    }

    fn count(&mut self, n: usize) -> Result<usize> {
        self.items = self.items.saturating_add(n);
        // Each item needs at least one byte.
        if self.items > MAX_ITEMS || n > self.data.len() - self.pos {
            bail!("MessagePack container claims more items than the data holds");
        }
        Ok(n)
    }

    pub fn value(&mut self) -> Result<Value> {
        self.value_at(0)
    }

    fn value_at(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH {
            bail!("MessagePack nesting is too deep");
        }
        let b = self.take(1)?[0];
        Ok(match b {
            0x00..=0x7f => Value::UInt(b as u64),
            0x80..=0x8f => self.map((b & 0x0f) as usize, depth)?,
            0x90..=0x9f => self.array((b & 0x0f) as usize, depth)?,
            0xa0..=0xbf => self.text((b & 0x1f) as usize)?,
            0xc0 => Value::Nil,
            0xc2 => Value::Bool(false),
            0xc3 => Value::Bool(true),
            0xc4..=0xc6 => {
                let n = self.be(1 << (b - 0xc4))? as usize;
                let (offset, len) = self.span(n)?;
                Value::Bin { offset, len }
            }
            0xc7..=0xc9 => {
                let n = self.be(1 << (b - 0xc7))? as usize;
                let kind = self.take(1)?[0] as i8;
                let (offset, len) = self.span(n)?;
                Value::Ext { kind, offset, len }
            }
            0xca => Value::Float(f32::from_bits(self.be(4)? as u32) as f64),
            0xcb => Value::Float(f64::from_bits(self.be(8)?)),
            0xcc..=0xcf => Value::UInt(self.be(1 << (b - 0xcc))?),
            0xd0 => Value::Int(self.be(1)? as u8 as i8 as i64),
            0xd1 => Value::Int(self.be(2)? as u16 as i16 as i64),
            0xd2 => Value::Int(self.be(4)? as u32 as i32 as i64),
            0xd3 => Value::Int(self.be(8)? as i64),
            0xd4..=0xd8 => {
                let kind = self.take(1)?[0] as i8;
                let (offset, len) = self.span(1 << (b - 0xd4))?;
                Value::Ext { kind, offset, len }
            }
            0xd9..=0xdb => {
                let n = self.be(1 << (b - 0xd9))? as usize;
                self.text(n)?
            }
            0xdc | 0xdd => {
                let n = self.be(if b == 0xdc { 2 } else { 4 })? as usize;
                self.array(n, depth)?
            }
            0xde | 0xdf => {
                let n = self.be(if b == 0xde { 2 } else { 4 })? as usize;
                self.map(n, depth)?
            }
            0xe0..=0xff => Value::Int(b as i8 as i64),
            _ => bail!("Corrupt MessagePack data (byte {b:#x})"),
        })
    }

    fn array(&mut self, n: usize, depth: usize) -> Result<Value> {
        let n = self.count(n)?;
        let mut v = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            v.push(self.value_at(depth + 1)?);
        }
        Ok(Value::Array(v))
    }

    fn map(&mut self, n: usize, depth: usize) -> Result<Value> {
        let n = self.count(n)?;
        let mut v = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            let k = self.value_at(depth + 1)?;
            v.push((k, self.value_at(depth + 1)?));
        }
        Ok(Value::Map(v))
    }
}

/// Parse one value from the start of `data`.
pub fn parse(data: &[u8]) -> Result<Value> {
    Parser::new(data, 0).value()
}
