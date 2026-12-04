//! Thrift compact protocol, just enough to read Parquet's metadata and page headers.
//!
//! Structures are read into a generic tree (`Field` values keyed by field id), so the Parquet code
//! can pick the fields it needs without a schema compiler.

use crate::{bail, Result};

/// A decoded Thrift value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Double(f64),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    /// (field id, value), in file order.
    Struct(Vec<(i16, Value)>),
}

impl Value {
    pub fn field(&self, id: i16) -> Option<&Value> {
        match self {
            Value::Struct(fields) => fields.iter().find(|(k, _)| *k == id).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn int(&self, id: i16) -> Option<i64> {
        match self.field(id)? {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }
    pub fn str(&self, id: i16) -> Option<String> {
        match self.field(id)? {
            Value::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        }
    }
    pub fn list(&self, id: i16) -> &[Value] {
        match self.field(id) {
            Some(Value::List(items)) => items,
            _ => &[],
        }
    }
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }
}

pub struct Reader<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, pos: 0 }
    }

    fn byte(&mut self) -> Result<u8> {
        let Some(&b) = self.data.get(self.pos) else { bail!("Thrift data ends early") };
        self.pos += 1;
        Ok(b)
    }

    pub fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            out |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
        }
        bail!("Thrift varint is too long")
    }

    fn zigzag(&mut self) -> Result<i64> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    fn bytes(&mut self) -> Result<Vec<u8>> {
        let n = usize::try_from(self.varint()?).map_err(|_| crate::Error::new("Thrift string runs past the end"))?;
        let Some(end) = self.pos.checked_add(n) else { bail!("Thrift string runs past the end") };
        let Some(b) = self.data.get(self.pos..end) else { bail!("Thrift string runs past the end") };
        self.pos = end;
        Ok(b.to_vec())
    }

    fn value(&mut self, kind: u8, depth: usize) -> Result<Value> {
        if depth > 64 {
            bail!("Thrift data is nested too deeply");
        }
        Ok(match kind {
            1 => Value::Bool(true),
            2 => Value::Bool(false),
            3 => Value::Int(self.byte()? as i8 as i64),
            4..=6 => Value::Int(self.zigzag()?),
            7 => {
                let Some(end) = self.pos.checked_add(8) else { bail!("Thrift double ends early") };
                let Some(b) = self.data.get(self.pos..end) else { bail!("Thrift double ends early") };
                self.pos = end;
                Value::Double(f64::from_le_bytes(b.try_into().unwrap()))
            }
            8 => Value::Bytes(self.bytes()?),
            9 | 10 => {
                let head = self.byte()?;
                let elem = head & 0x0f;
                let n = if head >> 4 == 15 { usize::try_from(self.varint()?).map_err(|_| crate::Error::new("Thrift list is longer than the data"))? } else { (head >> 4) as usize };
                if n > self.data.len().saturating_sub(self.pos) {
                    bail!("Thrift list is longer than the data");
                }
                let mut items = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    // Booleans in lists are one byte each.
                    let item = if elem == 1 || elem == 2 { Value::Bool(self.byte()? == 1) } else { self.value(elem, depth + 1)? };
                    items.push(item);
                }
                Value::List(items)
            }
            11 => {
                let n = usize::try_from(self.varint()?).map_err(|_| crate::Error::new("Thrift map is longer than the data"))?;
                if n > self.data.len().saturating_sub(self.pos) {
                    bail!("Thrift map is longer than the data");
                }
                let mut items = Vec::with_capacity(n.min(4096));
                if n > 0 {
                    let kinds = self.byte()?;
                    for _ in 0..n {
                        let k = self.value(kinds >> 4, depth + 1)?;
                        let v = self.value(kinds & 0x0f, depth + 1)?;
                        items.push(Value::List(vec![k, v]));
                    }
                }
                Value::List(items)
            }
            12 => self.structure(depth + 1)?,
            k => bail!("Unknown Thrift type {k}"),
        })
    }

    fn structure(&mut self, depth: usize) -> Result<Value> {
        let mut fields = Vec::new();
        let mut last = 0i16;
        loop {
            let head = self.byte()?;
            let kind = head & 0x0f;
            if kind == 0 {
                return Ok(Value::Struct(fields));
            }
            let delta = (head >> 4) as i16;
            let id = if delta == 0 { self.zigzag()? as i16 } else { last + delta };
            last = id;
            fields.push((id, self.value(kind, depth)?));
        }
    }

    /// Read one struct from the current position.
    pub fn read_struct(&mut self) -> Result<Value> {
        self.structure(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_small_struct() {
        // struct { 1: i32 = 5, 2: string = "ab", 3: list<i32> = [1, -2], 4: bool = true }
        let data = [0x15, 0x0a, 0x18, 0x02, b'a', b'b', 0x19, 0x25, 0x02, 0x03, 0x11, 0x00];
        let v = Reader::new(&data).read_struct().unwrap();
        assert_eq!(v.int(1), Some(5));
        assert_eq!(v.str(2).as_deref(), Some("ab"));
        assert_eq!(v.list(3), &[Value::Int(1), Value::Int(-2)]);
        assert_eq!(v.int(4), Some(1));
    }
}
