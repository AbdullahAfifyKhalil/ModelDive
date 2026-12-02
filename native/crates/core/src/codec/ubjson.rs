//! Universal Binary JSON (XGBoost's `.ubj` models) to `Json`. Typed and counted containers are
//! supported; strongly typed numeric arrays become arrays of numbers.

use crate::{Error, Json, Result};

const MAX_DEPTH: usize = 128;

struct P<'a> {
    b: &'a [u8],
    p: usize,
}

fn err() -> Error {
    Error::new("UBJSON: truncated or malformed")
}

impl P<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(err)?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.p).copied()
    }
    fn number(&mut self, t: u8) -> Result<Json> {
        Ok(match t {
            b'i' => Json::Int(self.byte()? as i8 as i64),
            b'U' => Json::Int(self.byte()? as i64),
            b'I' => Json::Int(i16::from_be_bytes(self.take(2)?.try_into().map_err(|_| err())?) as i64),
            b'l' => Json::Int(i32::from_be_bytes(self.take(4)?.try_into().map_err(|_| err())?) as i64),
            b'L' => Json::Int(i64::from_be_bytes(self.take(8)?.try_into().map_err(|_| err())?)),
            b'd' => Json::Float(f32::from_be_bytes(self.take(4)?.try_into().map_err(|_| err())?) as f64),
            b'D' => Json::Float(f64::from_be_bytes(self.take(8)?.try_into().map_err(|_| err())?)),
            _ => return Err(err()),
        })
    }
    fn length(&mut self) -> Result<usize> {
        let t = self.byte()?;
        let n = self.number(t)?.as_i64().ok_or_else(err)?;
        usize::try_from(n).ok().filter(|&n| n <= self.b.len().saturating_mul(8).max(16)).ok_or_else(err)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.length()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u8, depth: usize) -> Result<Json> {
        if depth > MAX_DEPTH {
            return Err(err());
        }
        Ok(match t {
            b'Z' => Json::Null,
            b'N' => return self.value_next(depth),
            b'T' => Json::Bool(true),
            b'F' => Json::Bool(false),
            b'S' | b'H' => Json::Str(self.string()?),
            b'C' => Json::Str((self.byte()? as char).to_string()),
            b'[' | b'{' => self.container(t == b'{', depth)?,
            t => self.number(t)?,
        })
    }
    fn value_next(&mut self, depth: usize) -> Result<Json> {
        let t = self.byte()?;
        self.value(t, depth)
    }
    fn container(&mut self, object: bool, depth: usize) -> Result<Json> {
        let mut typ = None;
        let mut count = None;
        if self.peek() == Some(b'$') {
            self.p += 1;
            typ = Some(self.byte()?);
        }
        if self.peek() == Some(b'#') {
            self.p += 1;
            count = Some(self.length()?);
        }
        let mut items = Vec::new();
        let mut pairs = Vec::new();
        let mut i = 0usize;
        loop {
            match count {
                Some(n) if i >= n => break,
                None if self.peek() == Some(if object { b'}' } else { b']' }) => {
                    self.p += 1;
                    break;
                }
                None if self.peek().is_none() => return Err(err()),
                _ => {}
            }
            let key = if object { Some(self.string()?) } else { None };
            let t = match typ {
                Some(t) => t,
                None => self.byte()?,
            };
            let v = self.value(t, depth + 1)?;
            match key {
                Some(k) => pairs.push((k, v)),
                None => items.push(v),
            }
            i += 1;
        }
        Ok(if object { Json::Object(pairs) } else { Json::Array(items) })
    }
}

pub fn parse(bytes: &[u8]) -> Result<Json> {
    let mut p = P { b: bytes, p: 0 };
    p.value_next(0)
}
