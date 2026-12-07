//! Protocol Buffers text format (`.prototxt`, `.pbtxt`): a tree of named fields.
//!
//! The parser keeps every field in file order with its raw spelling; readers ask for typed values.
//! `encode` turns a text message into the binary wire format with a small field table, so readers
//! written against `codec::proto::Msg` can read text files unchanged. Untrusted input: nesting depth
//! and field counts are bounded, errors are values.

use crate::{bail, Result};

/// Deepest nesting accepted.
const MAX_DEPTH: usize = 64;
/// Most fields in one file (all levels).
const MAX_FIELDS: usize = 8 << 20;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// An unquoted token: a number, an identifier (enum name, true/false).
    Token(String),
    /// A quoted string, escapes decoded (adjacent strings are joined).
    Bytes(Vec<u8>),
    Msg(Message),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Message {
    pub fields: Vec<(String, Value)>,
}

impl Value {
    pub fn text(&self) -> Option<String> {
        match self {
            Value::Token(t) => Some(t.clone()),
            Value::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
            Value::Msg(_) => None,
        }
    }
    pub fn f64(&self) -> Option<f64> {
        let t = match self {
            Value::Token(t) => t.as_str(),
            _ => return None,
        };
        parse_number(t)
    }
}

/// Numbers as the text format spells them: ints (hex, octal), floats with an `f` suffix, inf, nan.
pub fn parse_number(t: &str) -> Option<f64> {
    let (neg, body) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t),
    };
    let lower = body.to_ascii_lowercase();
    let v = if let Some(h) = lower.strip_prefix("0x") {
        u64::from_str_radix(h, 16).ok()? as f64
    } else if lower == "inf" || lower == "infinity" || lower == "inff" {
        f64::INFINITY
    } else if lower == "nan" || lower == "nanf" {
        f64::NAN
    } else {
        let b = lower.strip_suffix('f').filter(|s| s.contains('.') || s.contains('e')).unwrap_or(&lower);
        b.parse::<f64>().ok()?
    };
    Some(if neg { -v } else { v })
}

impl Message {
    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Value> + 'a {
        self.fields.iter().filter(move |(k, _)| k == name).map(|(_, v)| v)
    }
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.fields.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }
    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }
    pub fn str(&self, name: &str) -> Option<String> {
        self.get(name).and_then(Value::text)
    }
    pub fn strs(&self, name: &str) -> Vec<String> {
        self.all(name).filter_map(Value::text).collect()
    }
    pub fn f64(&self, name: &str) -> Option<f64> {
        self.get(name).and_then(Value::f64)
    }
    pub fn f64s(&self, name: &str) -> Vec<f64> {
        self.all(name).filter_map(Value::f64).collect()
    }
    pub fn int(&self, name: &str, default: i64) -> i64 {
        self.f64(name).filter(|v| v.is_finite()).map_or(default, |v| v as i64)
    }
    pub fn ints(&self, name: &str) -> Vec<i64> {
        self.f64s(name).into_iter().filter(|v| v.is_finite()).map(|v| v as i64).collect()
    }
    pub fn float(&self, name: &str, default: f32) -> f32 {
        self.f64(name).map_or(default, |v| v as f32)
    }
    pub fn bool(&self, name: &str, default: bool) -> bool {
        match self.get(name) {
            Some(Value::Token(t)) => matches!(t.as_str(), "true" | "True" | "t" | "1"),
            _ => default,
        }
    }
    pub fn msg(&self, name: &str) -> Option<&Message> {
        self.fields.iter().find_map(|(k, v)| if let (true, Value::Msg(m)) = (k == name, v) { Some(m) } else { None })
    }
    pub fn msgs<'a>(&'a self, name: &'a str) -> Vec<&'a Message> {
        self.all(name).filter_map(|v| if let Value::Msg(m) = v { Some(m) } else { None }).collect()
    }
}

struct Lexer<'a> {
    b: &'a [u8],
    pos: usize,
    fields: usize,
}

#[derive(Debug, PartialEq)]
enum Tok {
    Ident(String),
    Str(Vec<u8>),
    Punct(u8),
    End,
}

impl Lexer<'_> {
    fn skip(&mut self) {
        while self.pos < self.b.len() {
            match self.b[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                b'#' => {
                    while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }
    fn peek(&mut self) -> Result<Tok> {
        let save = self.pos;
        let t = self.next();
        self.pos = save;
        t
    }
    fn next(&mut self) -> Result<Tok> {
        self.skip();
        let Some(&c) = self.b.get(self.pos) else { return Ok(Tok::End) };
        if c == b'"' || c == b'\'' {
            let mut out = Vec::new();
            // Adjacent string literals concatenate.
            loop {
                self.string(&mut out)?;
                self.skip();
                match self.b.get(self.pos) {
                    Some(b'"') | Some(b'\'') => continue,
                    _ => break,
                }
            }
            return Ok(Tok::Str(out));
        }
        if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'+' | b'.') {
            let start = self.pos;
            while self.pos < self.b.len() && (self.b[self.pos].is_ascii_alphanumeric() || matches!(self.b[self.pos], b'_' | b'-' | b'+' | b'.')) {
                self.pos += 1;
            }
            return Ok(Tok::Ident(String::from_utf8_lossy(&self.b[start..self.pos]).into_owned()));
        }
        if c == b'[' {
            // An extension or Any type name: `[type.googleapis.com/x.Y]` is one identifier.
            let rest = &self.b[self.pos..];
            if let Some(end) = rest.iter().position(|&x| x == b']') {
                let inner = &rest[1..end];
                if !inner.is_empty() && inner.iter().all(|&x| x.is_ascii_alphanumeric() || matches!(x, b'_' | b'.' | b'/')) && inner.iter().any(|&x| x.is_ascii_alphabetic()) {
                    self.pos += end + 1;
                    return Ok(Tok::Ident(String::from_utf8_lossy(&rest[..=end]).into_owned()));
                }
            }
        }
        self.pos += 1;
        Ok(Tok::Punct(c))
    }
    fn string(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let q = self.b[self.pos];
        self.pos += 1;
        loop {
            let Some(&c) = self.b.get(self.pos) else { bail!("unterminated string") };
            self.pos += 1;
            if c == q {
                return Ok(());
            }
            if c == b'\n' {
                bail!("newline inside a string");
            }
            if c != b'\\' {
                out.push(c);
                continue;
            }
            let Some(&e) = self.b.get(self.pos) else { bail!("unterminated escape") };
            self.pos += 1;
            match e {
                b'n' => out.push(b'\n'),
                b't' => out.push(b'\t'),
                b'r' => out.push(b'\r'),
                b'a' => out.push(7),
                b'b' => out.push(8),
                b'f' => out.push(12),
                b'v' => out.push(11),
                b'x' | b'X' => {
                    let mut v = 0u32;
                    let mut k = 0;
                    while k < 2 && self.b.get(self.pos).is_some_and(u8::is_ascii_hexdigit) {
                        v = v * 16 + (self.b[self.pos] as char).to_digit(16).unwrap_or(0);
                        self.pos += 1;
                        k += 1;
                    }
                    out.push(v as u8);
                }
                b'0'..=b'7' => {
                    let mut v = u32::from(e - b'0');
                    let mut k = 1;
                    while k < 3 && self.b.get(self.pos).is_some_and(|c| (b'0'..=b'7').contains(c)) {
                        v = v * 8 + u32::from(self.b[self.pos] - b'0');
                        self.pos += 1;
                        k += 1;
                    }
                    out.push(v as u8);
                }
                other => out.push(other),
            }
        }
    }
}

/// Parse a whole text-format message.
pub fn parse(text: &[u8]) -> Result<Message> {
    let mut lx = Lexer { b: text, pos: 0, fields: 0 };
    let m = message(&mut lx, None, 0)?;
    Ok(m)
}

fn message(lx: &mut Lexer, close: Option<u8>, depth: usize) -> Result<Message> {
    if depth > MAX_DEPTH {
        bail!("text proto nested too deeply");
    }
    let mut m = Message::default();
    loop {
        let t = lx.next()?;
        let name = match t {
            Tok::End if close.is_none() => return Ok(m),
            Tok::End => bail!("unexpected end of text proto"),
            Tok::Punct(c) if Some(c) == close => return Ok(m),
            Tok::Punct(b',') | Tok::Punct(b';') => continue,
            Tok::Ident(n) => n,
            other => bail!("unexpected {other:?} at byte {}", lx.pos),
        };
        let mut colon = false;
        if lx.peek()? == Tok::Punct(b':') {
            lx.next()?;
            colon = true;
        }
        match lx.peek()? {
            Tok::Punct(o @ (b'{' | b'<')) => {
                lx.next()?;
                let sub = message(lx, Some(if o == b'{' { b'}' } else { b'>' }), depth + 1)?;
                push(lx, &mut m, name, Value::Msg(sub))?;
            }
            Tok::Punct(b'[') if colon => {
                lx.next()?;
                loop {
                    match lx.next()? {
                        Tok::Punct(b']') => break,
                        Tok::Punct(b',') => {}
                        Tok::Punct(o @ (b'{' | b'<')) => {
                            let sub = message(lx, Some(if o == b'{' { b'}' } else { b'>' }), depth + 1)?;
                            push(lx, &mut m, name.clone(), Value::Msg(sub))?;
                        }
                        Tok::Ident(v) => push(lx, &mut m, name.clone(), Value::Token(v))?,
                        Tok::Str(s) => push(lx, &mut m, name.clone(), Value::Bytes(s))?,
                        other => bail!("unexpected {other:?} in a list"),
                    }
                }
            }
            _ if colon => match lx.next()? {
                Tok::Ident(v) => push(lx, &mut m, name, Value::Token(v))?,
                Tok::Str(s) => push(lx, &mut m, name, Value::Bytes(s))?,
                other => bail!("field {name}: unexpected {other:?}"),
            },
            other => bail!("field {name}: expected ':' or '{{', found {other:?}"),
        }
    }
}

fn push(lx: &mut Lexer, m: &mut Message, name: String, v: Value) -> Result<()> {
    lx.fields += 1;
    if lx.fields > MAX_FIELDS {
        bail!("text proto has too many fields");
    }
    m.fields.push((name, v));
    Ok(())
}

/// How a field is written on the wire.
#[derive(Clone, Copy)]
pub enum Kind {
    /// int32/int64/uint32/uint64 (two's complement varint).
    Int,
    Bool,
    Float,
    Double,
    /// string or bytes.
    Bytes,
    /// An enum, by name or number.
    Enum(&'static [(&'static str, i64)]),
    Msg(&'static [Field]),
    /// map<K, V>: entries `{ key: .. value: .. }` with the key and value kinds.
    Map(&'static Kind, &'static Kind),
}

/// One field of a message schema.
#[derive(Clone, Copy)]
pub struct Field {
    pub name: &'static str,
    pub number: u32,
    pub kind: Kind,
}

pub const fn f(name: &'static str, number: u32, kind: Kind) -> Field {
    Field { name, number, kind }
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_key(out: &mut Vec<u8>, number: u32, wire: u8) {
    put_varint(out, (u64::from(number) << 3) | u64::from(wire));
}

/// Encode a text message as binary protobuf with `schema`; fields the schema does not name are skipped.
pub fn encode(m: &Message, schema: &[Field]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(&mut out, m, schema, 0);
    out
}

fn encode_into(out: &mut Vec<u8>, m: &Message, schema: &[Field], depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    for (name, v) in &m.fields {
        if let Some(fd) = schema.iter().find(|f| f.name == name) {
            encode_value(out, fd.number, &fd.kind, v, depth);
        }
    }
}

fn encode_value(out: &mut Vec<u8>, number: u32, kind: &Kind, v: &Value, depth: usize) {
    match (kind, v) {
        (Kind::Int, Value::Token(t)) => {
            if let Some(x) = parse_number(t).filter(|x| x.is_finite()) {
                put_key(out, number, 0);
                put_varint(out, x as i64 as u64);
            }
        }
        (Kind::Bool, Value::Token(t)) => {
            put_key(out, number, 0);
            put_varint(out, u64::from(matches!(t.as_str(), "true" | "True" | "t" | "1")));
        }
        (Kind::Float, Value::Token(t)) => {
            if let Some(x) = parse_number(t) {
                put_key(out, number, 5);
                out.extend_from_slice(&(x as f32).to_le_bytes());
            }
        }
        (Kind::Double, Value::Token(t)) => {
            if let Some(x) = parse_number(t) {
                put_key(out, number, 1);
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        (Kind::Bytes, Value::Bytes(b)) => {
            put_key(out, number, 2);
            put_varint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
        (Kind::Bytes, Value::Token(t)) => {
            put_key(out, number, 2);
            put_varint(out, t.len() as u64);
            out.extend_from_slice(t.as_bytes());
        }
        (Kind::Enum(names), Value::Token(t)) => {
            let n = names.iter().find(|(k, _)| k == t).map(|&(_, n)| n).or_else(|| parse_number(t).filter(|x| x.is_finite()).map(|x| x as i64));
            if let Some(n) = n {
                put_key(out, number, 0);
                put_varint(out, n as u64);
            }
        }
        (Kind::Msg(schema), Value::Msg(m)) => {
            let mut inner = Vec::new();
            encode_into(&mut inner, m, schema, depth + 1);
            put_key(out, number, 2);
            put_varint(out, inner.len() as u64);
            out.extend_from_slice(&inner);
        }
        (Kind::Map(k, val), Value::Msg(m)) => {
            let mut inner = Vec::new();
            if let Some(key) = m.get("key") {
                encode_value(&mut inner, 1, k, key, depth + 1);
            }
            if let Some(value) = m.get("value") {
                encode_value(&mut inner, 2, val, value, depth + 1);
            }
            put_key(out, number, 2);
            put_varint(out, inner.len() as u64);
            out.extend_from_slice(&inner);
        }
        _ => {}
    }
}

/// The reverse of `encode`: a binary message as a text tree, for the fields `schema` names
/// (numbers become tokens, enums their names). Lets one reader serve both encodings.
pub fn decode(b: &[u8], schema: &[Field]) -> Message {
    let mut budget = MAX_FIELDS;
    decode_at(b, schema, 0, &mut budget)
}

fn decode_at(b: &[u8], schema: &[Field], depth: usize, budget: &mut usize) -> Message {
    use crate::codec::proto::{Msg, Value as W};
    let mut m = Message::default();
    if depth > MAX_DEPTH || *budget == 0 {
        return m;
    }
    let raw = Msg::lenient(b);
    for (num, v) in &raw.fields {
        if *budget == 0 {
            break;
        }
        let Some(fd) = schema.iter().find(|f| f.number == *num) else { continue };
        let name = fd.name.to_string();
        match (&fd.kind, v) {
            (Kind::Int, W::Varint(x)) => {
                *budget -= 1;
                m.fields.push((name, Value::Token((*x as i64).to_string())));
            }
            (Kind::Int, W::Bytes(p)) => {
                let one = Msg { fields: vec![(1, W::Bytes(p))] };
                let cap = (*budget).min(1 << 20);
                for x in one.uints(1).into_iter().take(cap) {
                    *budget -= 1;
                    m.fields.push((name.clone(), Value::Token((x as i64).to_string())));
                }
            }
            (Kind::Bool, W::Varint(x)) => {
                *budget -= 1;
                m.fields.push((name, Value::Token(if *x != 0 { "true" } else { "false" }.into())));
            }
            (Kind::Enum(names), W::Varint(x)) => {
                *budget -= 1;
                m.fields.push((name, Value::Token(names.iter().find(|(_, n)| *n == *x as i64).map_or_else(|| x.to_string(), |(k, _)| k.to_string()))));
            }
            (Kind::Float, W::Fixed32(x)) => {
                *budget -= 1;
                m.fields.push((name, Value::Token(format!("{:?}", f32::from_bits(*x)))));
            }
            (Kind::Float, W::Bytes(p)) => {
                let cap = (*budget).min(1 << 20);
                for c in p.chunks_exact(4).take(cap) {
                    *budget -= 1;
                    m.fields.push((name.clone(), Value::Token(format!("{:?}", f32::from_le_bytes([c[0], c[1], c[2], c[3]])))));
                }
            }
            (Kind::Double, W::Fixed64(x)) => {
                *budget -= 1;
                m.fields.push((name, Value::Token(format!("{:?}", f64::from_bits(*x)))));
            }
            (Kind::Bytes, W::Bytes(p)) => {
                *budget -= 1;
                m.fields.push((name, Value::Bytes(p.to_vec())));
            }
            (Kind::Msg(s), W::Bytes(p)) => {
                *budget -= 1;
                let sub = decode_at(p, s, depth + 1, budget);
                m.fields.push((name, Value::Msg(sub)));
            }
            _ => {}
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_and_lists() {
        let m = parse(b"name: \"net\" # c\nlayer { type: 'Conv' p { k: 3 k: [4, 5] } }\nlayer < type: \"A\" \"B\" >\nx: -1.5e2f v: 0x10").unwrap();
        assert_eq!(m.str("name").as_deref(), Some("net"));
        let l = m.msgs("layer");
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].msg("p").unwrap().ints("k"), vec![3, 4, 5]);
        assert_eq!(l[1].str("type").as_deref(), Some("AB"));
        assert_eq!(m.f64("x"), Some(-150.0));
        assert_eq!(m.int("v", 0), 16);
    }

    #[test]
    fn bad_input_is_an_error() {
        for t in [&b"a { b: 1"[..], b"a: \"x", b"{", b"a b", &b"a{".repeat(100)] {
            assert!(parse(t).is_err());
        }
    }

    #[test]
    fn encodes_to_wire() {
        const INNER: &[Field] = &[f("v", 1, Kind::Int)];
        const S: &[Field] = &[f("s", 1, Kind::Bytes), f("m", 2, Kind::Msg(INNER)), f("x", 3, Kind::Float)];
        let m = parse(b"s: 'ab' m { v: 300 } x: 1 junk: 3").unwrap();
        let b = encode(&m, S);
        let p = crate::codec::proto::Msg::parse(&b).unwrap();
        assert_eq!(p.string(1), "ab");
        assert_eq!(p.msg(2).unwrap().int(1), 300);
        assert_eq!(p.f32(3), Some(1.0));
    }
}
