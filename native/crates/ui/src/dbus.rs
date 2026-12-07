//! A minimal D-Bus wire-protocol client half: values, signatures, marshalling (both byte
//! orders in, little-endian out), message headers, stream framing and the SASL EXTERNAL lines.
//! No sockets here (that is `linux.rs`), so it builds and is tested on every OS.
//!
//! Follows the D-Bus Specification, "Message Protocol" → "Marshaling (Wire Format)" and
//! "Authentication Protocol".

/// A D-Bus value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Byte(u8),
    Bool(bool),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
    Path(String),
    Sig(String),
    /// Element signature, elements.
    Array(String, Vec<Value>),
    Struct(Vec<Value>),
    /// A dict entry (only inside an array).
    Entry(Box<Value>, Box<Value>),
    Variant(Box<Value>),
}

impl Value {
    pub fn str(s: impl Into<String>) -> Value {
        Value::Str(s.into())
    }
    pub fn path(s: impl Into<String>) -> Value {
        Value::Path(s.into())
    }
    pub fn variant(v: Value) -> Value {
        Value::Variant(Box::new(v))
    }
    /// An object reference `(so)`.
    pub fn obj_ref(bus: &str, path: &str) -> Value {
        Value::Struct(vec![Value::str(bus), Value::path(path)])
    }

    pub fn signature(&self) -> String {
        match self {
            Value::Byte(_) => "y".into(),
            Value::Bool(_) => "b".into(),
            Value::I16(_) => "n".into(),
            Value::U16(_) => "q".into(),
            Value::I32(_) => "i".into(),
            Value::U32(_) => "u".into(),
            Value::I64(_) => "x".into(),
            Value::U64(_) => "t".into(),
            Value::F64(_) => "d".into(),
            Value::Str(_) => "s".into(),
            Value::Path(_) => "o".into(),
            Value::Sig(_) => "g".into(),
            Value::Array(e, _) => format!("a{e}"),
            Value::Struct(v) => format!("({})", v.iter().map(Value::signature).collect::<String>()),
            Value::Entry(k, v) => format!("{{{}{}}}", k.signature(), v.signature()),
            Value::Variant(_) => "v".into(),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) | Value::Path(s) | Value::Sig(s) => Some(s),
            Value::Variant(v) => v.as_str(),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        Some(match self {
            Value::Byte(x) => *x as i64,
            Value::I16(x) => *x as i64,
            Value::U16(x) => *x as i64,
            Value::I32(x) => *x as i64,
            Value::U32(x) => *x as i64,
            Value::I64(x) => *x,
            Value::U64(x) => *x as i64,
            Value::Variant(v) => return v.as_i64(),
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F64(x) => Some(*x),
            Value::Variant(v) => v.as_f64(),
            v => v.as_i64().map(|x| x as f64),
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            Value::Variant(v) => v.as_bool(),
            _ => None,
        }
    }
    pub fn as_bytes(&self) -> Option<Vec<u8>> {
        match self {
            Value::Array(sig, items) if sig == "y" => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    if let Value::Byte(b) = item {
                        out.push(*b);
                    } else {
                        return None;
                    }
                }
                Some(out)
            }
            Value::Variant(v) => v.as_bytes(),
            _ => None,
        }
    }
    pub fn dict_get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Array(_, items) => {
                for item in items {
                    if let Value::Entry(k, v) = item {
                        if k.as_str() == Some(key) {
                            return Some(v);
                        }
                    }
                }
                None
            }
            Value::Variant(v) => v.dict_get(key),
            _ => None,
        }
    }
}

/// Alignment of the first type in a signature.
fn align_of(c: u8) -> usize {
    match c {
        b'y' | b'g' | b'v' => 1,
        b'n' | b'q' => 2,
        b'b' | b'i' | b'u' | b's' | b'o' | b'a' | b'h' => 4,
        b'x' | b't' | b'd' | b'(' | b'{' => 8,
        _ => 1,
    }
}

/// Marshals values (little-endian), alignment counted from the start of `buf`.
#[derive(Default)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    fn pad(&mut self, a: usize) {
        while !self.buf.len().is_multiple_of(a) {
            self.buf.push(0);
        }
    }
    fn u32(&mut self, x: u32) {
        self.pad(4);
        self.buf.extend_from_slice(&x.to_le_bytes());
    }
    pub fn value(&mut self, v: &Value) {
        match v {
            Value::Byte(x) => self.buf.push(*x),
            Value::Bool(b) => self.u32(*b as u32),
            Value::I16(x) => {
                self.pad(2);
                self.buf.extend_from_slice(&x.to_le_bytes())
            }
            Value::U16(x) => {
                self.pad(2);
                self.buf.extend_from_slice(&x.to_le_bytes())
            }
            Value::I32(x) => self.u32(*x as u32),
            Value::U32(x) => self.u32(*x),
            Value::I64(x) => {
                self.pad(8);
                self.buf.extend_from_slice(&x.to_le_bytes())
            }
            Value::U64(x) => {
                self.pad(8);
                self.buf.extend_from_slice(&x.to_le_bytes())
            }
            Value::F64(x) => {
                self.pad(8);
                self.buf.extend_from_slice(&x.to_le_bytes())
            }
            Value::Str(s) | Value::Path(s) => {
                self.u32(s.len() as u32);
                self.buf.extend_from_slice(s.as_bytes());
                self.buf.push(0);
            }
            Value::Sig(s) => {
                self.buf.push(s.len() as u8);
                self.buf.extend_from_slice(s.as_bytes());
                self.buf.push(0);
            }
            Value::Array(elem, items) => {
                self.pad(4);
                let at = self.buf.len();
                self.buf.extend_from_slice(&[0; 4]);
                // Padding to the element alignment comes before the data and is not counted.
                self.pad(align_of(elem.as_bytes().first().copied().unwrap_or(b'y')));
                let start = self.buf.len();
                for it in items {
                    self.value(it);
                }
                let n = (self.buf.len() - start) as u32;
                self.buf[at..at + 4].copy_from_slice(&n.to_le_bytes());
            }
            Value::Struct(items) => {
                self.pad(8);
                for it in items {
                    self.value(it);
                }
            }
            Value::Entry(k, v) => {
                self.pad(8);
                self.value(k);
                self.value(v);
            }
            Value::Variant(inner) => {
                self.value(&Value::Sig(inner.signature()));
                self.value(inner);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

fn err<T>(s: &str) -> Result<T, Error> {
    Err(Error(s.to_string()))
}

/// Unmarshals values by signature, in either byte order, alignment from the start of `buf`.
pub struct Reader<'a> {
    pub buf: &'a [u8],
    pub pos: usize,
    pub big: bool,
    depth: usize,
}

const MAX_DEPTH: usize = 64;

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8], big: bool) -> Reader<'a> {
        Reader { buf, pos: 0, big, depth: 0 }
    }
    fn align(&mut self, a: usize) -> Result<(), Error> {
        let to = self.pos.div_ceil(a).checked_mul(a).ok_or_else(|| Error("alignment overflow".into()))?;
        if to > self.buf.len() {
            return err("truncated (padding)");
        }
        self.pos = to;
        Ok(())
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.pos.checked_add(n).ok_or_else(|| Error("truncated (overflow)".into()))?;
        if end > self.buf.len() {
            return err("truncated");
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        self.align(N)?;
        let mut b: [u8; N] = self.take(N)?.try_into().unwrap();
        if self.big {
            b.reverse();
        }
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.fixed::<4>()?))
    }
    fn string(&mut self, len: usize) -> Result<String, Error> {
        let s = self.take(len)?;
        let nul = self.take(1)?;
        if nul != [0] {
            return err("string not nul-terminated");
        }
        String::from_utf8(s.to_vec()).map_err(|_| Error("string not UTF-8".into()))
    }

    /// Read every value of a signature.
    pub fn values(&mut self, sig: &str) -> Result<Vec<Value>, Error> {
        let mut out = Vec::new();
        let mut rest = sig;
        while !rest.is_empty() {
            let (one, tail) = split_one(rest)?;
            out.push(self.value(one)?);
            rest = tail;
        }
        Ok(out)
    }

    /// Read one value of a single complete type.
    pub fn value(&mut self, t: &str) -> Result<Value, Error> {
        if self.depth >= MAX_DEPTH {
            return err("signature nesting too deep");
        }
        self.depth += 1;
        let res = self.value_inner(t);
        self.depth -= 1;
        res
    }

    fn value_inner(&mut self, t: &str) -> Result<Value, Error> {
        let c = *t.as_bytes().first().ok_or(Error("empty type".into()))?;
        Ok(match c {
            b'y' => Value::Byte(self.take(1)?[0]),
            b'b' => match self.u32()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                _ => return err("bad boolean"),
            },
            b'n' => Value::I16(i16::from_le_bytes(self.fixed::<2>()?)),
            b'q' => Value::U16(u16::from_le_bytes(self.fixed::<2>()?)),
            b'i' => Value::I32(self.u32()? as i32),
            b'u' => Value::U32(self.u32()?),
            b'h' => Value::U32(self.u32()?),
            b'x' => Value::I64(i64::from_le_bytes(self.fixed::<8>()?)),
            b't' => Value::U64(u64::from_le_bytes(self.fixed::<8>()?)),
            b'd' => Value::F64(f64::from_le_bytes(self.fixed::<8>()?)),
            b's' | b'o' => {
                let n = self.u32()? as usize;
                let s = self.string(n)?;
                if c == b's' {
                    Value::Str(s)
                } else {
                    Value::Path(s)
                }
            }
            b'g' => {
                let n = self.take(1)?[0] as usize;
                Value::Sig(self.string(n)?)
            }
            b'v' => {
                let n = self.take(1)?[0] as usize;
                let s = self.string(n)?;
                let (one, tail) = split_one(&s)?;
                if !tail.is_empty() {
                    return err("variant signature is not one type");
                }
                Value::variant(self.value(one)?)
            }
            b'a' => {
                let elem = &t[1..];
                let first = *elem.as_bytes().first().ok_or_else(|| Error("empty array element type".into()))?;
                let n = self.u32()? as usize;
                self.align(align_of(first))?;
                let end = self.pos.checked_add(n).ok_or_else(|| Error("array length overflow".into()))?;
                if end > self.buf.len() {
                    return err("truncated array");
                }
                let mut items = Vec::new();
                while self.pos < end {
                    items.push(self.value(elem)?);
                }
                if self.pos != end {
                    return err("array element overran boundary");
                }
                Value::Array(elem.to_string(), items)
            }
            b'(' => {
                if t.len() < 2 || !t.ends_with(')') {
                    return err("malformed struct signature");
                }
                self.align(8)?;
                Value::Struct(self.values(&t[1..t.len() - 1])?)
            }
            b'{' => {
                if t.len() < 2 || !t.ends_with('}') {
                    return err("malformed dict entry signature");
                }
                self.align(8)?;
                let inner = &t[1..t.len() - 1];
                let (k, v) = split_one(inner)?;
                Value::Entry(Box::new(self.value(k)?), Box::new(self.value(v)?))
            }
            _ => return err("unknown type code"),
        })
    }
}

/// Split the first complete type off a signature.
pub fn split_one(sig: &str) -> Result<(&str, &str), Error> {
    let b = sig.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i] == b'a' {
        i += 1;
        if i > MAX_DEPTH {
            return err("signature nesting too deep");
        }
    }
    if i >= b.len() {
        return err("array without element type");
    }
    let end = match b[i] {
        b'(' | b'{' => {
            let (open, close) = if b[i] == b'(' { (b'(', b')') } else { (b'{', b'}') };
            let mut depth = 0;
            let mut j = i;
            loop {
                if j >= b.len() {
                    return err("unbalanced signature");
                }
                if b[j] == open {
                    depth += 1;
                } else if b[j] == close {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            j + 1
        }
        _ => i + 1,
    };
    Ok((&sig[..end], &sig[end..]))
}

pub const METHOD_CALL: u8 = 1;
pub const METHOD_RETURN: u8 = 2;
pub const ERROR: u8 = 3;
pub const SIGNAL: u8 = 4;
/// Header flag: no reply expected.
pub const NO_REPLY_EXPECTED: u8 = 1;

/// A message: header fields and body.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Message {
    pub kind: u8,
    pub flags: u8,
    pub serial: u32,
    pub path: Option<String>,
    pub interface: Option<String>,
    pub member: Option<String>,
    pub error_name: Option<String>,
    pub reply_serial: Option<u32>,
    pub destination: Option<String>,
    pub sender: Option<String>,
    pub body: Vec<Value>,
}

impl Message {
    pub fn call(dest: &str, path: &str, iface: &str, member: &str, body: Vec<Value>) -> Message {
        Message { kind: METHOD_CALL, path: Some(path.into()), interface: Some(iface.into()), member: Some(member.into()), destination: Some(dest.into()), body, ..Default::default() }
    }
    pub fn signal(path: &str, iface: &str, member: &str, body: Vec<Value>) -> Message {
        Message { kind: SIGNAL, flags: NO_REPLY_EXPECTED, path: Some(path.into()), interface: Some(iface.into()), member: Some(member.into()), body, ..Default::default() }
    }
    pub fn reply_to(&self, body: Vec<Value>) -> Message {
        Message { kind: METHOD_RETURN, flags: NO_REPLY_EXPECTED, reply_serial: Some(self.serial), destination: self.sender.clone(), body, ..Default::default() }
    }
    pub fn error_to(&self, name: &str, text: &str) -> Message {
        Message { kind: ERROR, flags: NO_REPLY_EXPECTED, reply_serial: Some(self.serial), destination: self.sender.clone(), error_name: Some(name.into()), body: vec![Value::str(text)], ..Default::default() }
    }
    pub fn signature(&self) -> String {
        self.body.iter().map(Value::signature).collect()
    }

    /// The wire bytes (little-endian). Header fields go in the order libdbus writes a method
    /// call's: path, destination, interface, member, error name, reply serial, sender, signature.
    pub fn encode(&self) -> Vec<u8> {
        let mut body = Writer::default();
        for v in &self.body {
            body.value(v);
        }
        let mut fields = Vec::new();
        let mut f = |code: u8, v: Value| fields.push(Value::Struct(vec![Value::Byte(code), Value::variant(v)]));
        if let Some(s) = &self.path {
            f(1, Value::path(s));
        }
        if let Some(s) = &self.destination {
            f(6, Value::str(s));
        }
        if let Some(s) = &self.interface {
            f(2, Value::str(s));
        }
        if let Some(s) = &self.member {
            f(3, Value::str(s));
        }
        if let Some(s) = &self.error_name {
            f(4, Value::str(s));
        }
        if let Some(r) = self.reply_serial {
            f(5, Value::U32(r));
        }
        if let Some(s) = &self.sender {
            f(7, Value::str(s));
        }
        let sig = self.signature();
        if !sig.is_empty() {
            f(8, Value::Sig(sig));
        }
        let mut w = Writer::default();
        w.buf.extend_from_slice(&[b'l', self.kind, self.flags, 1]);
        w.buf.extend_from_slice(&(body.buf.len() as u32).to_le_bytes());
        w.buf.extend_from_slice(&self.serial.to_le_bytes());
        w.value(&Value::Array("(yv)".into(), fields));
        w.pad(8);
        w.buf.extend_from_slice(&body.buf);
        w.buf
    }

    /// Parse one whole message.
    pub fn decode(b: &[u8]) -> Result<Message, Error> {
        let total = frame_len(b).ok_or(Error("incomplete message".into()))??;
        let big = b[0] == b'B';
        let mut r = Reader::new(&b[..total], big);
        r.pos = 4;
        let body_len = r.u32()? as usize;
        let mut m = Message { kind: b[1], flags: b[2], serial: r.u32()?, ..Default::default() };
        let Value::Array(_, fields) = r.value("a(yv)")? else { return err("bad header") };
        let mut sig = String::new();
        for fv in fields {
            let Value::Struct(p) = fv else { continue };
            let (Some(Value::Byte(code)), Some(Value::Variant(v))) = (p.first(), p.get(1)) else { continue };
            let s = v.as_str().map(str::to_string);
            match code {
                1 => m.path = s,
                2 => m.interface = s,
                3 => m.member = s,
                4 => m.error_name = s,
                5 => m.reply_serial = v.as_i64().map(|x| x as u32),
                6 => m.destination = s,
                7 => m.sender = s,
                8 => sig = s.unwrap_or_default(),
                _ => {}
            }
        }
        r.align(8)?;
        let start = r.pos;
        if start + body_len != total {
            return err("body length mismatch");
        }
        let mut br = Reader::new(&b[start..total], big);
        m.body = br.values(&sig)?;
        if br.pos != body_len {
            return err("body longer than its signature");
        }
        Ok(m)
    }
}

/// How many bytes the message at the front of `b` takes: None = need more bytes.
pub fn frame_len(b: &[u8]) -> Option<Result<usize, Error>> {
    if b.len() < 16 {
        return None;
    }
    let big = match b[0] {
        b'l' => false,
        b'B' => true,
        _ => return Some(err("bad byte order")),
    };
    let rd = |i: usize| {
        let x: [u8; 4] = b[i..i + 4].try_into().unwrap();
        if big {
            u32::from_be_bytes(x)
        } else {
            u32::from_le_bytes(x)
        }
    };
    let (body, fields) = (rd(4) as usize, rd(12) as usize);
    if body > 1 << 27 || fields > 1 << 26 {
        return Some(err("message too large"));
    }
    let total = (16 + fields).div_ceil(8) * 8 + body;
    (b.len() >= total).then_some(Ok(total))
}

/// The SASL line that starts EXTERNAL authentication for a uid (after the leading nul byte).
pub fn auth_external(uid: u32) -> String {
    let hex: String = uid.to_string().bytes().map(|c| format!("{c:02x}")).collect();
    format!("AUTH EXTERNAL {hex}\r\n")
}

/// The server GUID from its "OK <guid>" reply, if authentication succeeded.
pub fn auth_ok(line: &str) -> Option<&str> {
    line.trim_end().strip_prefix("OK ")
}

/// A unix socket path from a bus address (`unix:path=…` or `unix:abstract=…`, first of a
/// `;`-separated list that works). Bool = abstract namespace.
pub fn unix_address(addr: &str) -> Option<(String, bool)> {
    for one in addr.split(';') {
        let Some(kv) = one.strip_prefix("unix:") else { continue };
        for p in kv.split(',') {
            if let Some(v) = p.strip_prefix("path=") {
                return Some((unescape(v), false));
            }
            if let Some(v) = p.strip_prefix("abstract=") {
                return Some((unescape(v), true));
            }
        }
    }
    None
}

fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(x) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(x);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Encode a POSIX file path as a `file://` URI with RFC 3986 percent-encoding.
pub fn file_uri(path: &str) -> String {
    let mut out = String::from("file://");
    for &b in path.as_bytes() {
        let safe = b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~');
        if safe {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Decode a `file://` URI back into a local path string (percent-decoding `%XX`).
pub fn decode_file_uri(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("file://")?;
    if rest.starts_with('/') {
        return Some(unescape(rest));
    }
    let after_host = rest.strip_prefix("localhost/")?;
    Some(format!("/{}", unescape(after_host)))
}

/// Linux D-Bus session-bus client built directly on `crate::dbus` over `UnixStream`.
#[cfg(target_os = "linux")]
pub mod session {
    use super::{Message, Value};
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    extern "C" {
        fn getuid() -> u32;
    }

    const MAX_INBUF: usize = 16 * 1024 * 1024;

    pub struct SessionBus {
        stream: UnixStream,
        inbuf: Vec<u8>,
        serial: u32,
        unique_name: String,
        queued_signals: VecDeque<Message>,
    }

    fn read_line(s: &mut UnixStream) -> Option<String> {
        let mut out = Vec::new();
        let mut b = [0u8; 1];
        while !out.ends_with(b"\r\n") {
            if s.read(&mut b).ok()? == 0 || out.len() > 4096 {
                return None;
            }
            out.push(b[0]);
        }
        String::from_utf8(out).ok()
    }

    fn connect_addr(addr: &str, timeout: Option<Duration>) -> Option<UnixStream> {
        let (path, abstract_ns) = super::unix_address(addr)?;
        let stream = if abstract_ns {
            use std::os::linux::net::SocketAddrExt;
            let a = std::os::unix::net::SocketAddr::from_abstract_name(path.as_bytes()).ok()?;
            UnixStream::connect_addr(&a).ok()?
        } else {
            UnixStream::connect(&path).ok()?
        };
        let _ = stream.set_read_timeout(timeout);
        let _ = stream.set_write_timeout(timeout);
        let mut s = stream;
        s.write_all(b"\0").ok()?;
        s.write_all(super::auth_external(unsafe { getuid() }).as_bytes()).ok()?;
        let line = read_line(&mut s)?;
        super::auth_ok(&line)?;
        s.write_all(b"BEGIN\r\n").ok()?;
        Some(s)
    }

    impl SessionBus {
        pub fn connect(timeout: Option<Duration>) -> Option<Self> {
            let addr = match std::env::var("DBUS_SESSION_BUS_ADDRESS") {
                Ok(a) if !a.is_empty() => a,
                _ => {
                    let dir = std::env::var("XDG_RUNTIME_DIR").ok()?;
                    format!("unix:path={dir}/bus")
                }
            };
            let stream = connect_addr(&addr, timeout)?;
            let mut bus = Self {
                stream,
                inbuf: Vec::new(),
                serial: 0,
                unique_name: String::new(),
                queued_signals: VecDeque::new(),
            };
            let reply = bus.call(Message::call(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "Hello",
                vec![],
            ))?;
            bus.unique_name = reply.body.first()?.as_str()?.to_string();
            Some(bus)
        }

        pub fn unique_name(&self) -> &str {
            &self.unique_name
        }

        pub fn fd(&self) -> i32 {
            self.stream.as_raw_fd()
        }

        pub fn set_nonblocking(&self, nonblocking: bool) -> bool {
            self.stream.set_nonblocking(nonblocking).is_ok()
        }

        pub fn set_read_timeout(&self, timeout: Option<Duration>) -> bool {
            self.stream.set_read_timeout(timeout).is_ok()
        }

        pub fn send(&mut self, mut msg: Message) -> Option<u32> {
            self.serial = self.serial.wrapping_add(1).max(1);
            msg.serial = self.serial;
            self.stream.write_all(&msg.encode()).ok()?;
            Some(self.serial)
        }

        pub fn call(&mut self, msg: Message) -> Option<Message> {
            let serial = self.send(msg)?;
            loop {
                while let Some(r) = super::frame_len(&self.inbuf) {
                    let n = r.ok()?;
                    let decoded = Message::decode(&self.inbuf[..n]).ok();
                    self.inbuf.drain(..n);
                    if let Some(m) = decoded {
                        if m.reply_serial == Some(serial) {
                            return (m.kind == super::METHOD_RETURN).then_some(m);
                        }
                        if m.kind == super::SIGNAL {
                            self.queued_signals.push_back(m);
                        }
                    }
                }
                let mut buf = [0u8; 4096];
                let n = self.stream.read(&mut buf).ok()?;
                if n == 0 || self.inbuf.len().saturating_add(n) > MAX_INBUF {
                    return None;
                }
                self.inbuf.extend_from_slice(&buf[..n]);
            }
        }

        pub fn add_match(&mut self, rule: &str) -> bool {
            self.call(Message::call(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "AddMatch",
                vec![Value::str(rule)],
            ))
            .is_some()
        }

        /// Wait for a matching signal (up to `timeout`). Checks already-buffered signals first.
        pub fn wait_signal(&mut self, timeout: Duration, pred: impl Fn(&Message) -> bool) -> Option<Message> {
            let mut i = 0;
            while i < self.queued_signals.len() {
                if pred(&self.queued_signals[i]) {
                    return self.queued_signals.remove(i);
                }
                i += 1;
            }
            let deadline = Instant::now() + timeout;
            loop {
                while let Some(r) = super::frame_len(&self.inbuf) {
                    let n = r.ok()?;
                    let decoded = Message::decode(&self.inbuf[..n]).ok();
                    self.inbuf.drain(..n);
                    if let Some(m) = decoded {
                        if m.kind == super::SIGNAL {
                            if pred(&m) {
                                return Some(m);
                            }
                            self.queued_signals.push_back(m);
                        }
                    }
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return None;
                }
                let _ = self.stream.set_read_timeout(Some(rem));
                let mut buf = [0u8; 4096];
                match self.stream.read(&mut buf) {
                    Ok(0) => return None,
                    Ok(n) => {
                        if self.inbuf.len().saturating_add(n) > MAX_INBUF {
                            return None;
                        }
                        self.inbuf.extend_from_slice(&buf[..n]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return None,
                }
            }
        }

        /// Drain any signals already available on a non-blocking session bus socket.
        /// Returns `None` if the connection closed or errored fatally.
        pub fn poll_signals(&mut self) -> Option<Vec<Message>> {
            let mut out: Vec<Message> = self.queued_signals.drain(..).collect();
            let mut buf = [0u8; 8192];
            loop {
                match self.stream.read(&mut buf) {
                    Ok(0) => return None,
                    Ok(n) => {
                        if self.inbuf.len().saturating_add(n) > MAX_INBUF {
                            return None;
                        }
                        self.inbuf.extend_from_slice(&buf[..n]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return None,
                }
            }
            while let Some(r) = super::frame_len(&self.inbuf) {
                let n = r.ok()?;
                let decoded = Message::decode(&self.inbuf[..n]).ok();
                self.inbuf.drain(..n);
                if let Some(m) = decoded {
                    if m.kind == super::SIGNAL {
                        out.push(m);
                    }
                }
            }
            Some(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marshal(v: &Value) -> Vec<u8> {
        let mut w = Writer::default();
        w.value(v);
        w.buf
    }

    // The examples in the specification's "Marshaling (Wire Format)" section.
    #[test]
    fn spec_examples() {
        // "an array containing only the 64-bit integer 5 would be marshalled as
        // 00 00 00 08, 00 00 00 00 (padding), 00 00 00 00 00 00 00 05" (big-endian).
        let be = [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5];
        assert_eq!(Reader::new(&be, true).value("ax").unwrap(), Value::Array("x".into(), vec![Value::I64(5)]));
        // Same in little-endian from our writer.
        assert_eq!(marshal(&Value::Array("x".into(), vec![Value::I64(5)])), vec![8, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
        // STRING "foo": length, bytes, nul.
        assert_eq!(marshal(&Value::str("foo")), b"\x03\x00\x00\x00foo\x00");
        // SIGNATURE: one-byte length.
        assert_eq!(marshal(&Value::Sig("a{sv}".into())), b"\x05a{sv}\x00");
        // BOOLEAN is a UINT32 0 / 1.
        assert_eq!(marshal(&Value::Bool(true)), [1, 0, 0, 0]);
        // VARIANT: signature of the one type, then the value aligned for it.
        assert_eq!(marshal(&Value::variant(Value::U32(7))), [1, b'u', 0, 0, 7, 0, 0, 0]);
        // An empty array of 8-aligned elements still pads to the element boundary.
        assert_eq!(marshal(&Value::Array("(so)".into(), vec![])), [0, 0, 0, 0, 0, 0, 0, 0]);
    }

    // The Hello call every client sends first, as libdbus writes it (as seen by dbus-monitor
    // / Wireshark): header field array length 0x6e = 110 bytes.
    #[test]
    fn hello_bytes() {
        let mut m = Message::call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello", vec![]);
        m.serial = 1;
        let b = m.encode();
        let mut want: Vec<u8> = vec![b'l', 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0x6e, 0, 0, 0];
        let field = |want: &mut Vec<u8>, code: u8, t: u8, s: &str| {
            while !want.len().is_multiple_of(8) {
                want.push(0);
            }
            want.extend_from_slice(&[code, 1, t, 0]);
            want.extend_from_slice(&(s.len() as u32).to_le_bytes());
            want.extend_from_slice(s.as_bytes());
            want.push(0);
        };
        field(&mut want, 1, b'o', "/org/freedesktop/DBus");
        field(&mut want, 6, b's', "org.freedesktop.DBus");
        field(&mut want, 2, b's', "org.freedesktop.DBus");
        field(&mut want, 3, b's', "Hello");
        while !want.len().is_multiple_of(8) {
            want.push(0);
        }
        assert_eq!(want.len(), 128);
        assert_eq!(b, want);
        assert_eq!(frame_len(&b), Some(Ok(128)));
        assert_eq!(frame_len(&b[..100]), None);
        assert_eq!(Message::decode(&b).unwrap(), m);
    }

    #[test]
    fn round_trip_with_body() {
        let mut m = Message::call("org.a11y.atspi.Registry", "/org/a11y/atspi/accessible/root", "org.a11y.atspi.Socket", "Embed", vec![Value::obj_ref(":1.42", "/org/a11y/atspi/accessible/root")]);
        m.serial = 7;
        m.sender = Some(":1.42".into());
        let b = m.encode();
        let d = Message::decode(&b).unwrap();
        assert_eq!(d, m);
        assert_eq!(d.signature(), "(so)");
        let dict = Value::Array("{sv}".into(), vec![Value::Entry(Box::new(Value::str("a")), Box::new(Value::variant(Value::F64(1.5)))), Value::Entry(Box::new(Value::str("b")), Box::new(Value::variant(Value::Array("u".into(), vec![Value::U32(1), Value::U32(2)]))))]);
        let mut r = m.reply_to(vec![dict, Value::Byte(3), Value::I16(-2), Value::U64(9), Value::Bool(false), Value::Sig("as".into())]);
        r.serial = 8;
        let d = Message::decode(&r.encode()).unwrap();
        assert_eq!(d, r);
        assert_eq!(d.signature(), "a{sv}yntbg");
    }

    #[test]
    fn big_endian_message() {
        // A big-endian METHOD_RETURN to serial 1 carrying the string ":1.5" (as a bus may send).
        let mut b: Vec<u8> = vec![b'B', 2, 1, 1, 0, 0, 0, 9, 0, 0, 0, 3];
        let mut fields: Vec<u8> = Vec::new();
        fields.extend_from_slice(&[5, 1, b'u', 0, 0, 0, 0, 1]); // REPLY_SERIAL = 1
        fields.extend_from_slice(&[8, 1, b'g', 0, 1, b's', 0]); // SIGNATURE = "s"
        b.extend_from_slice(&(fields.len() as u32).to_be_bytes());
        b.extend_from_slice(&fields);
        while !b.len().is_multiple_of(8) {
            b.push(0);
        }
        b.extend_from_slice(&[0, 0, 0, 4]);
        b.extend_from_slice(b":1.5\0");
        let m = Message::decode(&b).unwrap();
        assert_eq!((m.kind, m.serial, m.reply_serial), (METHOD_RETURN, 3, Some(1)));
        assert_eq!(m.body, vec![Value::str(":1.5")]);
    }

    #[test]
    fn rejects_bad_input() {
        let mut m = Message::call("a.b", "/a", "a.b", "C", vec![Value::str("x")]);
        m.serial = 1;
        let mut b = m.encode();
        let n = b.len();
        b[n - 1] = b'!'; // string's nul replaced
        assert!(Message::decode(&b).is_err());
        assert!(Reader::new(&[2, 0, 0, 0], false).value("b").is_err());
        assert!(split_one("a").is_err());
        assert_eq!(split_one("a{sv}i").unwrap(), ("a{sv}", "i"));
        assert_eq!(split_one("(so)(so)").unwrap(), ("(so)", "(so)"));

        // Reject excessively nested variant/struct/array signatures (depth > 64).
        let deep_struct = format!("{}y{}", "(".repeat(70), ")".repeat(70));
        let zeros = vec![0u8; 512];
        assert!(Reader::new(&zeros, false).value(&deep_struct).is_err(), "deeply nested struct must be rejected");
        let deep_arr = format!("{}y", "a".repeat(70));
        assert!(split_one(&deep_arr).is_err(), "deeply nested array signature must be rejected");
        let mut deep_var = Vec::new();
        for _ in 0..70 {
            deep_var.extend_from_slice(&[1, b'v', 0]);
        }
        deep_var.extend_from_slice(&[1, b'y', 0, 42]);
        assert!(Reader::new(&deep_var, false).value("v").is_err(), "deeply nested variant chain must be rejected");

        // Reject array whose element overruns the declared byte length (declares 2 bytes for u32).
        let overrun = [2, 0, 0, 0, 1, 2, 3, 4];
        assert!(Reader::new(&overrun, false).value("au").is_err(), "array element overrunning boundary must be rejected");
    }

    #[test]
    fn auth_and_addresses() {
        // The spec's example: uid 1000 → "31303030".
        assert_eq!(auth_external(1000), "AUTH EXTERNAL 31303030\r\n");
        assert_eq!(auth_ok("OK 1234deadbeef\r\n"), Some("1234deadbeef"));
        assert_eq!(auth_ok("REJECTED EXTERNAL\r\n"), None);
        assert_eq!(unix_address("unix:path=/run/user/1000/bus"), Some(("/run/user/1000/bus".into(), false)));
        assert_eq!(unix_address("unix:abstract=/tmp/dbus-XYZ,guid=abc"), Some(("/tmp/dbus-XYZ".into(), true)));
        assert_eq!(unix_address("tcp:host=x;unix:path=/a%20b,guid=1"), Some(("/a b".into(), false)));
        assert_eq!(unix_address("tcp:host=x"), None);
    }
}
