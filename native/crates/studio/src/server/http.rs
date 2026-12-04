//! HTTP/1.1 for the local server: a bounded request parser for untrusted input (sizes, header
//! counts, chunked bodies, timeouts; never panics) and response / server-sent-event writers.

use std::io::{Read, Write};

/// Limits for one request.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub head: usize,
    pub headers: usize,
    pub body: usize,
}

pub const LIMITS: Limits = Limits { head: 32 << 10, headers: 100, body: 16 << 20 };

#[derive(Debug, Clone, Default)]
pub struct Request {
    pub method: String,
    /// The path without the query, percent-decoded.
    pub path: String,
    pub query: Vec<(String, String)>,
    /// Header names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    pub fn param(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    pub fn bearer(&self) -> Option<&str> {
        let v = self.header("authorization")?;
        let (scheme, token) = v.split_once(' ')?;
        scheme.eq_ignore_ascii_case("bearer").then_some(token.trim())
    }
    pub fn accepts(&self, mime: &str) -> bool {
        self.header("accept").is_some_and(|a| a.split(',').any(|p| p.trim().starts_with(mime)))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParseError {
    /// The connection closed before a request started.
    Closed,
    Bad(&'static str),
    TooLarge(&'static str),
    Timeout,
}

impl ParseError {
    pub fn status(&self) -> u16 {
        match self {
            ParseError::TooLarge(_) => 413,
            ParseError::Timeout => 408,
            _ => 400,
        }
    }
    pub fn message(&self) -> &'static str {
        match self {
            ParseError::Closed => "closed",
            ParseError::Bad(m) | ParseError::TooLarge(m) => m,
            ParseError::Timeout => "the request took too long to arrive",
        }
    }
}

fn io_err(e: std::io::Error) -> ParseError {
    match e.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => ParseError::Timeout,
        _ => ParseError::Bad("the connection failed"),
    }
}

/// Read one request.
pub fn read_request(r: &mut impl Read, limits: Limits) -> Result<Request, ParseError> {
    let head_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut buf: Vec<u8> = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let end = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i;
        }
        if buf.len() > limits.head {
            return Err(ParseError::TooLarge("the request head is too large"));
        }
        if std::time::Instant::now() >= head_deadline {
            return Err(ParseError::Timeout);
        }
        let n = r.read(&mut chunk).map_err(io_err)?;
        if n == 0 {
            return Err(if buf.is_empty() { ParseError::Closed } else { ParseError::Bad("the request ended early") });
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    if end > limits.head {
        return Err(ParseError::TooLarge("the request head is too large"));
    }
    let head = std::str::from_utf8(&buf[..end]).map_err(|_| ParseError::Bad("the request head is not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split(' ');
    let (method, target, version) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if parts.next().is_some() || method.is_empty() || method.len() > 16 || !method.bytes().all(|b| b.is_ascii_uppercase()) {
        return Err(ParseError::Bad("bad request line"));
    }
    if !(version == "HTTP/1.1" || version == "HTTP/1.0") {
        return Err(ParseError::Bad("only HTTP/1.0 and 1.1"));
    }
    if !target.starts_with('/') || target.len() > 8192 {
        return Err(ParseError::Bad("bad request target"));
    }
    let mut headers = Vec::new();
    for l in lines {
        if headers.len() >= limits.headers {
            return Err(ParseError::TooLarge("too many headers"));
        }
        let (k, v) = l.split_once(':').ok_or(ParseError::Bad("bad header line"))?;
        if k.is_empty() || k.bytes().any(|b| b <= b' ' || b >= 127) {
            return Err(ParseError::Bad("bad header name"));
        }
        headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let query = query.split('&').filter(|p| !p.is_empty()).map(|p| {
        let (k, v) = p.split_once('=').unwrap_or((p, ""));
        (decode(k, true), decode(v, true))
    });
    let mut req = Request { method: method.to_string(), path: decode(path, false), query: query.collect(), headers, body: Vec::new() };
    let mut rest = buf[end + 4..].to_vec();
    let lengths: Vec<&str> = req.headers.iter().filter(|(k, _)| k == "content-length").map(|(_, v)| v.as_str()).collect();
    let chunked = req.header("transfer-encoding").map(|t| t.to_ascii_lowercase());
    match (lengths.as_slice(), chunked.as_deref()) {
        (_, Some(te)) if te != "chunked" => return Err(ParseError::Bad("unsupported transfer encoding")),
        ([_, ..], Some(_)) => return Err(ParseError::Bad("both content-length and chunked")),
        ([], Some(_)) => req.body = read_chunked(r, rest, limits.body)?,
        ([], None) => {}
        ([one], None) => {
            if one.is_empty() || !one.bytes().all(|b| b.is_ascii_digit()) || one.len() > 12 {
                return Err(ParseError::Bad("bad content-length"));
            }
            let n: usize = one.parse().map_err(|_| ParseError::Bad("bad content-length"))?;
            if n > limits.body {
                return Err(ParseError::TooLarge("the body is too large"));
            }
            while rest.len() < n {
                let k = r.read(&mut chunk).map_err(io_err)?;
                if k == 0 {
                    return Err(ParseError::Bad("the body ended early"));
                }
                rest.extend_from_slice(&chunk[..k]);
            }
            rest.truncate(n);
            req.body = rest;
        }
        _ => return Err(ParseError::Bad("several content-length headers")),
    }
    Ok(req)
}

fn read_chunked(r: &mut impl Read, mut have: Vec<u8>, max: usize) -> Result<Vec<u8>, ParseError> {
    let mut body = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut more = |have: &mut Vec<u8>| -> Result<(), ParseError> {
        let k = r.read(&mut chunk).map_err(io_err)?;
        if k == 0 {
            return Err(ParseError::Bad("the body ended early"));
        }
        if have.len() + k > max + 4096 {
            return Err(ParseError::TooLarge("the body is too large"));
        }
        have.extend_from_slice(&chunk[..k]);
        Ok(())
    };
    loop {
        let line_end = loop {
            if let Some(i) = find(&have, b"\r\n") {
                break i;
            }
            if have.len() > 1024 {
                return Err(ParseError::Bad("bad chunk size"));
            }
            more(&mut have)?;
        };
        let size_text = std::str::from_utf8(&have[..line_end]).map_err(|_| ParseError::Bad("bad chunk size"))?;
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        if size_text.is_empty() || size_text.len() > 8 {
            return Err(ParseError::Bad("bad chunk size"));
        }
        let size = usize::from_str_radix(size_text, 16).map_err(|_| ParseError::Bad("bad chunk size"))?;
        have.drain(..line_end + 2);
        if size == 0 {
            return Ok(body);
        }
        if body.len() + size > max {
            return Err(ParseError::TooLarge("the body is too large"));
        }
        while have.len() < size + 2 {
            more(&mut have)?;
        }
        body.extend_from_slice(&have[..size]);
        if &have[size..size + 2] != b"\r\n" {
            return Err(ParseError::Bad("bad chunk"));
        }
        have.drain(..size + 2);
    }
}

fn find(h: &[u8], needle: &[u8]) -> Option<usize> {
    h.windows(needle.len()).position(|w| w == needle)
}

/// Percent-decoding (and `+` as a space in query strings).
pub fn decode(s: &str, query: bool) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => match std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                Some(v) => {
                    out.push(v);
                    i += 3;
                    continue;
                }
                None => out.push(b'%'),
            },
            b'+' if query => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        499 => "Client Closed Request",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

/// Write a whole response (the connection closes after it).
pub fn respond(w: &mut impl Write, status: u16, content_type: &str, extra: &[(&str, String)], body: &[u8]) -> bool {
    let mut head = format!("HTTP/1.1 {status} {}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n", reason(status), body.len());
    if !content_type.is_empty() {
        head.push_str(&format!("Content-Type: {content_type}\r\n"));
    }
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    w.write_all(head.as_bytes()).and_then(|_| w.write_all(body)).and_then(|_| w.flush()).is_ok()
}

pub fn json(w: &mut impl Write, status: u16, body: &modeldive_core::Json, extra: &[(&str, String)]) -> bool {
    respond(w, status, "application/json", extra, body.to_compact().as_bytes())
}

/// A typed error: `{"error": {"code", "message"}}`.
pub fn error(w: &mut impl Write, status: u16, code: &str, message: &str) -> bool {
    json(w, status, &modeldive_core::obj! { "error" => modeldive_core::obj! { "code" => code, "message" => message } }, &[])
}

/// Start a server-sent-event stream.
pub fn sse_start(w: &mut impl Write, extra: &[(&str, String)]) -> bool {
    let mut head = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n");
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_ok()
}

/// One event (data lines may not hold newlines; JSON is written compact).
pub fn sse_event(w: &mut impl Write, id: Option<&str>, event: Option<&str>, data: &str) -> bool {
    let mut s = String::new();
    if let Some(i) = id {
        s.push_str(&format!("id: {i}\n"));
    }
    if let Some(e) = event {
        s.push_str(&format!("event: {e}\n"));
    }
    for line in data.split('\n') {
        s.push_str(&format!("data: {line}\n"));
    }
    s.push('\n');
    w.write_all(s.as_bytes()).and_then(|_| w.flush()).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(bytes: &[u8]) -> Result<Request, ParseError> {
        read_request(&mut std::io::Cursor::new(bytes.to_vec()), Limits { head: 4096, headers: 20, body: 1 << 16 })
    }

    #[test]
    fn parses_requests() {
        let r = parse(b"POST /v1/call/model.current?wait=0&x=a%20b HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nAuthorization: Bearer abc\r\n\r\n{}").unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice()), ("POST", "/v1/call/model.current", &b"{}"[..]));
        assert_eq!(r.param("x"), Some("a b"));
        assert_eq!(r.bearer(), Some("abc"));
        let c = parse(b"POST /mcp HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5;x=1\r\npedia\r\n0\r\n\r\n").unwrap();
        assert_eq!(c.body, b"Wikipedia");
        assert_eq!(parse(b"GET /v1/snapshot/Logit%20lens.png HTTP/1.1\r\n\r\n").unwrap().path, "/v1/snapshot/Logit lens.png");
    }

    #[test]
    fn rejects_bad_input() {
        assert!(matches!(parse(b""), Err(ParseError::Closed)));
        assert!(matches!(parse(b"GET / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"), Err(ParseError::TooLarge(_))));
        assert!(parse(b"GET / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello").is_err());
        assert!(parse(b"GET / HTTP/1.1\r\nContent-Length: -1\r\n\r\n").is_err());
        assert!(parse(b"GET / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n").is_err());
        assert!(parse(b"get / HTTP/1.1\r\n\r\n").is_err());
        assert!(parse(b"GET x HTTP/1.1\r\n\r\n").is_err());
        assert!(parse(b"GET / HTTP/2\r\n\r\n").is_err());
        assert!(parse(b"GET / HTTP/1.1\r\nno colon\r\n\r\n").is_err());
        assert!(matches!(parse(&[b"GET / HTTP/1.1\r\n".as_slice(), &b"a: b\r\n".repeat(30), b"\r\n"].concat()), Err(ParseError::TooLarge(_))));
        assert!(parse(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n").is_err());
        assert!(parse(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFF\r\n").is_err());
    }

    /// Fuzz-style: random bytes and mutations of good requests never panic.
    #[test]
    fn never_panics() {
        let good: [&[u8]; 3] = [b"POST /v1/call/x HTTP/1.1\r\nContent-Length: 3\r\n\r\n{1}", b"POST /mcp HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n", b"GET /a?b=%zz&c=%4 HTTP/1.1\r\nAccept: */*\r\n\r\n"];
        let mut x: u64 = 0x9e3779b97f4a7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..20000 {
            let mut b: Vec<u8> = if round % 3 == 0 { (0..(next() % 300)).map(|_| next() as u8).collect() } else { good[(next() % 3) as usize].to_vec() };
            for _ in 0..(next() % 6) {
                if b.is_empty() {
                    break;
                }
                let i = (next() as usize) % b.len();
                match next() % 4 {
                    0 => b[i] = next() as u8,
                    1 => {
                        b.remove(i);
                    }
                    2 => b.insert(i, b"\r\n:%0;"[(next() % 6) as usize]),
                    _ => b.truncate(i),
                }
            }
            let _ = parse(&b);
            let _ = decode(&String::from_utf8_lossy(&b), true);
        }
    }
}
