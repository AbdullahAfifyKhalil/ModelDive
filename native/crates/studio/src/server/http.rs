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
    pub version: String,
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
    pub fn header_values<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.headers.iter().filter(move |(k, _)| k == name).map(|(_, v)| v.as_str())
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
        self.header_values("accept").any(|a| {
            a.split(',').any(|part| {
                let mut segs = part.split(';');
                let media = segs.next().unwrap_or("").trim();
                if !media.eq_ignore_ascii_case(mime) {
                    return false;
                }
                for param in segs {
                    let Some((k, v)) = param.split_once('=') else { continue };
                    if k.trim().eq_ignore_ascii_case("q") && v.trim().parse::<f64>().is_ok_and(|q| !q.is_finite() || q <= 0.0) {
                        return false;
                    }
                }
                true
            })
        })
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

const HEAD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
const BODY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Wrapper around `&mut TcpStream` that tightens `SO_RCVTIMEO` to the remaining total deadline
/// before every `read()`, defeating Slowloris (0-byte stall or 1-byte-per-second trickle).
struct DeadlineTcp<'a> {
    stream: &'a mut std::net::TcpStream,
    deadline: std::time::Instant,
}

impl Read for DeadlineTcp<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let rem = self.deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "deadline exceeded"));
        }
        let _ = self.stream.set_read_timeout(Some(rem));
        self.stream.read(buf)
    }
}

/// Read one HTTP request from a `TcpStream` enforcing strict total deadlines on both header
/// arrival (5 s) and body arrival (30 s).
pub fn read_request_tcp(stream: &mut std::net::TcpStream, limits: Limits) -> Result<Request, ParseError> {
    let head_deadline = std::time::Instant::now() + HEAD_TIMEOUT;
    let mut head_reader = DeadlineTcp { stream, deadline: head_deadline };
    let (mut req, rest) = read_head(&mut head_reader, limits, head_deadline)?;
    let body_deadline = std::time::Instant::now() + BODY_TIMEOUT;
    let mut body_reader = DeadlineTcp { stream: head_reader.stream, deadline: body_deadline };
    read_body(&mut body_reader, &mut req, rest, limits, body_deadline)?;
    Ok(req)
}

fn io_err(e: std::io::Error) -> ParseError {
    match e.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => ParseError::Timeout,
        _ => ParseError::Bad("the connection failed"),
    }
}

fn read_retry(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match r.read(buf) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn flush_retry(w: &mut impl Write) -> std::io::Result<()> {
    loop {
        match w.flush() {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn clean_header(s: &str) -> String {
    s.chars().filter(|&c| !matches!(c, '\r' | '\n' | '\0')).collect()
}

/// Read one request.
pub fn read_request(r: &mut impl Read, limits: Limits) -> Result<Request, ParseError> {
    let head_deadline = std::time::Instant::now() + HEAD_TIMEOUT;
    let (mut req, rest) = read_head(r, limits, head_deadline)?;
    let body_deadline = std::time::Instant::now() + BODY_TIMEOUT;
    read_body(r, &mut req, rest, limits, body_deadline)?;
    Ok(req)
}

fn read_head(r: &mut impl Read, limits: Limits, head_deadline: std::time::Instant) -> Result<(Request, Vec<u8>), ParseError> {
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
        let n = read_retry(r, &mut chunk).map_err(io_err)?;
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
        if v.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
            return Err(ParseError::Bad("bad header value"));
        }
        headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let query = query.split('&').filter(|p| !p.is_empty()).map(|p| {
        let (k, v) = p.split_once('=').unwrap_or((p, ""));
        (decode(k, true), decode(v, true))
    });
    let req = Request { method: method.to_string(), version: version.to_string(), path: decode(path, false), query: query.collect(), headers, body: Vec::new() };
    let rest = buf[end + 4..].to_vec();
    Ok((req, rest))
}

fn read_body(r: &mut impl Read, req: &mut Request, mut rest: Vec<u8>, limits: Limits, body_deadline: std::time::Instant) -> Result<(), ParseError> {
    let mut chunk = [0u8; 4096];
    let lengths: Vec<&str> = req.header_values("content-length").collect();
    let tes: Vec<String> = req.header_values("transfer-encoding").map(|t| t.to_ascii_lowercase()).collect();
    let is_chunked = match tes.as_slice() {
        [] => false,
        [one] if one == "chunked" => true,
        _ => return Err(ParseError::Bad("unsupported transfer encoding")),
    };
    match (lengths.as_slice(), is_chunked) {
        ([_, ..], true) => return Err(ParseError::Bad("both content-length and chunked")),
        ([], true) => req.body = read_chunked(r, rest, limits.body, body_deadline)?,
        ([], false) => {}
        ([one], false) => {
            if one.is_empty() || !one.bytes().all(|b| b.is_ascii_digit()) || one.len() > 12 {
                return Err(ParseError::Bad("bad content-length"));
            }
            let n: usize = one.parse().map_err(|_| ParseError::Bad("bad content-length"))?;
            if n > limits.body {
                return Err(ParseError::TooLarge("the body is too large"));
            }
            while rest.len() < n {
                if std::time::Instant::now() >= body_deadline {
                    return Err(ParseError::Timeout);
                }
                let k = read_retry(r, &mut chunk).map_err(io_err)?;
                if k == 0 {
                    return Err(ParseError::Bad("the body ended early"));
                }
                let take = k.min(n - rest.len());
                rest.extend_from_slice(&chunk[..take]);
            }
            rest.truncate(n);
            req.body = rest;
        }
        _ => return Err(ParseError::Bad("several content-length headers")),
    }
    Ok(())
}

fn read_chunked(r: &mut impl Read, mut have: Vec<u8>, max: usize, deadline: std::time::Instant) -> Result<Vec<u8>, ParseError> {
    let mut body = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut pos = 0usize;
    let mut more = |have: &mut Vec<u8>, pos: &mut usize| -> Result<(), ParseError> {
        if std::time::Instant::now() >= deadline {
            return Err(ParseError::Timeout);
        }
        if *pos == have.len() {
            have.clear();
            *pos = 0;
        } else if *pos > 0 && *pos * 2 >= have.len() {
            have.drain(..*pos);
            *pos = 0;
        }
        let k = read_retry(r, &mut chunk).map_err(io_err)?;
        if k == 0 {
            return Err(ParseError::Bad("the body ended early"));
        }
        let avail = have.len() - *pos;
        if avail.saturating_add(k) > max.saturating_add(4096) {
            return Err(ParseError::TooLarge("the body is too large"));
        }
        have.extend_from_slice(&chunk[..k]);
        Ok(())
    };
    loop {
        let line_end = loop {
            let rem = &have[pos..];
            if let Some(i) = find(rem, b"\r\n") {
                break i;
            }
            if rem.len() > 1024 {
                return Err(ParseError::Bad("bad chunk size"));
            }
            more(&mut have, &mut pos)?;
        };
        let size_text = std::str::from_utf8(&have[pos..pos + line_end]).map_err(|_| ParseError::Bad("bad chunk size"))?;
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        if size_text.is_empty() || size_text.len() > 8 {
            return Err(ParseError::Bad("bad chunk size"));
        }
        let size = usize::from_str_radix(size_text, 16).map_err(|_| ParseError::Bad("bad chunk size"))?;
        pos += line_end + 2;
        if size == 0 {
            return Ok(body);
        }
        if body.len().saturating_add(size) > max {
            return Err(ParseError::TooLarge("the body is too large"));
        }
        while have.len() - pos < size + 2 {
            more(&mut have, &mut pos)?;
        }
        body.extend_from_slice(&have[pos..pos + size]);
        if &have[pos + size..pos + size + 2] != b"\r\n" {
            return Err(ParseError::Bad("bad chunk"));
        }
        pos += size + 2;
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
        406 => "Not Acceptable",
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
    let no_body = status == 204 || (100..200).contains(&status);
    let mut head = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    if !no_body {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n");
    if !content_type.is_empty() && !no_body {
        head.push_str(&format!("Content-Type: {}\r\n", clean_header(content_type)));
    }
    for (k, v) in extra {
        head.push_str(&format!("{}: {}\r\n", clean_header(k), clean_header(v)));
    }
    head.push_str("\r\n");
    let payload = if no_body { &[][..] } else { body };
    w.write_all(head.as_bytes()).and_then(|_| w.write_all(payload)).and_then(|_| flush_retry(w)).is_ok()
}

pub fn json(w: &mut impl Write, status: u16, body: &modeldive_core::Json, extra: &[(&str, String)]) -> bool {
    respond(w, status, "application/json", extra, body.to_compact().as_bytes())
}

/// A typed error: `{"error": {"code", "message"}}`.
pub fn error(w: &mut impl Write, status: u16, code: &str, message: &str) -> bool {
    error_with(w, status, code, message, &[])
}

/// A typed error with extra response headers (e.g. CORS, Allow).
pub fn error_with(w: &mut impl Write, status: u16, code: &str, message: &str, extra: &[(&str, String)]) -> bool {
    json(w, status, &modeldive_core::obj! { "error" => modeldive_core::obj! { "code" => code, "message" => message } }, extra)
}

/// Start a server-sent-event stream.
pub fn sse_start(w: &mut impl Write, extra: &[(&str, String)]) -> bool {
    let mut head = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n");
    for (k, v) in extra {
        head.push_str(&format!("{}: {}\r\n", clean_header(k), clean_header(v)));
    }
    head.push_str("\r\n");
    w.write_all(head.as_bytes()).and_then(|_| flush_retry(w)).is_ok()
}

/// One event (data lines may not hold newlines; JSON is written compact).
pub fn sse_event(w: &mut impl Write, id: Option<&str>, event: Option<&str>, data: &str) -> bool {
    let mut s = String::new();
    if let Some(i) = id {
        s.push_str(&format!("id: {}\n", clean_header(i)));
    }
    if let Some(e) = event {
        s.push_str(&format!("event: {}\n", clean_header(e)));
    }
    for line in data.split('\n') {
        s.push_str(&format!("data: {line}\n"));
    }
    s.push('\n');
    w.write_all(s.as_bytes()).and_then(|_| flush_retry(w)).is_ok()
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

    #[test]
    fn hardening_checks() {
        let r = parse(b"GET /mcp HTTP/1.1\r\nAccept: application/json\r\nAccept: TEXT/EVENT-STREAM; q=0.5\r\n\r\n").unwrap();
        assert!(r.accepts("text/event-stream"));
        let r_zero = parse(b"GET /mcp HTTP/1.1\r\nAccept: text/event-stream;q=0\r\n\r\n").unwrap();
        assert!(!r_zero.accepts("text/event-stream"));
        let r_prefix = parse(b"GET /mcp HTTP/1.1\r\nAccept: text/event-stream-foo\r\n\r\n").unwrap();
        assert!(!r_prefix.accepts("text/event-stream"));
        assert!(parse(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n\r\n0\r\n\r\n").is_err());
        assert!(parse(b"GET / HTTP/1.1\r\nX-Bad: a\nb\r\n\r\n").is_err());
        assert!(parse(b"GET / HTTP/1.1\r\nX-Bad: a\0b\r\n\r\n").is_err());
        assert_eq!(reason(406), "Not Acceptable");
        let mut out = Vec::new();
        assert!(respond(&mut out, 204, "", &[], b""));
        let s = String::from_utf8(out).unwrap();
        assert!(s.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(!s.contains("Content-Length"));
    }
}
