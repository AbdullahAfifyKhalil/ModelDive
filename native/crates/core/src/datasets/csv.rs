//! CSV and TSV with RFC 4180 quoting: quoted fields may hold the separator, newlines and doubled quotes.

use std::io::Read;

use crate::Json;

/// Reads records one at a time from any reader, so a file is never held whole in memory.
pub struct CsvReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    pub separator: u8,
}

impl<R: Read> CsvReader<R> {
    pub fn new(inner: R, separator: u8) -> CsvReader<R> {
        CsvReader { inner, buf: Vec::new(), pos: 0, eof: false, separator }
    }

    fn fill(&mut self) -> bool {
        if self.eof {
            return false;
        }
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let mut chunk = [0u8; 65536];
        match self.inner.read(&mut chunk) {
            Ok(0) | Err(_) => {
                self.eof = true;
                false
            }
            Ok(n) => {
                self.buf.extend_from_slice(&chunk[..n]);
                true
            }
        }
    }

    fn byte(&mut self) -> Option<u8> {
        if self.pos >= self.buf.len() && !self.fill() {
            return None;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Some(b)
    }

    fn peek(&mut self) -> Option<u8> {
        if self.pos >= self.buf.len() && !self.fill() {
            return None;
        }
        Some(self.buf[self.pos])
    }

    /// The next record's fields, or None at the end. Blank lines are skipped.
    pub fn record(&mut self) -> Option<Vec<String>> {
        loop {
            let mut fields = Vec::new();
            let mut field = Vec::new();
            let mut quoted = false;
            let mut any = false;
            loop {
                let Some(b) = self.byte() else {
                    if !any && field.is_empty() && fields.is_empty() {
                        return None;
                    }
                    fields.push(String::from_utf8_lossy(&field).into_owned());
                    return Some(fields);
                };
                any = true;
                if quoted {
                    if b == b'"' {
                        if self.peek() == Some(b'"') {
                            self.pos += 1;
                            field.push(b'"');
                        } else {
                            quoted = false;
                        }
                    } else {
                        field.push(b);
                    }
                } else if b == b'"' && field.is_empty() {
                    quoted = true;
                } else if b == self.separator {
                    fields.push(String::from_utf8_lossy(&field).into_owned());
                    field.clear();
                } else if b == b'\n' || b == b'\r' {
                    if b == b'\r' && self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                    if fields.is_empty() && field.is_empty() {
                        any = false;
                        break; // blank line
                    }
                    fields.push(String::from_utf8_lossy(&field).into_owned());
                    return Some(fields);
                } else {
                    field.push(b);
                }
            }
            if any {
                return Some(fields);
            }
        }
    }
}

/// A CSV field as a JSON value: numbers and booleans are typed, the rest stay text.
pub fn typed(s: &str) -> Json {
    let t = s.trim();
    if t.is_empty() {
        return Json::Null;
    }
    if t.len() < 20 && t.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        if let Ok(i) = t.parse::<i64>() {
            return Json::Int(i);
        }
    }
    if t.len() < 32 && t.bytes().next().is_some_and(|b| b.is_ascii_digit() || b == b'-' || b == b'.') {
        if let Ok(f) = t.parse::<f64>() {
            return Json::Float(f);
        }
    }
    match t {
        "true" | "True" | "TRUE" => Json::Bool(true),
        "false" | "False" | "FALSE" => Json::Bool(false),
        _ => Json::Str(s.to_string()),
    }
}

/// Guess the separator from the header line.
pub fn sniff(head: &[u8]) -> u8 {
    let line = head.split(|&b| b == b'\n').next().unwrap_or(head);
    let count = |c: u8| line.iter().filter(|&&b| b == c).count();
    let (tab, comma, semi, pipe) = (count(b'\t'), count(b','), count(b';'), count(b'|'));
    let best = tab.max(comma).max(semi).max(pipe);
    if best == 0 {
        b','
    } else if tab == best {
        b'\t'
    } else if comma == best {
        b','
    } else if semi == best {
        b';'
    } else {
        b'|'
    }
}

/// Write one CSV record with RFC 4180 quoting.
pub fn write_record(out: &mut String, fields: &[String]) {
    for (i, f) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if f.contains([',', '"', '\n', '\r']) {
            out.push('"');
            out.push_str(&f.replace('"', "\"\""));
            out.push('"');
        } else {
            out.push_str(f);
        }
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting() {
        let text = "a,b,c\n1,\"hello, world\",\"say \"\"hi\"\"\"\n2,\"multi\nline\",x\r\n\n3,,\n";
        let mut r = CsvReader::new(text.as_bytes(), b',');
        assert_eq!(r.record().unwrap(), vec!["a", "b", "c"]);
        assert_eq!(r.record().unwrap(), vec!["1", "hello, world", "say \"hi\""]);
        assert_eq!(r.record().unwrap(), vec!["2", "multi\nline", "x"]);
        assert_eq!(r.record().unwrap(), vec!["3", "", ""]);
        assert!(r.record().is_none());
    }

    #[test]
    fn tsv_and_sniffing() {
        assert_eq!(sniff(b"a\tb\tc\n1\t2\t3"), b'\t');
        assert_eq!(sniff(b"a;b;c"), b';');
        let mut r = CsvReader::new("x\ty\n1\t2".as_bytes(), b'\t');
        r.record();
        assert_eq!(r.record().unwrap(), vec!["1", "2"]);
    }

    #[test]
    fn typing_and_writing() {
        assert_eq!(typed("42"), Json::Int(42));
        assert_eq!(typed("4.5"), Json::Float(4.5));
        assert_eq!(typed("true"), Json::Bool(true));
        assert_eq!(typed("007x"), Json::Str("007x".into()));
        let mut out = String::new();
        write_record(&mut out, &["a".into(), "b,c".into(), "d\"e".into()]);
        assert_eq!(out, "a,\"b,c\",\"d\"\"e\"\n");
    }
}
