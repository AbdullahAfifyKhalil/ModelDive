//! WebSocket (RFC 6455), our own: the opening handshake's accept key, and text/binary/ping/pong/
//! close frames with masking and size limits. Frames from the client must be masked; ours are not.

use std::io::{self, Read, Write};

/// The largest message we accept from a client (selection and call messages are small).
pub const MAX_MESSAGE: usize = 1 << 20;
/// What a client accepts from the server (whole dense scenes of big models are a few MB).
pub const MAX_SERVER_MESSAGE: usize = 64 << 20;
/// Maximum continuation fragments allowed in a single fragmented WebSocket message.
pub const MAX_FRAGMENTS: usize = 64;
/// RFC 6455 §5.5: maximum payload length for control frames (Close, Ping, Pong).
const MAX_CONTROL_LEN: u64 = 125;

const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// `Sec-WebSocket-Accept` for a client's `Sec-WebSocket-Key`.
pub fn accept_key(key: &str) -> String {
    let h = modeldive_core::remote::local_copy::sha1(format!("{}{GUID}", key.trim()).as_bytes());
    crate::catalog::util::base64(&h)
}

/// The 101 answer that switches the connection to WebSocket.
pub fn upgrade(w: &mut impl Write, key: &str) -> io::Result<()> {
    let head = format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n", accept_key(key));
    w.write_all(head.as_bytes())?;
    w.flush()
}

#[derive(Debug, PartialEq)]
pub enum Frame {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close,
}

fn frame_head(op: u8, len: usize, mask: Option<[u8; 4]>) -> Vec<u8> {
    let mut h = vec![0x80 | op];
    let m = if mask.is_some() { 0x80 } else { 0 };
    if len < 126 {
        h.push(m | len as u8);
    } else if len <= 0xffff {
        h.push(m | 126);
        h.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        h.push(m | 127);
        h.extend_from_slice(&(len as u64).to_be_bytes());
    }
    if let Some(k) = mask {
        h.extend_from_slice(&k);
    }
    h
}

/// Write one frame (server side: unmasked).
pub fn write(w: &mut impl Write, f: &Frame) -> io::Result<()> {
    write_masked(w, f, None)
}

/// Write one frame, masked with `mask` (client side; tests and the CLI's client).
pub fn write_masked(w: &mut impl Write, f: &Frame, mask: Option<[u8; 4]>) -> io::Result<()> {
    let (op, data): (u8, &[u8]) = match f {
        Frame::Text(s) => (1, s.as_bytes()),
        Frame::Binary(b) => (2, b),
        Frame::Close => (8, &[]),
        Frame::Ping(b) => (9, b),
        Frame::Pong(b) => (10, b),
    };
    let mut out = frame_head(op, data.len(), mask);
    match mask {
        Some(k) => out.extend(data.iter().enumerate().map(|(i, b)| b ^ k[i % 4])),
        None => out.extend_from_slice(data),
    }
    w.write_all(&out)?;
    w.flush()
}

/// Read one message (continuation frames joined). `need_mask`: refuse unmasked frames (server).
pub fn read(r: &mut impl Read, need_mask: bool) -> io::Result<Frame> {
    let mut message: Vec<u8> = Vec::new();
    let mut kind = 0u8;
    let mut fragments = 0usize;
    let limit = if need_mask { MAX_MESSAGE } else { MAX_SERVER_MESSAGE };
    loop {
        let mut h = [0u8; 2];
        r.read_exact(&mut h)?;
        let fin = h[0] & 0x80 != 0;
        let op = h[0] & 0x0f;
        if h[0] & 0x70 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "reserved bits set"));
        }
        let is_control = op & 0x08 != 0;
        if is_control && !fin {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "control frames must not be fragmented"));
        }
        let masked = h[1] & 0x80 != 0;
        if need_mask && !masked {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "client frames must be masked"));
        }
        let mut len = (h[1] & 0x7f) as u64;
        if len == 126 {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            len = u16::from_be_bytes(b) as u64;
        } else if len == 127 {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            len = u64::from_be_bytes(b);
        }
        if is_control && len > MAX_CONTROL_LEN {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "control frame too large"));
        }
        if len > limit as u64 || message.len().checked_add(len as usize).is_none_or(|n| n > limit) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "message too large"));
        }
        let mut key = [0u8; 4];
        if masked {
            r.read_exact(&mut key)?;
        }
        let mut data = vec![0u8; len as usize];
        r.read_exact(&mut data)?;
        if masked {
            for (i, b) in data.iter_mut().enumerate() {
                *b ^= key[i % 4];
            }
        }
        match op {
            8 => return Ok(Frame::Close),
            9 => return Ok(Frame::Ping(data)),
            10 => return Ok(Frame::Pong(data)),
            0 if kind != 0 => {
                fragments += 1;
                if fragments > MAX_FRAGMENTS {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "too many fragments"));
                }
                message.extend_from_slice(&data);
            }
            1 | 2 if kind == 0 => {
                kind = op;
                fragments = 1;
                message = data;
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad opcode")),
        }
        if fin {
            return Ok(if kind == 1 { Frame::Text(String::from_utf8(message).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "text is not UTF-8"))?) } else { Frame::Binary(message) });
        }
    }
}

/// Reads frames from a stream with a read timeout without losing a frame cut by the timeout:
/// bytes are kept until a whole frame is there.
#[derive(Default)]
pub struct Reader {
    buf: Vec<u8>,
    /// A fragmented message being joined: (opcode, data, fragment_count).
    partial: Option<(u8, Vec<u8>, usize)>,
}

/// One frame from the start of `b`: (fin, opcode, unmasked data, bytes used), or None if more
/// bytes are needed.
fn parse_one(b: &[u8], need_mask: bool) -> io::Result<Option<(bool, u8, Vec<u8>, usize)>> {
    if b.len() < 2 {
        return Ok(None);
    }
    if b[0] & 0x70 != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "reserved bits set"));
    }
    let fin = b[0] & 0x80 != 0;
    let op = b[0] & 0x0f;
    let is_control = op & 0x08 != 0;
    if is_control && !fin {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "control frames must not be fragmented"));
    }
    let masked = b[1] & 0x80 != 0;
    if need_mask && !masked {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "client frames must be masked"));
    }
    let mut at: usize = 2;
    let mut len = (b[1] & 0x7f) as u64;
    if len == 126 {
        if b.len() < 4 {
            return Ok(None);
        }
        len = u16::from_be_bytes([b[2], b[3]]) as u64;
        at = 4;
    } else if len == 127 {
        if b.len() < 10 {
            return Ok(None);
        }
        len = u64::from_be_bytes(b[2..10].try_into().unwrap_or([0xff; 8]));
        at = 10;
    }
    if is_control && len > MAX_CONTROL_LEN {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "control frame too large"));
    }
    let limit = if need_mask { MAX_MESSAGE } else { MAX_SERVER_MESSAGE };
    if len > limit as u64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "message too large"));
    }
    let key_at = at;
    if masked {
        at += 4;
    }
    let end = at.checked_add(len as usize).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "message too large"))?;
    if b.len() < end {
        return Ok(None);
    }
    let mut data = b[at..end].to_vec();
    if masked {
        for (i, x) in data.iter_mut().enumerate() {
            *x ^= b[key_at + i % 4];
        }
    }
    Ok(Some((fin, op, data, end)))
}

impl Reader {
    /// A whole message if one is ready; Ok(None) when the read timed out or more bytes are needed.
    pub fn poll(&mut self, r: &mut impl Read, need_mask: bool) -> io::Result<Option<Frame>> {
        if let Some(f) = self.take(need_mask)? {
            return Ok(Some(f));
        }
        let mut chunk = [0u8; 16 << 10];
        match r.read(&mut chunk) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "closed")),
            Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => return Ok(None),
            Err(e) => return Err(e),
        }
        let limit = if need_mask { MAX_MESSAGE } else { MAX_SERVER_MESSAGE };
        if self.buf.len() > limit + 64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "message too large"));
        }
        self.take(need_mask)
    }

    fn take(&mut self, need_mask: bool) -> io::Result<Option<Frame>> {
        let limit = if need_mask { MAX_MESSAGE } else { MAX_SERVER_MESSAGE };
        loop {
            let Some((fin, op, data, used)) = parse_one(&self.buf, need_mask)? else { return Ok(None) };
            self.buf.drain(..used);
            match op {
                8 => return Ok(Some(Frame::Close)),
                9 => return Ok(Some(Frame::Ping(data))),
                10 => return Ok(Some(Frame::Pong(data))),
                1 | 2 if self.partial.is_none() => {
                    if fin {
                        return Ok(Some(message(op, data)?));
                    }
                    self.partial = Some((op, data, 1));
                }
                0 if self.partial.is_some() => {
                    let (k, mut m, count) = self.partial.take().unwrap_or_default();
                    let next_count = count + 1;
                    if next_count > MAX_FRAGMENTS {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "too many fragments"));
                    }
                    if m.len().checked_add(data.len()).is_none_or(|n| n > limit) {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "message too large"));
                    }
                    m.extend_from_slice(&data);
                    if fin {
                        return Ok(Some(message(k, m)?));
                    }
                    self.partial = Some((k, m, next_count));
                }
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad opcode")),
            }
        }
    }
}

fn message(op: u8, data: Vec<u8>) -> io::Result<Frame> {
    if op == 1 {
        String::from_utf8(data).map(Frame::Text).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "text is not UTF-8"))
    } else {
        Ok(Frame::Binary(data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc_example_key() {
        // RFC 6455 §1.3.
        assert_eq!(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }

    #[test]
    fn frames_round_trip_masked_and_long() {
        let long = "x".repeat(70_000);
        let mut buf = Vec::new();
        write_masked(&mut buf, &Frame::Text("héllo".into()), Some([1, 2, 3, 4])).unwrap();
        write_masked(&mut buf, &Frame::Text(long.clone()), Some([9, 8, 7, 6])).unwrap();
        write_masked(&mut buf, &Frame::Ping(b"p".to_vec()), Some([0, 0, 0, 1])).unwrap();
        let mut r = &buf[..];
        assert_eq!(read(&mut r, true).unwrap(), Frame::Text("héllo".into()));
        assert_eq!(read(&mut r, true).unwrap(), Frame::Text(long));
        assert_eq!(read(&mut r, true).unwrap(), Frame::Ping(b"p".to_vec()));
    }

    #[test]
    fn refuses_unmasked_and_huge() {
        let mut buf = Vec::new();
        write(&mut buf, &Frame::Text("a".into())).unwrap();
        assert!(read(&mut &buf[..], true).is_err());
        let mut huge = vec![0x81u8, 0xff];
        huge.extend_from_slice(&(u64::MAX).to_be_bytes());
        assert!(read(&mut &huge[..], true).is_err());
        // Fragmented text: "ab" + "c".
        let frames = [0x01u8, 0x82, 0, 0, 0, 0, b'a', b'b', 0x80, 0x81, 0, 0, 0, 0, b'c'];
        assert_eq!(read(&mut &frames[..], true).unwrap(), Frame::Text("abc".into()));
    }

    /// A reader that hands out one byte at a time and times out in between, like a socket
    /// with a short read timeout.
    struct Trickle(Vec<u8>, usize, bool);
    impl Read for Trickle {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            self.2 = !self.2;
            if self.2 {
                return Err(io::Error::new(io::ErrorKind::WouldBlock, "later"));
            }
            if self.1 >= self.0.len() {
                return Ok(0);
            }
            b[0] = self.0[self.1];
            self.1 += 1;
            Ok(1)
        }
    }

    #[test]
    fn reader_survives_timeouts_mid_frame() {
        let mut buf = Vec::new();
        write_masked(&mut buf, &Frame::Text("a".repeat(300)), Some([5, 6, 7, 8])).unwrap();
        write_masked(&mut buf, &Frame::Pong(vec![1]), Some([1, 1, 1, 1])).unwrap();
        let mut t = Trickle(buf, 0, false);
        let mut r = Reader::default();
        let mut got = Vec::new();
        for _ in 0..2000 {
            match r.poll(&mut t, true) {
                Ok(Some(f)) => got.push(f),
                Ok(None) => {}
                Err(_) => break,
            }
        }
        assert_eq!(got, vec![Frame::Text("a".repeat(300)), Frame::Pong(vec![1])]);
    }

    #[test]
    fn enforces_rfc6455_control_and_fragment_limits() {
        // Fragmented control frame (FIN=0 Ping) must be rejected.
        let frag_ping = [0x09u8, 0x81, 0, 0, 0, 0, b'x'];
        assert!(read(&mut &frag_ping[..], true).is_err());
        let mut rdr = Reader::default();
        assert!(rdr.poll(&mut &frag_ping[..], true).is_err());

        // Control frame with payload > 125 bytes (126-byte Ping) must be rejected.
        let mut big_ping = Vec::new();
        write_masked(&mut big_ping, &Frame::Ping(vec![b'p'; 126]), Some([1, 2, 3, 4])).unwrap();
        assert!(read(&mut &big_ping[..], true).is_err());
        let mut rdr = Reader::default();
        assert!(rdr.poll(&mut &big_ping[..], true).is_err());

        // More than MAX_FRAGMENTS continuation frames must be rejected.
        let mut many = Vec::new();
        many.extend_from_slice(&[0x01u8, 0x81, 0, 0, 0, 0, b'a']);
        for _ in 0..MAX_FRAGMENTS {
            many.extend_from_slice(&[0x00u8, 0x81, 0, 0, 0, 0, b'a']);
        }
        many.extend_from_slice(&[0x80u8, 0x81, 0, 0, 0, 0, b'a']);
        assert!(read(&mut &many[..], true).is_err());
        let mut rdr = Reader::default();
        assert!(rdr.poll(&mut &many[..], true).is_err());

        // Server message > MAX_MESSAGE (within MAX_SERVER_MESSAGE) is accepted when !need_mask.
        let big_server_msg = "s".repeat(MAX_MESSAGE + 128);
        let mut buf = Vec::new();
        write(&mut buf, &Frame::Text(big_server_msg.clone())).unwrap();
        let mut slice = &buf[..];
        let mut rdr = Reader::default();
        let mut got = None;
        while got.is_none() {
            got = rdr.poll(&mut slice, false).unwrap();
        }
        assert_eq!(got, Some(Frame::Text(big_server_msg)));
    }
}
