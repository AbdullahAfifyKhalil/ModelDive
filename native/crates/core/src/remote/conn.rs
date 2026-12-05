//! Our own small HTTP/1.1 client with keep-alive: one TCP connection per host reused across
//! requests (no process start, no new TLS handshake per range — about 150 ms saved each).
//! TLS comes from the OS: Secure Transport on macOS, OpenSSL found at run time (dlopen) on Linux.
//! Windows (and any TLS failure) falls back to the system `curl` in `http.rs`.
//!
//! Everything from the server is untrusted: header lines and counts are bounded, a body is never
//! larger than the caller's limit, chunk sizes are checked, and nothing here panics.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::RemoteError;

/// A byte stream to a server: plain TCP or TLS over it.
trait Stream: Read + Write + Send {}
impl<T: Read + Write + Send> Stream for T {}

struct Conn {
    stream: Box<dyn Stream>,
    /// Bytes read past the last response (keep-alive).
    buf: Vec<u8>,
    used: Instant,
}

type Key = (bool, String, u16);

static POOL: Mutex<Option<HashMap<Key, Vec<Conn>>>> = Mutex::new(None);
/// Set once a TLS connection could not be made natively, so later requests go to curl at once.
static NATIVE_TLS_BROKEN: AtomicBool = AtomicBool::new(false);

/// Whether this platform has a native TLS client (else https goes through curl).
pub fn tls_available() -> bool {
    (cfg!(target_os = "macos") || cfg!(target_os = "linux")) && !NATIVE_TLS_BROKEN.load(Ordering::Relaxed)
}

/// A parsed URL: (https, host, port, path+query).
pub fn split_url(url: &str) -> Option<(bool, String, u16, String)> {
    let (https, rest) = match url.strip_prefix("https://") {
        Some(r) => (true, r),
        None => (false, url.strip_prefix("http://")?),
    };
    let cut = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (auth, path) = rest.split_at(cut);
    if auth.contains('@') || auth.is_empty() {
        return None;
    }
    let path = path.split('#').next().unwrap_or("");
    let path = if path.is_empty() { "/".to_string() } else if path.starts_with('?') { format!("/{path}") } else { path.to_string() };
    let (host, port) = match auth.rsplit_once(':') {
        Some((h, p)) if !h.contains(']') || h.ends_with(']') => (h.to_string(), p.parse().ok()?),
        _ => (auth.to_string(), if https { 443 } else { 80 }),
    };
    if host.is_empty() || path.bytes().any(|b| b <= b' ' || b == 0x7f) || host.bytes().any(|b| b <= b' ' || b == b'/') {
        return None;
    }
    Some((https, host.to_lowercase(), port, path))
}

/// Resolve a `Location` header against the URL that sent it.
pub fn join_url(base: &str, loc: &str) -> String {
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return loc.to_string();
    }
    let Some((https, host, port, _)) = split_url(base) else { return loc.to_string() };
    let scheme = if https { "https" } else { "http" };
    let def = if https { 443 } else { 80 };
    let origin = if port == def { format!("{scheme}://{host}") } else { format!("{scheme}://{host}:{port}") };
    if loc.starts_with("//") {
        format!("{scheme}:{loc}")
    } else if loc.starts_with('/') {
        format!("{origin}{loc}")
    } else {
        let path = split_url(base).map(|u| u.3).unwrap_or_default();
        let dir = path.split('?').next().unwrap_or("/").rsplit_once('/').map_or("", |d| d.0);
        format!("{origin}{dir}/{loc}")
    }
}

/// Socket reads wake this often to look at the cancel flag.
const TICK: Duration = Duration::from_millis(200);

fn connect(https: bool, host: &str, port: u16, deadline: Instant) -> Result<Box<dyn Stream>, RemoteError> {
    let addrs: Vec<_> = (host, port).to_socket_addrs().map_err(|e| RemoteError::Offline(format!("{host}: {e}")))?.collect();
    let mut last = RemoteError::Offline(format!("{host}: no address"));
    let mut tcp = None;
    for a in addrs.iter().take(4) {
        if crate::stop::requested() {
            return Err(RemoteError::Cancelled);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(RemoteError::Timeout);
        }
        match TcpStream::connect_timeout(a, left.min(Duration::from_secs(15))) {
            Ok(s) => {
                tcp = Some(s);
                break;
            }
            Err(e) => last = RemoteError::Offline(format!("{host}: {e}")),
        }
    }
    let tcp = tcp.ok_or(last)?;
    let _ = tcp.set_nodelay(true);
    tcp.set_read_timeout(Some(TICK)).map_err(|e| RemoteError::Network(e.to_string()))?;
    tcp.set_write_timeout(Some(Duration::from_secs(30))).map_err(|e| RemoteError::Network(e.to_string()))?;
    if !https {
        return Ok(Box::new(Timed { s: tcp, deadline }));
    }
    tls::wrap(Timed { s: tcp, deadline }, host)
}

/// A TCP stream whose reads retry on the short socket timeout until the request's deadline or
/// a cancel, so a blocking TLS library above it still stops in time.
pub(crate) struct Timed {
    s: TcpStream,
    deadline: Instant,
}

impl Timed {
    /// Cancel is the calling thread's flag (a pooled stream serves whichever thread took it).
    fn stopped(&self) -> bool {
        crate::stop::requested()
    }
}

impl Read for Timed {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.s.read(buf) {
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted) => {
                    if self.stopped() {
                        return Err(std::io::Error::other("cancelled"));
                    }
                    if Instant::now() >= self.now_deadline() {
                        return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "deadline"));
                    }
                }
                r => return r,
            }
        }
    }
}

impl Write for Timed {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.s.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.s.flush()
    }
}

/// One response hop as read off the wire.
pub struct Raw {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

const MAX_HEAD: usize = 64 << 10;
const MAX_HEADERS: usize = 200;

fn io_err(e: std::io::Error) -> RemoteError {
    if e.to_string().contains("cancelled") {
        RemoteError::Cancelled
    } else if e.kind() == std::io::ErrorKind::TimedOut {
        RemoteError::Timeout
    } else {
        RemoteError::Network(e.to_string())
    }
}

impl Conn {
    fn fill(&mut self) -> Result<usize, RemoteError> {
        let mut tmp = [0u8; 64 << 10];
        let n = self.stream.read(&mut tmp).map_err(io_err)?;
        self.buf.extend_from_slice(&tmp[..n]);
        Ok(n)
    }

    fn read_head(&mut self) -> Result<(u16, Vec<(String, String)>), RemoteError> {
        loop {
            if let Some(end) = find(&self.buf, b"\r\n\r\n") {
                let head: Vec<u8> = self.buf.drain(..end + 4).collect();
                let text = String::from_utf8_lossy(&head[..end]).to_string();
                let mut lines = text.split("\r\n");
                let first = lines.next().unwrap_or("");
                if !first.starts_with("HTTP/1.") {
                    return Err(RemoteError::Corrupt(format!("not HTTP: {}", first.chars().take(40).collect::<String>())));
                }
                let status = first.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| RemoteError::Corrupt("bad status line".into()))?;
                let mut headers = Vec::new();
                for l in lines.take(MAX_HEADERS) {
                    if let Some((k, v)) = l.split_once(':') {
                        headers.push((k.trim().to_lowercase(), v.trim().to_string()));
                    }
                }
                return Ok((status, headers));
            }
            if self.buf.len() > MAX_HEAD {
                return Err(RemoteError::Corrupt("response header too long".into()));
            }
            if self.fill()? == 0 {
                return Err(RemoteError::Network("connection closed before the answer".into()));
            }
        }
    }

    fn read_exact_body(&mut self, n: usize, out: &mut Vec<u8>, progress: &dyn Fn(u64)) -> Result<(), RemoteError> {
        while self.buf.len() < n {
            let before = self.buf.len();
            if self.fill()? == 0 {
                return Err(RemoteError::Network(format!("connection closed after {before} of {n} bytes")));
            }
            progress((out.len() + self.buf.len()) as u64);
        }
        out.extend(self.buf.drain(..n));
        Ok(())
    }

    fn read_line(&mut self) -> Result<String, RemoteError> {
        loop {
            if let Some(i) = find(&self.buf, b"\r\n") {
                let l: Vec<u8> = self.buf.drain(..i + 2).collect();
                return Ok(String::from_utf8_lossy(&l[..i]).to_string());
            }
            if self.buf.len() > 4096 {
                return Err(RemoteError::Corrupt("chunk line too long".into()));
            }
            if self.fill()? == 0 {
                return Err(RemoteError::Network("connection closed in a chunk".into()));
            }
        }
    }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

fn header<'a>(h: &'a [(String, String)], name: &str) -> Option<&'a str> {
    h.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// One request on a pooled connection. `limit` caps the body; a larger answer is an error.
/// Returns the hop and whether the connection may be reused.
pub fn request(url: &str, extra: &[(String, String)], limit: usize, deadline: Instant, progress: &dyn Fn(u64)) -> Result<Raw, RemoteError> {
    let (https, host, port, path) = split_url(url).ok_or_else(|| RemoteError::Network(format!("unsupported URL {url}")))?;
    if https && !tls_available() {
        return Err(RemoteError::Network("native TLS not available".into()));
    }
    let key: Key = (https, host.clone(), port);
    let def = if https { 443 } else { 80 };
    let host_header = if port == def { host.clone() } else { format!("{host}:{port}") };
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: ModelDive/0.1 (https://github.com/AbdullahAfifyKhalil/ModelDive)\r\nAccept-Encoding: identity\r\nConnection: keep-alive\r\n");
    for (k, v) in extra {
        if k.bytes().chain(v.bytes()).any(|b| b == b'\r' || b == b'\n') {
            continue;
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    // A reused connection may have been closed by the server: retry once on a fresh one.
    for attempt in 0..2 {
        let pooled = if attempt == 0 { take(&key) } else { None };
        let reused = pooled.is_some();
        let mut c = match pooled {
            Some(c) => c,
            None => Conn { stream: connect(https, &host, port, deadline)?, buf: Vec::new(), used: Instant::now() },
        };
        DEADLINE.with(|d| d.set(Some(deadline)));
        if let Err(e) = c.stream.write_all(req.as_bytes()).and_then(|_| c.stream.flush()) {
            if reused {
                continue;
            }
            return Err(io_err(e));
        }
        let (status, headers) = match c.read_head() {
            Ok(h) => h,
            Err(RemoteError::Network(_)) if reused => continue,
            Err(e) => return Err(e),
        };
        let mut body = Vec::new();
        let chunked = header(&headers, "transfer-encoding").is_some_and(|v| v.to_lowercase().contains("chunked"));
        let close = header(&headers, "connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        let mut keep = !close;
        if chunked {
            loop {
                let line = c.read_line()?;
                let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).map_err(|_| RemoteError::Corrupt("bad chunk size".into()))?;
                if size == 0 {
                    // Trailers until the empty line.
                    while !c.read_line()?.is_empty() {}
                    break;
                }
                if body.len().saturating_add(size) > limit {
                    return Err(RemoteError::Corrupt(format!("answer larger than {limit} bytes")));
                }
                c.read_exact_body(size, &mut body, progress)?;
                if !c.read_line()?.is_empty() {
                    return Err(RemoteError::Corrupt("bad chunk end".into()));
                }
            }
        } else if let Some(len) = header(&headers, "content-length") {
            let n: usize = len.trim().parse().map_err(|_| RemoteError::Corrupt("bad content-length".into()))?;
            if n > limit {
                // Not read; this connection is dropped. Fine for a redirect, an error otherwise.
                if (300..400).contains(&status) {
                    return Ok(Raw { status, headers, body: Vec::new() });
                }
                return Err(RemoteError::Corrupt(format!("answer of {n} bytes is larger than {limit}")));
            }
            body.reserve(n.min(4 << 20));
            c.read_exact_body(n, &mut body, progress)?;
        } else if status == 204 || status == 304 {
        } else {
            // Until the server closes.
            keep = false;
            loop {
                if c.buf.len() > limit {
                    return Err(RemoteError::Corrupt(format!("answer larger than {limit} bytes")));
                }
                if c.fill()? == 0 {
                    break;
                }
            }
            body = std::mem::take(&mut c.buf);
        }
        if keep && c.buf.is_empty() {
            c.used = Instant::now();
            give(key, c);
        }
        return Ok(Raw { status, headers, body });
    }
    Err(RemoteError::Network("connection lost".into()))
}

thread_local! {
    /// The deadline of the request running on this thread (read by pooled streams).
    pub(crate) static DEADLINE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

fn take(key: &Key) -> Option<Conn> {
    let mut expired = Vec::new();
    let found = {
        let mut p = POOL.lock().ok()?;
        let list = p.get_or_insert_with(HashMap::new).get_mut(key)?;
        let mut out = None;
        while let Some(c) = list.pop() {
            if c.used.elapsed() < Duration::from_secs(40) {
                out = Some(c);
                break;
            }
            // Drop expired TLS connections outside `POOL.lock()` so `SSLClose` never stalls other threads.
            expired.push(c);
        }
        out
    };
    drop(expired);
    found
}

fn give(key: Key, c: Conn) {
    let overflow = {
        let mut p = match POOL.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let list = p.get_or_insert_with(HashMap::new).entry(key).or_default();
        if list.len() < 8 {
            list.push(c);
            None
        } else {
            Some(c)
        }
    };
    drop(overflow);
}

/// Close every pooled connection.
pub fn close_all() {
    let drained = POOL.lock().ok().and_then(|mut p| p.take());
    drop(drained);
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
pub(crate) fn mark_tls_broken() {
    NATIVE_TLS_BROKEN.store(true, Ordering::Relaxed);
}

impl Timed {
    /// The deadline in force: this request's (thread-local) when set, else the one it was made with.
    fn now_deadline(&self) -> Instant {
        DEADLINE.with(|d| d.get()).unwrap_or(self.deadline)
    }
}

#[cfg(target_os = "macos")]
mod tls {
    //! Secure Transport (Security.framework). It verifies the server's certificate against the
    //! system trust store and the peer name by default.
    use super::{RemoteError, Stream, Timed};
    use std::ffi::c_void;
    use std::io::{Read, Write};

    type Ctx = *mut c_void;
    type ReadFn = extern "C" fn(conn: *const c_void, data: *mut c_void, len: *mut usize) -> i32;
    type WriteFn = extern "C" fn(conn: *const c_void, data: *const c_void, len: *mut usize) -> i32;

    #[link(name = "Security", kind = "framework")]
    extern "C" {
        fn SSLCreateContext(alloc: *const c_void, side: u32, kind: u32) -> Ctx;
        fn SSLSetIOFuncs(ctx: Ctx, read: ReadFn, write: WriteFn) -> i32;
        fn SSLSetConnection(ctx: Ctx, conn: *const c_void) -> i32;
        fn SSLSetPeerDomainName(ctx: Ctx, name: *const u8, len: usize) -> i32;
        fn SSLSetProtocolVersionMin(ctx: Ctx, v: i32) -> i32;
        fn SSLHandshake(ctx: Ctx) -> i32;
        fn SSLWrite(ctx: Ctx, data: *const c_void, len: usize, done: *mut usize) -> i32;
        fn SSLRead(ctx: Ctx, data: *mut c_void, len: usize, done: *mut usize) -> i32;
        fn SSLClose(ctx: Ctx) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(p: *const c_void);
    }

    const CLOSED_GRACEFUL: i32 = -9805;
    const CLOSED_ABORT: i32 = -9806;
    const CLOSED_NO_NOTIFY: i32 = -9816;
    const IO_ERR: i32 = -36;

    struct Io {
        s: Timed,
        err: Option<std::io::Error>,
    }

    extern "C" fn read_cb(conn: *const c_void, data: *mut c_void, len: *mut usize) -> i32 {
        // SAFETY: `conn` is the `Io` boxed by `wrap`, alive as long as the context; `data` has
        // room for `*len` bytes (Secure Transport's contract).
        unsafe {
            let io = &mut *(conn as *mut Io);
            let want = *len;
            let buf = std::slice::from_raw_parts_mut(data as *mut u8, want);
            let mut got = 0;
            io.s.deadline = io.s.now_deadline();
            while got < want {
                match io.s.read(&mut buf[got..]) {
                    Ok(0) => {
                        *len = got;
                        return CLOSED_GRACEFUL;
                    }
                    Ok(n) => got += n,
                    Err(e) => {
                        *len = got;
                        io.err = Some(e);
                        return CLOSED_ABORT;
                    }
                }
            }
            *len = got;
            0
        }
    }

    extern "C" fn write_cb(conn: *const c_void, data: *const c_void, len: *mut usize) -> i32 {
        // SAFETY: as in `read_cb`; `data` holds `*len` bytes.
        unsafe {
            let io = &mut *(conn as *mut Io);
            let buf = std::slice::from_raw_parts(data as *const u8, *len);
            match io.s.write_all(buf) {
                Ok(()) => 0,
                Err(e) => {
                    *len = 0;
                    io.err = Some(e);
                    IO_ERR
                }
            }
        }
    }

    pub struct Tls {
        ctx: Ctx,
        io: *mut Io,
    }
    // SAFETY: the context and its I/O box are used by one thread at a time (the pool hands a
    // connection to one request); Secure Transport contexts are not tied to a thread.
    unsafe impl Send for Tls {}

    impl Tls {
        fn take_err(&mut self, code: i32) -> std::io::Error {
            // SAFETY: `io` stays valid until drop.
            let e = unsafe { (*self.io).err.take() };
            e.unwrap_or_else(|| std::io::Error::other(format!("TLS error {code}")))
        }
    }

    impl Read for Tls {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let mut done = 0usize;
            // SAFETY: valid context; `buf` is writable for its length.
            let r = unsafe { SSLRead(self.ctx, buf.as_mut_ptr() as *mut c_void, buf.len(), &mut done) };
            match r {
                0 => Ok(done),
                CLOSED_GRACEFUL | CLOSED_NO_NOTIFY if done == 0 => Ok(0),
                _ if done > 0 => Ok(done),
                CLOSED_GRACEFUL | CLOSED_NO_NOTIFY => Ok(0),
                c => Err(self.take_err(c)),
            }
        }
    }

    impl Write for Tls {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut done = 0usize;
            // SAFETY: valid context; `buf` is readable for its length.
            let r = unsafe { SSLWrite(self.ctx, buf.as_ptr() as *const c_void, buf.len(), &mut done) };
            if r == 0 {
                Ok(done)
            } else {
                Err(self.take_err(r))
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Drop for Tls {
        fn drop(&mut self) {
            // SAFETY: created in `wrap`, released once here; the box is freed after the context.
            unsafe {
                SSLClose(self.ctx);
                CFRelease(self.ctx as *const c_void);
                drop(Box::from_raw(self.io));
            }
        }
    }

    pub fn wrap(s: Timed, host: &str) -> Result<Box<dyn Stream>, RemoteError> {
        // SAFETY: plain C calls; every pointer passed lives through the call (host bytes) or
        // until `Tls::drop` (the I/O box).
        unsafe {
            let ctx = SSLCreateContext(std::ptr::null(), 1, 0);
            if ctx.is_null() {
                super::mark_tls_broken();
                return Err(RemoteError::Network("TLS context".into()));
            }
            let io = Box::into_raw(Box::new(Io { s, err: None }));
            let mut t = Tls { ctx, io };
            SSLSetIOFuncs(ctx, read_cb, write_cb);
            SSLSetConnection(ctx, io as *const c_void);
            SSLSetPeerDomainName(ctx, host.as_ptr(), host.len());
            SSLSetProtocolVersionMin(ctx, 8); // TLS 1.2
            let r = SSLHandshake(ctx);
            if r != 0 {
                let e = t.take_err(r);
                if e.to_string().contains("cancelled") {
                    return Err(RemoteError::Cancelled);
                }
                // A certificate or protocol failure: let curl try (and report its own error).
                if (-9899..=-9800).contains(&r) {
                    return Err(RemoteError::Network(format!("TLS handshake with {host} failed ({r})")));
                }
                return Err(RemoteError::Network(format!("TLS handshake: {e}")));
            }
            Ok(Box::new(t))
        }
    }
}

#[cfg(target_os = "linux")]
mod tls {
    //! OpenSSL (libssl 3 or 1.1), found at run time like FreeType. Certificates are checked
    //! against the system paths, and the host name with `SSL_set1_host`.
    use super::{RemoteError, Stream, Timed};
    use std::ffi::{c_char, c_int, c_long, c_void, CString};
    use std::io::{Read, Write};
    use std::os::fd::AsRawFd;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[derive(Clone, Copy)]
    struct Lib {
        method: unsafe extern "C" fn() -> *const c_void,
        ctx_new: unsafe extern "C" fn(*const c_void) -> *mut c_void,
        default_paths: unsafe extern "C" fn(*mut c_void) -> c_int,
        set_verify: unsafe extern "C" fn(*mut c_void, c_int, *const c_void),
        new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        set_fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
        ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long,
        set1_host: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int,
        connect: unsafe extern "C" fn(*mut c_void) -> c_int,
        read: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int,
        write: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int,
        get_error: unsafe extern "C" fn(*const c_void, c_int) -> c_int,
        free: unsafe extern "C" fn(*mut c_void),
        ctx: *mut c_void,
    }
    // SAFETY: the SSL_CTX is shared read-only after setup, which OpenSSL allows across threads.
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
        let c = CString::new(name).ok()?;
        let p = dlsym(lib, c.as_ptr());
        if p.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }

    fn lib() -> Option<Lib> {
        static L: OnceLock<Option<Lib>> = OnceLock::new();
        *L.get_or_init(|| unsafe {
            let h = ["libssl.so.3", "libssl.so.1.1", "libssl.so"].iter().map(|n| CString::new(*n).map(|c| dlopen(c.as_ptr(), 2)).unwrap_or(std::ptr::null_mut())).find(|p| !p.is_null())?;
            let mut l = Lib {
                method: sym(h, "TLS_client_method")?,
                ctx_new: sym(h, "SSL_CTX_new")?,
                default_paths: sym(h, "SSL_CTX_set_default_verify_paths")?,
                set_verify: sym(h, "SSL_CTX_set_verify")?,
                new: sym(h, "SSL_new")?,
                set_fd: sym(h, "SSL_set_fd")?,
                ctrl: sym(h, "SSL_ctrl")?,
                set1_host: sym(h, "SSL_set1_host")?,
                connect: sym(h, "SSL_connect")?,
                read: sym(h, "SSL_read")?,
                write: sym(h, "SSL_write")?,
                get_error: sym(h, "SSL_get_error")?,
                free: sym(h, "SSL_free")?,
                ctx: std::ptr::null_mut(),
            };
            l.ctx = (l.ctx_new)((l.method)());
            if l.ctx.is_null() {
                return None;
            }
            (l.default_paths)(l.ctx);
            (l.set_verify)(l.ctx, 1, std::ptr::null());
            Some(l)
        })
    }

    pub struct Tls {
        l: Lib,
        ssl: *mut c_void,
        s: Timed,
    }
    // SAFETY: one SSL object used by one thread at a time.
    unsafe impl Send for Tls {}

    impl Tls {
        fn retry(&self, r: c_int) -> std::io::Result<bool> {
            // SAFETY: valid SSL object.
            let e = unsafe { (self.l.get_error)(self.ssl, r) };
            // 2/3 want read/write; 5 syscall (our socket timeout surfaces here).
            if e == 2 || e == 3 || e == 5 {
                if self.s.stopped() {
                    return Err(std::io::Error::other("cancelled"));
                }
                if std::time::Instant::now() >= self.s.now_deadline() {
                    return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "deadline"));
                }
                if e == 5 && std::io::Error::last_os_error().raw_os_error().is_some_and(|c| c != 11 && c != 4) {
                    return Err(std::io::Error::other(format!("TLS error {e}")));
                }
                return Ok(true);
            }
            if e == 6 {
                return Ok(false);
            }
            Err(std::io::Error::other(format!("TLS error {e}")))
        }
    }

    impl Read for Tls {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            loop {
                // SAFETY: valid SSL object; `buf` writable.
                let r = unsafe { (self.l.read)(self.ssl, buf.as_mut_ptr() as *mut c_void, buf.len().min(i32::MAX as usize) as c_int) };
                if r > 0 {
                    return Ok(r as usize);
                }
                if !self.retry(r)? {
                    return Ok(0);
                }
            }
        }
    }

    impl Write for Tls {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            loop {
                // SAFETY: valid SSL object; `buf` readable.
                let r = unsafe { (self.l.write)(self.ssl, buf.as_ptr() as *const c_void, buf.len().min(i32::MAX as usize) as c_int) };
                if r > 0 {
                    return Ok(r as usize);
                }
                if !self.retry(r)? {
                    return Err(std::io::Error::other("TLS closed"));
                }
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Drop for Tls {
        fn drop(&mut self) {
            // SAFETY: created in `wrap`, freed once.
            unsafe { (self.l.free)(self.ssl) }
        }
    }

    pub fn wrap(s: Timed, host: &str) -> Result<Box<dyn Stream>, RemoteError> {
        let Some(l) = lib() else {
            super::mark_tls_broken();
            return Err(RemoteError::Network("libssl not found".into()));
        };
        let name = CString::new(host).map_err(|_| RemoteError::Network("bad host".into()))?;
        // SAFETY: plain C calls on objects created here.
        unsafe {
            let ssl = (l.new)(l.ctx);
            if ssl.is_null() {
                return Err(RemoteError::Network("SSL_new".into()));
            }
            let t = Tls { l, ssl, s };
            (l.set_fd)(ssl, t.s.s.as_raw_fd());
            (l.ctrl)(ssl, 55, 0, name.as_ptr() as *mut c_void);
            (l.set1_host)(ssl, name.as_ptr());
            loop {
                let r = (l.connect)(ssl);
                if r == 1 {
                    break;
                }
                match t.retry(r) {
                    Ok(true) => continue,
                    Ok(false) => return Err(RemoteError::Network("TLS closed in handshake".into())),
                    Err(e) => return Err(super::io_err(e)),
                }
            }
            Ok(Box::new(t))
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod tls {
    use super::{RemoteError, Stream, Timed};
    pub fn wrap(_s: Timed, _host: &str) -> Result<Box<dyn Stream>, RemoteError> {
        Err(RemoteError::Network("no native TLS on this platform".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn urls() {
        assert_eq!(split_url("https://hf.co/a/b?x=1#f"), Some((true, "hf.co".into(), 443, "/a/b?x=1".into())));
        assert_eq!(split_url("http://127.0.0.1:8080"), Some((false, "127.0.0.1".into(), 8080, "/".into())));
        assert_eq!(split_url("https://u@x/"), None);
        assert_eq!(split_url("ftp://x/"), None);
        assert_eq!(join_url("https://a.b/c/d?q", "/e"), "https://a.b/e");
        assert_eq!(join_url("http://a.b:81/c/d", "e"), "http://a.b:81/c/e");
        assert_eq!(join_url("https://a.b/c", "https://x/y"), "https://x/y");
    }
}
