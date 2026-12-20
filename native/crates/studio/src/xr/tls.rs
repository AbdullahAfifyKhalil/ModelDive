//! Local HTTPS for the headset page (WebXR needs a secure context off `localhost`).
//!
//! Certificates: a local certificate authority made once per computer (`ca.pem`, kept under
//! `<settings>/secrets/xr/`), and a server certificate signed by it for this computer's current
//! addresses and names (made again when they change; the authority stays, so a headset that
//! trusted it keeps trusting). They are made with the system's `openssl` (LibreSSL on macOS,
//! OpenSSL on Linux), as `net.rs` uses the system's curl: no TLS code of our own for key
//! generation. The handshake runs in OS libraries: Secure Transport on macOS (identity imported
//! in memory only, `kSecImportToMemoryOnly`, never into a keychain) and libssl on Linux. Windows
//! has no HTTPS yet (the page is served over HTTP: use the USB link or a browser flag).

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const P12_PASS: &str = "modeldive";

/// A byte stream the server reads and writes (TCP, or TLS over TCP).
pub trait Conn: Read + Write + Send {}
impl<T: Read + Write + Send> Conn for T {}

#[derive(Clone, Debug)]
pub struct Cert {
    pub dir: PathBuf,
    pub names: Vec<String>,
    /// SHA-256 of the server certificate (DER), hex: shown in the app so it can be compared.
    pub fingerprint: String,
}

impl Cert {
    pub fn ca_pem(&self) -> PathBuf {
        self.dir.join("ca.pem")
    }
    pub fn p12(&self) -> PathBuf {
        self.dir.join("server.p12")
    }
    pub fn chain(&self) -> PathBuf {
        self.dir.join("server-chain.pem")
    }
    pub fn key(&self) -> PathBuf {
        self.dir.join("server.key")
    }
}

fn openssl() -> Option<PathBuf> {
    for p in ["/usr/bin/openssl", "/opt/homebrew/bin/openssl", "/usr/local/bin/openssl"] {
        if Path::new(p).exists() {
            return Some(p.into());
        }
    }
    None
}

fn run_env(dir: &Path, args: &[&str], envs: &[(&str, &str)]) -> Result<(), String> {
    let exe = openssl().ok_or("openssl was not found on this computer")?;
    let mut cmd = Command::new(exe);
    cmd.args(args).current_dir(dir);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("openssl {}: {}", args.first().unwrap_or(&""), String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("")));
    }
    Ok(())
}

fn run(dir: &Path, args: &[&str]) -> Result<(), String> {
    run_env(dir, args, &[])
}

#[cfg(unix)]
fn create_dir_private(dir: &Path) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if !dir.exists() {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(|e| e.to_string())?;
    }
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())
}

#[cfg(not(unix))]
fn create_dir_private(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())
}

/// Pre-create a private file with mode `0600` before `openssl` writes secret key material to it
/// (eliminating the world-readable TOCTOU window between file creation and `chmod`).
#[cfg(unix)]
fn prepare_private_file(p: &Path) -> Result<(), String> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let _ = std::fs::OpenOptions::new().create(true).write(true).truncate(true).mode(0o600).open(p).map_err(|e| e.to_string())?;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())
}

#[cfg(not(unix))]
fn prepare_private_file(_p: &Path) -> Result<(), String> {
    Ok(())
}

/// Sanitize SAN entries so newlines, commas, NULs, or arbitrary OpenSSL config directives can
/// never be injected into `server.ext`.
pub(crate) fn sanitize_san(names: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in names {
        let s = raw.trim();
        if s.is_empty() || s.bytes().any(|b| b <= 0x20 || b == 0x7f || matches!(b, b',' | b'=' | b'/' | b'\\')) {
            continue;
        }
        if s.parse::<std::net::IpAddr>().is_ok() {
            out.push(s.to_string());
        } else if s.len() <= 253 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.') && !s.starts_with('-') && !s.ends_with('-') {
            out.push(s.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

fn sanitize_cn(raw: &str) -> String {
    let s: String = raw
        .chars()
        .filter(|c| c.is_ascii_graphic() && !matches!(c, '/' | '\\' | '=' | ',' | '+' | '<' | '>' | ';' | '"'))
        .take(48)
        .collect();
    if s.is_empty() { "modeldive".into() } else { s }
}

/// True if `pem_file` exists and remains valid for at least 30 days (`2_592_000` s).
fn cert_valid_30d(dir: &Path, pem_file: &str) -> bool {
    if !dir.join(pem_file).exists() {
        return false;
    }
    run(dir, &["x509", "-in", pem_file, "-noout", "-checkend", "2592000"]).is_ok()
}

/// Wait for `fd` to become readable (`!want_write`) or writable (`want_write`) until `deadline`
/// using POSIX `poll()`, preventing 100% CPU busy-spin on TLS `WANT_READ`/`WANT_WRITE`.
#[cfg(unix)]
fn wait_fd(fd: std::ffi::c_int, want_write: bool, deadline: std::time::Instant) -> io::Result<()> {
    #[repr(C)]
    struct PollFd {
        fd: std::ffi::c_int,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: std::ffi::c_int) -> std::ffi::c_int;
    }
    const POLLIN: i16 = 0x0001;
    const POLLOUT: i16 = 0x0004;
    let events = if want_write { POLLOUT } else { POLLIN };
    loop {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "TLS I/O timed out"));
        }
        let ms = rem.as_millis().min(i32::MAX as u128) as std::ffi::c_int;
        let mut pfd = PollFd { fd, events, revents: 0 };
        // SAFETY: valid single PollFd stack struct passed to POSIX poll().
        let r = unsafe { poll(&mut pfd, 1, ms.max(1)) };
        if r > 0 {
            return Ok(());
        }
        if r == 0 {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "TLS I/O timed out"));
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Make (or reuse) the authority and a server certificate for `names` (IP addresses and DNS
/// names). Only Unix-like systems with `openssl`.
pub fn ensure(dir: &Path, names: &[String]) -> Result<Cert, String> {
    if cfg!(windows) {
        return Err("HTTPS on Windows is not available yet".into());
    }
    create_dir_private(dir)?;
    let host = sanitize_cn(&crate::xr::links::host_name());
    let mut ca_regenerated = false;
    if !dir.join("ca.key").exists() || !cert_valid_30d(dir, "ca.pem") {
        let subj = format!("/CN=ModelDive local authority ({host})");
        prepare_private_file(&dir.join("ca.key"))?;
        // Restrict CA with nameConstraints so it can only ever sign local/private LAN certs, never public internet sites.
        run(dir, &["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", "3650", "-keyout", "ca.key", "-out", "ca.pem", "-subj", &subj, "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0", "-addext", "keyUsage=critical,keyCertSign,cRLSign", "-addext", "nameConstraints=critical,permitted;DNS:.local,permitted;DNS:localhost,permitted;IP:10.0.0.0/255.0.0.0,permitted;IP:172.16.0.0/255.240.0.0,permitted;IP:192.168.0.0/255.255.0.0,permitted;IP:127.0.0.0/255.0.0.0,permitted;IP:fc00::/fe00::,permitted;IP:fe80::/ffc0::,permitted;IP:::1/ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"])?;
        prepare_private_file_chmod(&dir.join("ca.key"));
        ca_regenerated = true;
    }
    let names = sanitize_san(names);
    let want = names.join(",");
    let have = std::fs::read_to_string(dir.join("server.names")).unwrap_or_default();
    let cert = Cert { dir: dir.to_path_buf(), names: names.clone(), fingerprint: String::new() };
    let need_p12 = cfg!(target_os = "macos") && !cert.p12().exists();
    let need_server = ca_regenerated || have != want || !cert.chain().exists() || !cert.key().exists() || need_p12 || !cert_valid_30d(dir, "server.pem");
    if need_server {
        let san: Vec<String> = names.iter().map(|n| if n.parse::<std::net::IpAddr>().is_ok() { format!("IP:{n}") } else { format!("DNS:{n}") }).collect();
        let ext = format!("basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName={}\n", san.join(","));
        std::fs::write(dir.join("server.ext"), ext).map_err(|e| e.to_string())?;
        prepare_private_file(&dir.join("server.key"))?;
        run(dir, &["req", "-newkey", "rsa:2048", "-nodes", "-sha256", "-keyout", "server.key", "-out", "server.csr", "-subj", "/CN=ModelDive"])?;
        prepare_private_file_chmod(&dir.join("server.key"));
        // 397 days: within what browsers accept for a server certificate.
        let serial = format!("0x{}", crate::catalog::util::random_hex(8));
        run(dir, &["x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-set_serial", &serial, "-days", "397", "-sha256", "-extfile", "server.ext", "-out", "server.pem"])?;
        let chain = format!("{}{}", std::fs::read_to_string(dir.join("server.pem")).map_err(|e| e.to_string())?, std::fs::read_to_string(dir.join("ca.pem")).map_err(|e| e.to_string())?);
        std::fs::write(cert.chain(), chain).map_err(|e| e.to_string())?;
        // Only macOS imports PKCS#12 (Linux libssl reads PEM directly, avoiding OpenSSL 3.x legacy cipher failures).
        #[cfg(target_os = "macos")]
        {
            prepare_private_file(&cert.p12())?;
            run_env(
                dir,
                &["pkcs12", "-export", "-inkey", "server.key", "-in", "server.pem", "-certfile", "ca.pem", "-out", "server.p12", "-passout", "env:MODELDIVE_P12_PASS", "-keypbe", "PBE-SHA1-3DES", "-certpbe", "PBE-SHA1-3DES", "-macalg", "sha1"],
                &[("MODELDIVE_P12_PASS", P12_PASS)],
            )?;
            prepare_private_file_chmod(&cert.p12());
        }
        let _ = std::fs::remove_file(dir.join("server.csr"));
        std::fs::write(dir.join("server.names"), &want).map_err(|e| e.to_string())?;
    }
    let fingerprint = pem_der(&std::fs::read_to_string(dir.join("server.pem")).unwrap_or_default()).map(|d| crate::catalog::sha256::hex(&d)).unwrap_or_default();
    Ok(Cert { fingerprint, ..cert })
}

#[cfg(unix)]
fn prepare_private_file_chmod(p: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn prepare_private_file_chmod(_p: &Path) {}

/// The first certificate of a PEM file, as DER.
pub fn pem_der(pem: &str) -> Option<Vec<u8>> {
    let start = pem.find("-----BEGIN CERTIFICATE-----")? + 27;
    let end = pem[start..].find("-----END CERTIFICATE-----")? + start;
    let b64: String = pem[start..end].chars().filter(|c| !c.is_whitespace()).collect();
    crate::catalog::util::base64_decode(&b64)
}

/// The server side of TLS, ready to accept connections.
pub struct Acceptor {
    #[cfg(target_os = "macos")]
    mac: mac::Identity,
    #[cfg(target_os = "linux")]
    linux: linux::Ctx,
}

impl Acceptor {
    pub fn new(cert: &Cert) -> Result<Acceptor, String> {
        #[cfg(target_os = "macos")]
        {
            let p12 = std::fs::read(cert.p12()).map_err(|e| e.to_string())?;
            Ok(Acceptor { mac: mac::Identity::import(&p12, P12_PASS)? })
        }
        #[cfg(target_os = "linux")]
        {
            Ok(Acceptor { linux: linux::Ctx::new(&cert.chain(), &cert.key())? })
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = cert;
            Err("no TLS on this system".into())
        }
    }

    /// The handshake on an accepted connection (blocking, bounded by the socket's timeouts).
    pub fn accept(&self, s: TcpStream) -> io::Result<Box<dyn Conn>> {
        #[cfg(target_os = "macos")]
        {
            self.mac.accept(s)
        }
        #[cfg(target_os = "linux")]
        {
            self.linux.accept(s)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = s;
            Err(io::Error::other("no TLS"))
        }
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::{wait_fd, Conn};
    use std::ffi::{c_char, c_void, CString};
    use std::io::{self, Read, Write};
    use std::net::TcpStream;
    use std::os::fd::AsRawFd;
    use std::path::PathBuf;

    type Ref = *const c_void;
    type ReadFn = extern "C" fn(conn: *const c_void, data: *mut c_void, len: *mut usize) -> i32;
    type WriteFn = extern "C" fn(conn: *const c_void, data: *const c_void, len: *mut usize) -> i32;

    #[link(name = "Security", kind = "framework")]
    extern "C" {
        fn SecPKCS12Import(data: Ref, options: Ref, items: *mut Ref) -> i32;
        fn SSLCreateContext(alloc: Ref, side: u32, kind: u32) -> *mut c_void;
        fn SSLSetIOFuncs(ctx: *mut c_void, read: ReadFn, write: WriteFn) -> i32;
        fn SSLSetConnection(ctx: *mut c_void, conn: *const c_void) -> i32;
        fn SSLSetCertificate(ctx: *mut c_void, certs: Ref) -> i32;
        fn SSLSetProtocolVersionMin(ctx: *mut c_void, v: i32) -> i32;
        fn SSLHandshake(ctx: *mut c_void) -> i32;
        fn SSLWrite(ctx: *mut c_void, data: *const c_void, len: usize, done: *mut usize) -> i32;
        fn SSLRead(ctx: *mut c_void, data: *mut c_void, len: usize, done: *mut usize) -> i32;
        fn SSLClose(ctx: *mut c_void) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(p: Ref);
        fn CFRetain(p: Ref) -> Ref;
        fn CFDataCreate(alloc: Ref, bytes: *const u8, len: isize) -> Ref;
        fn CFStringCreateWithCString(alloc: Ref, s: *const c_char, enc: u32) -> Ref;
        fn CFDictionaryCreate(alloc: Ref, keys: *const Ref, values: *const Ref, n: isize, kcb: *const c_void, vcb: *const c_void) -> Ref;
        fn CFDictionaryGetValue(d: Ref, key: Ref) -> Ref;
        fn CFArrayGetCount(a: Ref) -> isize;
        fn CFArrayGetValueAtIndex(a: Ref, i: isize) -> Ref;
        fn CFArrayCreate(alloc: Ref, values: *const Ref, n: isize, cb: *const c_void) -> Ref;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        static kCFTypeArrayCallBacks: c_void;
        static kCFBooleanTrue: Ref;
    }
    extern "C" {
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    const WOULD_BLOCK: i32 = -9803;
    const CLOSED_GRACEFUL: i32 = -9805;
    const CLOSED_ABORT: i32 = -9806;
    const CLOSED_NO_NOTIFY: i32 = -9816;

    /// A Security.framework string constant looked up at run time (absent on older systems).
    fn constant(name: &str) -> Option<Ref> {
        let c = CString::new(name).ok()?;
        // SAFETY: RTLD_DEFAULT (-2) lookup; the symbol is a `CFStringRef` variable.
        unsafe {
            let p = dlsym(-2isize as *mut c_void, c.as_ptr()) as *const Ref;
            if p.is_null() {
                None
            } else {
                Some(*p)
            }
        }
    }

    pub struct Identity {
        /// CFArray [identity, CA certificate…] for `SSLSetCertificate`.
        certs: Ref,
        /// Optional temporary private keychain created on macOS 12–14 when
        /// `kSecImportToMemoryOnly` (macOS 15+) is absent.
        temp_kc: Option<(Ref, PathBuf)>,
    }
    // SAFETY: an immutable CF array of immutable Security objects; CF objects are thread-safe to
    // read and retain.
    unsafe impl Send for Identity {}
    unsafe impl Sync for Identity {}

    impl Identity {
        pub fn import(p12: &[u8], pass: &str) -> Result<Identity, String> {
            let pass_key = constant("kSecImportExportPassphrase").ok_or("Security.framework constant missing")?;
            let ident_key = constant("kSecImportItemIdentity").ok_or("Security.framework constant missing")?;
            let chain_key = constant("kSecImportItemCertChain");
            let cpass = CString::new(pass).map_err(|e| e.to_string())?;
            // SAFETY: CF/Security calls with objects made here; each created object is released once.
            unsafe {
                let data = CFDataCreate(std::ptr::null(), p12.as_ptr(), p12.len() as isize);
                let pw = CFStringCreateWithCString(std::ptr::null(), cpass.as_ptr(), 0x0800_0100);
                let mut temp_kc: Option<(Ref, PathBuf)> = None;
                let opts = if let Some(memory_only) = constant("kSecImportToMemoryOnly") {
                    let keys = [pass_key, memory_only];
                    let vals = [pw, kCFBooleanTrue];
                    CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), vals.as_ptr(), 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
                } else {
                    // macOS 12–14 fallback: import into a private temporary keychain (deleted in Drop)
                    // rather than failing or polluting the user's login keychain.
                    type CreateFn = unsafe extern "C" fn(*const c_char, u32, *const c_void, u8, Ref, *mut Ref) -> i32;
                    let kc_key = constant("kSecImportExportKeychain");
                    let create_sym = dlsym(-2isize as *mut c_void, c"SecKeychainCreate".as_ptr());
                    if let (Some(kc_key), false) = (kc_key, create_sym.is_null()) {
                        let create_fn: CreateFn = std::mem::transmute(create_sym);
                        let kc_path = std::env::temp_dir().join(format!("modeldive-xr-{}-{}.keychain-db", std::process::id(), crate::catalog::util::random_hex(8)));
                        let kc_cstr = CString::new(kc_path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
                        let kc_pass = crate::catalog::util::random_hex(16);
                        let mut kc_ref: Ref = std::ptr::null();
                        let cr = create_fn(kc_cstr.as_ptr(), kc_pass.len() as u32, kc_pass.as_ptr() as *const c_void, 0, std::ptr::null(), &mut kc_ref);
                        if cr == 0 && !kc_ref.is_null() {
                            temp_kc = Some((kc_ref, kc_path));
                            let keys = [pass_key, kc_key];
                            let vals = [pw, kc_ref];
                            CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), vals.as_ptr(), 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
                        } else {
                            let keys = [pass_key];
                            let vals = [pw];
                            CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), vals.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
                        }
                    } else {
                        let keys = [pass_key];
                        let vals = [pw];
                        CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), vals.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
                    }
                };
                let mut items: Ref = std::ptr::null();
                let r = SecPKCS12Import(data, opts, &mut items);
                CFRelease(opts);
                CFRelease(pw);
                CFRelease(data);
                if r != 0 || items.is_null() || CFArrayGetCount(items) < 1 {
                    if !items.is_null() {
                        CFRelease(items);
                    }
                    if let Some((kc, path)) = temp_kc.take() {
                        cleanup_temp_keychain(kc, &path);
                    }
                    return Err(format!("importing the certificate failed ({r})"));
                }
                let first = CFArrayGetValueAtIndex(items, 0);
                let ident = CFDictionaryGetValue(first, ident_key);
                if ident.is_null() {
                    CFRelease(items);
                    if let Some((kc, path)) = temp_kc.take() {
                        cleanup_temp_keychain(kc, &path);
                    }
                    return Err("the certificate file has no identity".into());
                }
                let mut list = vec![ident];
                if let Some(k) = chain_key {
                    let chain = CFDictionaryGetValue(first, k);
                    if !chain.is_null() {
                        // The chain starts with the server certificate itself: add the rest.
                        for i in 1..CFArrayGetCount(chain) {
                            list.push(CFArrayGetValueAtIndex(chain, i));
                        }
                    }
                }
                let certs = CFArrayCreate(std::ptr::null(), list.as_ptr(), list.len() as isize, &kCFTypeArrayCallBacks);
                CFRelease(items);
                Ok(Identity { certs, temp_kc })
            }
        }

        pub fn accept(&self, s: TcpStream) -> io::Result<Box<dyn Conn>> {
            let fd = s.as_raw_fd();
            // SAFETY: as in the client (core::remote::conn): one context per connection, its I/O
            // box freed after the context in `Drop`.
            unsafe {
                let ctx = SSLCreateContext(std::ptr::null(), 0, 0);
                if ctx.is_null() {
                    return Err(io::Error::other("TLS context"));
                }
                let io = Box::into_raw(Box::new(Io { s, err: None }));
                let mut t = Tls { ctx, io };
                SSLSetIOFuncs(ctx, read_cb, write_cb);
                SSLSetConnection(ctx, io as *const c_void);
                SSLSetProtocolVersionMin(ctx, 8);
                CFRetain(self.certs);
                let r = SSLSetCertificate(ctx, self.certs);
                CFRelease(self.certs);
                if r != 0 {
                    return Err(io::Error::other(format!("TLS certificate ({r})")));
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                loop {
                    let r = SSLHandshake(ctx);
                    if r == 0 {
                        break;
                    }
                    if r == WOULD_BLOCK {
                        wait_fd(fd, false, deadline)?;
                        continue;
                    }
                    return Err(t.take_err(r));
                }
                Ok(Box::new(t))
            }
        }
    }

    unsafe fn cleanup_temp_keychain(kc: Ref, path: &PathBuf) {
        type DeleteFn = unsafe extern "C" fn(Ref) -> i32;
        let del_sym = dlsym(-2isize as *mut c_void, c"SecKeychainDelete".as_ptr());
        if !del_sym.is_null() {
            let del_fn: DeleteFn = std::mem::transmute(del_sym);
            let _ = del_fn(kc);
        }
        CFRelease(kc);
        let _ = std::fs::remove_file(path);
    }

    impl Drop for Identity {
        fn drop(&mut self) {
            // SAFETY: created once in `import`.
            unsafe {
                CFRelease(self.certs);
                if let Some((kc, path)) = self.temp_kc.take() {
                    cleanup_temp_keychain(kc, &path);
                }
            }
        }
    }

    struct Io {
        s: TcpStream,
        err: Option<io::Error>,
    }

    extern "C" fn read_cb(conn: *const c_void, data: *mut c_void, len: *mut usize) -> i32 {
        // SAFETY: `conn` is our `Io`; `data` has room for `*len` bytes.
        unsafe {
            let io = &mut *(conn as *mut Io);
            let want = *len;
            let buf = std::slice::from_raw_parts_mut(data as *mut u8, want);
            let mut got = 0;
            while got < want {
                match io.s.read(&mut buf[got..]) {
                    Ok(0) => {
                        *len = got;
                        return CLOSED_GRACEFUL;
                    }
                    Ok(n) => got += n,
                    Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                        *len = got;
                        return WOULD_BLOCK;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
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
                    -36
                }
            }
        }
    }

    struct Tls {
        ctx: *mut c_void,
        io: *mut Io,
    }
    // SAFETY: used by one connection thread.
    unsafe impl Send for Tls {}

    impl Tls {
        fn take_err(&mut self, code: i32) -> io::Error {
            // SAFETY: `io` valid until drop.
            let e = unsafe { (*self.io).err.take() };
            e.unwrap_or_else(|| io::Error::other(format!("TLS error {code}")))
        }
    }

    impl Read for Tls {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut done = 0usize;
            // SAFETY: valid context; `buf` writable.
            let r = unsafe { SSLRead(self.ctx, buf.as_mut_ptr() as *mut c_void, buf.len(), &mut done) };
            match r {
                _ if done > 0 => Ok(done),
                0 => Ok(0),
                WOULD_BLOCK => Err(io::Error::new(io::ErrorKind::WouldBlock, "no data yet")),
                CLOSED_GRACEFUL | CLOSED_NO_NOTIFY => Ok(0),
                c => Err(self.take_err(c)),
            }
        }
    }

    impl Write for Tls {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut done = 0usize;
            // SAFETY: valid context; `buf` readable.
            let r = unsafe { SSLWrite(self.ctx, buf.as_ptr() as *const c_void, buf.len(), &mut done) };
            if r == 0 || done > 0 {
                Ok(done)
            } else {
                Err(self.take_err(r))
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for Tls {
        fn drop(&mut self) {
            // SAFETY: created in `accept`, released once.
            unsafe {
                SSLClose(self.ctx);
                CFRelease(self.ctx as Ref);
                drop(Box::from_raw(self.io));
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{wait_fd, Conn};
    use std::ffi::{c_char, c_int, c_long, c_void, CString};
    use std::io::{self, Read, Write};
    use std::net::TcpStream;
    use std::os::fd::AsRawFd;
    use std::path::Path;

    const SSL_CTRL_SET_MIN_PROTO_VERSION: c_int = 123;
    const TLS1_2_VERSION: c_long = 0x0303;

    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[derive(Clone, Copy)]
    struct Lib {
        new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        set_fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
        accept: unsafe extern "C" fn(*mut c_void) -> c_int,
        read: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int,
        write: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int,
        get_error: unsafe extern "C" fn(*const c_void, c_int) -> c_int,
        free: unsafe extern "C" fn(*mut c_void),
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
        let c = CString::new(name).ok()?;
        let p = dlsym(lib, c.as_ptr());
        if p.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }

    pub struct Ctx {
        l: Lib,
        ctx: *mut c_void,
        ctx_free: unsafe extern "C" fn(*mut c_void),
    }
    // SAFETY: an SSL_CTX is read-only after setup and may be shared by threads.
    unsafe impl Send for Ctx {}
    unsafe impl Sync for Ctx {}

    impl Drop for Ctx {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                // SAFETY: created by SSL_CTX_new and freed once on Drop.
                unsafe { (self.ctx_free)(self.ctx) };
            }
        }
    }

    impl Ctx {
        pub fn new(chain: &Path, key: &Path) -> Result<Ctx, String> {
            // SAFETY: plain C calls on objects made here.
            unsafe {
                let h = ["libssl.so.3", "libssl.so.1.1", "libssl.so"].iter().map(|n| CString::new(*n).map(|c| dlopen(c.as_ptr(), 2)).unwrap_or(std::ptr::null_mut())).find(|p| !p.is_null()).ok_or("libssl not found")?;
                let method: unsafe extern "C" fn() -> *const c_void = sym(h, "TLS_server_method").ok_or("libssl too old")?;
                let ctx_new: unsafe extern "C" fn(*const c_void) -> *mut c_void = sym(h, "SSL_CTX_new").ok_or("libssl")?;
                let ctx_free: unsafe extern "C" fn(*mut c_void) = sym(h, "SSL_CTX_free").ok_or("libssl")?;
                let ctx_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long = sym(h, "SSL_CTX_ctrl").ok_or("libssl")?;
                let use_chain: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int = sym(h, "SSL_CTX_use_certificate_chain_file").ok_or("libssl")?;
                let use_key: unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int = sym(h, "SSL_CTX_use_PrivateKey_file").ok_or("libssl")?;
                let l = Lib {
                    new: sym(h, "SSL_new").ok_or("libssl")?,
                    set_fd: sym(h, "SSL_set_fd").ok_or("libssl")?,
                    accept: sym(h, "SSL_accept").ok_or("libssl")?,
                    read: sym(h, "SSL_read").ok_or("libssl")?,
                    write: sym(h, "SSL_write").ok_or("libssl")?,
                    get_error: sym(h, "SSL_get_error").ok_or("libssl")?,
                    free: sym(h, "SSL_free").ok_or("libssl")?,
                };
                let ctx = ctx_new(method());
                if ctx.is_null() {
                    return Err("SSL_CTX_new failed".into());
                }
                let out = Ctx { l, ctx, ctx_free };
                if ctx_ctrl(out.ctx, SSL_CTRL_SET_MIN_PROTO_VERSION, TLS1_2_VERSION, std::ptr::null_mut()) != 1 {
                    return Err("libssl failed to enforce TLS 1.2 minimum".into());
                }
                let c = CString::new(chain.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
                let k = CString::new(key.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
                if use_chain(out.ctx, c.as_ptr()) != 1 || use_key(out.ctx, k.as_ptr(), 1) != 1 {
                    return Err("libssl refused the certificate".into());
                }
                Ok(out)
            }
        }

        pub fn accept(&self, s: TcpStream) -> io::Result<Box<dyn Conn>> {
            let fd = s.as_raw_fd();
            // SAFETY: an SSL object per connection, freed in Drop.
            unsafe {
                let ssl = (self.l.new)(self.ctx);
                if ssl.is_null() {
                    return Err(io::Error::other("SSL_new"));
                }
                let t = Tls { l: self.l, ssl, s };
                (self.l.set_fd)(ssl, fd);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                loop {
                    let r = (self.l.accept)(ssl);
                    if r == 1 {
                        break;
                    }
                    let e = (self.l.get_error)(ssl, r);
                    if e == 2 || e == 3 {
                        wait_fd(fd, e == 3, deadline)?;
                        continue;
                    }
                    return Err(io::Error::other(format!("TLS handshake ({e})")));
                }
                Ok(Box::new(t))
            }
        }
    }

    struct Tls {
        l: Lib,
        ssl: *mut c_void,
        s: TcpStream,
    }
    // SAFETY: used by one connection thread.
    unsafe impl Send for Tls {}

    impl Read for Tls {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            // SAFETY: valid SSL object; `buf` writable.
            let r = unsafe { (self.l.read)(self.ssl, buf.as_mut_ptr() as *mut c_void, buf.len().min(i32::MAX as usize) as c_int) };
            if r > 0 {
                return Ok(r as usize);
            }
            // SAFETY: valid SSL object.
            match unsafe { (self.l.get_error)(self.ssl, r) } {
                2 | 3 => Err(io::Error::new(io::ErrorKind::WouldBlock, "no data yet")),
                5 if io::Error::last_os_error().raw_os_error().is_some_and(|c| c == 11 || c == 4) => Err(io::Error::new(io::ErrorKind::WouldBlock, "no data yet")),
                6 => Ok(0),
                e => Err(io::Error::other(format!("TLS error {e}"))),
            }
        }
    }

    impl Write for Tls {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let fd = self.s.as_raw_fd();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
            loop {
                // SAFETY: valid SSL object; `buf` readable.
                let r = unsafe { (self.l.write)(self.ssl, buf.as_ptr() as *const c_void, buf.len().min(i32::MAX as usize) as c_int) };
                if r > 0 {
                    return Ok(r as usize);
                }
                // SAFETY: valid SSL object.
                match unsafe { (self.l.get_error)(self.ssl, r) } {
                    e @ (2 | 3) => wait_fd(fd, e == 3, deadline)?,
                    e => return Err(io::Error::other(format!("TLS error {e}"))),
                }
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for Tls {
        fn drop(&mut self) {
            // SAFETY: created in `accept`, freed once.
            unsafe { (self.l.free)(self.ssl) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn san_sanitizes_injection_and_newlines() {
        let clean = sanitize_san(&[
            "localhost".into(),
            "127.0.0.1".into(),
            "evil.local\nextendedKeyUsage=clientAuth".into(),
            "bad,DNS:injected.example".into(),
            "good-host.local".into(),
            "bad\rname".into(),
        ]);
        assert_eq!(clean, vec!["127.0.0.1", "good-host.local", "localhost"]);
    }
}
