//! HTTP for the assistant and for fetching benchmark data.
//!
//! Requests go through the system's `curl` (part of macOS, Windows 10+ and every Linux), which
//! brings HTTPS, proxies and certificates without a TLS stack of our own. Keys never appear on
//! a command line: headers and the body are handed to curl in files only this user can read,
//! deleted as soon as the request ends.

use crate::lang::trf;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn status_sentinel() -> String {
    format!("__MODELDIVE_STATUS_{}__", crate::catalog::util::random_hex(12))
}

fn has_auth_header(headers: &[(String, String)]) -> bool {
    headers.iter().any(|(k, _)| {
        k.eq_ignore_ascii_case("authorization")
            || k.eq_ignore_ascii_case("x-api-key")
            || k.eq_ignore_ascii_case("xi-api-key")
    })
}

pub struct Request {
    pub url: String,
    pub method: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Option<String>,
    /// The longest the whole request may take, in seconds.
    pub max_time: u32,
}

impl Request {
    pub fn get(url: &str) -> Request {
        Request { url: url.into(), method: "GET", headers: Vec::new(), body: None, max_time: 600 }
    }
    pub fn post(url: &str, body: String) -> Request {
        Request { url: url.into(), method: "POST", headers: vec![("Content-Type".into(), "application/json".into())], body: Some(body), max_time: 600 }
    }
    pub fn timeout(mut self, secs: u32) -> Request {
        self.max_time = secs;
        self
    }
    pub fn header(mut self, k: &str, v: &str) -> Request {
        self.headers.push((k.into(), v.into()));
        self
    }
}

/// A private scratch folder for one request, removed when dropped.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new() -> std::io::Result<Scratch> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = crate::settings::dir().join("tmp").join(format!("req-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(Scratch(dir))
    }
    fn write(&self, name: &str, text: &str) -> std::io::Result<std::path::PathBuf> {
        let p = self.0.join(name);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&p)?.write_all(text.as_bytes())?;
        Ok(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn command(req: &Request, scratch: &Scratch, stream: bool, sentinel: &str) -> Result<Command, String> {
    command_to(req, scratch, stream, None, sentinel)
}

fn check_clean(s: &str, what: &str) -> Result<(), String> {
    if s.contains(['\r', '\n', '\0']) {
        return Err(format!("invalid {what}: contains control characters"));
    }
    Ok(())
}

fn command_to(req: &Request, scratch: &Scratch, stream: bool, output: Option<&std::path::Path>, sentinel: &str) -> Result<Command, String> {
    check_clean(&req.url, "URL")?;
    if !(req.url.starts_with("https://") || req.url.starts_with("http://")) {
        return Err(format!("unsupported URL scheme: {}", req.url));
    }
    let mut config = String::new();
    if let Some(out) = output {
        let s = out.display().to_string();
        check_clean(&s, "output path")?;
        config.push_str(&format!("output = {}\n", quote(&s)));
    }
    config.push_str(&format!("url = {}\n", quote(&req.url)));
    config.push_str(&format!("request = {}\n", quote(req.method)));
    for (k, v) in &req.headers {
        check_clean(k, "header name")?;
        check_clean(v, "header value")?;
        config.push_str(&format!("header = {}\n", quote(&format!("{k}: {v}"))));
    }
    // A generic User-Agent, never curl's own (which names its version).
    if !req.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("user-agent")) {
        config.push_str("header = \"User-Agent: ModelDive\"\n");
    }
    if let Some(body) = &req.body {
        let p = scratch.write("body.json", body).map_err(|e| e.to_string())?;
        config.push_str(&format!("data-binary = {}\n", quote(&format!("@{}", p.display()))));
    }
    config.push_str(&format!("write-out = {}\n", quote(&format!("\\n{sentinel}%{{http_code}}\\n"))));
    let cfg = scratch.write("curl.cfg", &config).map_err(|e| e.to_string())?;
    let mut c = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
    c.arg("--silent").arg("--show-error").arg("--proto").arg("=http,https");
    // Never follow redirects when authentication/API-key headers are present (curl forwards
    // custom headers like x-api-key / xi-api-key across hosts on redirects).
    if !has_auth_header(&req.headers) {
        c.arg("--location").arg("--proto-redir").arg("=http,https").arg("--max-redirs").arg("5");
    }
    c.arg("--connect-timeout").arg("15").arg("--max-time").arg(req.max_time.to_string()).arg("--config").arg(cfg);
    if stream {
        c.arg("--no-buffer").arg("--speed-limit").arg("1").arg("--speed-time").arg("60");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: prevent console window flash on Windows GUI builds.
        c.creation_flags(0x0800_0000);
    }
    c.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    Ok(c)
}

/// Send a request and wait for the whole answer: (HTTP status, body).
pub fn send(req: &Request) -> Result<(u16, String), String> {
    let scratch = Scratch::new().map_err(|e| e.to_string())?;
    let sentinel = status_sentinel();
    let out = command(req, &scratch, false, &sentinel)?.output().map_err(|e| trf("could not run curl: {}", &[&e]))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    match text.rfind(&sentinel) {
        Some(i) => {
            let code = text[i + sentinel.len()..].trim().parse().unwrap_or(0);
            if code == 0 {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                return Err(if err.is_empty() { "connection failed".into() } else { err });
            }
            Ok((code, text[..i].trim_end_matches('\n').to_string()))
        }
        None => Err(String::from_utf8_lossy(&out.stderr).trim().to_string()),
    }
}

/// Send a request and write the answer's body to `out` (binary-safe, for audio and files).
/// Gives the HTTP status; the file holds the error body when the status is not 2xx.
pub fn download(req: &Request, out: &std::path::Path) -> Result<u16, String> {
    let scratch = Scratch::new().map_err(|e| e.to_string())?;
    let sentinel = status_sentinel();
    let o = command_to(req, &scratch, false, Some(out), &sentinel)?.output().map_err(|e| trf("could not run curl: {}", &[&e]))?;
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    match text.rfind(&sentinel) {
        Some(i) => {
            let code = text[i + sentinel.len()..].trim().parse().unwrap_or(0);
            if code == 0 {
                let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
                return Err(if err.is_empty() { "connection failed".into() } else { err });
            }
            Ok(code)
        }
        None => Err(String::from_utf8_lossy(&o.stderr).trim().to_string()),
    }
}

/// Send a request and hand each line of the answer to `line` as it arrives (server-sent events).
/// Return false from `line` to stop early. Gives the HTTP status and, on errors, the body.
pub fn stream(req: &Request, mut line: impl FnMut(&str) -> bool) -> Result<u16, String> {
    let scratch = Scratch::new().map_err(|e| e.to_string())?;
    let sentinel = status_sentinel();
    let mut child = command(req, &scratch, true, &sentinel)?.spawn().map_err(|e| trf("could not run curl: {}", &[&e]))?;
    let stdout = child.stdout.take().ok_or("no output")?;
    let child_pid = child.id();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = modeldive_core::stop::current();
    // Watch the job's cancel flag so clicking Stop interrupts `curl` immediately even while idle before the first SSE chunk.
    let watcher = flag.map(|stop_flag| {
        let done_w = done.clone();
        std::thread::spawn(move || {
            while !done_w.load(std::sync::atomic::Ordering::Acquire) {
                if stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    kill_pid(child_pid);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(60));
            }
        })
    });
    let mut status = 0u16;
    for l in BufReader::new(stdout).lines() {
        let Ok(l) = l else { break };
        if let Some(code) = l.strip_prefix(&sentinel) {
            status = code.trim().parse().unwrap_or(0);
            continue;
        }
        if !line(&l) {
            let _ = child.kill();
            break;
        }
    }
    done.store(true, std::sync::atomic::Ordering::Release);
    if let Some(w) = watcher {
        let _ = w.join();
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if status == 0 {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if !err.is_empty() {
            return Err(err);
        }
    }
    Ok(status)
}

#[cfg(unix)]
fn kill_pid(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    if pid > 0 && pid <= i32::MAX as u32 {
        unsafe {
            kill(pid as i32, 9);
        }
    }
}

#[cfg(windows)]
fn kill_pid(pid: u32) {
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut std::ffi::c_void;
        fn TerminateProcess(handle: *mut std::ffi::c_void, exit_code: u32) -> i32;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    const PROCESS_TERMINATE: u32 = 0x0001;
    if pid > 0 {
        // SAFETY: OpenProcess/TerminateProcess/CloseHandle on the spawned child PID.
        unsafe {
            let h = OpenProcess(PROCESS_TERMINATE, 0, pid);
            if !h.is_null() {
                let _ = TerminateProcess(h, 1);
                let _ = CloseHandle(h);
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn kill_pid(_pid: u32) {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quoting_escapes() {
        assert_eq!(quote(r#"a"b\c"#), r#""a\"b\\c""#);
    }

    #[test]
    fn redirects_disabled_with_auth_headers_and_sentinel_is_random() {
        let scratch = Scratch::new().unwrap();
        let s1 = status_sentinel();
        let s2 = status_sentinel();
        assert_ne!(s1, s2);
        assert!(s1.starts_with("__MODELDIVE_STATUS_"));

        let req_pub = Request::get("https://example.com/file");
        let cmd_pub = command(&req_pub, &scratch, false, &s1).unwrap();
        let args_pub: Vec<String> = cmd_pub.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args_pub.contains(&"--location".to_string()));
        assert!(args_pub.contains(&"--proto".to_string()));
        assert!(args_pub.contains(&"--proto-redir".to_string()));
        assert!(args_pub.contains(&"--max-redirs".to_string()));

        for hdr in ["Authorization", "x-api-key", "XI-API-KEY"] {
            let req_auth = Request::get("https://api.example.com/v1").header(hdr, "secret");
            let cmd_auth = command(&req_auth, &scratch, false, &s1).unwrap();
            let args_auth: Vec<String> = cmd_auth.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
            assert!(!args_auth.contains(&"--location".to_string()), "must not follow redirects when {hdr} is set");
            assert!(args_auth.contains(&"--proto".to_string()));
        }
    }
}
