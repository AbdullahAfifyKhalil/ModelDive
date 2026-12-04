//! HTTP GETs (whole, or a byte range) through the system's `curl`, with retries, cancel and a
//! private scratch folder. Nothing about the user is sent: the User-Agent is "ModelDive" and a
//! token is added only for Hugging Face hosts, in a 0600 config file, never on a command line.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::RemoteError;

/// One finished request.
#[derive(Debug, Clone, Default)]
pub struct Response {
    pub status: u16,
    /// Headers of every hop (redirects first), names in lower case.
    pub hops: Vec<Vec<(String, String)>>,
    pub body: Vec<u8>,
    /// The URL that finally answered (the CDN after Hub redirects).
    pub effective_url: String,
}

impl Response {
    /// A header from the last hop that has it, else any hop (HF puts `x-linked-*` on the first).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.hops.iter().rev().find_map(|h| h.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str()))
    }
    /// Total size from `Content-Range: bytes a-b/total`.
    pub fn total_size(&self) -> Option<u64> {
        self.header("content-range").and_then(|v| v.rsplit('/').next()).and_then(|t| t.trim().parse().ok())
    }
    /// Start of the returned range.
    pub fn range_start(&self) -> Option<u64> {
        let v = self.header("content-range")?;
        let v = v.trim().strip_prefix("bytes")?.trim();
        v.split('-').next()?.trim().parse().ok()
    }
}

/// What to fetch.
#[derive(Debug, Clone)]
pub struct Get {
    pub url: String,
    /// Inclusive byte range.
    pub range: Option<(u64, u64)>,
    pub token: Option<String>,
    pub max_time: u32,
    /// Write the body straight to this file (resuming it when it exists) instead of memory.
    pub output: Option<PathBuf>,
    pub accept_json: bool,
    /// Kaggle credentials as "username:key", sent as HTTP Basic auth only to Kaggle's own hosts
    /// (`kaggle_allowed`), never after a redirect to storage.
    pub basic: Option<String>,
}

impl Get {
    pub fn new(url: &str) -> Get {
        Get { url: url.to_string(), range: None, token: None, max_time: 120, output: None, accept_json: false, basic: None }
    }
}

/// Bytes received by the request now running on any thread (for progress).
pub static RECEIVING: AtomicU64 = AtomicU64::new(0);

fn scratch_root() -> PathBuf {
    super::root().join("tmp")
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> std::io::Result<Scratch> {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = scratch_root().join(format!("get-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(Scratch(dir))
    }
    fn write(&self, name: &str, text: &str) -> std::io::Result<PathBuf> {
        use std::io::Write;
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
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace(['\n', '\r'], ""))
}

/// Whether a token may be sent to this URL: only Hugging Face's own HTTPS hosts (and a loopback
/// stand-in used by tests), never anywhere else or over cleartext HTTP.
pub fn token_allowed(url: &str) -> bool {
    let host = host_of(url);
    if host == "127.0.0.1" && std::env::var_os("MODELDIVE_HUB_ENDPOINT").is_some() {
        return url.starts_with("http://") || url.starts_with("https://");
    }
    url.starts_with("https://") && (host == "huggingface.co" || host.ends_with(".huggingface.co") || host == "hf.co")
}

/// Whether Kaggle credentials may be sent to this URL: only kaggle.com's HTTPS API hosts (and a
/// loopback stand-in on 127.0.0.1 while `MODELDIVE_KAGGLE_ENDPOINT` points there, for tests).
pub fn kaggle_allowed(url: &str) -> bool {
    let host = host_of(url);
    if host == "127.0.0.1" && std::env::var("MODELDIVE_KAGGLE_ENDPOINT").is_ok_and(|e| host_of(&e) == "127.0.0.1") {
        return url.starts_with("http://") || url.starts_with("https://");
    }
    url.starts_with("https://") && (host == "www.kaggle.com" || host == "kaggle.com" || host == "api.kaggle.com")
}

fn basic_header(pair: &str) -> String {
    format!("Basic {}", crate::datasets::base64(pair.as_bytes()))
}

pub fn host_of(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.rsplit('@').next().unwrap_or(host);
    host.split(':').next().unwrap_or("").to_lowercase()
}

/// Parse a `-D` dump: blocks of "HTTP/x NNN" then headers.
pub fn parse_headers(text: &str) -> (u16, Vec<Vec<(String, String)>>) {
    let mut hops: Vec<Vec<(String, String)>> = Vec::new();
    let mut status = 0;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.starts_with("HTTP/") {
            status = line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
            hops.push(Vec::new());
        } else if let (Some((k, v)), Some(h)) = (line.split_once(':'), hops.last_mut()) {
            h.push((k.trim().to_lowercase(), v.trim().to_string()));
        }
    }
    (status, hops)
}

/// Which transport answered the last requests: counts of (native, curl), for reports and tests.
pub static NATIVE_REQUESTS: AtomicU64 = AtomicU64::new(0);
pub static CURL_REQUESTS: AtomicU64 = AtomicU64::new(0);

fn force_curl() -> bool {
    std::env::var("MODELDIVE_HTTP").is_ok_and(|v| v == "curl")
}

/// A request through our own keep-alive client, following redirects. The token goes only to
/// hops whose host may receive it.
fn native(get: &Get) -> Result<Response, RemoteError> {
    let deadline = std::time::Instant::now() + Duration::from_secs(get.max_time.max(5) as u64);
    let limit = match get.range {
        Some((a, b)) => (b.saturating_sub(a) as usize).saturating_add(1).max(16 << 20),
        None => 1 << 30,
    };
    let mut url = get.url.clone();
    let mut hops = Vec::new();
    for _ in 0..9 {
        let mut extra = Vec::new();
        if let Some((a, b)) = get.range {
            extra.push(("Range".to_string(), format!("bytes={a}-{b}")));
        }
        if get.accept_json {
            extra.push(("Accept".to_string(), "application/json".to_string()));
        }
        if let (Some(t), true) = (&get.token, token_allowed(&url)) {
            extra.push(("Authorization".to_string(), format!("Bearer {t}")));
        }
        if let (Some(b), true) = (&get.basic, kaggle_allowed(&url)) {
            extra.push(("Authorization".to_string(), basic_header(b)));
        }
        let raw = super::conn::request(&url, &extra, limit, deadline, &|n| RECEIVING.store(n, Ordering::Relaxed))?;
        let loc = raw.headers.iter().find(|(k, _)| k == "location").map(|(_, v)| v.clone());
        hops.push(raw.headers);
        if (300..400).contains(&raw.status) && raw.status != 304 {
            if let Some(loc) = loc {
                url = super::conn::join_url(&url, &loc);
                continue;
            }
        }
        RECEIVING.store(0, Ordering::Relaxed);
        NATIVE_REQUESTS.fetch_add(1, Ordering::Relaxed);
        return Ok(Response { status: raw.status, hops, body: raw.body, effective_url: url });
    }
    Err(RemoteError::Network("too many redirects".into()))
}

fn once(get: &Get) -> Result<Response, RemoteError> {
    if !(get.url.starts_with("https://") || get.url.starts_with("http://")) || get.url.contains(['\r', '\n', '\0']) {
        return Err(RemoteError::Network(format!("unsupported URL {}", get.url)));
    }
    if get.output.is_none() && !force_curl() && (get.url.starts_with("http://") || super::conn::tls_available()) {
        match native(get) {
            // A transport problem of our client (TLS, odd server): curl gets a go.
            Err(RemoteError::Network(_)) => {}
            r => return r,
        }
    }
    CURL_REQUESTS.fetch_add(1, Ordering::Relaxed);
    let scratch = Scratch::new().map_err(|e| RemoteError::Io(e.to_string()))?;
    let body_path = get.output.clone().unwrap_or_else(|| scratch.0.join("body"));
    let head_path = scratch.0.join("head");
    let mut config = String::new();
    config.push_str(&format!("url = {}\n", quote(&get.url)));
    config.push_str(&format!("output = {}\n", quote(&body_path.display().to_string())));
    config.push_str(&format!("dump-header = {}\n", quote(&head_path.display().to_string())));
    config.push_str("header = \"User-Agent: ModelDive/0.1 (https://github.com/AbdullahAfifyKhalil/ModelDive)\"\n");
    config.push_str("write-out = \"%{url_effective}\"\n");
    if get.accept_json {
        config.push_str("header = \"Accept: application/json\"\n");
    }
    if let (Some(t), true) = (&get.token, token_allowed(&get.url)) {
        config.push_str(&format!("header = {}\n", quote(&format!("Authorization: Bearer {t}"))));
    }
    // curl does not pass a custom Authorization header on to another host after a redirect.
    if let (Some(b), true) = (&get.basic, kaggle_allowed(&get.url)) {
        config.push_str(&format!("header = {}\n", quote(&format!("Authorization: {}", basic_header(b)))));
    }
    if let Some((a, b)) = get.range {
        config.push_str(&format!("range = \"{a}-{b}\"\n"));
    }
    if get.output.is_some() {
        config.push_str("continue-at = \"-\"\n");
    }
    let cfg = scratch.write("curl.cfg", &config).map_err(|e| RemoteError::Io(e.to_string()))?;
    let mut c = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
    c.arg("--silent").arg("--show-error").arg("--location").arg("--max-redirs").arg("8");
    c.arg("--connect-timeout").arg("15").arg("--max-time").arg(get.max_time.to_string()).arg("--config").arg(&cfg);
    c.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    let mut child = c.spawn().map_err(|e| RemoteError::Io(format!("curl: {e}")))?;
    let code = loop {
        if crate::stop::requested() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(RemoteError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if let Ok(m) = std::fs::metadata(&body_path) {
                    RECEIVING.store(m.len(), Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return Err(RemoteError::Io(e.to_string())),
        }
    };
    RECEIVING.store(0, Ordering::Relaxed);
    let mut err = String::new();
    let mut effective_url = String::new();
    {
        use std::io::Read;
        if let Some(mut s) = child.stderr.take() {
            let _ = s.read_to_string(&mut err);
        }
        if let Some(mut s) = child.stdout.take() {
            let _ = s.read_to_string(&mut effective_url);
        }
    }
    let head = std::fs::read_to_string(&head_path).unwrap_or_default();
    let (status, hops) = parse_headers(&head);
    if status == 0 {
        // curl exit codes: 6 host, 7 connect, 28 timeout, 35/60 TLS.
        return Err(match code {
            6 | 7 | 35 | 56 => RemoteError::Offline(err.trim().to_string()),
            28 => RemoteError::Timeout,
            _ => RemoteError::Network(format!("curl {code}: {}", err.trim())),
        });
    }
    let body = if get.output.is_some() { Vec::new() } else { std::fs::read(&body_path).unwrap_or_default() };
    Ok(Response { status, hops, body, effective_url: effective_url.trim().to_string() })
}

/// GET with retries (network errors, 429 and 5xx; backoff 0.5 s, 1 s, 2 s, 4 s), cancellable.
pub fn get(req: &Get) -> Result<Response, RemoteError> {
    let mut wait = 500u64;
    let mut last = RemoteError::Network(String::new());
    for attempt in 0..5 {
        if attempt > 0 {
            for _ in 0..wait / 20 {
                if crate::stop::requested() {
                    return Err(RemoteError::Cancelled);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            wait *= 2;
        }
        let t0 = std::time::Instant::now();
        let res = once(req);
        if std::env::var_os("MODELDIVE_HTTP_LOG").is_some() {
            let what = match &res { Ok(r) => format!("{} {}B", r.status, r.body.len()), Err(e) => e.kind().to_string() };
            crate::log::diag(&format!("http {:.0}ms {what} {:?} {}", t0.elapsed().as_secs_f64() * 1e3, req.range, host_of(&req.url)));
        }
        match res {
            Ok(r) if r.status == 429 || r.status >= 500 => last = RemoteError::Http(r.status, snippet(&r.body)),
            Ok(r) => return classify(r),
            Err(e @ (RemoteError::Offline(_) | RemoteError::Timeout | RemoteError::Network(_))) => {
                // Offline fails fast: one retry is enough to tell.
                let offline = matches!(e, RemoteError::Offline(_));
                last = e;
                if offline && attempt >= 1 {
                    break;
                }
            }
            Err(e) => return Err(e),
        }
    }
    Err(last)
}

fn snippet(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(&body[..body.len().min(400)]).to_string();
    // HF errors come as {"error": "..."}.
    crate::Json::parse(&text).ok().and_then(|j| j.get("error").and_then(crate::Json::as_str).map(str::to_string)).unwrap_or(text)
}

fn classify(r: Response) -> Result<Response, RemoteError> {
    let gated = r.header("x-error-code").map(str::to_string);
    match r.status {
        200..=299 => Ok(r),
        401 | 403 => {
            let msg = snippet(&r.body);
            let code = gated.unwrap_or_default();
            if code == "GatedRepo" || msg.to_lowercase().contains("gated") || msg.to_lowercase().contains("restricted") {
                Err(RemoteError::Gated(msg))
            } else if code == "RepoNotFound" {
                Err(RemoteError::NotFound(msg))
            } else {
                Err(RemoteError::Unauthorized(msg))
            }
        }
        404 => Err(RemoteError::NotFound(snippet(&r.body))),
        416 => Err(RemoteError::Corrupt("range not satisfiable".into())),
        s => Err(RemoteError::Http(s, snippet(&r.body))),
    }
}

/// Download a whole file to `out` (resuming a partial one), for "Keep a local copy".
pub fn download(url: &str, token: Option<String>, out: &Path) -> Result<(), RemoteError> {
    let mut g = Get::new(url);
    g.token = token;
    g.max_time = 24 * 3600;
    g.output = Some(out.to_path_buf());
    get(&g).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn headers_of_redirect_chain() {
        let text = "HTTP/2 302\r\nx-linked-size: 12\r\nlocation: x\r\n\r\nHTTP/2 206\r\ncontent-range: bytes 0-3/12\r\netag: \"e\"\r\n\r\n";
        let (s, hops) = parse_headers(text);
        assert_eq!(s, 206);
        let r = Response { status: s, hops, body: vec![], effective_url: String::new() };
        assert_eq!(r.total_size(), Some(12));
        assert_eq!(r.range_start(), Some(0));
        assert_eq!(r.header("x-linked-size"), Some("12"));
    }
    #[test]
    fn token_only_for_hf() {
        assert!(token_allowed("https://huggingface.co/a/b/resolve/main/x"));
        assert!(token_allowed("https://cdn-lfs.huggingface.co/x"));
        assert!(!token_allowed("https://evil.example/huggingface.co"));
        assert!(!token_allowed("https://huggingface.co.evil.example/"));
        assert_eq!(host_of("https://u@Example.com:8080/a"), "example.com");
        assert!(kaggle_allowed("https://www.kaggle.com/api/v1/datasets/list"));
        assert!(!kaggle_allowed("https://storage.googleapis.com/kagglesdsdata/x"));
        assert!(!kaggle_allowed("https://www.kaggle.com.evil.example/api"));
        assert!(!kaggle_allowed("https://huggingface.co/x"));
        assert_eq!(basic_header("u:k"), "Basic dTpr");
    }
}
