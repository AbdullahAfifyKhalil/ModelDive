//! HTTP GETs (whole, or a byte range) through the system's `curl`, with retries, cancel,
//! pause/resume, live rolling throughput tracking, and a private scratch folder. Nothing about
//! the user is sent: the User-Agent is "ModelDive/<version>" and a token is added only for
//! Hugging Face hosts, in a 0600 config file, never on a command line.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::RemoteError;

/// User-Agent sent by both the native keep-alive client and `curl`.
pub const USER_AGENT: &str = concat!("ModelDive/", env!("CARGO_PKG_VERSION"), " (https://github.com/AbdullahAfifyKhalil/ModelDive)");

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
    /// Optional `If-None-Match` ETag header for conditional GETs (returns `status == 304` on match).
    pub if_none_match: Option<String>,
}

impl Get {
    pub fn new(url: &str) -> Get {
        Get { url: url.to_string(), range: None, token: None, max_time: 120, output: None, accept_json: false, basic: None, if_none_match: None }
    }
}

/// Bytes received by the request now running on any thread (for progress).
pub static RECEIVING: AtomicU64 = AtomicU64::new(0);

/// Monotonic cumulative bytes received across all transfers (for rolling throughput).
pub static TOTAL_RECEIVED: AtomicU64 = AtomicU64::new(0);

static PAUSED: AtomicBool = AtomicBool::new(false);

const RATE_WINDOW: Duration = Duration::from_secs(2);
const RATE_MIN_GAP: Duration = Duration::from_millis(40);
const RATE_MAX_SAMPLES: usize = 64;

struct RateTracker {
    samples: VecDeque<(Instant, u64)>,
}

impl RateTracker {
    fn new() -> Self {
        Self { samples: VecDeque::with_capacity(RATE_MAX_SAMPLES) }
    }
    fn reset(&mut self, now: Instant, total: u64) {
        self.samples.clear();
        self.samples.push_back((now, total));
    }
    fn record(&mut self, now: Instant, prev_total: u64, new_total: u64) {
        if self.samples.is_empty() {
            self.samples.push_back((now, prev_total));
        }
        let push_new = self.samples.len() < 2 || self.samples.back().is_none_or(|(t, _)| now.saturating_duration_since(*t) >= RATE_MIN_GAP);
        if push_new {
            self.samples.push_back((now, new_total));
        } else if let Some(last) = self.samples.back_mut() {
            last.0 = now;
            last.1 = new_total;
        }
        self.prune(now);
    }
    fn prune(&mut self, now: Instant) {
        while self.samples.len() > 2 && now.saturating_duration_since(self.samples[1].0) > RATE_WINDOW {
            self.samples.pop_front();
        }
        while self.samples.len() > RATE_MAX_SAMPLES {
            self.samples.pop_front();
        }
    }
    fn rate_bps(&mut self, now: Instant, total: u64) -> f64 {
        self.prune(now);
        let Some(&(last_t, last_b)) = self.samples.back() else { return 0.0 };
        if now.saturating_duration_since(last_t) > RATE_WINDOW && last_b == total {
            self.reset(now, total);
            return 0.0;
        }
        let (t0, b0) = self.samples[0];
        let db = total.saturating_sub(b0);
        if db == 0 {
            return 0.0;
        }
        let dt = now.saturating_duration_since(t0).as_secs_f64();
        db as f64 / dt.max(0.05)
    }
}

fn rate_tracker() -> &'static Mutex<RateTracker> {
    static RATE: OnceLock<Mutex<RateTracker>> = OnceLock::new();
    RATE.get_or_init(|| Mutex::new(RateTracker::new()))
}

fn record_received(delta: u64) {
    if delta == 0 {
        return;
    }
    let prev = TOTAL_RECEIVED.fetch_add(delta, Ordering::Relaxed);
    let next = prev.saturating_add(delta);
    let now = Instant::now();
    if let Ok(mut rt) = rate_tracker().try_lock() {
        rt.record(now, prev, next);
    }
}

/// Pause or resume active file downloads (`http::download` / `http::download_with_progress`).
/// Pausing terminates any active `curl` subprocess cleanly without deleting its `.incomplete` file,
/// and resuming restarts `curl` automatically with `continue-at = "-"`.
pub fn set_paused(paused: bool) {
    let was = PAUSED.swap(paused, Ordering::SeqCst);
    if was && !paused {
        if let Ok(mut rt) = rate_tracker().lock() {
            rt.reset(Instant::now(), TOTAL_RECEIVED.load(Ordering::Relaxed));
        }
    }
}

/// Whether remote file downloads are currently paused.
pub fn is_paused() -> bool {
    PAUSED.load(Ordering::Relaxed)
}

/// Rolling download throughput in bytes per second across the last 2 seconds.
/// Returns `0.0` when idle or paused and never blocks on network I/O.
pub fn transfer_rate_bps() -> f64 {
    static LAST_RATE_BITS: AtomicU64 = AtomicU64::new(0);
    if is_paused() {
        LAST_RATE_BITS.store(0, Ordering::Relaxed);
        return 0.0;
    }
    let now = Instant::now();
    let total = TOTAL_RECEIVED.load(Ordering::Relaxed);
    match rate_tracker().try_lock() {
        Ok(mut rt) => {
            let r = rt.rate_bps(now, total);
            LAST_RATE_BITS.store(r.to_bits(), Ordering::Relaxed);
            r
        }
        Err(_) => f64::from_bits(LAST_RATE_BITS.load(Ordering::Relaxed)),
    }
}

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

fn has_userinfo(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let auth = rest.split(['/', '?', '#', '\\']).next().unwrap_or("");
    auth.contains('@')
}

/// Whether a token may be sent to this URL: only Hugging Face's own HTTPS hosts (and a loopback
/// stand-in used by tests), never anywhere else, never with `@` userinfo, and never over cleartext HTTP.
pub fn token_allowed(url: &str) -> bool {
    if has_userinfo(url) {
        return false;
    }
    let host = host_of(url);
    if host == "127.0.0.1" && std::env::var("MODELDIVE_HUB_ENDPOINT").is_ok_and(|e| host_of(&e) == "127.0.0.1") {
        return url.starts_with("http://") || url.starts_with("https://");
    }
    url.starts_with("https://") && (host == "huggingface.co" || host.ends_with(".huggingface.co") || host == "hf.co")
}

/// Whether Kaggle credentials may be sent to this URL: only kaggle.com's HTTPS API hosts (and a
/// loopback stand-in on 127.0.0.1 while `MODELDIVE_KAGGLE_ENDPOINT` points there, for tests).
pub fn kaggle_allowed(url: &str) -> bool {
    if has_userinfo(url) {
        return false;
    }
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
    let auth = rest.split(['/', '?', '#', '\\']).next().unwrap_or("");
    let hostport = auth.rsplit('@').next().unwrap_or(auth);
    if let Some(rest_br) = hostport.strip_prefix('[') {
        return match rest_br.find(']') {
            Some(end) => rest_br[..end].to_lowercase(),
            None => String::new(),
        };
    }
    // Reject unbracketed multi-colon IPv6 literals or stray brackets.
    if hostport.contains(['[', ']']) || hostport.matches(':').count() > 1 {
        return String::new();
    }
    hostport.split(':').next().unwrap_or("").to_lowercase()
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

struct ReceivingGuard;
impl Drop for ReceivingGuard {
    fn drop(&mut self) {
        RECEIVING.store(0, Ordering::Relaxed);
    }
}

fn reject_downgrade(from: &str, to: &str) -> Result<(), RemoteError> {
    if from.starts_with("https://") && to.starts_with("http://") {
        return Err(RemoteError::Corrupt(format!("refused HTTPS-to-HTTP redirect to {to}")));
    }
    if !(to.starts_with("https://") || to.starts_with("http://")) || to.contains(['\r', '\n', '\0']) || has_userinfo(to) {
        return Err(RemoteError::Corrupt(format!("unsupported redirect URL {to}")));
    }
    Ok(())
}

fn truncate_back(path: &Path, len: u64) {
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_len(len);
    }
}

/// A request through our own keep-alive client, following redirects. The token goes only to
/// hops whose host may receive it.
fn native(get: &Get) -> Result<Response, RemoteError> {
    let _guard = ReceivingGuard;
    let deadline = Instant::now() + Duration::from_secs(get.max_time.max(5) as u64);
    let limit = match get.range {
        Some((a, b)) => (b.saturating_sub(a) as usize).saturating_add(1).max(16 << 20),
        None => 1 << 30,
    };
    let initial_host = host_of(&get.url);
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
        if host_of(&url) == initial_host {
            if let Some(etag) = get.if_none_match.as_deref().filter(|e| !e.is_empty() && !e.contains(['\r', '\n', '\0'])) {
                extra.push(("If-None-Match".to_string(), etag.to_string()));
            }
        }
        if let (Some(t), true) = (&get.token, token_allowed(&url)) {
            extra.push(("Authorization".to_string(), format!("Bearer {t}")));
        }
        if let (Some(b), true) = (&get.basic, kaggle_allowed(&url)) {
            extra.push(("Authorization".to_string(), basic_header(b)));
        }
        let hop_prev = std::cell::Cell::new(0u64);
        let raw = super::conn::request(&url, &extra, limit, deadline, &|n| {
            RECEIVING.store(n, Ordering::Relaxed);
            let prev = hop_prev.get();
            if n > prev {
                hop_prev.set(n);
                record_received(n - prev);
            }
        })?;
        let body_len = raw.body.len() as u64;
        if body_len > hop_prev.get() {
            record_received(body_len - hop_prev.get());
        }
        let loc = raw.headers.iter().find(|(k, _)| k == "location").map(|(_, v)| v.clone());
        hops.push(raw.headers);
        if (300..400).contains(&raw.status) && raw.status != 304 {
            if let Some(loc) = loc {
                let next = super::conn::join_url(&url, &loc);
                reject_downgrade(&url, &next)?;
                url = next;
                continue;
            }
        }
        NATIVE_REQUESTS.fetch_add(1, Ordering::Relaxed);
        return Ok(Response { status: raw.status, hops, body: raw.body, effective_url: url });
    }
    Err(RemoteError::Corrupt("too many redirects".into()))
}

fn wait_while_paused(body_path: &Path) -> Result<(), RemoteError> {
    while is_paused() {
        if crate::stop::requested() {
            RECEIVING.store(0, Ordering::Relaxed);
            return Err(RemoteError::Cancelled);
        }
        if let Ok(m) = std::fs::metadata(body_path) {
            RECEIVING.store(m.len(), Ordering::Relaxed);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

fn once_with_progress(get: &Get, on_bytes: Option<&dyn Fn(u64)>) -> Result<Response, RemoteError> {
    if !(get.url.starts_with("https://") || get.url.starts_with("http://")) || get.url.contains(['\r', '\n', '\0']) || has_userinfo(&get.url) {
        return Err(RemoteError::Corrupt(format!("unsupported URL {}", get.url)));
    }
    if get.output.is_none() && !force_curl() && (get.url.starts_with("http://") || super::conn::tls_available()) {
        match native(get) {
            // A transport problem of our client (TLS, odd server): curl gets a go.
            // Policy rejections (Unauthorized/Corrupt) never fall back to curl.
            Err(RemoteError::Network(_)) => {}
            r => return r,
        }
    }

    let _guard = ReceivingGuard;
    let initial_host = host_of(&get.url);
    let mut cur_url = get.url.clone();
    let mut all_hops: Vec<Vec<(String, String)>> = Vec::new();
    let mut redirects_used = 0usize;

    loop {
        let resolved = super::conn::check_url_ssrf_resolved(&cur_url)?;
        if let Some(out_path) = &get.output {
            wait_while_paused(out_path)?;
        }
        CURL_REQUESTS.fetch_add(1, Ordering::Relaxed);
        let scratch = Scratch::new().map_err(|e| RemoteError::Io(e.to_string()))?;
        let body_path = get.output.clone().unwrap_or_else(|| scratch.0.join("body"));
        let head_path = scratch.0.join("head");
        let initial_len = if get.output.is_some() { std::fs::metadata(&body_path).map(|m| m.len()).unwrap_or(0) } else { 0 };
        let mut last_len = initial_len;
        RECEIVING.store(last_len, Ordering::Relaxed);
        if let Some(cb) = on_bytes {
            cb(last_len);
        }
        let mut last_cb = Instant::now();
        let mut last_cb_bytes = last_len;

        let mut config = String::new();
        config.push_str(&format!("url = {}\n", quote(&cur_url)));
        config.push_str(&format!("output = {}\n", quote(&body_path.display().to_string())));
        config.push_str(&format!("dump-header = {}\n", quote(&head_path.display().to_string())));
        config.push_str(&format!("header = {}\n", quote(&format!("User-Agent: {USER_AGENT}"))));
        config.push_str("write-out = \"%{url_effective}\"\n");
        if get.accept_json {
            config.push_str("header = \"Accept: application/json\"\n");
        }
        if host_of(&cur_url) == initial_host {
            if let Some(etag) = get.if_none_match.as_deref().filter(|e| !e.is_empty() && !e.contains(['\r', '\n', '\0'])) {
                config.push_str(&format!("header = {}\n", quote(&format!("If-None-Match: {etag}"))));
            }
        }
        if let (Some(t), true) = (&get.token, token_allowed(&cur_url)) {
            config.push_str(&format!("header = {}\n", quote(&format!("Authorization: Bearer {t}"))));
        }
        if let (Some(b), true) = (&get.basic, kaggle_allowed(&cur_url)) {
            config.push_str(&format!("header = {}\n", quote(&format!("Authorization: {}", basic_header(b)))));
        }
        if let Some((a, b)) = get.range {
            config.push_str(&format!("range = \"{a}-{b}\"\n"));
        }
        if get.output.is_some() {
            config.push_str("continue-at = \"-\"\n");
        }
        if let Some((host, port, ips)) = &resolved {
            // Pin curl to the exact IPs vetted by check_url_ssrf_resolved to prevent DNS rebinding TOCTOU.
            if host.parse::<std::net::IpAddr>().is_err() && !ips.is_empty() {
                let ip_list = ips
                    .iter()
                    .map(|ip| match ip {
                        std::net::IpAddr::V6(v6) => format!("[{v6}]"),
                        std::net::IpAddr::V4(v4) => v4.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                config.push_str(&format!("resolve = {}\n", quote(&format!("{host}:{port}:{ip_list}"))));
            }
        }
        let cfg = scratch.write("curl.cfg", &config).map_err(|e| RemoteError::Io(e.to_string()))?;
        let mut c = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
        // Follow redirects manually in Rust so every hop passes SSRF and HTTPS-downgrade checks.
        c.arg("--silent").arg("--show-error").arg("--proto").arg("=http,https");
        c.arg("--connect-timeout").arg("15").arg("--max-time").arg(get.max_time.to_string()).arg("--config").arg(&cfg);
        c.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
        let mut child = c.spawn().map_err(|e| RemoteError::Io(format!("curl: {e}")))?;

        let mut paused_mid_run = false;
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
                        let cur = m.len();
                        RECEIVING.store(cur, Ordering::Relaxed);
                        if cur > last_len {
                            record_received(cur - last_len);
                            last_len = cur;
                        }
                        if let Some(cb) = on_bytes {
                            if cur != last_cb_bytes && last_cb.elapsed() >= Duration::from_millis(50) {
                                cb(cur);
                                last_cb = Instant::now();
                                last_cb_bytes = cur;
                            }
                        }
                    }
                    if get.output.is_some() && is_paused() {
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Ok(m) = std::fs::metadata(&body_path) {
                            let cur = m.len();
                            RECEIVING.store(cur, Ordering::Relaxed);
                            if cur > last_len {
                                record_received(cur - last_len);
                                last_len = cur;
                            }
                            if let Some(cb) = on_bytes {
                                if cur != last_cb_bytes {
                                    cb(cur);
                                }
                            }
                        }
                        paused_mid_run = true;
                        break 0;
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => {
                    return Err(RemoteError::Io(e.to_string()));
                }
            }
        };

        if paused_mid_run {
            wait_while_paused(&body_path)?;
            continue;
        }

        if let Ok(m) = std::fs::metadata(&body_path) {
            let cur = m.len();
            if cur > last_len {
                record_received(cur - last_len);
            }
            if let Some(cb) = on_bytes {
                if cur != last_cb_bytes {
                    cb(cur);
                }
            }
        }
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
        let (mut status, mut hops) = parse_headers(&head);

        // Never let HTTP redirect or 4xx/5xx error response bodies corrupt an `.incomplete` output file.
        let is_redirect = (300..400).contains(&status) && status != 304;
        if get.output.is_some() && (status >= 400 || is_redirect) {
            truncate_back(&body_path, initial_len);
        }

        // Check curl exit code BEFORE accepting any response (catches mid-stream truncation 18,
        // write error 23, timeout 28, recv error 56, TLS error 60 even after 200/206 headers arrived).
        if code != 0 {
            let already_done_416 = get.output.is_some() && status == 416 && initial_len > 0 && {
                let probe = Response { status, hops: hops.clone(), body: Vec::new(), effective_url: cur_url.clone() };
                probe.total_size() == Some(initial_len)
            };
            if !already_done_416 {
                return Err(match code {
                    6 | 7 | 35 | 56 | 60 => RemoteError::Offline(err.trim().to_string()),
                    23 => RemoteError::Io(format!("curl write error: {}", err.trim())),
                    28 => RemoteError::Timeout,
                    47 => RemoteError::Corrupt("too many redirects".into()),
                    _ => RemoteError::Network(format!("curl {code}: {}", err.trim())),
                });
            }
        }
        if status == 0 {
            return Err(RemoteError::Network(format!("curl empty status ({code}): {}", err.trim())));
        }

        let loc = hops.last().and_then(|h| h.iter().find(|(k, _)| k == "location").map(|(_, v)| v.clone()));
        all_hops.append(&mut hops);
        if is_redirect {
            if let Some(loc) = loc {
                if redirects_used >= 8 {
                    return Err(RemoteError::Corrupt("too many redirects".into()));
                }
                let next = super::conn::join_url(&cur_url, &loc);
                reject_downgrade(&cur_url, &next)?;
                cur_url = next;
                redirects_used += 1;
                continue;
            }
        }

        let body = if get.output.is_some() { Vec::new() } else { std::fs::read(&body_path).unwrap_or_default() };
        let eff = effective_url.trim();
        let resp = Response {
            status,
            hops: all_hops,
            body,
            effective_url: if eff.is_empty() { cur_url } else { eff.to_string() },
        };
        // Resuming an `.incomplete` file that already had every byte on disk returns 416 with
        // `Content-Range: bytes */<size>`; treat that as already complete.
        if get.output.is_some() && status == 416 && initial_len > 0 && resp.total_size() == Some(initial_len) {
            status = 200;
            return Ok(Response { status, ..resp });
        }
        return Ok(resp);
    }
}

/// GET with retries (network errors, 429 and 5xx; backoff 0.5 s, 1 s, 2 s, 4 s), cancellable.
pub fn get(req: &Get) -> Result<Response, RemoteError> {
    get_with_progress(req, None)
}

fn get_with_progress(req: &Get, on_bytes: Option<&dyn Fn(u64)>) -> Result<Response, RemoteError> {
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
        let t0 = Instant::now();
        let res = once_with_progress(req, on_bytes);
        if std::env::var_os("MODELDIVE_HTTP_LOG").is_some() {
            let what = match &res {
                Ok(r) => format!("{} {}B", r.status, r.body.len()),
                Err(e) => e.kind().to_string(),
            };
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
        200..=299 | 304 => Ok(r),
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

struct FlightGuard;
impl Drop for FlightGuard {
    fn drop(&mut self) {
        super::clear_flight();
    }
}

fn label_for_download(url: &str, out: &Path) -> String {
    let path_part = url.split(['?', '#']).next().unwrap_or(url);
    if let Some(name) = path_part.rsplit('/').next().filter(|s| !s.is_empty()) {
        return name.to_string();
    }
    out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "download".into())
}

/// Download a whole file to `out` (resuming a partial one), for "Keep a local copy" and datasets.
pub fn download(url: &str, token: Option<String>, out: &Path) -> Result<(), RemoteError> {
    let label = label_for_download(url, out);
    download_with_progress(url, token, out, &label, 0, &|_| {})
}

/// Download a whole file to `out` (resuming a partial one), publishing `FLIGHT` status and
/// invoking `on_bytes(live_bytes_on_disk)` as bytes arrive.
pub fn download_with_progress(url: &str, token: Option<String>, out: &Path, display_name: &str, expected_size: u64, on_bytes: &dyn Fn(u64)) -> Result<(), RemoteError> {
    super::set_flight(display_name, expected_size);
    let _flight = FlightGuard;
    let mut g = Get::new(url);
    g.token = token;
    g.max_time = 24 * 3600;
    g.output = Some(out.to_path_buf());
    get_with_progress(&g, Some(on_bytes)).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    struct PauseReset;
    impl Drop for PauseReset {
        fn drop(&mut self) {
            set_paused(false);
        }
    }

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
        assert!(USER_AGENT.starts_with(concat!("ModelDive/", env!("CARGO_PKG_VERSION"))));
    }

    #[test]
    fn pause_resume_preserves_incomplete_file_and_resumes_cleanly() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _reset = PauseReset;
        set_paused(false);
        let payload: Vec<u8> = (0..128 * 1024usize).map(|i| ((i * 73 + 19) % 251) as u8).collect();
        let data = std::sync::Arc::new(payload.clone());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let resumed_with_range = std::sync::Arc::new(AtomicBool::new(false));
        let seen_range = resumed_with_range.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().take(4).flatten() {
                let data = data.clone();
                let seen_range = seen_range.clone();
                std::thread::spawn(move || {
                    let mut r = BufReader::new(match stream.try_clone() { Ok(c) => c, Err(_) => return });
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let mut start = 0usize;
                    let mut has_range = false;
                    loop {
                        let mut h = String::new();
                        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                            break;
                        }
                        if let Some(v) = h.to_lowercase().strip_prefix("range: bytes=") {
                            has_range = true;
                            start = v.trim().split('-').next().unwrap_or("0").parse().unwrap_or(0);
                        }
                    }
                    let mut s = stream;
                    if has_range && start > 0 {
                        seen_range.store(true, Ordering::SeqCst);
                    }
                    if start >= data.len() {
                        let _ = write!(s, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", data.len());
                        return;
                    }
                    let slice = &data[start..];
                    if has_range {
                        let _ = write!(s, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", start, data.len() - 1, data.len(), slice.len());
                    } else {
                        let _ = write!(s, "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", slice.len());
                    }
                    for chunk in slice.chunks(8 * 1024) {
                        if s.write_all(chunk).is_err() {
                            return;
                        }
                        let _ = s.flush();
                        std::thread::sleep(Duration::from_millis(25));
                    }
                });
            }
        });

        let dir = std::env::temp_dir().join(format!("md-pause-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let part = dir.join("weights.safetensors.incomplete");
        let url = format!("http://127.0.0.1:{port}/weights.safetensors");
        let part_bg = part.clone();
        let url_bg = url.clone();
        let seen_live = std::sync::Arc::new(AtomicU64::new(0));
        let seen_live_bg = seen_live.clone();
        let payload_len = payload.len() as u64;
        let handle = std::thread::spawn(move || {
            download_with_progress(&url_bg, None, &part_bg, "weights.safetensors", payload_len, &|n| {
                seen_live_bg.fetch_max(n, Ordering::Relaxed);
            })
        });

        // Wait until some partial bytes arrive, then pause.
        let deadline = Instant::now() + Duration::from_secs(5);
        while seen_live.load(Ordering::Relaxed) < 16 * 1024 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(15));
        }
        set_paused(true);
        assert!(is_paused());
        assert_eq!(transfer_rate_bps(), 0.0);
        std::thread::sleep(Duration::from_millis(180));
        // `.incomplete` file must still exist on disk with partial data while paused!
        let paused_len = std::fs::metadata(&part).expect("incomplete file preserved").len();
        assert!(paused_len > 0 && paused_len < payload.len() as u64, "paused_len={paused_len}");
        if let Some(info) = super::super::in_flight_info() {
            assert_eq!(info.file, "weights.safetensors");
            assert!(info.paused);
            assert_eq!(info.bps, 0.0);
        }

        // Resume and wait for completion.
        set_paused(false);
        handle.join().expect("thread").expect("download resumed cleanly");
        assert!(resumed_with_range.load(Ordering::SeqCst), "resumed curl should send Range header");
        assert_eq!(std::fs::read(&part).expect("read"), payload);
        assert!(super::super::in_flight_info().is_none(), "FLIGHT cleared after download");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn throughput_tracks_byte_deltas_and_zeroes_when_paused() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _reset = PauseReset;
        set_paused(false);
        record_received(64 * 1024);
        assert!(transfer_rate_bps() > 0.0);
        set_paused(true);
        assert_eq!(transfer_rate_bps(), 0.0);
        set_paused(false);
    }
}
