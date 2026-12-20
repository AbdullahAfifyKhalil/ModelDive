//! Models that stay on a server: files read by HTTP range requests through a block cache.
//!
//! A remote repository is opened as a *stub folder* under `<root>/repos/…/<commit>/`: the small
//! files (config, tokenizer, model card) are fetched whole and written there; every weights file
//! is a sparse placeholder of its real size, listed in the folder's `.modeldive-remote.json`.
//! `Blob::open` recognises a placeholder and reads its bytes through `RemoteFile::read_at`, so
//! every reader (safetensors, GGUF, ONNX, PyTorch zip…) works unchanged and fetches only the
//! byte ranges it touches. Memory-mapping a placeholder fails unless the user chose "stream into
//! memory", in which case the whole file is fetched into RAM (`map::Mapping` owns it).

pub mod cache;
pub mod conn;
pub mod http;
pub mod hub;
pub mod kaggle;
pub mod local_copy;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{obj, Json};
use cache::{BlockCache, BLOCK};

/// What went wrong talking to a server, in kinds the interface explains in the user's language.
#[derive(Debug, Clone, PartialEq)]
pub enum RemoteError {
    /// No connection (and nothing cached for what was asked).
    Offline(String),
    Timeout,
    Network(String),
    /// The repository needs a token (or the token has no access).
    Unauthorized(String),
    /// A gated repository: accept its conditions on the Hub, then use a token.
    Gated(String),
    NotFound(String),
    Http(u16, String),
    /// The server's answer does not fit what was asked (wrong size, no range support…).
    Corrupt(String),
    Cancelled,
    Io(String),
}

impl RemoteError {
    /// A stable id for the interface: "offline", "gated"…
    pub fn kind(&self) -> &'static str {
        match self {
            RemoteError::Offline(_) => "offline",
            RemoteError::Timeout => "timeout",
            RemoteError::Network(_) => "network",
            RemoteError::Unauthorized(_) => "unauthorized",
            RemoteError::Gated(_) => "gated",
            RemoteError::NotFound(_) => "not_found",
            RemoteError::Http(..) => "http",
            RemoteError::Corrupt(_) => "corrupt",
            RemoteError::Cancelled => "cancelled",
            RemoteError::Io(_) => "io",
        }
    }
    pub fn detail(&self) -> String {
        match self {
            RemoteError::Offline(s) | RemoteError::Network(s) | RemoteError::Unauthorized(s) | RemoteError::Gated(s) | RemoteError::NotFound(s) | RemoteError::Corrupt(s) | RemoteError::Io(s) => s.clone(),
            RemoteError::Http(c, s) => format!("HTTP {c}: {s}"),
            RemoteError::Timeout | RemoteError::Cancelled => String::new(),
        }
    }
}

impl std::fmt::Display for RemoteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = match self {
            RemoteError::Offline(_) => "No connection to the server, and this part is not in the cache",
            RemoteError::Timeout => "The server did not answer in time",
            RemoteError::Network(_) => "Network error",
            RemoteError::Unauthorized(_) => "This repository needs a Hugging Face token with access to it",
            RemoteError::Gated(_) => "This repository is gated: accept its conditions on huggingface.co, then add a token",
            RemoteError::NotFound(_) => "Not found on the server",
            RemoteError::Http(..) => "The server refused the request",
            RemoteError::Corrupt(_) => "The server's answer does not match what was asked",
            RemoteError::Cancelled => "Cancelled",
            RemoteError::Io(_) => "Could not write the cache",
        };
        let d = self.detail();
        // Kaggle's refusals carry a tag: say what they mean on Kaggle.
        let what = match d.strip_prefix("kaggle:").map(|r| r.split(' ').next().unwrap_or("")) {
            Some("credentials") => "Kaggle needs your username and API key (Settings, KAGGLE_USERNAME + KAGGLE_KEY, or kaggle.json)",
            Some("licence") => "Accept this model's licence on kaggle.com with your account first",
            Some("rules") => "Accept this competition's rules on kaggle.com with your account first (Join Competition)",
            Some("private") => "Your Kaggle account has no access to this",
            _ => what,
        };
        if d.is_empty() {
            write!(f, "{what} [{}]", self.kind())
        } else {
            write!(f, "{what} [{}]: {d}", self.kind())
        }
    }
}

impl From<RemoteError> for crate::Error {
    fn from(e: RemoteError) -> crate::Error {
        crate::Error::new(e.to_string())
    }
}

static ROOT: OnceLock<Mutex<PathBuf>> = OnceLock::new();
static CACHE: OnceLock<BlockCache> = OnceLock::new();
static TOKEN: Mutex<Option<String>> = Mutex::new(None);
static FILES: OnceLock<Mutex<HashMap<PathBuf, Arc<RemoteFile>>>> = OnceLock::new();
static OFFLINE: AtomicBool = AtomicBool::new(false);

fn default_root() -> PathBuf {
    if let Some(d) = std::env::var_os("MODELDIVE_SETTINGS_DIR") {
        // Absolute, so placeholder paths compare equal with the root (a relative setting broke this).
        let d = PathBuf::from(d);
        let d = if d.is_absolute() { d } else { std::env::current_dir().map(|c| c.join(&d)).unwrap_or(d) };
        let _ = std::fs::create_dir_all(&d);
        return crate::readers::strip_win_verbatim(d.canonicalize().unwrap_or(d)).join("hub");
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/ModelDive/hub")
    } else {
        home.join(".modeldive/hub")
    }
}

/// Where stub folders, the block cache and API answers live.
pub fn root() -> PathBuf {
    ROOT.get_or_init(|| Mutex::new(default_root())).lock().map(|p| p.clone()).unwrap_or_else(|_| default_root())
}

/// Use another folder (the app's settings folder + "hub"). Call before opening anything remote.
pub fn set_root(dir: &Path) {
    let _ = std::fs::create_dir_all(dir);
    let dir = crate::readers::strip_win_verbatim(dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf()));
    let m = ROOT.get_or_init(|| Mutex::new(dir.clone()));
    if let Ok(mut p) = m.lock() {
        *p = dir;
    }
}

/// The block cache (default cap 4 GB).
pub fn cache() -> &'static BlockCache {
    CACHE.get_or_init(|| BlockCache::new(root().join("blocks"), 4 << 30))
}

/// The token the user stored in the app (Keychain). `None` falls back to `HF_TOKEN` and the
/// huggingface_hub token file, both read-only.
pub fn set_token(token: Option<String>) {
    if let Ok(mut t) = TOKEN.lock() {
        *t = token.filter(|t| !t.trim().is_empty()).map(|t| t.trim().to_string());
    }
}

/// Where the token comes from, without the token: "app", "HF_TOKEN", "token file" or none.
pub fn token_source() -> Option<&'static str> {
    if TOKEN.lock().ok().is_some_and(|t| t.is_some()) {
        return Some("app");
    }
    if std::env::var("HF_TOKEN").is_ok_and(|t| !t.trim().is_empty()) || std::env::var("HUGGING_FACE_HUB_TOKEN").is_ok_and(|t| !t.trim().is_empty()) {
        return Some("HF_TOKEN");
    }
    std::fs::read_to_string(hf_home().join("token")).ok().filter(|t| !t.trim().is_empty()).map(|_| "token file")
}

pub fn token() -> Option<String> {
    if let Some(t) = TOKEN.lock().ok().and_then(|t| t.clone()) {
        return Some(t);
    }
    for k in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(k) {
            if !t.trim().is_empty() {
                return Some(t.trim().to_string());
            }
        }
    }
    std::fs::read_to_string(hf_home().join("token")).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty() && t.len() < 400)
}

/// huggingface_hub's home: `$HF_HOME`, else `~/.cache/huggingface`.
pub fn hf_home() -> PathBuf {
    if let Some(h) = std::env::var_os("HF_HOME") {
        return PathBuf::from(h);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    home.join(".cache/huggingface")
}

/// Pretend there is no network (tests, and the "work offline" switch): only cached blocks.
pub fn set_offline(on: bool) {
    OFFLINE.store(on, Ordering::Relaxed);
}
pub fn offline() -> bool {
    OFFLINE.load(Ordering::Relaxed)
}

/// Bytes read for the open remote model: from the network, from the cache, and the model's size.
pub struct Stats {
    pub fetched: AtomicU64,
    pub cached: AtomicU64,
    pub total: AtomicU64,
    pub requests: AtomicU64,
}

pub static STATS: Stats = Stats { fetched: AtomicU64::new(0), cached: AtomicU64::new(0), total: AtomicU64::new(0), requests: AtomicU64::new(0) };

/// (bytes fetched from the network, bytes served from the cache, model size, requests).
pub fn stats() -> (u64, u64, u64, u64) {
    (STATS.fetched.load(Ordering::Relaxed), STATS.cached.load(Ordering::Relaxed), STATS.total.load(Ordering::Relaxed), STATS.requests.load(Ordering::Relaxed))
}

pub fn reset_stats(total: u64) {
    STATS.fetched.store(0, Ordering::Relaxed);
    STATS.cached.store(0, Ordering::Relaxed);
    STATS.requests.store(0, Ordering::Relaxed);
    STATS.total.store(total, Ordering::Relaxed);
}

pub use http::{is_paused, set_paused, transfer_rate_bps};

/// Live snapshot of the transfer currently running (range fetch or file download).
#[derive(Debug, Clone, PartialEq)]
pub struct InFlightInfo {
    pub file: String,
    pub got: u64,
    pub want: u64,
    pub bps: f64,
    pub paused: bool,
}

/// Set the currently active transfer label and expected byte size (cleared by `clear_flight`).
pub fn set_flight(file: &str, want: u64) {
    if let Ok(mut f) = FLIGHT.lock() {
        *f = Some((file.to_string(), want));
    }
}

/// Clear the currently active transfer.
pub fn clear_flight() {
    if let Ok(mut f) = FLIGHT.lock() {
        *f = None;
    }
}

/// The fetch running now, if any: (file name, bytes received, bytes asked for).
pub fn in_flight() -> Option<(String, u64, u64)> {
    let f = FLIGHT.lock().ok()?.clone()?;
    Some((f.0, http::RECEIVING.load(Ordering::Relaxed), f.1))
}

/// Detailed live status of the fetch or download running now, including rolling throughput and
/// pause state.
pub fn in_flight_info() -> Option<InFlightInfo> {
    let f = FLIGHT.lock().ok()?.clone()?;
    Some(InFlightInfo {
        file: f.0,
        got: http::RECEIVING.load(Ordering::Relaxed),
        want: f.1,
        bps: http::transfer_rate_bps(),
        paused: http::is_paused(),
    })
}
static FLIGHT: Mutex<Option<(String, u64)>> = Mutex::new(None);

/// One file on a server, read in blocks.
#[derive(Debug)]
pub struct RemoteFile {
    pub url: String,
    pub size: u64,
    /// The content's identity (LFS sha256, git blob id or HTTP etag); part of the cache key.
    pub etag: String,
    pub name: String,
    key: String,
    /// Fetch the whole file into memory when it is mapped ("stream into memory").
    pub stream: AtomicBool,
    /// Where the Hub last redirected to (a signed CDN URL) and when: later ranges go straight
    /// there, saving a round trip, until it is ten minutes old or refused.
    direct: Mutex<Option<(String, std::time::Instant)>>,
    /// Block after the last fetch, and the read-ahead now in force (doubles while reads run
    /// on sequentially, back to one block on a jump).
    next: AtomicU64,
    ahead: AtomicU64,
    /// The same for `peek`'s small pages.
    peek_next: AtomicU64,
    peek_run: AtomicU64,
}

/// Blocks fetched beyond what was asked, for sequential readers (start; grows to MAX_AHEAD).
const READ_AHEAD: u64 = 1;
const MAX_AHEAD: u64 = 16;
/// The most blocks fetched by one request.
const MAX_RUN: u64 = 64;
/// Connections used to stream a whole file into memory, and the bytes each request asks for.
const PARALLEL: usize = 4;
const CHUNK: u64 = 8 * BLOCK;

impl RemoteFile {
    pub fn new(url: &str, size: u64, etag: &str, name: &str) -> RemoteFile {
        let base = url.split('?').next().unwrap_or(url);
        RemoteFile { url: url.into(), size, etag: etag.into(), name: name.into(), key: cache::key_of(&format!("{base}#{etag}")), stream: AtomicBool::new(false), direct: Mutex::new(None), next: AtomicU64::new(u64::MAX), ahead: AtomicU64::new(READ_AHEAD), peek_next: AtomicU64::new(u64::MAX), peek_run: AtomicU64::new(1) }
    }

    fn block_len(&self, index: u64) -> usize {
        (self.size.saturating_sub(index * BLOCK)).min(BLOCK) as usize
    }

    /// GET bytes `a..=b`, straight from the CDN when a fresh redirect target is known.
    fn range(&self, a: u64, b: u64) -> Result<http::Response, RemoteError> {
        let direct = self.direct.lock().ok().and_then(|d| d.clone()).filter(|(_, at)| at.elapsed().as_secs() < 600).map(|(u, _)| u);
        if let Some(url) = direct {
            let mut g = http::Get::new(&url);
            g.range = Some((a, b));
            g.max_time = 600;
            match http::get(&g) {
                Ok(r) if r.status == 206 => return Ok(r),
                Err(RemoteError::Cancelled) => return Err(RemoteError::Cancelled),
                _ => {
                    if let Ok(mut d) = self.direct.lock() {
                        *d = None;
                    }
                }
            }
        }
        let mut g = http::Get::new(&self.url);
        g.range = Some((a, b));
        g.token = token();
        if http::kaggle_allowed(&self.url) {
            g.basic = kaggle::credentials().map(|c| c.0.pair());
        }
        g.max_time = 600;
        let r = http::get(&g)?;
        if !r.effective_url.is_empty() && r.effective_url != self.url && r.status == 206 && (r.effective_url.starts_with("https://") || cfg!(test)) {
            if let Ok(mut d) = self.direct.lock() {
                *d = Some((r.effective_url.clone(), std::time::Instant::now()));
            }
        }
        Ok(r)
    }

    /// How many of this file's blocks are cached.
    pub fn cached_blocks(&self) -> u64 {
        (0..self.size.div_ceil(BLOCK)).filter(|&i| cache().has(&self.key, i)).count() as u64
    }

    /// Fetch blocks `first..=last` in one range request and store them.
    fn fetch(&self, first: u64, last: u64) -> Result<Vec<Arc<Vec<u8>>>, RemoteError> {
        if offline() {
            return Err(RemoteError::Offline(format!("{} (offline)", self.name)));
        }
        if crate::stop::requested() {
            return Err(RemoteError::Cancelled);
        }
        let start = first * BLOCK;
        let end = ((last + 1) * BLOCK).min(self.size) - 1;
        struct FlightGuard;
        impl Drop for FlightGuard {
            fn drop(&mut self) {
                clear_flight();
            }
        }
        set_flight(&self.name, end + 1 - start);
        let _flight = FlightGuard;
        let r = self.range(start, end)?;
        drop(_flight);
        STATS.requests.fetch_add(1, Ordering::Relaxed);
        let want = (end + 1 - start) as usize;
        let body = if r.status == 206 {
            if r.range_start() != Some(start) || r.body.len() != want {
                return Err(RemoteError::Corrupt(format!("{}: asked for {want} bytes at {start}, got {}", self.name, r.body.len())));
            }
            r.body
        } else if r.body.len() as u64 == self.size {
            // A server that ignores ranges sent the whole file (only accepted when it is small).
            r.body[start as usize..=end as usize].to_vec()
        } else {
            return Err(RemoteError::Corrupt(format!("{}: the server does not support range requests (status {})", self.name, r.status)));
        };
        STATS.fetched.fetch_add(body.len() as u64, Ordering::Relaxed);
        let mut out = Vec::new();
        for i in first..=last {
            let a = ((i - first) * BLOCK) as usize;
            let b = a + self.block_len(i);
            out.push(cache().put(&self.key, i, body[a..b].to_vec()));
        }
        Ok(out)
    }

    /// Exactly `buf.len()` bytes from `offset`.
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> crate::Result<()> {
        self.try_read_at(offset, buf).map_err(Into::into)
    }

    /// `read_at` with the typed error.
    pub fn try_read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), RemoteError> {
        let end = offset.checked_add(buf.len() as u64).filter(|&e| e <= self.size).ok_or_else(|| RemoteError::Corrupt(format!("{} is truncated: wanted bytes {offset}..{} of {}", self.name, offset.saturating_add(buf.len() as u64), self.size)))?;
        if buf.is_empty() {
            return Ok(());
        }
        let first = offset / BLOCK;
        let last = (end - 1) / BLOCK;
        let blocks = self.size.div_ceil(BLOCK);
        // A small read in a block not fetched yet (a header, an index): small pages instead of a
        // whole block, so a shard's 30 KB header does not cost 2 MB.
        if buf.len() <= 64 << 10 && first == last && !cache().has(&self.key, first) {
            let d = self.try_peek(offset, buf.len())?;
            if d.len() == buf.len() {
                buf.copy_from_slice(&d);
                return Ok(());
            }
        }
        let mut i = first;
        while i <= last {
            let data = match cache().get(&self.key, i, self.block_len(i)) {
                Some(d) => {
                    STATS.cached.fetch_add(d.len() as u64, Ordering::Relaxed);
                    d
                }
                None => {
                    // Fetch the run of missing blocks from here (plus read-ahead) in one request.
                    let mut j = i;
                    let ahead = if self.next.load(Ordering::Relaxed) == i { (self.ahead.load(Ordering::Relaxed) * 2).min(MAX_AHEAD) } else { READ_AHEAD };
                    self.ahead.store(ahead, Ordering::Relaxed);
                    let stop = (last + ahead).min(blocks - 1).min(i + MAX_RUN - 1);
                    while j < stop && !cache().has(&self.key, j + 1) {
                        j += 1;
                    }
                    let got = self.fetch(i, j)?;
                    self.next.store(j + 1, Ordering::Relaxed);
                    // Copy every fetched block in the asked range now (read-ahead ones stay cached).
                    for (k, d) in got.iter().enumerate() {
                        let b = i + k as u64;
                        if b <= last {
                            copy_block(offset, buf, b, d);
                        }
                    }
                    i = (j + 1).min(last + 1);
                    continue;
                }
            };
            copy_block(offset, buf, i, &data);
            i += 1;
        }
        Ok(())
    }

    /// Like `read_at` but fetching exactly the missing blocks of the range (no read-ahead), for
    /// parallel workers that each own a part of the file.
    fn read_exact(&self, offset: u64, buf: &mut [u8]) -> crate::Result<()> {
        let end = offset.checked_add(buf.len() as u64).filter(|&e| e <= self.size).ok_or_else(|| crate::Error::new(format!("{} is truncated", self.name)))?;
        if buf.is_empty() {
            return Ok(());
        }
        let (first, last) = (offset / BLOCK, (end - 1) / BLOCK);
        let mut i = first;
        while i <= last {
            if let Some(d) = cache().get(&self.key, i, self.block_len(i)) {
                copy_block(offset, buf, i, &d);
                i += 1;
                continue;
            }
            let mut j = i;
            while j < last && !cache().has(&self.key, j + 1) {
                j += 1;
            }
            for (k, d) in self.fetch(i, j)?.iter().enumerate() {
                copy_block(offset, buf, i + k as u64, d);
            }
            i = j + 1;
        }
        Ok(())
    }

    /// Bytes read in small pages (64 KB) instead of blocks: for skimming a file's structure
    /// (an ONNX graph whose weights sit between the parts needed) without pulling megabytes.
    pub fn peek(&self, offset: u64, len: usize) -> crate::Result<Vec<u8>> {
        self.try_peek(offset, len).map_err(Into::into)
    }

    /// `peek` with the typed error.
    pub fn try_peek(&self, offset: u64, len: usize) -> Result<Vec<u8>, RemoteError> {
        // 16 KB pages; a run of misses that follows the previous one grows (up to 64 pages per
        // request), so a walk through a dense region costs few round trips and a jump costs one
        // small one.
        const PAGE: u64 = 16 << 10;
        const MAX_PAGES: u64 = 64;
        let end = offset.checked_add(len as u64).filter(|&e| e <= self.size).ok_or_else(|| RemoteError::Corrupt(format!("{} is truncated", self.name)))?;
        let mut out = Vec::with_capacity(len);
        let key = format!("{}q", self.key);
        let pages = self.size.div_ceil(PAGE);
        let mut page = offset / PAGE;
        while page * PAGE < end {
            let start = page * PAGE;
            let plen = (self.size - start).min(PAGE) as usize;
            let data = match cache().get(&key, page, plen) {
                Some(d) => {
                    STATS.cached.fetch_add(d.len() as u64, Ordering::Relaxed);
                    d
                }
                None => {
                    if offline() {
                        return Err(RemoteError::Offline(format!("{} (offline)", self.name)));
                    }
                    if crate::stop::requested() {
                        return Err(RemoteError::Cancelled);
                    }
                    let grow = if self.peek_next.load(Ordering::Relaxed) == page { (self.peek_run.load(Ordering::Relaxed) * 2).min(MAX_PAGES) } else { 1 };
                    let need = (end - 1) / PAGE - page + 1;
                    let mut n = grow.max(need.min(MAX_PAGES)).min(pages - page);
                    // Stop the run at a page already cached.
                    if let Some(k) = (1..n).find(|&k| cache().has(&key, page + k)) {
                        n = k;
                    }
                    self.peek_run.store(n, Ordering::Relaxed);
                    self.peek_next.store(page + n, Ordering::Relaxed);
                    let last = ((page + n) * PAGE).min(self.size) - 1;
                    let r = self.range(start, last)?;
                    STATS.requests.fetch_add(1, Ordering::Relaxed);
                    let want = (last + 1 - start) as usize;
                    if r.status != 206 || r.range_start() != Some(start) || r.body.len() != want {
                        return Err(RemoteError::Corrupt(format!("{}: bad range answer", self.name)));
                    }
                    STATS.fetched.fetch_add(want as u64, Ordering::Relaxed);
                    let mut first = None;
                    for k in 0..n {
                        let a = (k * PAGE) as usize;
                        let b = (a + PAGE as usize).min(want);
                        let d = cache().put(&key, page + k, r.body[a..b].to_vec());
                        first.get_or_insert(d);
                    }
                    first.ok_or_else(|| RemoteError::Corrupt("empty range".into()))?
                }
            };
            let a = offset.max(start) - start;
            let b = end.min(start + plen as u64) - start;
            out.extend_from_slice(&data[a as usize..b as usize]);
            page += 1;
        }
        Ok(out)
    }

    /// The whole file in memory (stream-to-memory), reporting progress through `p(done, total)`.
    /// Parts go over `PARALLEL` keep-alive connections at once, `CHUNK` bytes per request.
    pub fn read_all(&self, p: &dyn Fn(u64, u64)) -> crate::Result<Vec<u8>> {
        let size = usize::try_from(self.size).map_err(|_| crate::Error::new("file too large"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| crate::Error::new("not enough memory to stream this file into RAM"))?;
        out.resize(size, 0u8);
        if self.size == 0 {
            return Ok(out);
        }
        // Warm the redirect target first so the workers go straight to the CDN.
        let first = CHUNK.min(self.size);
        self.read_at(0, &mut out[..first as usize])?;
        p(first, self.size);
        let done = AtomicU64::new(first);
        let active = std::sync::atomic::AtomicUsize::new(PARALLEL);
        struct ActiveGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let flag = crate::stop::current();
        let parts: Vec<(u64, &mut [u8])> = {
            let mut v = Vec::new();
            let mut rest = &mut out[first as usize..];
            let mut at = first;
            while !rest.is_empty() {
                let n = (CHUNK as usize).min(rest.len());
                let (a, b) = rest.split_at_mut(n);
                v.push((at, a));
                at += n as u64;
                rest = b;
            }
            v
        };
        let queue = Mutex::new(parts);
        let failed: Mutex<Option<crate::Error>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..PARALLEL {
                s.spawn(|| {
                    let _active = ActiveGuard(&active);
                    let _g = flag.clone().map(crate::stop::install);
                    loop {
                        if failed.lock().map(|f| f.is_some()).unwrap_or(true) {
                            return;
                        }
                        let Some((at, buf)) = queue.lock().ok().and_then(|mut q| q.pop()) else { return };
                        let n = buf.len() as u64;
                        if let Err(e) = self.read_exact(at, buf) {
                            if let Ok(mut f) = failed.lock() {
                                f.get_or_insert(e);
                            }
                            return;
                        }
                        done.fetch_add(n, Ordering::Relaxed);
                    }
                });
            }
            // Progress from this thread while the workers run.
            loop {
                let d = done.load(Ordering::Relaxed);
                p(d, self.size);
                let fail = failed.lock().map(|f| f.is_some()).unwrap_or(true);
                if d >= self.size || fail || active.load(Ordering::Acquire) == 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
                if crate::stop::requested() {
                    break;
                }
            }
        });
        if let Some(e) = failed.lock().ok().and_then(|mut f| f.take()) {
            return Err(e);
        }
        crate::stop::check()?;
        p(self.size, self.size);
        Ok(out)
    }
}

fn copy_block(offset: u64, buf: &mut [u8], index: u64, data: &[u8]) {
    let block_start = index * BLOCK;
    let end = offset + buf.len() as u64;
    let a = offset.max(block_start);
    let b = end.min(block_start + data.len() as u64);
    if a < b {
        buf[(a - offset) as usize..(b - offset) as usize].copy_from_slice(&data[(a - block_start) as usize..(b - block_start) as usize]);
    }
}

/// Tensors larger than this are sampled, not read whole, while they stay on the server.
pub const SAMPLE_ABOVE: u64 = 64 << 20;

thread_local! {
    static SAMPLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether reads of `path` should be sampled: a remote placeholder not streamed into memory.
pub fn sampling(path: &Path) -> bool {
    let root = root();
    if !path.starts_with(&root) && !path.canonicalize().is_ok_and(|p| crate::readers::strip_win_verbatim(p).starts_with(&root)) {
        return false;
    }
    let dir = if path.is_dir() { Some(path.to_path_buf()) } else { stub_folder(path) };
    dir.is_some_and(|d| files_of(&d).iter().any(|f| !f.stream.load(Ordering::Relaxed)))
}

pub fn mark_sampled() {
    SAMPLED.with(|s| s.set(true));
}

/// Whether the last analysis on this thread used samples (and clear the mark).
pub fn take_sampled() -> bool {
    SAMPLED.with(|s| s.replace(false))
}

pub const MANIFEST: &str = ".modeldive-remote.json";

fn files() -> &'static Mutex<HashMap<PathBuf, Arc<RemoteFile>>> {
    FILES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register a placeholder path as a remote file.
pub fn register(path: &Path, file: Arc<RemoteFile>) {
    if let Ok(mut m) = files().lock() {
        m.insert(path.to_path_buf(), file);
    }
}

/// Register a placeholder only when not already present, preserving `stream` and CDN cache.
fn register_if_absent(path: &Path, file: Arc<RemoteFile>) {
    if let Ok(mut m) = files().lock() {
        m.entry(path.to_path_buf()).or_insert(file);
    }
}

/// The remote file behind a placeholder path, loading the folder's manifest when needed.
pub fn lookup(path: &Path) -> Option<Arc<RemoteFile>> {
    if let Some(f) = files().lock().ok()?.get(path).cloned() {
        return Some(f);
    }
    let root = root();
    if !path.starts_with(&root) {
        return None;
    }
    // The manifest sits in the snapshot folder, at most a few levels up (diffusers subfolders).
    for dir in path.ancestors().skip(1).take(4) {
        let m = dir.join(MANIFEST);
        if m.is_file() {
            load_manifest(dir);
            return files().lock().ok()?.get(path).cloned();
        }
        if dir == root {
            break;
        }
    }
    None
}

/// Register every placeholder listed in a stub folder's manifest. Returns the manifest.
pub fn load_manifest(dir: &Path) -> Json {
    let j = std::fs::read_to_string(dir.join(MANIFEST)).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
    for f in j.get("files").and_then(Json::as_array).unwrap_or(&[]) {
        let (Some(p), Some(url)) = (f.get("path").and_then(Json::as_str), f.get("url").and_then(Json::as_str)) else { continue };
        // Paths in the manifest are relative and must stay strictly inside the folder.
        let Ok(joined) = crate::map::safe_rel_path(dir, p) else { continue };
        let size = f.get("size").and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as u64;
        let etag = f.get("etag").and_then(Json::as_str).unwrap_or("");
        register_if_absent(&joined, Arc::new(RemoteFile::new(url, size, etag, p)));
    }
    j
}

/// The stub folder holding `path` (a placeholder or the folder itself), if it is remote.
pub fn stub_folder(path: &Path) -> Option<PathBuf> {
    let root = root();
    let canon = crate::readers::strip_win_verbatim(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
    if !canon.starts_with(&root) {
        return None;
    }
    canon.ancestors().take(6).find(|d| d.join(MANIFEST).is_file()).map(Path::to_path_buf)
}

/// Everything a stub folder's manifest says (repo, revision, commit, total size…).
pub fn manifest_of(path: &Path) -> Option<Json> {
    let dir = stub_folder(path)?;
    let j = load_manifest(&dir);
    (!j.is_null()).then_some(j)
}

/// The remote files of a stub folder.
pub fn files_of(dir: &Path) -> Vec<Arc<RemoteFile>> {
    load_manifest(dir);
    files().lock().map(|m| m.iter().filter(|(p, _)| p.starts_with(dir)).map(|(_, f)| f.clone()).collect()).unwrap_or_default()
}

/// Turn "stream into memory" on or off for every weights file of a stub folder.
pub fn set_stream(dir: &Path, on: bool) {
    for f in files_of(dir) {
        f.stream.store(on, Ordering::Relaxed);
    }
}

/// Write a manifest and the sparse placeholders it lists.
pub fn write_stub(dir: &Path, info: Json, entries: &[(String, String, u64, String)]) -> std::io::Result<()> {
    let r = root();
    let _ = std::fs::create_dir_all(&r);
    crate::map::verify_under(&r, dir).map_err(|e| std::io::Error::new(std::io::ErrorKind::PermissionDenied, e.0))?;
    std::fs::create_dir_all(dir)?;
    crate::map::verify_under(&r, dir).map_err(|e| std::io::Error::new(std::io::ErrorKind::PermissionDenied, e.0))?;
    let mut list = Vec::new();
    for (path, url, size, etag) in entries {
        let p = crate::map::safe_rel_path(dir, path).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.0))?;
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        crate::map::verify_under(dir, &p).map_err(|e| std::io::Error::new(std::io::ErrorKind::PermissionDenied, e.0))?;
        // A sparse file of the real size: sizes are right everywhere, no disk is used.
        let f = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(&p)?;
        if f.metadata()?.len() != *size {
            f.set_len(*size)?;
        }
        register(&p, Arc::new(RemoteFile::new(url, *size, etag, path)));
        list.push(obj! { "path" => path.clone(), "url" => url.clone(), "size" => *size, "etag" => etag.clone() });
    }
    let mut info = info;
    info.insert("files", Json::Array(list));
    crate::map::atomic_write(&dir.join(MANIFEST), info.to_compact().as_bytes())
}

#[cfg(test)]
mod tests;
