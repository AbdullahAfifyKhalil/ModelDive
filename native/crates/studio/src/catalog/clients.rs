//! Client tokens: named bearer tokens with scopes, an optional expiry, a per-token rate limit
//! and standing approvals, kept hashed (SHA-256) in `<settings>/secrets/clients.json` (0600).
//! A token is shown once, when it is made. The app's own token (`settings.api_token`, the one
//! `modeldive token` prints and the window uses) is the "app" client with every scope.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::scopes::{self, Scope};
use super::{sha256, util};

pub const DEFAULT_RATE: u32 = 600;

#[derive(Debug, Clone, PartialEq)]
pub struct Client {
    pub id: String,
    pub name: String,
    hash: String,
    pub scopes: Vec<Scope>,
    /// Seconds since the epoch.
    pub created: u64,
    pub expires: Option<u64>,
    pub last_used: Option<u64>,
    pub revoked: bool,
    /// Calls per minute.
    pub rate: u32,
    /// Capabilities the user allowed for good ("Always allow").
    pub approved: Vec<String>,
    /// Not stored: the app's own client.
    pub builtin: bool,
}

impl Client {
    pub fn to_json(&self) -> Json {
        obj! {
            "id" => self.id.clone(), "name" => self.name.clone(), "scopes" => Json::Array(self.scopes.iter().map(|s| Json::from(s.name())).collect()),
            "created" => self.created as i64, "expires" => self.expires.map(|e| e as i64), "last_used" => self.last_used.map(|e| e as i64),
            "revoked" => self.revoked, "rate_per_minute" => self.rate as i64, "approved" => Json::Array(self.approved.iter().map(|s| Json::from(s.as_str())).collect()), "builtin" => self.builtin,
        }
    }
    fn stored(&self) -> Json {
        let mut j = self.to_json();
        j.insert("hash", self.hash.clone());
        j
    }
    fn from_stored(j: &Json) -> Option<Client> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(str::to_string);
        Some(Client {
            id: s("id")?,
            name: s("name").unwrap_or_default(),
            hash: s("hash")?,
            scopes: j.get("scopes").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).filter_map(Scope::parse).collect(),
            created: j.get("created").and_then(Json::as_i64).unwrap_or(0).max(0) as u64,
            expires: j.get("expires").and_then(Json::as_i64).map(|v| v.max(0) as u64),
            last_used: j.get("last_used").and_then(Json::as_i64).map(|v| v.max(0) as u64),
            revoked: j.get("revoked").and_then(Json::as_bool).unwrap_or(false),
            rate: j.get("rate_per_minute").and_then(Json::as_i64).unwrap_or(DEFAULT_RATE as i64).clamp(1, 100_000) as u32,
            approved: j.get("approved").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect(),
            builtin: false,
        })
    }
    pub fn expired(&self, now: u64) -> bool {
        self.expires.is_some_and(|e| now >= e)
    }
}

/// Who is calling, as checks and the audit log see it.
#[derive(Debug, Clone, PartialEq)]
pub struct Caller {
    pub id: String,
    pub name: String,
    pub scopes: Vec<Scope>,
    /// No window prompt for this caller (the app itself, the CLI, stdio MCP).
    pub trusted: bool,
}

impl Caller {
    /// The local, trusted caller (the CLI, stdio MCP, the window's own assistant).
    pub fn local(name: &str, scopes: Vec<Scope>) -> Caller {
        Caller { id: "local".into(), name: name.into(), scopes, trusted: true }
    }
    pub fn label(&self) -> String {
        format!("{} ({})", self.name, self.id)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum AuthError {
    Missing,
    Unknown,
    Revoked,
    Expired,
    RateLimited,
}

impl AuthError {
    pub fn message(&self) -> &'static str {
        match self {
            AuthError::Missing => "send Authorization: Bearer <token> (make a client token in Settings → API clients, or `modeldive token create NAME`)",
            AuthError::Unknown | AuthError::Revoked | AuthError::Expired => "unauthorized (invalid, expired, or revoked token)",
            AuthError::RateLimited => "too many requests or failed auth attempts; slow down",
        }
    }
    pub fn status(&self) -> u16 {
        if *self == AuthError::RateLimited {
            429
        } else {
            401
        }
    }
    pub fn code(&self) -> &'static str {
        if *self == AuthError::RateLimited {
            "rate_limited"
        } else {
            "unauthorized"
        }
    }
}

/// Consecutive failed token attempts from one IP before exponential backoff engages.
const IP_FAIL_THRESHOLD: u32 = 5;

pub struct Clients {
    path: Option<PathBuf>,
    list: Mutex<Vec<Client>>,
    /// The file's modification time as last read or written: another process (the CLI's
    /// `token create`, a second window) may change it, and the next check reloads it.
    stamp: Mutex<Option<std::time::SystemTime>>,
    recent: Mutex<HashMap<String, VecDeque<Instant>>>,
    /// Per-IP failed-authentication backoff: IP -> (consecutive failures, last_fail, blocked_until).
    ip_backoff: Mutex<HashMap<std::net::IpAddr, (u32, Instant, Instant)>>,
}

fn stamp(p: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// The file as it should be: a list whose every entry is a client.
fn whole(j: &Json) -> bool {
    j.get("clients").and_then(Json::as_array).is_some_and(|a| a.iter().all(|c| Client::from_stored(c).is_some()))
}

/// The stored clients. From a damaged file none at all: which tokens were revoked cannot be told,
/// so every client token is refused until the user makes new ones.
fn read_file(p: &std::path::Path) -> Vec<Client> {
    match crate::util::read_kept(p, whole) {
        Ok(Some(j)) => j.get("clients").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Client::from_stored).collect(),
        Ok(None) => Vec::new(),
        Err(e) => {
            crate::crash::log(crate::crash::Level::Warn, &format!("{} could not be read ({e}); client tokens are refused", p.display()));
            Vec::new()
        }
    }
}

pub fn now() -> u64 {
    util::now_ms() / 1000
}

fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut d = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        d |= (a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(1)) as usize;
    }
    d == 0
}

impl Clients {
    /// The store in the settings folder, with the app's own token as the builtin client.
    pub fn load(app_token: &str) -> Clients {
        Clients::load_from(crate::settings::dir().join("secrets").join("clients.json"), app_token)
    }

    fn load_from(path: PathBuf, app_token: &str) -> Clients {
        let c = Clients::with(Some(path.clone()), read_file(&path), app_token);
        if let Ok(mut s) = c.stamp.lock() {
            *s = stamp(&path);
        }
        c
    }

    /// In memory only (tests).
    pub fn memory(app_token: &str) -> Clients {
        Clients::with(None, Vec::new(), app_token)
    }

    fn with(path: Option<PathBuf>, mut list: Vec<Client>, app_token: &str) -> Clients {
        list.retain(|c| c.id != "app");
        if !app_token.is_empty() {
            list.insert(0, Client { id: "app".into(), name: "ModelDive app token".into(), hash: sha256::hex(app_token.as_bytes()), scopes: scopes::ALL.to_vec(), created: 0, expires: None, last_used: None, revoked: false, rate: 1200, approved: Vec::new(), builtin: true });
        }
        Clients { path, list: Mutex::new(list), stamp: Mutex::new(None), recent: Mutex::new(HashMap::new()), ip_backoff: Mutex::new(HashMap::new()) }
    }

    /// Replace (or clear) the builtin `"app"` token hash immediately without needing a server restart.
    pub fn set_app_token(&self, token: &str) {
        if let Ok(mut l) = self.list.lock() {
            l.retain(|c| c.id != "app");
            if !token.is_empty() {
                l.insert(0, Client { id: "app".into(), name: "ModelDive app token".into(), hash: sha256::hex(token.as_bytes()), scopes: scopes::ALL.to_vec(), created: 0, expires: None, last_used: None, revoked: false, rate: 1200, approved: Vec::new(), builtin: true });
            }
        }
    }

    /// Write the list. A damaged file is copied aside first; where that fails, nothing is written.
    fn save(&self, list: &[Client]) -> Result<(), String> {
        let Some(p) = &self.path else { return Ok(()) };
        crate::util::read_or_keep(p, whole)?;
        let arr: Vec<Json> = list.iter().filter(|c| !c.builtin).map(Client::stored).collect();
        let data = obj! { "version" => 1, "clients" => Json::Array(arr) }.to_pretty();
        write_private_atomic_locked(p, data.as_bytes()).map_err(|e| e.to_string())?;
        if let Ok(mut s) = self.stamp.lock() {
            *s = stamp(p);
        }
        Ok(())
    }

    /// Reload when the file changed since we last saw it.
    fn refresh(&self) {
        let Some(p) = &self.path else { return };
        let now = stamp(p);
        let Ok(mut s) = self.stamp.lock() else { return };
        if *s == now {
            return;
        }
        *s = now;
        drop(s);
        let fresh = read_file(p);
        if let Ok(mut l) = self.list.lock() {
            l.retain(|c| c.builtin);
            l.extend(fresh);
        }
    }

    pub fn list(&self) -> Vec<Client> {
        self.refresh();
        self.list.lock().map(|l| l.clone()).unwrap_or_default()
    }

    pub fn get(&self, id: &str) -> Option<Client> {
        self.list().into_iter().find(|c| c.id == id)
    }

    /// Make a token: returns the client and the token (shown once; only its hash is kept).
    pub fn create(&self, name: &str, scopes: Vec<Scope>, expires_in_days: Option<f64>, rate: Option<u32>) -> Result<(Client, String), String> {
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 80 {
            return Err("give the client a name (1 to 80 characters)".into());
        }
        if scopes.is_empty() {
            return Err("give the client at least one scope".into());
        }
        self.refresh();
        let id = format!("c{}", util::random_hex(4));
        let token = format!("mdc_{}_{}", id, util::random_hex(24));
        let n = now();
        let expires = match expires_in_days {
            Some(d) if !(d > 0.0 && d <= 3650.0) => return Err("expiry must be between 0 and 3650 days".into()),
            Some(d) => Some(n + (d * 86400.0) as u64),
            None => None,
        };
        let c = Client { id, name: name.to_string(), hash: sha256::hex(token.as_bytes()), scopes, created: n, expires, last_used: None, revoked: false, rate: rate.unwrap_or(DEFAULT_RATE).clamp(1, 100_000), approved: Vec::new(), builtin: false };
        let Ok(mut l) = self.list.lock() else { return Err("the client list is unavailable".into()) };
        l.push(c.clone());
        // A token that is not stored would stop working at the next start.
        if let Err(e) = self.save(&l) {
            l.pop();
            return Err(e);
        }
        Ok((c, token))
    }

    fn edit(&self, id: &str, f: impl FnOnce(&mut Client)) -> Result<Client, String> {
        self.refresh();
        let Ok(mut l) = self.list.lock() else { return Err("the client list is unavailable".into()) };
        let c = l.iter_mut().find(|c| c.id == id).ok_or_else(|| format!("no client {id}"))?;
        if c.builtin {
            return Err("the app's own token cannot be changed here (Serve → New app token replaces it)".into());
        }
        f(c);
        let out = c.clone();
        // The change holds for this run even when it could not be stored (a revoked token stays
        // refused); the caller is told.
        self.save(&l)?;
        Ok(out)
    }

    pub fn rename(&self, id: &str, name: &str) -> Result<Client, String> {
        let name = name.trim().to_string();
        if name.is_empty() || name.chars().count() > 80 {
            return Err("give the client a name (1 to 80 characters)".into());
        }
        self.edit(id, |c| c.name = name)
    }

    pub fn revoke(&self, id: &str) -> Result<Client, String> {
        self.edit(id, |c| c.revoked = true)
    }

    pub fn set_scopes(&self, id: &str, scopes: Vec<Scope>) -> Result<Client, String> {
        if scopes.is_empty() {
            return Err("give the client at least one scope".into());
        }
        self.edit(id, |c| c.scopes = scopes)
    }

    /// Delete revoked or expired clients for good.
    pub fn forget(&self, id: &str) -> Result<(), String> {
        self.refresh();
        let Ok(mut l) = self.list.lock() else { return Err("the client list is unavailable".into()) };
        let n = now();
        let before = l.len();
        l.retain(|c| !(c.id == id && !c.builtin && (c.revoked || c.expired(n))));
        if l.len() == before {
            return Err(format!("no revoked or expired client {id}"));
        }
        self.save(&l)
    }

    pub fn approve(&self, id: &str, capability: &str) {
        let cap = capability.to_string();
        let _ = self.edit(id, |c| {
            if !c.approved.contains(&cap) {
                c.approved.push(cap)
            }
        });
    }

    pub fn approved(&self, id: &str, capability: &str) -> bool {
        self.get(id).is_some_and(|c| c.approved.iter().any(|a| a == capability))
    }

    /// Check a bearer token: who it is, or why not. Counts the call against the rate limit and
    /// records the last-used time.
    pub fn authenticate(&self, token: Option<&str>) -> Result<Caller, AuthError> {
        self.authenticate_from(token, None)
    }

    /// Check a bearer token with per-IP failure backoff against brute-force probing.
    pub fn authenticate_from(&self, token: Option<&str>, ip: Option<std::net::IpAddr>) -> Result<Caller, AuthError> {
        let (caller, rate) = self.recognise(token, ip)?;
        if !self.rate_ok(&caller.id, rate) {
            return Err(AuthError::RateLimited);
        }
        Ok(caller)
    }

    /// Is this the token of a client that may still come in? Not counted as a call: for the
    /// pictures of a moving lesson, of which a headset asks many each second.
    pub fn known(&self, token: Option<&str>) -> bool {
        self.recognise(token, None).is_ok()
    }

    fn recognise(&self, token: Option<&str>, ip: Option<std::net::IpAddr>) -> Result<(Caller, u32), AuthError> {
        if let Some(ip) = ip {
            if let Ok(mut b) = self.ip_backoff.lock() {
                let now = Instant::now();
                b.retain(|_, (_, last_fail, _)| now.duration_since(*last_fail) < Duration::from_secs(600));
                if let Some((_, _, blocked_until)) = b.get(&ip) {
                    if *blocked_until > now {
                        return Err(AuthError::RateLimited);
                    }
                }
            }
        }
        let token = token.filter(|t| !t.is_empty()).ok_or(AuthError::Missing)?;
        let h = sha256::hex(token.as_bytes());
        let n = now();
        self.refresh();
        let record_fail = |ip: Option<std::net::IpAddr>| {
            let Some(ip) = ip else { return };
            if let Ok(mut b) = self.ip_backoff.lock() {
                if b.len() > 2048 {
                    b.clear();
                }
                let now = Instant::now();
                let entry = b.entry(ip).or_insert((0, now, now));
                entry.0 = entry.0.saturating_add(1);
                entry.1 = now;
                if entry.0 >= IP_FAIL_THRESHOLD {
                    let secs = 1u64.checked_shl((entry.0 - IP_FAIL_THRESHOLD).min(6)).unwrap_or(60).min(60);
                    entry.2 = now + Duration::from_secs(secs);
                }
            }
        };
        let found = {
            let Ok(mut l) = self.list.lock() else { return Err(AuthError::Unknown) };
            // Compare with every hash so the time does not say which one matched.
            let mut found = None;
            for (i, c) in l.iter().enumerate() {
                if same(&c.hash, &h) {
                    found = Some(i);
                }
            }
            let Some(idx) = found else {
                drop(l);
                record_fail(ip);
                return Err(AuthError::Unknown);
            };
            let c = &mut l[idx];
            if c.revoked {
                drop(l);
                record_fail(ip);
                return Err(AuthError::Revoked);
            }
            if c.expired(n) {
                drop(l);
                record_fail(ip);
                return Err(AuthError::Expired);
            }
            let save = c.last_used.is_none_or(|t| n >= t + 60) && !c.builtin;
            c.last_used = Some(n);
            let out = (Caller { id: c.id.clone(), name: c.name.clone(), scopes: c.scopes.clone(), trusted: false }, c.rate);
            if save {
                // Only the time of last use: the call goes on without it.
                if let Err(e) = self.save(&l) {
                    crate::crash::log(crate::crash::Level::Warn, &e);
                }
            }
            out
        };
        if let Some(ip) = ip {
            if let Ok(mut b) = self.ip_backoff.lock() {
                b.remove(&ip);
            }
        }
        Ok(found)
    }

    fn rate_ok(&self, id: &str, per_minute: u32) -> bool {
        let Ok(mut r) = self.recent.lock() else { return true };
        let q = r.entry(id.to_string()).or_default();
        let now = Instant::now();
        while q.front().is_some_and(|t| now.duration_since(*t) > Duration::from_secs(60)) {
            q.pop_front();
        }
        if q.len() >= per_minute as usize {
            return false;
        }
        q.push_back(now);
        true
    }
}

/// Cross-process lockfile + private (`0600` on Unix) atomic replacement for `clients.json`.
fn write_private_atomic_locked(dst: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
    }
    let lock_path = dst.with_extension("json.lock");
    struct LockGuard(PathBuf);
    impl Drop for LockGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let mut acquired = false;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock_path) {
            Ok(_) => {
                acquired = true;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                // Reclaim locks older than 30 s left by a crashed process.
                if let Ok(m) = std::fs::metadata(&lock_path) {
                    if m.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age > Duration::from_secs(30)) {
                        let _ = std::fs::remove_file(&lock_path);
                        continue;
                    }
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => break,
        }
    }
    let _guard = acquired.then_some(LockGuard(lock_path));
    // Write to a sibling temp file created 0600 (Unix) before placing any bytes, then atomically replace.
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let base = dst.file_name().and_then(|n| n.to_str()).unwrap_or("clients.json");
        let tmp_name = format!(".{base}.{}.{seq}.tmp", std::process::id());
        let tmp = dst.parent().map(|p| p.join(&tmp_name)).unwrap_or_else(|| PathBuf::from(&tmp_name));
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
        if let Err(e) = f.write_all(data).and_then(|_| f.sync_all()) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        drop(f);
        if let Err(e) = modeldive_core::map::atomic_replace(&tmp, dst) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        modeldive_core::map::atomic_write(dst, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_use_rename_revoke() {
        let cs = Clients::memory("md_app_token_long_enough_0000000000000");
        assert!(cs.authenticate(Some("md_app_token_long_enough_0000000000000")).is_ok_and(|c| c.scopes.len() == 6));
        let (c, tok) = cs.create("notebook", vec![Scope::Read], None, None).expect("create");
        assert!(!cs.list().iter().any(|x| x.hash.contains(&tok)), "the token itself is never kept");
        let who = cs.authenticate(Some(&tok)).expect("auth");
        assert_eq!(who.scopes, vec![Scope::Read]);
        assert!(cs.get(&c.id).and_then(|c| c.last_used).is_some());
        assert_eq!(cs.rename(&c.id, "lab").map(|c| c.name), Ok("lab".into()));
        assert_eq!(cs.authenticate(Some("mdc_wrong")), Err(AuthError::Unknown));
        assert_eq!(cs.authenticate(None), Err(AuthError::Missing));
        cs.revoke(&c.id).expect("revoke");
        assert_eq!(cs.authenticate(Some(&tok)), Err(AuthError::Revoked));
        assert!(cs.revoke("app").is_err(), "the app token is not revocable here");
        assert!(cs.forget(&c.id).is_ok());
        assert_eq!(cs.authenticate(Some(&tok)), Err(AuthError::Unknown));
    }

    /// A damaged list lets nobody in, and is kept aside before a new one is written.
    #[test]
    fn a_damaged_list_fails_closed_and_is_kept() {
        let dir = std::env::temp_dir().join(format!("modeldive-clients-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("clients.json");
        let app = "md_app_token_long_enough_0000000000000";
        let cs = Clients::load_from(p.clone(), app);
        let (c, tok) = cs.create("notebook", vec![Scope::Read], None, None).expect("create");
        assert!(Clients::load_from(p.clone(), app).authenticate(Some(&tok)).is_ok());
        // One entry that is not a client spoils the list: it may have been the revoked mark.
        let text = std::fs::read_to_string(&p).unwrap();
        for bad in [text[..text.len() - 9].to_string(), text.replacen("\"hash\"", "\"hsah\"", 1), "{\"clients\":{}}".into()] {
            std::fs::write(&p, &bad).unwrap();
            let cs = Clients::load_from(p.clone(), app);
            assert_eq!(cs.authenticate(Some(&tok)), Err(AuthError::Unknown));
            assert!(cs.authenticate(Some(app)).is_ok());
            assert!(cs.revoke(&c.id).is_err());
            assert_eq!(std::fs::read_to_string(&p).unwrap(), bad, "reading writes nothing");
            let (_, new) = cs.create("again", vec![Scope::Read], None, None).expect("create");
            assert!(cs.authenticate(Some(&new)).is_ok());
            let kept = std::fs::read_dir(&dir).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("clients.json.bad-") && std::fs::read_to_string(e.path()).is_ok_and(|t| t == bad));
            assert!(kept, "{bad}");
        }
        // No copy possible: no token is made.
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        let cs = Clients::load_from(p.clone(), app);
        assert!(cs.create("no", vec![Scope::Read], None, None).is_err() && cs.list().len() == 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expiry_and_rate() {
        let cs = Clients::memory("");
        let (c, tok) = cs.create("short", vec![Scope::Run], Some(1.0), Some(3)).expect("create");
        for _ in 0..3 {
            assert!(cs.authenticate(Some(&tok)).is_ok());
        }
        assert_eq!(cs.authenticate(Some(&tok)), Err(AuthError::RateLimited));
        // The pictures of a lesson go on, for this client and no other.
        assert!(cs.known(Some(&tok)) && !cs.known(Some("mdc_wrong")) && !cs.known(None));
        // Move the expiry into the past.
        if let Ok(mut l) = cs.list.lock() {
            if let Some(x) = l.iter_mut().find(|x| x.id == c.id) {
                x.expires = Some(1);
            }
        }
        assert_eq!(cs.authenticate(Some(&tok)), Err(AuthError::Expired));
        assert!(cs.create("", vec![Scope::Run], None, None).is_err());
        assert!(cs.create("x", vec![], None, None).is_err());
        assert!(cs.create("x", vec![Scope::Run], Some(-1.0), None).is_err());
    }

    #[test]
    fn stored_round_trip() {
        let cs = Clients::memory("");
        let (c, _) = cs.create("round", vec![Scope::Read, Scope::Files], Some(2.0), Some(5)).expect("create");
        let back = Client::from_stored(&c.stored()).expect("parse");
        assert_eq!(back, c);
    }

    #[test]
    fn set_app_token_rotates_and_unifies_auth_errors_and_ip_backoff() {
        let cs = Clients::memory("md_old_app_token_0000000000000000000");
        assert!(cs.authenticate(Some("md_old_app_token_0000000000000000000")).is_ok());
        cs.set_app_token("md_new_app_token_1111111111111111111");
        assert_eq!(cs.authenticate(Some("md_old_app_token_0000000000000000000")), Err(AuthError::Unknown));
        assert!(cs.authenticate(Some("md_new_app_token_1111111111111111111")).is_ok());

        // Unified message across Unknown / Revoked / Expired prevents token-state oracle.
        assert_eq!(AuthError::Unknown.message(), AuthError::Revoked.message());
        assert_eq!(AuthError::Unknown.message(), AuthError::Expired.message());

        // Per-IP failure backoff kicks in after IP_FAIL_THRESHOLD consecutive failures.
        let ip: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        for _ in 0..IP_FAIL_THRESHOLD {
            assert_eq!(cs.authenticate_from(Some("mdc_wrong"), Some(ip)), Err(AuthError::Unknown));
        }
        assert_eq!(cs.authenticate_from(Some("mdc_wrong"), Some(ip)), Err(AuthError::RateLimited));
    }
}
