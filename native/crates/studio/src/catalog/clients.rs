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
            AuthError::Unknown => "the token is wrong",
            AuthError::Revoked => "this client token was revoked",
            AuthError::Expired => "this client token has expired",
            AuthError::RateLimited => "this client made too many calls in the last minute; slow down",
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

pub struct Clients {
    path: Option<PathBuf>,
    list: Mutex<Vec<Client>>,
    /// The file's modification time as last read or written: another process (the CLI's
    /// `token create`, a second window) may change it, and the next check reloads it.
    stamp: Mutex<Option<std::time::SystemTime>>,
    recent: Mutex<HashMap<String, VecDeque<Instant>>>,
}

fn stamp(p: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

fn read_file(p: &std::path::Path) -> Vec<Client> {
    std::fs::read_to_string(p).ok().and_then(|t| Json::parse(&t).ok()).and_then(|j| j.get("clients").and_then(Json::as_array).map(|a| a.iter().filter_map(Client::from_stored).collect())).unwrap_or_default()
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
        let path = crate::settings::dir().join("secrets").join("clients.json");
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
        Clients { path, list: Mutex::new(list), stamp: Mutex::new(None), recent: Mutex::new(HashMap::new()) }
    }

    fn save(&self, list: &[Client]) {
        let Some(p) = &self.path else { return };
        let arr: Vec<Json> = list.iter().filter(|c| !c.builtin).map(Client::stored).collect();
        let _ = crate::settings::write_private(p, &obj! { "version" => 1, "clients" => Json::Array(arr) }.to_pretty());
        if let Ok(mut s) = self.stamp.lock() {
            *s = stamp(p);
        }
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
        self.save(&l);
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
        self.save(&l);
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
        self.save(&l);
        Ok(())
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
        let token = token.filter(|t| !t.is_empty()).ok_or(AuthError::Missing)?;
        let h = sha256::hex(token.as_bytes());
        let n = now();
        self.refresh();
        let (caller, rate) = {
            let Ok(mut l) = self.list.lock() else { return Err(AuthError::Unknown) };
            // Compare with every hash so the time does not say which one matched.
            let mut found = None;
            for (i, c) in l.iter().enumerate() {
                if same(&c.hash, &h) {
                    found = Some(i);
                }
            }
            let c = &mut l[found.ok_or(AuthError::Unknown)?];
            if c.revoked {
                return Err(AuthError::Revoked);
            }
            if c.expired(n) {
                return Err(AuthError::Expired);
            }
            let save = c.last_used.is_none_or(|t| n >= t + 60) && !c.builtin;
            c.last_used = Some(n);
            let out = (Caller { id: c.id.clone(), name: c.name.clone(), scopes: c.scopes.clone(), trusted: false }, c.rate);
            if save {
                self.save(&l);
            }
            out
        };
        if !self.rate_ok(&caller.id, rate) {
            return Err(AuthError::RateLimited);
        }
        Ok(caller)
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

    #[test]
    fn expiry_and_rate() {
        let cs = Clients::memory("");
        let (c, tok) = cs.create("short", vec![Scope::Run], Some(1.0), Some(3)).expect("create");
        for _ in 0..3 {
            assert!(cs.authenticate(Some(&tok)).is_ok());
        }
        assert_eq!(cs.authenticate(Some(&tok)), Err(AuthError::RateLimited));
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
}
