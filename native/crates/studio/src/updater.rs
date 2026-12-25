//! Zero-dependency in-app auto-updater: queries GitHub Releases for newer ModelDive desktop
//! builds, selects the right installer for the running OS & CPU architecture, checks that
//! `SHA256SUMS.txt` carries the release key's Ed25519 signature and that the installer matches its
//! SHA-256 entry there (both fail-closed), and
//! performs a 1-click in-app install & restart with rollback when running from an installed
//! desktop bundle (or opens the verified installer directly otherwise).

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", windows))]
use std::process::{Command, Stdio};

use modeldive_core::remote::http;
use modeldive_core::Json;

use crate::jobs::Progress;
use crate::trust::hash;

mod ed25519;
#[cfg(unix)]
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub mod linux;

/// The public half of the key that signs every release's `SHA256SUMS.txt` (see `release.yml`).
const RELEASE_KEY_PEM: &str = include_str!("../../../../RELEASE_ED25519.pub");

/// Outcome of `install_and_restart`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallOutcome {
    /// A detached updater is waiting for the current process to exit so it can swap and relaunch.
    RestartNow,
    /// Opened the downloaded installer package directly (e.g. dev binary or read-only directory).
    OpenedInstaller(PathBuf),
}

pub const RELEASES_API: &str = "https://api.github.com/repos/AbdullahAfifyKhalil/ModelDive/releases/latest";
pub const RELEASES_PAGE: &str = "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub version: String,
    pub tag: String,
    pub html_url: String,
    pub asset_name: Option<String>,
    pub asset_url: Option<String>,
    pub asset_size: Option<u64>,
    pub checksums_url: Option<String>,
    /// `SHA256SUMS.txt.sig`: the raw Ed25519 signature of `SHA256SUMS.txt`.
    pub signature_url: Option<String>,
    pub notes: String,
}

impl ReleaseInfo {
    /// True when this release includes a trusted installer for the running OS/arch,
    /// `SHA256SUMS.txt` and its signature, so 1-click verified download & install can run in-app.
    pub fn can_auto_install(&self) -> bool {
        self.asset_name.is_some()
            && self.asset_url.as_deref().is_some_and(is_trusted_release_url)
            && self.checksums_url.as_deref().is_some_and(is_trusted_release_url)
            && self.signature_url.as_deref().is_some_and(is_trusted_release_url)
    }

    /// Clean one-line plain-text highlight extracted from GitHub release notes (for the banner).
    pub fn summary_line(&self) -> String {
        for raw in self.notes.lines() {
            let line = raw.trim();
            if line.is_empty()
                || line.starts_with('#')
                || line.starts_with("<!--")
                || line.starts_with("```")
                || line.starts_with("|")
                || line.starts_with("---")
            {
                continue;
            }
            let stripped = line
                .trim_start_matches(['-', '*', '•', '>'])
                .trim()
                .replace("**", "")
                .replace('`', "");
            if stripped.len() < 8 {
                continue;
            }
            let low = stripped.to_ascii_lowercase();
            if low.starts_with("full changelog") || low.starts_with("sha256") || low.starts_with("checksums") {
                continue;
            }
            let mut out: String = stripped.chars().take(120).collect();
            if stripped.chars().count() > 120 {
                out.push('…');
            }
            return out;
        }
        String::new()
    }

    pub fn to_json(&self) -> Json {
        let mut j = Json::object();
        j.insert("version", self.version.clone());
        j.insert("tag", self.tag.clone());
        j.insert("html_url", self.html_url.clone());
        if let Some(n) = &self.asset_name {
            j.insert("asset_name", n.clone());
        }
        if let Some(u) = &self.asset_url {
            j.insert("asset_url", u.clone());
        }
        if let Some(sz) = self.asset_size {
            j.insert("asset_size", sz as i64);
        }
        if let Some(c) = &self.checksums_url {
            j.insert("checksums_url", c.clone());
        }
        if let Some(c) = &self.signature_url {
            j.insert("signature_url", c.clone());
        }
        j.insert("notes", self.notes.clone());
        j
    }

    pub fn from_json(j: &Json) -> Option<ReleaseInfo> {
        let version = j.get("version")?.as_str()?.trim().to_string();
        let tag = j.get("tag").and_then(Json::as_str).unwrap_or("").trim().to_string();
        if version.is_empty() {
            return None;
        }
        let html_url = j
            .get("html_url")
            .and_then(Json::as_str)
            .filter(|u| u.starts_with("https://github.com/AbdullahAfifyKhalil/ModelDive/"))
            .unwrap_or(RELEASES_PAGE)
            .to_string();
        let asset_name = j.get("asset_name").and_then(Json::as_str).map(str::to_string);
        let asset_url = j
            .get("asset_url")
            .and_then(Json::as_str)
            .filter(|u| is_trusted_release_url(u))
            .map(str::to_string);
        let asset_size = j.get("asset_size").and_then(Json::as_f64).filter(|v| *v > 0.0).map(|v| v as u64);
        let trusted = |key: &str| j.get(key).and_then(Json::as_str).filter(|u| is_trusted_release_url(u)).map(str::to_string);
        let checksums_url = trusted("checksums_url");
        let signature_url = trusted("signature_url");
        let notes = j.get("notes").and_then(Json::as_str).unwrap_or("").chars().take(2400).collect();
        Some(ReleaseInfo { version, tag, html_url, asset_name, asset_url, asset_size, checksums_url, signature_url, notes })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    pre: Vec<PreIdent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreIdent {
    Num(u64),
    Alpha(String),
}

impl Ord for PreIdent {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (PreIdent::Num(a), PreIdent::Num(b)) => a.cmp(b),
            // SemVer 2.0.0 §11.4.3: numeric identifiers always have lower precedence than non-numeric.
            (PreIdent::Num(_), PreIdent::Alpha(_)) => Ordering::Less,
            (PreIdent::Alpha(_), PreIdent::Num(_)) => Ordering::Greater,
            (PreIdent::Alpha(a), PreIdent::Alpha(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreIdent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                // SemVer 2.0.0 §11.3: a normal version has higher precedence than a pre-release version.
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.pre.iter().zip(other.pre.iter()) {
                        let c = a.cmp(b);
                        if c != Ordering::Equal {
                            return c;
                        }
                    }
                    self.pre.len().cmp(&other.pre.len())
                }
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_pre_ident(raw: &str) -> Vec<PreIdent> {
    // Split `rc1` into `[Alpha("rc"), Num(1)]` as well as dot-separated identifiers so
    // `0.3.0-rc10 > 0.3.0-rc2` and `0.3.0-rc.2 > 0.3.0-rc.1`.
    let mut out = Vec::new();
    for seg in raw.split('.').filter(|s| !s.is_empty()) {
        if let Ok(n) = seg.parse::<u64>() {
            out.push(PreIdent::Num(n));
        } else {
            let mut cur = String::new();
            let mut in_num: Option<bool> = None;
            for ch in seg.chars() {
                let d = ch.is_ascii_digit();
                if in_num.is_some_and(|prev| prev != d) && !cur.is_empty() {
                    if in_num == Some(true) {
                        if let Ok(n) = cur.parse::<u64>() {
                            out.push(PreIdent::Num(n));
                        } else {
                            out.push(PreIdent::Alpha(cur.to_ascii_lowercase()));
                        }
                    } else {
                        out.push(PreIdent::Alpha(cur.to_ascii_lowercase()));
                    }
                    cur.clear();
                }
                cur.push(ch);
                in_num = Some(d);
            }
            if !cur.is_empty() {
                if in_num == Some(true) {
                    if let Ok(n) = cur.parse::<u64>() {
                        out.push(PreIdent::Num(n));
                    } else {
                        out.push(PreIdent::Alpha(cur.to_ascii_lowercase()));
                    }
                } else {
                    out.push(PreIdent::Alpha(cur.to_ascii_lowercase()));
                }
            }
        }
    }
    out
}

fn parse_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    // Strip build metadata (+...) which does not affect precedence (SemVer §10).
    let no_build = trimmed.split('+').next().unwrap_or(trimmed);
    let (core, pre_str) = match no_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (no_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let pre = pre_str.map(parse_pre_ident).unwrap_or_default();
    Some(SemVer { major, minor, patch, pre })
}

/// True when `remote` is strictly newer than `current` under SemVer 2.0.0
/// (e.g. `"v0.3.0"` > `"0.3.0-rc1"` > `"0.2.0"`).
pub fn is_newer(remote: &str, current: &str) -> bool {
    match (parse_semver(remote), parse_semver(current)) {
        (Some(r), Some(c)) => r > c,
        _ => false,
    }
}

/// True when `url` is a trusted HTTPS GitHub release URL (rejecting `@` userinfo and non-GitHub hosts).
pub fn is_trusted_release_url(url: &str) -> bool {
    if !url.starts_with("https://") {
        return false;
    }
    let rest = &url["https://".len()..];
    let auth = rest.split(['/', '?', '#', '\\']).next().unwrap_or("");
    if auth.contains('@') || auth.is_empty() {
        return false;
    }
    let host = http::host_of(url);
    match host.as_str() {
        "github.com" => {
            let path = rest.split_once('/').map_or("", |(_, p)| p);
            path.starts_with("AbdullahAfifyKhalil/ModelDive/releases/")
        }
        "objects.githubusercontent.com" | "release-assets.githubusercontent.com" => true,
        _ => false,
    }
}

fn asset_matches_arch(name: &str, os: &str, arch: &str) -> bool {
    let low = name.to_ascii_lowercase();
    let has_arm = low.contains("arm64") || low.contains("aarch64");
    let has_x64 = low.contains("x86_64") || low.contains("x64") || low.contains("amd64") || low.contains("intel");
    let is_universal = low.contains("universal");
    if os == "macos" && is_universal {
        return matches!(arch, "aarch64" | "x86_64");
    }
    match arch {
        "aarch64" => has_arm || (!has_x64 && !has_arm && os == "macos"),
        "x86_64" => has_x64 || (!has_arm && !has_x64),
        _ => !has_arm && !has_x64,
    }
}

fn asset_matches_os_hint(name: &str, os: &str) -> bool {
    let low = name.to_ascii_lowercase();
    let other_os = match os {
        "macos" => low.contains("windows") || low.contains("win64") || low.contains("linux"),
        "windows" => low.contains("macos") || low.contains("darwin") || low.contains("linux"),
        "linux" => low.contains("macos") || low.contains("darwin") || low.contains("windows") || low.contains("win64"),
        _ => false,
    };
    !other_os
}

/// The kinds of release file to look for on `os`, best first. On the running system the kind that
/// updates this very copy comes first: offering an AppImage to a Debian package, or the installer
/// to the portable Windows folder, would leave the installed copy as it was.
fn preferred_files(os: &str) -> &'static [&'static str] {
    match os {
        "macos" => &[".dmg"],
        #[cfg(windows)]
        "windows" if portable_folder() => &[".zip", ".msi"],
        "windows" => &[".msi", ".zip"],
        #[cfg(all(unix, not(target_os = "macos")))]
        "linux" => linux::kind().assets(),
        #[cfg(not(all(unix, not(target_os = "macos"))))]
        "linux" => &[".AppImage", ".deb", ".tar.gz"],
        _ => &[],
    }
}

/// The portable folder rather than the installed program: outside Program Files, in a folder
/// this user can write to.
#[cfg(windows)]
fn portable_folder() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let installed = ["ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"].iter().filter_map(std::env::var_os).any(|d| exe.starts_with(d));
    !installed && exe.parent().is_some_and(is_dir_writable)
}

/// Pick the preferred ready-to-install desktop artifact for `(os, arch)`.
pub fn select_asset_for_os_arch(assets: &[Json], os: &str, arch: &str) -> Option<(String, String, Option<u64>)> {
    select_asset(assets, os, arch, preferred_files(os))
}

fn select_asset(assets: &[Json], os: &str, arch: &str, prefs: &[&str]) -> Option<(String, String, Option<u64>)> {
    let items: Vec<(String, String, Option<u64>)> = assets
        .iter()
        .filter_map(|a| {
            let name = a.get("name")?.as_str()?.to_string();
            let url = a.get("browser_download_url")?.as_str()?.to_string();
            let size = a.get("size").and_then(Json::as_f64).filter(|v| *v > 0.0).map(|v| v as u64);
            Some((name, url, size))
        })
        .collect();
    // First pass: exact arch match (or macOS universal).
    for ext in prefs {
        if let Some(hit) = items.iter().find(|(n, _, _)| {
            n.to_ascii_lowercase().ends_with(&ext.to_ascii_lowercase())
                && asset_matches_os_hint(n, os)
                && asset_matches_arch(n, os, arch)
        }) {
            return Some(hit.clone());
        }
    }
    None
}

/// Pick the preferred ready-to-install desktop artifact for `os` matching the running CPU architecture.
pub fn select_asset_for_os(assets: &[Json], os: &str) -> Option<(String, String)> {
    select_asset_for_os_arch(assets, os, std::env::consts::ARCH).map(|(n, u, _)| (n, u))
}

pub fn select_asset_for_platform(assets: &[Json]) -> Option<(String, String, Option<u64>)> {
    select_asset_for_os_arch(assets, std::env::consts::OS, std::env::consts::ARCH)
}

fn find_asset_url(assets: &[Json], wanted: &str) -> Option<String> {
    assets.iter().find_map(|a| {
        let name = a.get("name")?.as_str()?;
        if name.eq_ignore_ascii_case(wanted) {
            a.get("browser_download_url")?.as_str().map(String::from)
        } else {
            None
        }
    })
}

/// Time (seconds) between automatic checks against GitHub Releases, counted across restarts.
pub const AUTO_CHECK_SECS: u64 = 24 * 3600;

/// How soon (seconds) an automatic check that got no answer may be tried again.
pub const AUTO_RETRY_SECS: u64 = 3600;

fn cache_path() -> PathBuf {
    crate::settings::dir().join("release_cache.json")
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Default)]
struct ReleaseCache {
    etag: Option<String>,
    /// The last check GitHub answered, and the last automatic one started.
    checked_at: u64,
    attempted_at: u64,
    release: Option<ReleaseInfo>,
}

impl ReleaseCache {
    /// True when an automatic check is due. A time in the future means the clock was set back, so
    /// it does not hold a check off.
    fn due(&self, now: u64) -> bool {
        let passed = |since: u64, wait: u64| since > now || now - since >= wait;
        passed(self.checked_at, AUTO_CHECK_SECS) && passed(self.attempted_at, AUTO_RETRY_SECS)
    }
}

fn load_cache() -> ReleaseCache {
    let Ok(text) = std::fs::read_to_string(cache_path()) else {
        return ReleaseCache::default();
    };
    let Ok(j) = Json::parse(&text) else {
        return ReleaseCache::default();
    };
    let etag = j
        .get("etag")
        .and_then(Json::as_str)
        .filter(|e| !e.is_empty() && e.len() <= 256 && !e.contains(['\r', '\n', '\0']))
        .map(str::to_string);
    let time = |key: &str| j.get(key).and_then(Json::as_f64).filter(|v| *v >= 0.0).map(|v| v as u64).unwrap_or(0);
    let release = j.get("release").and_then(ReleaseInfo::from_json);
    // Versions before 0.3.13 did not record the signature, and a 304 answer would keep it that way.
    let etag = etag.filter(|_| release.as_ref().is_none_or(|r| r.signature_url.is_some()));
    // Another copy of the app may have noted the file that updates it (an AppImage beside a Debian
    // package share this folder): ask again for the one that updates this copy.
    let best = preferred_files(std::env::consts::OS).first();
    let ours = release.as_ref().and_then(|r| r.asset_name.as_deref()).is_none_or(|n| best.is_some_and(|b| n.to_ascii_lowercase().ends_with(&b.to_ascii_lowercase())));
    if !ours {
        return ReleaseCache { etag: None, checked_at: 0, attempted_at: time("attempted_at"), release: None };
    }
    ReleaseCache { etag, checked_at: time("checked_at"), attempted_at: time("attempted_at"), release }
}

fn save_cache(cache: &ReleaseCache) {
    let mut j = Json::object();
    if let Some(etag) = &cache.etag {
        j.insert("etag", etag.clone());
    }
    j.insert("checked_at", cache.checked_at as i64);
    j.insert("attempted_at", cache.attempted_at as i64);
    if let Some(rel) = &cache.release {
        j.insert("release", rel.to_json());
    }
    let p = cache_path();
    let _ = modeldive_core::map::atomic_write(&p, j.to_pretty().as_bytes());
}

/// Immediately return a cached newer GitHub release on startup (so the Update button appears on
/// Frame 1 even before the network round-trip finishes). Auto-clears once the user has upgraded.
pub fn load_cached_update() -> Option<ReleaseInfo> {
    let mut cache = load_cache();
    if let Some(rel) = &cache.release {
        if is_newer(&rel.version, env!("CARGO_PKG_VERSION")) {
            return Some(rel.clone());
        }
        cache.release = None;
        save_cache(&cache);
    }
    None
}

/// True when the daily automatic check is due (at launch, or while the app stays open).
pub fn should_auto_check() -> bool {
    if modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some() {
        return false;
    }
    load_cache().due(unix_now())
}

/// Parse GitHub `/releases/latest` JSON into a `ReleaseInfo` if strictly newer than `current_ver`.
pub fn parse_release_response(text: &str, current_ver: &str) -> Result<Option<ReleaseInfo>, String> {
    let j = Json::parse(text).map_err(|e| format!("Invalid release metadata: {e}"))?;
    let tag = j.get("tag_name").and_then(Json::as_str).unwrap_or("").trim().to_string();
    if tag.is_empty() {
        return Ok(None);
    }
    let version = tag.trim_start_matches(['v', 'V']).to_string();
    if !is_newer(&version, current_ver) {
        return Ok(None);
    }
    let html_url = j
        .get("html_url")
        .and_then(Json::as_str)
        .filter(|u| u.starts_with("https://github.com/AbdullahAfifyKhalil/ModelDive/"))
        .unwrap_or(RELEASES_PAGE)
        .to_string();
    let assets = j.get("assets").and_then(Json::as_array).unwrap_or(&[]);
    let (asset_name, asset_url, asset_size) = match select_asset_for_platform(assets) {
        Some((n, u, sz)) => (Some(n), Some(u), sz),
        None => (None, None, None),
    };
    let checksums_url = find_asset_url(assets, "SHA256SUMS.txt");
    let signature_url = find_asset_url(assets, "SHA256SUMS.txt.sig");
    let notes = j.get("body").and_then(Json::as_str).unwrap_or("").chars().take(2400).collect();
    Ok(Some(ReleaseInfo { version, tag, html_url, asset_name, asset_url, asset_size, checksums_url, signature_url, notes }))
}

fn check_latest_inner(use_etag: bool) -> Result<Option<ReleaseInfo>, String> {
    if modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some() {
        return Err("Offline mode is enabled".into());
    }
    let mut cache = load_cache();
    let mut req = http::Get::new(RELEASES_API);
    req.accept_json = true;
    req.max_time = 20;
    if use_etag {
        req.if_none_match = cache.etag.clone();
    }
    let resp = match http::get(&req) {
        Ok(r) => r,
        Err(modeldive_core::remote::RemoteError::Unauthorized(msg))
            if msg.to_ascii_lowercase().contains("rate limit") =>
        {
            return Err("GitHub API rate limit reached — try again later.".into());
        }
        Err(e) => return Err(e.to_string()),
    };
    if resp.status == 304 {
        cache.checked_at = unix_now();
        let found = cache.release.clone().filter(|r| is_newer(&r.version, env!("CARGO_PKG_VERSION")));
        if found.is_none() {
            cache.release = None;
        }
        save_cache(&cache);
        return Ok(found);
    }
    if resp.status != 200 {
        return Err(format!("GitHub API returned HTTP {}", resp.status));
    }
    let text = String::from_utf8_lossy(&resp.body);
    let found = parse_release_response(&text, env!("CARGO_PKG_VERSION"))?;
    cache.etag = resp.header("etag").map(str::to_string).or(cache.etag);
    cache.checked_at = unix_now();
    cache.release = found.clone();
    save_cache(&cache);
    Ok(found)
}

/// The automatic daily check against GitHub Releases (uses `If-None-Match`, so an unchanged
/// release costs an empty `304 Not Modified`).
pub fn check_latest_conditional() -> Result<Option<ReleaseInfo>, String> {
    let mut cache = load_cache();
    cache.attempted_at = unix_now();
    save_cache(&cache);
    check_latest_inner(true)
}

/// Fresh manual check against GitHub Releases for a version newer than `env!("CARGO_PKG_VERSION")`.
/// Returns `Ok(Some(info))` when an update is available, or `Ok(None)` when already up to date.
pub fn check_latest() -> Result<Option<ReleaseInfo>, String> {
    check_latest_inner(false)
}

/// Private `0700` staging directory inside ModelDive's settings folder (never shared `/tmp`).
fn update_dir() -> Result<PathBuf, String> {
    let dir = crate::settings::dir().join("updates");
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create update folder: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("Could not secure update folder: {e}"))?;
    }
    Ok(dir)
}

fn expected_sha256(sums_text: &str, asset_name: &str) -> Option<String> {
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(digest) = parts.next() else { continue };
        let Some(raw_name) = parts.next() else { continue };
        let name = raw_name.trim_start_matches('*');
        let base = Path::new(name).file_name().and_then(|n| n.to_str()).unwrap_or(name);
        if base == asset_name && digest.len() == 64 && digest.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(digest.to_ascii_lowercase());
        }
    }
    None
}

/// True when `asset` is an installer of exactly `version`, by the names the packaging scripts give
/// (`ModelDive-0.3.12-macos-universal.dmg`, `modeldive_0.3.12_amd64.deb`).
fn asset_is_version(asset: &str, version: &str) -> bool {
    let rest = ["ModelDive-", "modeldive_"]
        .iter()
        .find_map(|p| asset.strip_prefix(p)?.strip_prefix(version))
        .and_then(|r| r.strip_prefix(['-', '_']));
    // The platform must come next, so 0.4.0 does not match a file of 0.4.0-rc1.
    const PLATFORMS: [&str; 8] = ["macos", "windows", "linux", "x86_64", "x64", "amd64", "aarch64", "arm64"];
    !version.is_empty() && rest.is_some_and(|r| PLATFORMS.iter().any(|p| r.starts_with(p)))
}

/// The SHA-256 that a genuine release of `version` lists for `asset`. Nothing in `sums` is looked
/// at before its signature checks out. The signature says only that some release was signed, so the
/// file name, which carries the version, ties it to this one: the signed list of an older release
/// has no entry for a newer version's installer.
fn signed_sha256(sums: &[u8], signature: &[u8], asset: &str, version: &str) -> Result<String, String> {
    let key = ed25519::public_key_from_pem(RELEASE_KEY_PEM).ok_or("The built-in release key is unreadable; refusing unverified update.")?;
    if !ed25519::verify(&key, sums, signature) {
        return Err("SHA256SUMS.txt is not signed by the ModelDive release key; refusing this update.".into());
    }
    if !asset_is_version(asset, version) {
        return Err(format!("{asset} is not an installer for version {version}; refusing this update."));
    }
    expected_sha256(&String::from_utf8_lossy(sums), asset)
        .ok_or_else(|| format!("No SHA-256 entry for {asset} in SHA256SUMS.txt; refusing unverified update."))
}

fn fetch_small(url: &str, what: &str) -> Result<Vec<u8>, String> {
    let mut req = http::Get::new(url);
    req.max_time = 20;
    let resp = http::get(&req).map_err(|e| format!("Could not fetch {what}: {e}"))?;
    if resp.status != 200 {
        return Err(format!("Could not fetch {what} (HTTP {})", resp.status));
    }
    Ok(resp.body)
}

/// Download the platform installer for `info` into a private `0700` directory, verify it against
/// the signed `SHA256SUMS.txt` (fail-closed), and return the verified local file path.
pub fn download_and_verify(info: &ReleaseInfo, progress: &Progress) -> Result<PathBuf, String> {
    if progress.cancelled() {
        return Err("Cancelled".into());
    }
    let (Some(name), Some(url)) = (&info.asset_name, &info.asset_url) else {
        return Err("No installer artifact found for this operating system and architecture; open the releases page instead.".into());
    };
    if !is_trusted_release_url(url) {
        return Err("Refused untrusted release download URL".into());
    }
    let sums_url = info
        .checksums_url
        .as_deref()
        .ok_or_else(|| "Release is missing SHA256SUMS.txt; refusing unverified update.".to_string())?;
    if !is_trusted_release_url(sums_url) {
        return Err("Refused untrusted SHA256SUMS.txt URL".into());
    }
    let sig_url = info
        .signature_url
        .as_deref()
        .ok_or_else(|| "Release is missing SHA256SUMS.txt.sig; refusing unsigned update.".to_string())?;
    if !is_trusted_release_url(sig_url) {
        return Err("Refused untrusted SHA256SUMS.txt.sig URL".into());
    }
    if !is_newer(&info.version, env!("CARGO_PKG_VERSION")) {
        return Err(format!("Version {} is not newer than this one; refusing this update.", info.version));
    }

    // Sanitize asset filename to basename only (prevents any path traversal).
    let clean_name = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && !n.contains("..") && !n.contains(['/', '\\', '\0']))
        .ok_or_else(|| "Invalid release filename".to_string())?;

    let dir = update_dir()?;
    let dest = dir.join(clean_name);
    let part = dir.join(format!("{clean_name}.{}.incomplete", std::process::id()));
    let _ = std::fs::remove_file(&part);

    // The signed checksums come first (fail-closed before spending bandwidth on the binary).
    progress.set(0.02, "Checking the release signature…");
    let sums = fetch_small(sums_url, "SHA256SUMS.txt")?;
    let signature = fetch_small(sig_url, "SHA256SUMS.txt.sig")?;
    if progress.cancelled() {
        return Err("Cancelled".into());
    }
    let want_sha = signed_sha256(&sums, &signature, clean_name, &info.version)?;

    let expected_size = info.asset_size.unwrap_or(0);
    progress.set(0.05, format!("Downloading {clean_name}…"));
    let dl_res = http::download_with_progress(url, None, &part, clean_name, expected_size, &|got| {
        if progress.cancelled() {
            return;
        }
        let mb = got as f64 / (1024.0 * 1024.0);
        let frac = if expected_size > 0 {
            0.05 + 0.80 * (got as f64 / expected_size as f64).clamp(0.0, 1.0) as f32
        } else {
            0.05 + 0.75 * (1.0 - 1.0 / (1.0 + mb / 25.0)) as f32
        };
        let label = if expected_size > 0 {
            let tot_mb = expected_size as f64 / (1024.0 * 1024.0);
            format!("Downloading {clean_name} ({mb:.1} / {tot_mb:.1} MB)…")
        } else {
            format!("Downloading {clean_name} ({mb:.1} MB)…")
        };
        progress.set(frac, label);
    });
    if let Err(e) = dl_res {
        let _ = std::fs::remove_file(&part);
        return Err(if progress.cancelled() { "Cancelled".into() } else { e.to_string() });
    }
    if progress.cancelled() {
        let _ = std::fs::remove_file(&part);
        return Err("Cancelled".into());
    }

    progress.set(0.87, "Verifying SHA-256 checksum…");
    let actual = match hash::file(&part, &mut |_| !progress.cancelled()) {
        Ok(Some(digest)) => digest,
        Ok(None) => {
            let _ = std::fs::remove_file(&part);
            return Err("Cancelled".into());
        }
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            return Err(format!("Could not verify SHA-256 checksum: {e}"));
        }
    };
    if actual != want_sha {
        let _ = std::fs::remove_file(&part);
        return Err(format!("Checksum mismatch for {clean_name} (expected {want_sha}, got {actual})"));
    }

    modeldive_core::map::atomic_replace(&part, &dest).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        e.to_string()
    })?;
    progress.set(1.0, format!("Verified {clean_name}"));
    Ok(dest)
}

/// Given a running executable path, return the enclosing `.app` bundle directory if it matches
/// `.../Something.app/Contents/MacOS/<binary>`.
pub fn detect_app_bundle_path(exe: &Path) -> Option<PathBuf> {
    let macos_dir = exe.parent()?;
    if macos_dir.file_name()?.to_str()? != "MacOS" {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name()?.to_str()? != "Contents" {
        return None;
    }
    let app_dir = contents_dir.parent()?;
    let ext = app_dir.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("app") {
        Some(app_dir.to_path_buf())
    } else {
        None
    }
}

#[cfg(any(target_os = "macos", test))]
fn parse_hdiutil_mount_point(stdout: &str) -> Option<PathBuf> {
    for line in stdout.lines().rev() {
        let candidate = line.rsplit('\t').next()?.trim();
        if candidate.starts_with('/') && !candidate.starts_with("/dev/") {
            return Some(PathBuf::from(candidate));
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn read_bundle_executable(app_bundle: &Path) -> String {
    let plist = app_bundle.join("Contents/Info.plist");
    if let Ok(text) = std::fs::read_to_string(&plist) {
        if let Some(pos) = text.find("<key>CFBundleExecutable</key>") {
            let after = &text[pos + "<key>CFBundleExecutable</key>".len()..];
            if let Some(s) = after.find("<string>") {
                let val_start = s + "<string>".len();
                if let Some(e) = after[val_start..].find("</string>") {
                    let name = after[val_start..val_start + e].trim();
                    if !name.is_empty() && !name.contains(['/', '\\', '\0']) && !name.contains("..") {
                        return name.to_string();
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(out) = Command::new("/usr/bin/plutil")
        .args(["-extract", "CFBundleExecutable", "raw", "-o", "-"])
        .arg(&plist)
        .output()
    {
        if out.status.success() {
            let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !name.is_empty() && !name.contains(['/', '\\', '\0']) && !name.contains("..") {
                return name;
            }
        }
    }
    "modeldive".to_string()
}

/// The `codesign` requirement for a build made with an Apple Developer Team ID. CI passes the
/// variable even when the secret behind it is not set, so a blank one means "no team".
#[cfg(any(target_os = "macos", test))]
fn team_requirement(team_id: Option<&str>) -> Option<String> {
    let team_id = team_id.map(str::trim).filter(|t| !t.is_empty())?;
    Some(format!("=anchor apple generic and certificate leaf[subject.OU]=\"{team_id}\""))
}

#[cfg(target_os = "macos")]
struct MountGuard(Option<PathBuf>);

#[cfg(target_os = "macos")]
impl MountGuard {
    fn detach_now(&mut self) {
        if let Some(mp) = self.0.take() {
            let ok = Command::new("/usr/bin/hdiutil")
                .args(["detach", "-quiet"])
                .arg(&mp)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if !ok {
                let _ = Command::new("/usr/bin/hdiutil")
                    .args(["detach", "-force", "-quiet"])
                    .arg(&mp)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for MountGuard {
    fn drop(&mut self) {
        self.detach_now();
    }
}

fn is_dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(format!(".modeldive-update-probe-{}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Where the new app goes: over the running one, or into an Applications folder when that one
/// cannot be replaced (started from the disk image, from a quarantined download macOS runs from a
/// hidden read-only place, or installed by another account).
#[cfg(target_os = "macos")]
fn mac_target(app: &Path) -> Option<PathBuf> {
    if app.is_dir() && app.parent().is_some_and(is_dir_writable) {
        return Some(app.to_path_buf());
    }
    let shared = Path::new("/Applications/ModelDive.app");
    let replaceable = |p: &Path| !p.exists() || is_dir_writable(p);
    if is_dir_writable(Path::new("/Applications")) && replaceable(shared) {
        return Some(shared.to_path_buf());
    }
    let own = PathBuf::from(std::env::var_os("HOME")?).join("Applications");
    std::fs::create_dir_all(&own).ok()?;
    Some(own.join("ModelDive.app"))
}

/// Install a verified release package seamlessly in-place when running from a writable
/// installed app bundle (macOS `.dmg` -> `.app`, Linux `.AppImage`, Windows `.msi`/`.zip`),
/// or open the downloaded installer directly otherwise.
pub fn install_and_restart(downloaded: &Path) -> Result<InstallOutcome, String> {
    if !downloaded.exists() {
        return Err("Downloaded installer file was not found".into());
    }

    #[cfg(target_os = "macos")]
    {
        use std::os::unix::process::CommandExt;

        let is_dmg = downloaded
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("dmg"));
        let target_app = is_dmg
            .then(|| std::env::current_exe().ok().and_then(|exe| detect_app_bundle_path(&exe)))
            .flatten()
            .and_then(|app| mac_target(&app));

        if let Some(target_app) = target_app {
            let mnt_root = update_dir()?.join("mounts");
            std::fs::create_dir_all(&mnt_root).map_err(|e| format!("Could not create mount folder: {e}"))?;
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&mnt_root, std::fs::Permissions::from_mode(0o700));
            }
            let attach = Command::new("/usr/bin/hdiutil")
                .args(["attach", "-nobrowse", "-readonly", "-mountrandom"])
                .arg(&mnt_root)
                .arg(downloaded)
                .output()
                .map_err(|e| format!("Could not launch hdiutil: {e}"))?;
            if !attach.status.success() {
                let err = String::from_utf8_lossy(&attach.stderr).trim().to_string();
                return Err(if err.is_empty() {
                    "Could not mount installer disk image".into()
                } else {
                    format!("Could not mount installer disk image: {err}")
                });
            }
            let stdout = String::from_utf8_lossy(&attach.stdout);
            let mount_point = parse_hdiutil_mount_point(&stdout)
                .ok_or_else(|| "Could not determine mounted disk image location".to_string())?;
            let mut mount_guard = MountGuard(Some(mount_point.clone()));

            let preferred = mount_point.join("ModelDive.app");
            let source_app = if preferred.is_dir() {
                preferred
            } else {
                std::fs::read_dir(&mount_point)
                    .ok()
                    .and_then(|entries| {
                        entries
                            .filter_map(|e| e.ok().map(|d| d.path()))
                            .find(|p| p.is_dir() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("app")))
                    })
                    .ok_or_else(|| "No ModelDive.app bundle found inside disk image".to_string())?
            };

            let parent = target_app.parent().ok_or_else(|| "Invalid target app bundle path".to_string())?;
            let bundle_name = target_app.file_name().and_then(|n| n.to_str()).unwrap_or("ModelDive.app");
            let staged = parent.join(format!(".{bundle_name}.new"));
            let backup = parent.join(format!(".{bundle_name}.bak"));
            let _ = std::fs::remove_dir_all(&staged);

            let ditto = Command::new("/usr/bin/ditto")
                .arg(&source_app)
                .arg(&staged)
                .output()
                .map_err(|e| {
                    let _ = std::fs::remove_dir_all(&staged);
                    format!("Could not stage updated app bundle: {e}")
                })?;
            // Detach the DMG immediately after copying out of it (also covered by RAII Drop).
            mount_guard.detach_now();

            if !ditto.status.success() {
                let _ = std::fs::remove_dir_all(&staged);
                let err = String::from_utf8_lossy(&ditto.stderr).trim().to_string();
                return Err(if err.is_empty() {
                    "Could not copy updated app bundle".into()
                } else {
                    format!("Could not copy updated app bundle: {err}")
                });
            }

            let exec_name = read_bundle_executable(&staged);
            if !staged.join("Contents/MacOS").join(&exec_name).is_file() {
                let _ = std::fs::remove_dir_all(&staged);
                return Err(format!("Staged app bundle is missing Contents/MacOS/{exec_name}"));
            }

            // Verify the staged app bundle's macOS code signature before replacing the installed app.
            // When built with an Apple Developer Team ID (`MODELDIVE_APPLE_TEAM_ID`), also enforce
            // the designated requirement so ad-hoc or third-party signatures are rejected.
            let mut cs = Command::new("/usr/bin/codesign");
            cs.args(["--verify", "--deep", "--strict"]);
            if let Some(requirement) = team_requirement(option_env!("MODELDIVE_APPLE_TEAM_ID")) {
                cs.arg("-R").arg(requirement);
            }
            let verify = cs
                .arg(&staged)
                .output()
                .map_err(|e| {
                    let _ = std::fs::remove_dir_all(&staged);
                    format!("Could not run codesign verification: {e}")
                })?;
            if !verify.status.success() {
                let _ = std::fs::remove_dir_all(&staged);
                let err = String::from_utf8_lossy(&verify.stderr).trim().to_string();
                return Err(if err.is_empty() {
                    "Updated app bundle failed macOS code signature verification".into()
                } else {
                    format!("Updated app bundle failed code signature verification: {err}")
                });
            }

            // Swap target -> backup, staged -> target, launch new app, and keep backup until
            // relaunch is verified (rolling back automatically if launch fails).
            let script = r#"trap '' HUP
pid="$1"
target="$2"
staged="$3"
backup="$4"
exec_name="$5"
i=0
while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 200 ]; do
    sleep 0.1
    i=$((i + 1))
done
rm -rf "$backup"
[ -e "$target" ] || mkdir -p "$target"
if mv "$target" "$backup"; then
    if mv "$staged" "$target"; then
        if /usr/bin/open -n "$target"; then
            sleep 2
            if ps -axo args= | grep -F -q -- "$target/Contents/MacOS/$exec_name"; then
                rm -rf "$backup"
            else
                rm -rf "$target"
                mv "$backup" "$target" 2>/dev/null || true
                /usr/bin/open -n "$target" 2>/dev/null || true
            fi
        else
            rm -rf "$target"
            mv "$backup" "$target" 2>/dev/null || true
        fi
    else
        mv "$backup" "$target" 2>/dev/null || true
        rm -rf "$staged"
    fi
else
    rm -rf "$staged"
fi"#;
            let spawn_res = Command::new("/bin/sh")
                .arg("-c")
                .arg(script)
                .arg("modeldive-updater")
                .arg(std::process::id().to_string())
                .arg(&target_app)
                .arg(&staged)
                .arg(&backup)
                .arg(&exec_name)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .process_group(0)
                .spawn();
            if let Err(e) = spawn_res {
                let _ = std::fs::remove_dir_all(&staged);
                return Err(format!("Could not launch updater helper: {e}"));
            }
            return Ok(InstallOutcome::RestartNow);
        }

        Command::new("/usr/bin/open")
            .arg(downloaded)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open installer: {e}"))?;
        Ok(InstallOutcome::OpenedInstaller(downloaded.to_path_buf()))
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let ext = downloaded
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let cur_exe = std::env::current_exe().unwrap_or_default();

        if ext == "msi" {
            // When built as an Authenticode-signed official release (`MODELDIVE_REQUIRE_AUTHENTICODE=1`),
            // verify the downloaded MSI's Authenticode signature before invoking msiexec.
            if option_env!("MODELDIVE_REQUIRE_AUTHENTICODE").is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
                let sig_check = Command::new("powershell.exe")
                    .args([
                        "-NoProfile",
                        "-NonInteractive",
                        "-WindowStyle",
                        "Hidden",
                        "-Command",
                        "if ((Get-AuthenticodeSignature -LiteralPath $env:MD_UPD_INSTALLER).Status -ne 'Valid') { exit 1 }",
                    ])
                    .env("MD_UPD_INSTALLER", downloaded)
                    .creation_flags(CREATE_NO_WINDOW)
                    .status()
                    .map_err(|e| format!("Could not verify Windows Authenticode signature: {e}"))?;
                if !sig_check.success() {
                    return Err("Downloaded MSI failed Windows Authenticode signature verification".into());
                }
            }
            // The app always comes back: the new one, or the old one when the installation was refused.
            // Pass all dynamic paths/PID via environment variables (zero string interpolation or cmd.exe).
            let ps = r#"$ErrorActionPreference='SilentlyContinue'; Wait-Process -Id ([int]$env:MD_UPD_PID) -Timeout 30; $p = Start-Process -FilePath 'msiexec.exe' -ArgumentList @('/i', $env:MD_UPD_INSTALLER, '/passive') -Wait -PassThru; $exe = Join-Path $env:ProgramFiles 'ModelDive\modeldive.exe'; if (-not ($p -and ($p.ExitCode -eq 0 -or $p.ExitCode -eq 3010) -and (Test-Path -LiteralPath $exe))) { $exe = $env:MD_UPD_EXE }; if ($exe -and (Test-Path -LiteralPath $exe)) { Start-Process -FilePath $exe }"#;
            Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps])
                .env("MD_UPD_PID", std::process::id().to_string())
                .env("MD_UPD_INSTALLER", downloaded)
                .env("MD_UPD_EXE", &cur_exe)
                .creation_flags(CREATE_NO_WINDOW)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Could not launch Windows Installer helper: {e}"))?;
            return Ok(InstallOutcome::RestartNow);
        }

        if ext == "zip" {
            let exe_dir = cur_exe.parent().map(Path::to_path_buf).unwrap_or_default();
            let ps = r#"$ErrorActionPreference='Stop'; try { Wait-Process -Id ([int]$env:MD_UPD_PID) -Timeout 30 -ErrorAction SilentlyContinue; $tmp = Join-Path $env:MD_UPD_DIR ('.update-' + $env:MD_UPD_PID); if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }; Expand-Archive -LiteralPath $env:MD_UPD_INSTALLER -DestinationPath $tmp -Force; $srcExe = Get-ChildItem -LiteralPath $tmp -Filter 'modeldive.exe' -Recurse | Select-Object -First 1; if ($srcExe) { $bak = $env:MD_UPD_EXE + '.bak'; if (Test-Path -LiteralPath $bak) { Remove-Item -LiteralPath $bak -Force }; Move-Item -LiteralPath $env:MD_UPD_EXE -Destination $bak -Force; try { Copy-Item -LiteralPath $srcExe.FullName -Destination $env:MD_UPD_EXE -Force; Start-Process -FilePath $env:MD_UPD_EXE; Remove-Item -LiteralPath $bak -Force -ErrorAction SilentlyContinue } catch { if (Test-Path -LiteralPath $bak) { Move-Item -LiteralPath $bak -Destination $env:MD_UPD_EXE -Force } } }; Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } catch {}"#;
            Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps])
                .env("MD_UPD_PID", std::process::id().to_string())
                .env("MD_UPD_INSTALLER", downloaded)
                .env("MD_UPD_EXE", &cur_exe)
                .env("MD_UPD_DIR", &exe_dir)
                .creation_flags(CREATE_NO_WINDOW)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Could not launch Windows ZIP updater: {e}"))?;
            return Ok(InstallOutcome::RestartNow);
        }

        // Open other verified installer via PowerShell Start-Process with env var (no cmd /C start).
        Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", "Start-Process -FilePath $env:MD_UPD_INSTALLER"])
            .env("MD_UPD_INSTALLER", downloaded)
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open installer: {e}"))?;
        Ok(InstallOutcome::OpenedInstaller(downloaded.to_path_buf()))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let name = downloaded.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let version = version_in_name(name).ok_or("The update's file name carries no version")?;
        linux::install(downloaded, &version, linux::kind(), linux::Places::for_user().as_ref(), &update_dir()?.join("unpacked"))?;
        Ok(InstallOutcome::RestartNow)
    }
}

/// `0.4.0-rc1` in `ModelDive-0.4.0-rc1-linux-x86_64.tar.gz`, `0.4.0` in `modeldive_0.4.0_amd64.deb`.
#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn version_in_name(name: &str) -> Option<String> {
    let rest = ["ModelDive-", "modeldive_"].iter().find_map(|p| name.strip_prefix(p))?;
    (1..rest.len()).filter(|&i| rest.is_char_boundary(i)).map(|i| &rest[..i]).find(|v| parse_semver(v).is_some() && asset_is_version(name, v)).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    #[test]
    fn semver_comparison_handles_v_prefix_and_prereleases() {
        assert!(is_newer("v0.3.0", "0.2.0"));
        assert!(is_newer("0.2.1", "0.2.0"));
        assert!(is_newer("1.0.0", "0.9.9"));
        assert!(!is_newer("v0.2.0", "0.2.0"));
        assert!(!is_newer("0.1.9", "0.2.0"));
        assert!(is_newer("v0.3.0-rc1", "0.2.0"));
        // SemVer 2.0.0 prerelease precedence: final > prerelease, rc10 > rc2 > rc1 > beta.
        assert!(is_newer("0.3.0", "0.3.0-rc1"));
        assert!(!is_newer("0.3.0-rc1", "0.3.0"));
        assert!(is_newer("0.3.0-rc2", "0.3.0-rc1"));
        assert!(is_newer("0.3.0-rc10", "0.3.0-rc2"));
        assert!(is_newer("0.3.0-rc1", "0.3.0-beta.2"));
        assert!(!is_newer("0.3.0+build5", "0.3.0"));
    }

    #[test]
    fn selects_correct_installer_per_os_and_arch() {
        let assets = vec![
            obj! { "name" => "ModelDive-0.3.0-macos-universal.dmg", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/mac.dmg", "size" => 42_000_000i64 },
            obj! { "name" => "ModelDive-0.3.0-windows-x64.msi", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/win.msi" },
            obj! { "name" => "ModelDive-0.3.0-windows-arm64.msi", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/win-arm64.msi" },
            obj! { "name" => "ModelDive-0.3.0-windows-x64.zip", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/win.zip" },
            obj! { "name" => "ModelDive-0.3.0-linux-x64.AppImage", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/linux-x64.AppImage" },
            obj! { "name" => "ModelDive-0.3.0-linux-arm64.AppImage", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/linux-arm64.AppImage" },
            obj! { "name" => "SHA256SUMS.txt", "browser_download_url" => "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/SHA256SUMS.txt" },
        ];
        assert_eq!(select_asset_for_os_arch(&assets, "macos", "aarch64").unwrap().0, "ModelDive-0.3.0-macos-universal.dmg");
        assert_eq!(select_asset_for_os_arch(&assets, "macos", "x86_64").unwrap().0, "ModelDive-0.3.0-macos-universal.dmg");
        assert_eq!(select_asset(&assets, "windows", "x86_64", &[".msi", ".zip"]).unwrap().0, "ModelDive-0.3.0-windows-x64.msi");
        assert_eq!(select_asset(&assets, "windows", "aarch64", &[".msi", ".zip"]).unwrap().0, "ModelDive-0.3.0-windows-arm64.msi");
        assert_eq!(select_asset(&assets, "windows", "x86_64", &[".zip", ".msi"]).unwrap().0, "ModelDive-0.3.0-windows-x64.zip");
        assert_eq!(select_asset_for_os_arch(&assets, "linux", "x86_64").unwrap().0, "ModelDive-0.3.0-linux-x64.AppImage");
        assert_eq!(select_asset_for_os_arch(&assets, "linux", "aarch64").unwrap().0, "ModelDive-0.3.0-linux-arm64.AppImage");
        assert_eq!(find_asset_url(&assets, "SHA256SUMS.txt").as_deref(), Some("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/SHA256SUMS.txt"));
    }

    #[test]
    fn a_debian_copy_is_offered_the_debian_package() {
        let file = |n: &str| obj! { "name" => n, "browser_download_url" => format!("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.4.0/{n}") };
        let assets = vec![file("ModelDive-0.4.0-x86_64.AppImage"), file("modeldive_0.4.0_amd64.deb"), file("modeldive_0.4.0_arm64.deb"), file("ModelDive-0.4.0-linux-x86_64.tar.gz"), file("ModelDive-0.4.0-linux-aarch64.tar.gz")];
        let pick = |arch, prefs: &[&str]| select_asset(&assets, "linux", arch, prefs).unwrap().0;
        assert_eq!(pick("x86_64", &[".deb", ".tar.gz"]), "modeldive_0.4.0_amd64.deb");
        assert_eq!(pick("aarch64", &[".deb", ".tar.gz"]), "modeldive_0.4.0_arm64.deb");
        assert_eq!(pick("x86_64", &[".AppImage", ".tar.gz"]), "ModelDive-0.4.0-x86_64.AppImage");
        assert_eq!(pick("aarch64", &[".AppImage", ".tar.gz"]), "ModelDive-0.4.0-linux-aarch64.tar.gz");
        for (name, v) in [("modeldive_0.4.14_amd64.deb", "0.4.14"), ("ModelDive-0.4.14-x86_64.AppImage", "0.4.14"), ("ModelDive-0.4.0-rc1-linux-x86_64.tar.gz", "0.4.0-rc1")] {
            assert_eq!(version_in_name(name).as_deref(), Some(v));
        }
        assert_eq!(version_in_name("setup.deb"), None);
    }

    #[test]
    fn parses_sha256sums_lines_with_blank_lines_and_comments() {
        let digest = "a".repeat(64);
        let sums = format!("\n# release checksums\n\n{digest}  *ModelDive-0.3.0-macos-universal.dmg\n\n");
        assert_eq!(expected_sha256(&sums, "ModelDive-0.3.0-macos-universal.dmg").as_deref(), Some(digest.as_str()));
        assert_eq!(expected_sha256(&sums, "other.dmg"), None);
    }

    #[test]
    fn validates_trusted_github_urls_and_fails_closed_without_checksums() {
        assert!(is_trusted_release_url("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v0.3.0/SHA256SUMS.txt"));
        assert!(is_trusted_release_url("https://objects.githubusercontent.com/github-production-release-asset/foo"));
        assert!(!is_trusted_release_url("https://github.com/evil/repo/releases/download/v1/SHA256SUMS.txt"));
        assert!(!is_trusted_release_url("https://github.com@evil.example/AbdullahAfifyKhalil/ModelDive/releases/x"));
        assert!(!is_trusted_release_url("http://github.com/AbdullahAfifyKhalil/ModelDive/releases/x"));

        let missing_sums = ReleaseInfo {
            version: "9.9.9".into(),
            tag: "v9.9.9".into(),
            html_url: RELEASES_PAGE.into(),
            asset_name: Some("ModelDive-9.9.9-macos-universal.dmg".into()),
            asset_url: Some("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.9.9/ModelDive-9.9.9-macos-universal.dmg".into()),
            asset_size: None,
            checksums_url: None,
            signature_url: None,
            notes: String::new(),
        };
        let err = download_and_verify(&missing_sums, &Progress::default()).unwrap_err();
        assert!(err.contains("SHA256SUMS.txt"), "{err}");

        let url = |f: &str| Some(format!("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.9.9/{f}"));
        let unsigned = ReleaseInfo { checksums_url: url("SHA256SUMS.txt"), ..missing_sums };
        assert!(!unsigned.can_auto_install());
        let err = download_and_verify(&unsigned, &Progress::default()).unwrap_err();
        assert!(err.contains("SHA256SUMS.txt.sig"), "{err}");

        let old = ReleaseInfo { version: "0.0.1".into(), signature_url: url("SHA256SUMS.txt.sig"), ..unsigned };
        let err = download_and_verify(&old, &Progress::default()).unwrap_err();
        assert!(err.contains("not newer"), "{err}");
    }

    const SUMS: &[u8] = include_bytes!("../tests/fixtures/release-v0.3.12/SHA256SUMS.txt");
    const SIG: &[u8] = include_bytes!("../tests/fixtures/release-v0.3.12/SHA256SUMS.txt.sig");

    #[test]
    fn trusts_only_checksums_signed_by_the_release_key() {
        // The published v0.3.12 files.
        for asset in ["ModelDive-0.3.12-macos-universal.dmg", "ModelDive-0.3.12-windows-x64.msi", "ModelDive-0.3.12-x86_64.AppImage", "modeldive_0.3.12_amd64.deb"] {
            assert_eq!(signed_sha256(SUMS, SIG, asset, "0.3.12").unwrap(), expected_sha256(&String::from_utf8_lossy(SUMS), asset).unwrap());
        }
        let dmg = "ModelDive-0.3.12-macos-universal.dmg";
        let refused = |sums: &[u8], sig: &[u8]| signed_sha256(sums, sig, dmg, "0.3.12").unwrap_err().contains("not signed");
        let swapped = String::from_utf8_lossy(SUMS).replace("e6ec7502", "00000000");
        assert!(refused(swapped.as_bytes(), SIG));
        assert!(refused(SUMS, &SIG[..63]));
        assert!(refused(SUMS, &[]));
        assert!(refused(SUMS, b"<html>not found</html>"));
        assert!(refused(b"", SIG));
        let mut flipped = SIG.to_vec();
        flipped[40] ^= 1;
        assert!(refused(SUMS, &flipped));
    }

    #[test]
    fn an_old_signed_release_cannot_pose_as_a_newer_one() {
        // Its genuine installer offered under a newer tag, with or without renaming the file.
        let err = signed_sha256(SUMS, SIG, "ModelDive-0.3.12-macos-universal.dmg", "9.9.9").unwrap_err();
        assert!(err.contains("not an installer for version 9.9.9"), "{err}");
        let err = signed_sha256(SUMS, SIG, "ModelDive-9.9.9-macos-universal.dmg", "9.9.9").unwrap_err();
        assert!(err.contains("No SHA-256 entry"), "{err}");

        assert!(asset_is_version("ModelDive-0.4.0-rc1-linux-x86_64.tar.gz", "0.4.0-rc1"));
        assert!(!asset_is_version("ModelDive-0.4.0-rc1-linux-x86_64.tar.gz", "0.4.0"));
        assert!(!asset_is_version("ModelDive-0.3.12-windows-x64.msi", "0.3.1"));
        assert!(!asset_is_version("ModelDive-0.3.12-windows-x64.msi", ""));
        assert!(!asset_is_version("setup.msi", "0.3.12"));
    }

    #[test]
    fn a_blank_apple_team_is_no_requirement() {
        assert_eq!(team_requirement(None), None);
        assert_eq!(team_requirement(Some("")), None);
        assert_eq!(team_requirement(Some(" \n")), None);
        assert_eq!(team_requirement(Some("ABCDE12345")).unwrap(), "=anchor apple generic and certificate leaf[subject.OU]=\"ABCDE12345\"");
    }

    #[test]
    fn automatic_checks_are_a_day_apart() {
        let now = 1_800_000_000;
        let cache = |checked_at, attempted_at| ReleaseCache { checked_at, attempted_at, ..Default::default() };
        assert!(cache(0, 0).due(now), "never checked");
        assert!(!cache(now, now).due(now));
        assert!(!cache(now - AUTO_CHECK_SECS + 1, 0).due(now));
        assert!(cache(now - AUTO_CHECK_SECS, now - AUTO_CHECK_SECS).due(now));
        // No answer last time: again after an hour, not on every launch.
        assert!(!cache(0, now - 60).due(now));
        assert!(cache(0, now - AUTO_RETRY_SECS).due(now));
        // The clock was set back.
        assert!(cache(now + 9999, now + 9999).due(now));
    }

    #[test]
    fn detects_macos_app_bundle_paths() {
        assert_eq!(
            detect_app_bundle_path(Path::new("/Applications/ModelDive.app/Contents/MacOS/modeldive")),
            Some(PathBuf::from("/Applications/ModelDive.app"))
        );
        assert_eq!(
            detect_app_bundle_path(Path::new("/Users/me/Applications/ModelDive Beta.app/Contents/MacOS/modeldive")),
            Some(PathBuf::from("/Users/me/Applications/ModelDive Beta.app"))
        );
        assert_eq!(
            detect_app_bundle_path(Path::new("/Users/me/dev/ModelDive/native/target/release/modeldive")),
            None
        );
        assert_eq!(
            detect_app_bundle_path(Path::new("/Applications/ModelDive.app/Contents/Resources/helper")),
            None
        );
    }

    #[test]
    fn parses_hdiutil_attach_mount_point() {
        let out = "/dev/disk4          \tGUID_partition_scheme          \t\n\
                   /dev/disk4s1        \tApple_HFS                      \t/tmp/dmg.aBcDeF\n";
        assert_eq!(parse_hdiutil_mount_point(out), Some(PathBuf::from("/tmp/dmg.aBcDeF")));
        let vol = "/dev/disk5s1\tApple_APFS\t/Volumes/ModelDive 0.3.0\n";
        assert_eq!(parse_hdiutil_mount_point(vol), Some(PathBuf::from("/Volumes/ModelDive 0.3.0")));
        assert_eq!(parse_hdiutil_mount_point("no mount here\n"), None);
    }

    #[test]
    fn release_cache_and_summary_line_work_safely() {
        let rel = ReleaseInfo {
            version: "9.9.9".into(),
            tag: "v9.9.9".into(),
            html_url: "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/tag/v9.9.9".into(),
            asset_name: Some("ModelDive-9.9.9-macos-universal.dmg".into()),
            asset_url: Some("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.9.9/ModelDive-9.9.9-macos-universal.dmg".into()),
            asset_size: Some(42_000_000),
            checksums_url: Some("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.9.9/SHA256SUMS.txt".into()),
            signature_url: Some("https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v9.9.9/SHA256SUMS.txt.sig".into()),
            notes: "# Release 9.9.9\n\n- **New onboarding** and `Simple` mode.\n".into(),
        };
        assert!(rel.can_auto_install());
        assert_eq!(rel.summary_line(), "New onboarding and Simple mode.");
        let back = ReleaseInfo::from_json(&rel.to_json()).expect("roundtrip");
        assert_eq!(back, rel);
    }
}
