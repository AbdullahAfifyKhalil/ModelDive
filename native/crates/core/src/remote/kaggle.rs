//! Kaggle: datasets, Kaggle Models (the former TensorFlow Hub models among them: every framework,
//! variation and version) and competition data, through Kaggle's public REST API (`/api/v1`).
//!
//! - `parse` reads `kaggle://datasets/owner/slug[@version][/file]`,
//!   `kaggle://models/owner/model/framework/variation[/version][/file]`,
//!   `kaggle://competitions/slug[/file]`, the short forms kagglehub takes (`owner/slug`,
//!   `owner/model/framework/variation[/version]`) after `kaggle:`, and kaggle.com links.
//! - Search and pages: `search_datasets`, `search_models`, `search_competitions`, `dataset_info`,
//!   `model_info`, `instance_files`, `competition_files`. Answers are cached on disk for offline.
//! - Bytes: every download URL of the API answers with a redirect to a signed storage URL
//!   (Google Cloud Storage), which serves byte ranges. `resolve` follows it once with a 1-byte
//!   range (credentials go to Kaggle's host only, never to storage), so a model opens as a stub
//!   folder whose large files are read on demand through the block cache, like a Hugging Face
//!   repository; dataset files are downloaded (resumable) because the Datasets tab reads local
//!   files, or, past a size limit, only their first bytes are fetched for a preview.
//! - "Keep a local copy" writes kagglehub's cache layout (`$KAGGLEHUB_CACHE`, else
//!   `~/.cache/kagglehub`): `datasets/o/s/versions/N/`, `models/o/m/framework/variation/N/`,
//!   `competitions/slug/`, each with kagglehub's `<folder>.complete` marker.
//! - Credentials: stored in the app (`set_app_credentials`, from Settings' Keychain entry or
//!   0600 file), else `KAGGLE_USERNAME` + `KAGGLE_KEY`, else `kaggle.json` (`$KAGGLE_CONFIG_DIR`,
//!   `~/.kaggle`, `$XDG_CONFIG_HOME/kaggle` or `~/.config/kaggle`), read only. Sent as HTTP Basic
//!   auth to Kaggle's hosts only (`http::kaggle_allowed`).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::{http, RemoteError};
use crate::{obj, Json};

/// `https://www.kaggle.com/api/v1`, or `MODELDIVE_KAGGLE_ENDPOINT` (tests use a loopback server).
pub fn endpoint() -> String {
    if let Ok(e) = std::env::var("MODELDIVE_KAGGLE_ENDPOINT") {
        if e.starts_with("http://") || e.starts_with("https://") {
            return e.trim_end_matches('/').to_string();
        }
    }
    "https://www.kaggle.com/api/v1".into()
}

// ---------------------------------------------------------------------------------------------
// Credentials

/// A Kaggle username and API key.
#[derive(Clone, PartialEq, Eq)]
pub struct Credentials {
    pub username: String,
    pub key: String,
}

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Credentials({}, key hidden)", self.username)
    }
}

impl Credentials {
    pub fn new(username: &str, key: &str) -> Option<Credentials> {
        let (u, k) = (username.trim(), key.trim());
        let ok = !u.is_empty() && !k.is_empty() && u.len() < 200 && k.len() < 400 && !u.contains([':', '\n', '\r']) && !k.contains(['\n', '\r']);
        ok.then(|| Credentials { username: u.into(), key: k.into() })
    }
    pub(crate) fn pair(&self) -> String {
        format!("{}:{}", self.username, self.key)
    }
}

static APP: Mutex<Option<Credentials>> = Mutex::new(None);

/// The credentials the user stored in the app (Settings). `None` falls back to the environment
/// and `kaggle.json`, read only.
pub fn set_app_credentials(c: Option<Credentials>) {
    if let Ok(mut a) = APP.lock() {
        *a = c;
    }
}

/// `{"username": "...", "key": "..."}` as the Kaggle CLI writes it.
pub fn parse_kaggle_json(text: &str) -> Option<Credentials> {
    let j = Json::parse(text).ok()?;
    Credentials::new(j.get("username")?.as_str()?, j.get("key")?.as_str()?)
}

/// Where the Kaggle CLI's `kaggle.json` is looked for, in order.
pub fn kaggle_json_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(d) = std::env::var_os("KAGGLE_CONFIG_DIR") {
        out.push(PathBuf::from(d).join("kaggle.json"));
        return out;
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    out.push(home.join(".kaggle/kaggle.json"));
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        out.push(PathBuf::from(x).join("kaggle/kaggle.json"));
    }
    out.push(home.join(".config/kaggle/kaggle.json"));
    out
}

/// The credentials in use and where they come from ("app", "env", "kaggle.json"), if any.
pub fn credentials() -> Option<(Credentials, &'static str)> {
    if let Some(c) = APP.lock().ok().and_then(|a| a.clone()) {
        return Some((c, "app"));
    }
    if let (Ok(u), Ok(k)) = (std::env::var("KAGGLE_USERNAME"), std::env::var("KAGGLE_KEY")) {
        if let Some(c) = Credentials::new(&u, &k) {
            return Some((c, "env"));
        }
    }
    for p in kaggle_json_candidates() {
        if let Some(c) = std::fs::read_to_string(&p).ok().and_then(|t| parse_kaggle_json(&t)) {
            return Some((c, "kaggle.json"));
        }
    }
    None
}

/// Where the credentials come from, without them.
pub fn credentials_source() -> Option<&'static str> {
    credentials().map(|c| c.1)
}

// ---------------------------------------------------------------------------------------------
// What the user named

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Dataset,
    Model,
    Competition,
}

impl Kind {
    pub fn word(self) -> &'static str {
        match self {
            Kind::Dataset => "datasets",
            Kind::Model => "models",
            Kind::Competition => "competitions",
        }
    }
}

/// A dataset (`owner/slug`), a model variation (`owner/model/framework/variation`) or a
/// competition (`slug`), an optional version and an optional file inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub kind: Kind,
    /// "owner/slug", "owner/model" or the competition's slug.
    pub handle: String,
    /// Models only.
    pub framework: String,
    pub variation: String,
    pub version: Option<u32>,
    pub path: Option<String>,
}

impl Spec {
    /// `kaggle://…` form, which every path argument accepts.
    pub fn uri(&self) -> String {
        let mut s = format!("kaggle://{}/{}", self.kind.word(), self.handle);
        if self.kind == Kind::Model {
            s.push_str(&format!("/{}/{}", self.framework, self.variation));
            if let Some(v) = self.version {
                s.push_str(&format!("/{v}"));
            }
        } else if let Some(v) = self.version {
            s.push_str(&format!("@{v}"));
        }
        if let Some(p) = &self.path {
            s.push('/');
            s.push_str(p);
        }
        s
    }
}

fn ok_part(p: &str) -> bool {
    !p.is_empty()
        && p.len() < 200
        && crate::map::validate_path_segment(p).is_ok()
        && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

fn valid_path(p: &str) -> bool {
    !p.is_empty() && p.len() < 1024 && !p.contains(['?', '#']) && crate::map::validate_rel_path(p).is_ok()
}

/// Parse what the user typed or pasted. Plain `owner/name` is left to Hugging Face: Kaggle
/// needs `kaggle:`, `kaggle://` or a kaggle.com link.
pub fn parse(text: &str) -> Option<Spec> {
    let t = text.trim();
    let rest = if let Some(r) = t.strip_prefix("kaggle://").or_else(|| t.strip_prefix("kaggle:")) {
        r.to_string()
    } else {
        let r = t.strip_prefix("https://").or_else(|| t.strip_prefix("http://")).unwrap_or(t);
        let r = r.strip_prefix("www.").unwrap_or(r);
        let r = r.strip_prefix("kaggle.com/")?;
        let r = r.split(['?', '#']).next().unwrap_or("");
        // Links: /datasets/o/s[/versions/N|/data], /models/o/m/Framework/var[/N|/code|/data], /competitions/slug[/data], /c/slug.
        let mut parts: Vec<&str> = r.split('/').filter(|p| !p.is_empty()).collect();
        if parts.first() == Some(&"c") {
            parts[0] = "competitions";
        }
        if parts.first() == Some(&"datasets") && parts.len() >= 5 && parts[3] == "versions" {
            if !ok_part(parts[1]) || !ok_part(parts[2]) {
                return None;
            }
            return Some(Spec { kind: Kind::Dataset, handle: format!("{}/{}", parts[1], parts[2]), framework: String::new(), variation: String::new(), version: parts[4].parse().ok(), path: None });
        }
        // Only strip Kaggle tab suffixes positionally, never owner/model/slug names like "data" or "code".
        let keep = match parts.first() {
            Some(&"datasets") => 3,
            Some(&"models") => {
                if parts.len() > 5 && matches!(parts[5], "data" | "code") {
                    5
                } else {
                    6
                }
            }
            Some(&"competitions") => 2,
            _ => return None,
        };
        parts.truncate(keep);
        parts.join("/")
    };
    let rest = rest.trim_matches('/');
    let parts: Vec<&str> = rest.split('/').collect();
    let (kind, body): (Kind, Vec<&str>) = match parts.first() {
        Some(&"datasets") => (Kind::Dataset, parts[1..].to_vec()),
        Some(&"models") => (Kind::Model, parts[1..].to_vec()),
        Some(&"competitions") => (Kind::Competition, parts[1..].to_vec()),
        _ if parts.len() >= 4 => (Kind::Model, parts.clone()),
        _ => (Kind::Dataset, parts.clone()),
    };
    let file = |from: usize| -> Option<Option<String>> {
        if body.len() <= from {
            return Some(None);
        }
        let p = body[from..].join("/");
        valid_path(&p).then_some(Some(p))
    };
    match kind {
        Kind::Dataset => {
            if body.len() < 2 {
                return None;
            }
            let (slug, version) = match body[1].split_once('@') {
                Some((s, v)) => (s, Some(v.parse().ok()?)),
                None => (body[1], None),
            };
            (ok_part(body[0]) && ok_part(slug)).then_some(())?;
            Some(Spec { kind, handle: format!("{}/{slug}", body[0]), framework: String::new(), variation: String::new(), version, path: file(2)? })
        }
        Kind::Model => {
            if body.len() < 4 || !body[..4].iter().all(|p| ok_part(p)) {
                return None;
            }
            let version = body.get(4).and_then(|v| v.parse::<u32>().ok());
            let from = if version.is_some() { 5 } else { 4 };
            Some(Spec { kind, handle: format!("{}/{}", body[0], body[1]), framework: body[2].into(), variation: body[3].into(), version, path: file(from)? })
        }
        Kind::Competition => {
            let slug = *body.first()?;
            ok_part(slug).then_some(())?;
            Some(Spec { kind, handle: slug.into(), framework: String::new(), variation: String::new(), version: None, path: file(1)? })
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The API

fn enc(s: &str) -> String {
    super::hub::percent(s)
}

fn enc_path(p: &str) -> String {
    p.split('/').map(enc).collect::<Vec<_>>().join("/")
}

fn api_cache(url: &str) -> PathBuf {
    super::root().join("kaggle").join("api").join(format!("{}.json", super::cache::key_of(url)))
}

/// What a refusal means where it happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    None,
    /// A model whose licence must be accepted on kaggle.com first.
    Licence,
    /// A competition whose rules must be accepted on kaggle.com first.
    Rules,
}

/// Turn a refusal into what it means on Kaggle. The detail starts with a stable tag the
/// interface explains: `kaggle:credentials`, `kaggle:licence`, `kaggle:rules`, `kaggle:private`.
fn meaning(e: RemoteError, gate: Gate) -> RemoteError {
    let have = credentials().is_some();
    match e {
        RemoteError::Unauthorized(m) | RemoteError::Gated(m) => {
            if !have {
                RemoteError::Unauthorized(format!("kaggle:credentials {m}"))
            } else {
                match gate {
                    Gate::Licence => RemoteError::Gated(format!("kaggle:licence {m}")),
                    Gate::Rules => RemoteError::Gated(format!("kaggle:rules {m}")),
                    Gate::None if m.contains("Unauthenticated") => RemoteError::Unauthorized(format!("kaggle:credentials {m}")),
                    Gate::None => RemoteError::Unauthorized(format!("kaggle:private {m}")),
                }
            }
        }
        e => e,
    }
}

fn request(url: &str) -> http::Get {
    let mut g = http::Get::new(url);
    g.basic = credentials().map(|c| c.0.pair());
    g.max_time = 30;
    g.accept_json = true;
    g
}

/// GET a JSON answer; remembered on disk so pages open again offline.
pub fn api(url: &str, gate: Gate) -> Result<(Json, bool), RemoteError> {
    let cached = || std::fs::read_to_string(api_cache(url)).ok().and_then(|t| Json::parse(&t).ok());
    if super::offline() {
        return cached().map(|j| (j, true)).ok_or_else(|| RemoteError::Offline(url.into()));
    }
    match http::get(&request(url)) {
        Ok(r) => {
            let text = String::from_utf8_lossy(&r.body).to_string();
            let j = Json::parse(&text).map_err(|e| RemoteError::Corrupt(e.to_string()))?;
            // Kaggle sometimes answers 200 with {"code": 4xx, "message": …}.
            if let Some(code) = j.get("code").and_then(Json::as_i64).filter(|c| *c >= 400) {
                let m = j.get("message").and_then(Json::as_str).unwrap_or("").to_string();
                return Err(meaning(if code == 404 { RemoteError::NotFound(m) } else if code == 401 || code == 403 { RemoteError::Unauthorized(m) } else { RemoteError::Http(code as u16, m) }, gate));
            }
            let p = api_cache(url);
            let _ = crate::map::atomic_write(&p, text.as_bytes());
            Ok((j, false))
        }
        Err(e @ (RemoteError::Offline(_) | RemoteError::Timeout | RemoteError::Network(_))) => cached().map(|j| (j, true)).ok_or(e),
        Err(e) => Err(meaning(message_of(e), gate)),
    }
}

/// Kaggle's errors are `{"code": 403, "message": "…"}`; `http` keeps the raw body for them.
fn message_of(e: RemoteError) -> RemoteError {
    let pick = |m: String| Json::parse(&m).ok().and_then(|j| j.get("message").and_then(Json::as_str).map(str::to_string)).unwrap_or(m);
    match e {
        RemoteError::Unauthorized(m) => RemoteError::Unauthorized(pick(m)),
        RemoteError::Gated(m) => RemoteError::Gated(pick(m)),
        RemoteError::NotFound(m) => RemoteError::NotFound(pick(m)),
        RemoteError::Http(c, m) => RemoteError::Http(c, pick(m)),
        e => e,
    }
}

fn s(j: &Json, keys: &[&str]) -> String {
    keys.iter().find_map(|k| j.get(k).and_then(Json::as_str).filter(|v| !v.is_empty())).unwrap_or("").to_string()
}

fn n(j: &Json, keys: &[&str]) -> u64 {
    keys.iter().find_map(|k| j.get(k).and_then(Json::as_f64)).unwrap_or(0.0).max(0.0) as u64
}

fn f(j: &Json, keys: &[&str]) -> f64 {
    keys.iter().find_map(|k| j.get(k).and_then(Json::as_f64)).unwrap_or(0.0)
}

fn tag_names(j: &Json) -> Vec<String> {
    j.get("tags").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|t| t.as_str().map(str::to_string).or_else(|| Some(s(t, &["name", "nameNullable", "ref"])))).filter(|t| !t.is_empty()).collect()
}

/// A dataset in a search result.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetHit {
    pub handle: String,
    pub title: String,
    pub subtitle: String,
    pub size: u64,
    pub license: String,
    pub downloads: u64,
    pub votes: u64,
    pub updated: String,
    pub usability: f64,
    pub version: u32,
}

/// Orders the datasets search takes.
pub const DATASET_SORTS: [&str; 5] = ["hottest", "votes", "updated", "active", "published"];
/// File types the datasets search filters by.
pub const FILE_TYPES: [&str; 6] = ["all", "csv", "sqlite", "json", "bigQuery", "parquet"];
/// Licence groups the datasets search filters by.
pub const LICENCES: [&str; 5] = ["all", "cc", "gpl", "odb", "other"];

pub fn dataset_hits(j: &Json) -> Vec<DatasetHit> {
    j.as_array()
        .unwrap_or(&[])
        .iter()
        .filter_map(|d| {
            let handle = s(d, &["ref"]);
            let handle = handle.trim_start_matches("https://www.kaggle.com/datasets/").to_string();
            (!handle.is_empty()).then(|| DatasetHit {
                title: s(d, &["title", "titleNullable"]),
                subtitle: s(d, &["subtitle", "subtitleNullable"]),
                size: n(d, &["totalBytes", "totalBytesNullable"]),
                license: s(d, &["licenseName", "licenseNameNullable"]),
                downloads: n(d, &["downloadCount"]),
                votes: n(d, &["voteCount"]),
                updated: s(d, &["lastUpdated"]).chars().take(10).collect(),
                usability: f(d, &["usabilityRating", "usabilityRatingNullable"]),
                version: n(d, &["currentVersionNumber", "currentVersionNumberNullable"]) as u32,
                handle,
            })
        })
        .collect()
}

/// Search datasets. `file_type` / `license` are from `FILE_TYPES` / `LICENCES`; sizes in bytes.
pub fn search_datasets(query: &str, sort: &str, file_type: &str, license: &str, min_size: Option<u64>, max_size: Option<u64>, page: u32) -> Result<Vec<DatasetHit>, RemoteError> {
    let mut url = format!("{}/datasets/list?search={}&sortBy={}&page={}", endpoint(), enc(query.trim()), enc(sort), page.max(1));
    if !file_type.is_empty() && file_type != "all" {
        url.push_str(&format!("&filetype={}", enc(file_type)));
    }
    if !license.is_empty() && license != "all" {
        url.push_str(&format!("&license={}", enc(license)));
    }
    if let Some(m) = min_size {
        url.push_str(&format!("&minSize={m}"));
    }
    if let Some(m) = max_size {
        url.push_str(&format!("&maxSize={m}"));
    }
    Ok(dataset_hits(&api(&url, Gate::None)?.0))
}

/// A model in a search result.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelHit {
    pub handle: String,
    pub title: String,
    pub subtitle: String,
    pub author: String,
    pub votes: u64,
    /// Frameworks of its variations ("tensorFlow2", "pyTorch", "jax", "keras", "tfLite"…).
    pub frameworks: Vec<String>,
    pub variations: usize,
}

/// Orders the models search takes.
pub const MODEL_SORTS: [&str; 5] = ["hotness", "downloadCount", "voteCount", "notebookCount", "createTime"];
/// Frameworks Kaggle Models has (filtered on our side: the list API has no framework filter).
pub const FRAMEWORKS: [&str; 10] = ["", "tensorFlow2", "tensorFlow1", "tfLite", "tfJs", "pyTorch", "jax", "keras", "transformers", "gguf"];

pub fn model_hits(j: &Json) -> Vec<ModelHit> {
    j.get("models")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|m| {
            let handle = s(m, &["ref"]);
            let inst = m.get("instances").and_then(Json::as_array).unwrap_or(&[]);
            let mut frameworks: Vec<String> = inst.iter().map(|i| s(i, &["framework"])).filter(|f| !f.is_empty()).collect();
            frameworks.sort();
            frameworks.dedup();
            (handle.contains('/')).then(|| ModelHit { title: s(m, &["title"]), subtitle: s(m, &["subtitle"]), author: s(m, &["author"]), votes: n(m, &["voteCount", "voteCountNullable"]), frameworks, variations: inst.len(), handle })
        })
        .collect()
}

/// Search Kaggle Models. `framework` filters the hits (empty = all).
pub fn search_models(query: &str, sort: &str, owner: &str, framework: &str, page_size: usize) -> Result<Vec<ModelHit>, RemoteError> {
    let mut url = format!("{}/models/list?search={}&sortBy={}&pageSize={}", endpoint(), enc(query.trim()), enc(sort), page_size.clamp(1, 50));
    if !owner.is_empty() {
        url.push_str(&format!("&owner={}", enc(owner)));
    }
    let mut hits = model_hits(&api(&url, Gate::None)?.0);
    if !framework.is_empty() {
        hits.retain(|h| h.frameworks.iter().any(|f| f.eq_ignore_ascii_case(framework)));
    }
    Ok(hits)
}

/// A competition in a search result.
#[derive(Debug, Clone, PartialEq)]
pub struct CompetitionHit {
    pub slug: String,
    pub title: String,
    pub category: String,
    pub deadline: String,
    pub reward: String,
    pub entered: bool,
}

/// Search competitions (needs credentials).
pub fn search_competitions(query: &str) -> Result<Vec<CompetitionHit>, RemoteError> {
    let url = format!("{}/competitions/list?search={}", endpoint(), enc(query.trim()));
    let (j, _) = api(&url, Gate::None)?;
    Ok(j.as_array()
        .unwrap_or(&[])
        .iter()
        .filter_map(|c| {
            let r = s(c, &["ref"]);
            let slug = r.rsplit('/').next().unwrap_or("").to_string();
            ok_part(&slug).then(|| CompetitionHit { title: s(c, &["title"]), category: s(c, &["category"]), deadline: s(c, &["deadline"]).chars().take(10).collect(), reward: s(c, &["reward"]), entered: c.get("userHasEntered").and_then(Json::as_bool).unwrap_or(false), slug })
        })
        .collect())
}

/// One file of a dataset version, a model variation version or a competition.
#[derive(Debug, Clone, PartialEq)]
pub struct KFile {
    pub path: String,
    pub size: u64,
}

fn files_from(list: &[Json]) -> Vec<KFile> {
    let mut out: Vec<KFile> = list.iter().filter_map(|x| {
        let path = s(x, &["name", "nameNullable", "ref"]);
        valid_path(&path).then(|| KFile { size: n(x, &["totalBytes", "size", "totalBytesNullable"]), path })
    }).collect();
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out.dedup_by(|a, b| a.path == b.path);
    out
}

/// A dataset page.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DatasetInfo {
    pub handle: String,
    pub title: String,
    pub subtitle: String,
    pub description: String,
    pub license: String,
    pub size: u64,
    /// The version shown (the current one unless asked).
    pub version: u32,
    pub current: u32,
    /// (number, date, notes), newest first.
    pub versions: Vec<(u32, String, String)>,
    pub files: Vec<KFile>,
    pub tags: Vec<String>,
    pub downloads: u64,
    pub votes: u64,
    pub usability: f64,
    pub private: bool,
    pub from_cache: bool,
}

pub fn dataset_info_from(view: &Json, files: &Json, version: Option<u32>) -> DatasetInfo {
    let mut versions: Vec<(u32, String, String)> = view
        .get("versions")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|v| (n(v, &["versionNumber"]) as u32, s(v, &["creationDate"]).chars().take(10).collect(), s(v, &["versionNotes", "versionNotesNullable"])))
        .filter(|v| v.0 > 0)
        .collect();
    versions.sort_by_key(|v| std::cmp::Reverse(v.0));
    let current = n(view, &["currentVersionNumber", "currentVersionNumberNullable"]) as u32;
    let list = files.get("datasetFiles").and_then(Json::as_array).unwrap_or(&[]);
    DatasetInfo {
        handle: s(view, &["ref"]),
        title: s(view, &["title", "titleNullable"]),
        subtitle: s(view, &["subtitle", "subtitleNullable"]),
        description: s(view, &["description", "descriptionNullable"]),
        license: s(view, &["licenseName", "licenseNameNullable"]),
        size: n(view, &["totalBytes", "totalBytesNullable"]),
        version: version.unwrap_or(current),
        current,
        versions,
        files: files_from(list),
        tags: tag_names(view),
        downloads: n(view, &["downloadCount"]),
        votes: n(view, &["voteCount"]),
        usability: f(view, &["usabilityRating", "usabilityRatingNullable"]),
        private: view.get("isPrivate").and_then(Json::as_bool).unwrap_or(false),
        from_cache: false,
    }
}

/// A dataset's page: metadata, versions and the files of `version` (default current).
pub fn dataset_info(handle: &str, version: Option<u32>) -> Result<DatasetInfo, RemoteError> {
    let ep = endpoint();
    let (view, c1) = api(&format!("{ep}/datasets/view/{handle}"), Gate::None)?;
    let vq = version.map(|v| format!("?datasetVersionNumber={v}")).unwrap_or_default();
    let mut files = Vec::new();
    let mut c2 = false;
    let mut token = String::new();
    // Paged: 200 files at a time; at most 10 pages for the page.
    for _ in 0..10 {
        let sep = if vq.is_empty() { "?" } else { "&" };
        let page = if token.is_empty() { String::new() } else { format!("{sep}pageToken={}", enc(&token)) };
        let (j, c) = api(&format!("{ep}/datasets/list/{handle}{vq}{page}"), Gate::None)?;
        c2 |= c;
        files.extend(j.get("datasetFiles").and_then(Json::as_array).unwrap_or(&[]).iter().cloned());
        token = s(&j, &["nextPageToken"]);
        if token.is_empty() {
            break;
        }
    }
    let mut info = dataset_info_from(&view, &obj! { "datasetFiles" => Json::Array(files) }, version);
    if info.handle.is_empty() {
        info.handle = handle.into();
    }
    info.from_cache = c1 || c2;
    Ok(info)
}

/// One variation of a model (framework + variation slug), at its latest version.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Instance {
    pub framework: String,
    pub variation: String,
    pub version: u32,
    pub license: String,
    pub size: u64,
    pub overview: String,
    pub fine_tunable: bool,
}

/// A model page.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelInfo {
    pub handle: String,
    pub title: String,
    pub subtitle: String,
    pub description: String,
    pub author: String,
    pub tags: Vec<String>,
    pub votes: u64,
    pub instances: Vec<Instance>,
    pub from_cache: bool,
}

pub fn model_info_from(j: &Json) -> ModelInfo {
    let instances = j
        .get("instances")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|i| Instance {
            framework: s(i, &["framework"]),
            variation: s(i, &["slug"]),
            version: n(i, &["versionNumber"]) as u32,
            license: s(i, &["licenseName"]),
            size: n(i, &["totalUncompressedBytes"]),
            overview: s(i, &["overview"]),
            fine_tunable: i.get("fineTunable").and_then(Json::as_bool).unwrap_or(false),
        })
        .filter(|i| ok_part(&i.framework) && ok_part(&i.variation))
        .collect();
    ModelInfo { handle: s(j, &["ref"]), title: s(j, &["title"]), subtitle: s(j, &["subtitle"]), description: s(j, &["description"]), author: s(j, &["author"]), tags: tag_names(j), votes: n(j, &["voteCount", "voteCountNullable"]), instances, from_cache: false }
}

/// A model's page with every variation (framework × variation, latest version of each).
pub fn model_info(handle: &str) -> Result<ModelInfo, RemoteError> {
    let (j, c) = api(&format!("{}/models/{handle}/get", endpoint()), Gate::None)?;
    let mut info = model_info_from(&j);
    if info.handle.is_empty() {
        info.handle = handle.into();
    }
    info.from_cache = c;
    Ok(info)
}

fn instance_base(handle: &str, framework: &str, variation: &str, version: u32) -> String {
    format!("{}/models/{handle}/{framework}/{variation}/{version}", endpoint())
}

/// The files of one model variation version. A licence that must be accepted first is
/// `Gated("kaggle:licence …")`.
pub fn instance_files(handle: &str, framework: &str, variation: &str, version: u32) -> Result<Vec<KFile>, RemoteError> {
    let base = instance_base(handle, framework, variation, version);
    let mut out = Vec::new();
    let mut token = String::new();
    for _ in 0..20 {
        let page = if token.is_empty() { String::new() } else { format!("?pageToken={}", enc(&token)) };
        let (j, _) = api(&format!("{base}/files{page}"), Gate::Licence)?;
        out.extend(files_from(j.get("files").and_then(Json::as_array).unwrap_or(&[])));
        token = s(&j, &["nextPageToken"]);
        if token.is_empty() {
            break;
        }
    }
    Ok(out)
}

/// A competition's data files (credentials and accepted rules needed).
pub fn competition_files(slug: &str) -> Result<Vec<KFile>, RemoteError> {
    let (j, _) = api(&format!("{}/competitions/data/list/{slug}", endpoint()), Gate::Rules)?;
    let list = j.as_array().or_else(|| j.get("files").and_then(Json::as_array)).unwrap_or(&[]);
    Ok(files_from(list))
}

// ---------------------------------------------------------------------------------------------
// Bytes

/// The API URL that downloads one file.
pub fn download_url(spec: &Spec, version: u32, path: &str) -> String {
    let ep = endpoint();
    match spec.kind {
        Kind::Dataset => format!("{ep}/datasets/download/{}/{}?datasetVersionNumber={version}", spec.handle, enc_path(path)),
        Kind::Model => format!("{}/download/{}", instance_base(&spec.handle, &spec.framework, &spec.variation, version), enc_path(path)),
        Kind::Competition => format!("{ep}/competitions/data/download/{}/{}", spec.handle, enc_path(path)),
    }
}

fn gate_of(kind: Kind) -> Gate {
    match kind {
        Kind::Dataset => Gate::None,
        Kind::Model => Gate::Licence,
        Kind::Competition => Gate::Rules,
    }
}

/// Where a download URL leads: the signed storage URL, the size and the content's etag. One
/// request for one byte; credentials go to Kaggle's host only.
pub fn resolve(api_url: &str, gate: Gate) -> Result<(String, u64, String), RemoteError> {
    let mut g = request(api_url);
    g.accept_json = false;
    g.range = Some((0, 0));
    let r = http::get(&g).map_err(|e| meaning(message_of(e), gate))?;
    let size = r.total_size().or_else(|| r.header("content-length").and_then(|v| v.parse().ok())).unwrap_or(0);
    let etag = r.header("etag").unwrap_or("").trim_matches('"').to_string();
    let url = if r.effective_url.is_empty() { api_url.to_string() } else { r.effective_url.clone() };
    Ok((url, size, etag))
}

/// Download one file to `out` (resumable through `<out>.part`). Skips a file already complete.
pub fn download(api_url: &str, gate: Gate, out: &Path, expected: u64) -> Result<u64, RemoteError> {
    if expected > 0 && std::fs::metadata(out).map(|m| m.len()).ok() == Some(expected) {
        return Ok(expected);
    }
    let (url, size, _) = resolve(api_url, gate)?;
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| RemoteError::Io(e.to_string()))?;
    }
    let part = PathBuf::from(format!("{}.part", out.display()));
    if size > 0 && std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0) > size {
        let _ = std::fs::remove_file(&part);
    }
    http::download(&url, None, &part)?;
    let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if size > 0 && got != size {
        return Err(RemoteError::Corrupt(format!("got {got} of {size} bytes")));
    }
    crate::map::atomic_replace(&part, out).map_err(|e| RemoteError::Io(e.to_string()))?;
    Ok(got)
}

/// The first `len` bytes of a file (a preview of a large table), cut after the last line break.
pub fn head(api_url: &str, gate: Gate, len: u64) -> Result<(Vec<u8>, u64), RemoteError> {
    let (url, size, _) = resolve(api_url, gate)?;
    let mut g = http::Get::new(&url);
    g.range = Some((0, len.max(1) - 1));
    g.max_time = 120;
    let r = http::get(&g)?;
    let mut body = r.body;
    if (body.len() as u64) < size {
        if let Some(i) = body.iter().rposition(|&b| b == b'\n') {
            body.truncate(i + 1);
        }
    }
    Ok((body, size))
}

// ---------------------------------------------------------------------------------------------
// Where files go

/// kagglehub's cache: `$KAGGLEHUB_CACHE`, else `~/.cache/kagglehub`.
pub fn kagglehub_cache() -> PathBuf {
    if let Some(d) = std::env::var_os("KAGGLEHUB_CACHE") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    home.join(".cache/kagglehub")
}

/// The folder of a version in kagglehub's layout.
pub fn layout_dir(base: &Path, spec: &Spec, version: u32) -> PathBuf {
    match spec.kind {
        Kind::Dataset => base.join("datasets").join(&spec.handle).join("versions").join(version.to_string()),
        Kind::Model => base.join("models").join(&spec.handle).join(&spec.framework).join(&spec.variation).join(version.to_string()),
        Kind::Competition => base.join("competitions").join(&spec.handle),
    }
}

fn marker(dir: &Path) -> PathBuf {
    PathBuf::from(format!("{}.complete", dir.display()))
}

/// A complete kagglehub copy of this version, if there is one.
pub fn local_copy(spec: &Spec, version: u32) -> Option<PathBuf> {
    let d = layout_dir(&kagglehub_cache(), spec, version);
    (d.is_dir() && marker(&d).is_file()).then_some(d)
}

/// The app's own working copy (downloads made to open a dataset; not the user's cache).
pub fn work_dir(spec: &Spec, version: u32) -> PathBuf {
    layout_dir(&super::root().join("kaggle"), spec, version)
}

fn is_table(path: &str) -> bool {
    let p = path.to_lowercase();
    [".csv", ".tsv", ".jsonl", ".txt", ".ndjson"].iter().any(|e| p.ends_with(e))
}

/// Tables larger than this open as a preview of their first bytes (a range read).
pub const PREVIEW_BYTES: u64 = 32 << 20;

/// Fetch the chosen dataset or competition files for the Datasets tab: a kept kagglehub copy is
/// used as is; otherwise files are downloaded (resumable) into the app's working folder, and a
/// text table over `PREVIEW_BYTES` only up to that many bytes (named `<file>.preview.<ext>`).
/// Returns the file (one chosen) or the folder.
pub fn fetch_for_datasets(spec: &Spec, version: u32, files: &[KFile], full: bool, progress: &dyn Fn(f32, &str)) -> Result<PathBuf, RemoteError> {
    if let Some(local) = local_copy(spec, version) {
        return match files {
            [one] => crate::map::safe_rel_path(&local, &one.path).map_err(|e| RemoteError::Corrupt(e.0)),
            _ => Ok(local),
        };
    }
    let dir = work_dir(spec, version);
    std::fs::create_dir_all(&dir).map_err(|e| RemoteError::Io(e.to_string()))?;
    let gate = gate_of(spec.kind);
    let mut opened = Vec::new();
    for (i, f) in files.iter().enumerate() {
        progress(i as f32 / files.len().max(1) as f32, &f.path);
        let url = download_url(spec, version, &f.path);
        if !full && f.size > PREVIEW_BYTES && is_table(&f.path) {
            let (ext, stem) = match f.path.rsplit_once('.') { Some((s, e)) => (e.to_string(), s.to_string()), None => (String::new(), f.path.clone()) };
            let out = crate::map::safe_rel_path(&dir, &format!("{stem}.preview.{ext}")).map_err(|e| RemoteError::Corrupt(e.0))?;
            if !out.is_file() {
                let (bytes, _) = head(&url, gate, PREVIEW_BYTES)?;
                crate::map::atomic_write(&out, &bytes).map_err(|e| RemoteError::Io(e.to_string()))?;
            }
            opened.push(out);
        } else {
            let out = crate::map::safe_rel_path(&dir, &f.path).map_err(|e| RemoteError::Corrupt(e.0))?;
            download(&url, gate, &out, f.size)?;
            opened.push(out);
        }
    }
    Ok(if opened.len() == 1 { opened.remove(0) } else { dir })
}

/// Files a model needs whole when it opens (configuration, graphs, vocabularies; anything small).
fn fetch_whole(f: &KFile) -> bool {
    let p = f.path.to_lowercase();
    f.size <= 2 << 20 || (f.size <= 64 << 20 && (p.ends_with(".pb") || p.ends_with(".json") || p.ends_with(".txt") || p.ends_with(".model") || p.ends_with(".index") || p.ends_with(".yaml")))
}

/// Open a model variation version as a stub folder under `<root>/kaggle/models/…`: small files
/// fetched whole, the rest placeholders read by range from Kaggle's storage. A kept kagglehub
/// copy opens as a normal folder instead.
pub fn materialize_model(spec: &Spec, version: u32, files: &[KFile], licence: &str, progress: &dyn Fn(f32, &str)) -> Result<PathBuf, RemoteError> {
    if let Some(local) = local_copy(spec, version) {
        return match &spec.path {
            Some(p) => crate::map::safe_rel_path(&local, p).map_err(|e| RemoteError::Corrupt(e.0)),
            None => Ok(local),
        };
    }
    let dir = work_dir(spec, version);
    let root = super::root();
    let _ = std::fs::create_dir_all(&root);
    crate::map::verify_under(&root, &dir).map_err(|e| RemoteError::Corrupt(e.0))?;
    std::fs::create_dir_all(&dir).map_err(|e| RemoteError::Io(e.to_string()))?;
    let mut entries = Vec::new();
    let mut whole = Vec::new();
    for f in files.iter().take(2000) {
        if !valid_path(&f.path) {
            continue;
        }
        if fetch_whole(f) { whole.push(f) } else { entries.push(f) }
    }
    let mut placeholders = Vec::new();
    let steps = (entries.len() + whole.len()).max(1) as f32;
    for (i, f) in entries.iter().enumerate() {
        progress(i as f32 / steps, &f.path);
        let api_url = download_url(spec, version, &f.path);
        let (_signed_url, size, etag) = resolve(&api_url, Gate::Licence)?;
        // Persist the canonical Kaggle API URL (never the expiring signed GCS URL) so future
        // sessions and expired-signature 400/403 responses re-resolve transparently.
        let id = if etag.is_empty() { format!("kaggle:{}:{version}:{}", spec.uri(), f.path) } else { etag };
        placeholders.push((f.path.clone(), api_url, if size > 0 { size } else { f.size }, id));
    }
    let manifest = obj! {
        "source" => "kaggle",
        "repo" => format!("kaggle:{}/{}/{}", spec.handle, spec.framework, spec.variation),
        "kaggle" => spec.uri(),
        "revision" => version.to_string(),
        "sha" => version.to_string(),
        "license" => licence,
        "library_name" => spec.framework.clone(),
        "total" => placeholders.iter().map(|e| e.2).sum::<u64>(),
        "repo_total" => files.iter().map(|f| f.size).sum::<u64>(),
        "whole" => Json::Array(whole.iter().map(|f| obj! { "path" => f.path.clone(), "size" => f.size }).collect()),
    };
    super::write_stub(&dir, manifest, &placeholders).map_err(|e| RemoteError::Io(e.to_string()))?;
    for (i, f) in whole.iter().enumerate() {
        progress((entries.len() + i) as f32 / steps, &f.path);
        let out = crate::map::safe_rel_path(&dir, &f.path).map_err(|e| RemoteError::Corrupt(e.0))?;
        download(&download_url(spec, version, &f.path), Gate::Licence, &out, f.size)?;
    }
    match &spec.path {
        Some(p) => crate::map::safe_rel_path(&dir, p).map_err(|e| RemoteError::Corrupt(e.0)),
        None => Ok(dir),
    }
}

/// "Keep a local copy" of a whole version into kagglehub's cache layout, with its `.complete`
/// marker. Files already in the app's working folder are copied, the rest downloaded (resumable).
pub fn keep(spec: &Spec, version: u32, files: &[KFile], progress: &dyn Fn(u64, u64, &str)) -> Result<PathBuf, RemoteError> {
    let dest = layout_dir(&kagglehub_cache(), spec, version);
    std::fs::create_dir_all(&dest).map_err(|e| RemoteError::Io(e.to_string()))?;
    let work = work_dir(spec, version);
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut done = 0;
    let gate = gate_of(spec.kind);
    for f in files {
        progress(done, total, &f.path);
        let out = crate::map::safe_rel_path(&dest, &f.path).map_err(|e| RemoteError::Corrupt(e.0))?;
        let have = crate::map::safe_rel_path(&work, &f.path).ok();
        let real = have.as_ref().is_some_and(|h| std::fs::metadata(h).map(|m| m.len()).ok() == Some(f.size) && super::lookup(h).is_none());
        if real && !out.is_file() {
            if let Some(d) = out.parent() {
                std::fs::create_dir_all(d).map_err(|e| RemoteError::Io(e.to_string()))?;
            }
            if let Some(h) = have {
                std::fs::copy(&h, &out).map_err(|e| RemoteError::Io(e.to_string()))?;
            }
        } else {
            download(&download_url(spec, version, &f.path), gate, &out, f.size)?;
        }
        done += f.size;
    }
    progress(total, total, "");
    crate::map::atomic_write(&marker(&dest), b"").map_err(|e| RemoteError::Io(e.to_string()))?;
    Ok(dest)
}

/// "Keep a local copy" of a model opened as a stub folder (its manifest says what it is).
pub fn keep_stub(stub: &Path, progress: &dyn Fn(u64, u64, &str)) -> Result<PathBuf, RemoteError> {
    let m = super::load_manifest(stub);
    let spec = m.get("kaggle").and_then(Json::as_str).and_then(parse).ok_or_else(|| RemoteError::Corrupt("not a Kaggle folder".into()))?;
    let version = m.get("revision").and_then(Json::as_str).and_then(|v| v.parse().ok()).ok_or_else(|| RemoteError::Corrupt("no version".into()))?;
    let mut files: Vec<KFile> = m.get("files").and_then(Json::as_array).unwrap_or(&[]).iter().map(|f| KFile { path: s(f, &["path"]), size: n(f, &["size"]) }).collect();
    files.extend(m.get("whole").and_then(Json::as_array).unwrap_or(&[]).iter().map(|f| KFile { path: s(f, &["path"]), size: n(f, &["size"]) }));
    files.retain(|f| valid_path(&f.path));
    let spec = Spec { path: None, ..spec };
    keep(&spec, version, &files, progress)
}

/// Whether a stub folder came from Kaggle.
pub fn is_kaggle_stub(stub: &Path) -> bool {
    super::load_manifest(stub).get("source").and_then(Json::as_str) == Some("kaggle")
}

/// Open what the user named (`kaggle://…`, a kaggle.com link): a model becomes a stub folder, a
/// dataset or competition its downloaded files. The path to open, or why not.
pub fn open_spec(spec: &Spec, progress: &dyn Fn(f32, &str)) -> Result<PathBuf, RemoteError> {
    match spec.kind {
        Kind::Model => {
            let info = model_info(&spec.handle)?;
            let inst = info.instances.iter().find(|i| i.framework.eq_ignore_ascii_case(&spec.framework) && i.variation == spec.variation).ok_or_else(|| RemoteError::NotFound(format!("{}/{}", spec.framework, spec.variation)))?;
            let version = spec.version.unwrap_or(inst.version).max(1);
            let spec = Spec { framework: inst.framework.clone(), ..spec.clone() };
            let files = instance_files(&spec.handle, &spec.framework, &spec.variation, version)?;
            materialize_model(&spec, version, &files, &inst.license, progress)
        }
        Kind::Dataset => {
            let info = dataset_info(&spec.handle, spec.version)?;
            let chosen: Vec<KFile> = match &spec.path {
                Some(p) => info.files.iter().filter(|f| &f.path == p).cloned().collect(),
                None => info.files.clone(),
            };
            if chosen.is_empty() {
                return Err(RemoteError::NotFound(spec.path.clone().unwrap_or_else(|| spec.handle.clone())));
            }
            fetch_for_datasets(spec, info.version.max(1), &chosen, false, progress)
        }
        Kind::Competition => {
            let files = competition_files(&spec.handle)?;
            let chosen: Vec<KFile> = match &spec.path {
                Some(p) => files.into_iter().filter(|f| &f.path == p).collect(),
                None => files,
            };
            if chosen.is_empty() {
                return Err(RemoteError::NotFound(spec.handle.clone()));
            }
            fetch_for_datasets(spec, 0, &chosen, false, progress)
        }
    }
}

/// `readers::open` and the CLI: a `kaggle://…` / kaggle.com text, resolved; `None` if it is not one.
pub fn resolve_text(text: &str, progress: &dyn Fn(f32, &str)) -> Option<Result<PathBuf, RemoteError>> {
    let t = text.trim();
    if !(t.starts_with("kaggle:") || t.contains("kaggle.com/")) {
        return None;
    }
    parse(t).map(|s| open_spec(&s, progress))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs() {
        let d = parse("kaggle://datasets/uciml/iris@2/Iris.csv").unwrap();
        assert_eq!((d.kind, d.handle.as_str(), d.version, d.path.as_deref()), (Kind::Dataset, "uciml/iris", Some(2), Some("Iris.csv")));
        assert_eq!(d.uri(), "kaggle://datasets/uciml/iris@2/Iris.csv");
        let m = parse("kaggle:google/mobilenet-v2/tensorFlow2/035-128-classification/1").unwrap();
        assert_eq!((m.kind, m.framework.as_str(), m.variation.as_str(), m.version), (Kind::Model, "tensorFlow2", "035-128-classification", Some(1)));
        assert_eq!(parse(&m.uri()), Some(m.clone()));
        let u = parse("https://www.kaggle.com/models/google/mobilenet-v2/TensorFlow2/035-128-classification/1").unwrap();
        assert_eq!((u.kind, u.version), (Kind::Model, Some(1)));
        let v = parse("https://www.kaggle.com/datasets/uciml/iris/versions/1").unwrap();
        assert_eq!((v.handle.as_str(), v.version), ("uciml/iris", Some(1)));
        assert_eq!(parse("https://www.kaggle.com/datasets/uciml/iris/data").unwrap().path, None);
        let c = parse("https://www.kaggle.com/c/titanic/data").unwrap();
        assert_eq!((c.kind, c.handle.as_str()), (Kind::Competition, "titanic"));
        assert!(parse("Qwen/Qwen2.5-0.5B").is_none(), "plain owner/name is Hugging Face's");
        assert!(parse("kaggle://datasets/a/../x").is_none());
        assert!(parse("kaggle://datasets/a/b/../../etc/passwd").is_none());
        assert!(parse("https://kaggle.com.evil.example/datasets/a/b").is_none());
    }

    #[test]
    fn kaggle_json_and_debug_hide_the_key() {
        let c = parse_kaggle_json(r#"{"username":"someone","key":"0123abcd"}"#).unwrap();
        assert_eq!(c.pair(), "someone:0123abcd");
        assert!(!format!("{c:?}").contains("0123abcd"));
        assert!(parse_kaggle_json(r#"{"username":"","key":"k"}"#).is_none());
        assert!(Credentials::new("a:b", "k").is_none());
    }

    #[test]
    fn layout_is_kagglehubs() {
        let base = Path::new("/c");
        let d = parse("kaggle:uciml/iris").unwrap();
        assert_eq!(layout_dir(base, &d, 2), Path::new("/c/datasets/uciml/iris/versions/2"));
        let m = parse("kaggle:google/gemma/pyTorch/2b/3").unwrap();
        assert_eq!(layout_dir(base, &m, 3), Path::new("/c/models/google/gemma/pyTorch/2b/3"));
        let c = parse("kaggle://competitions/titanic").unwrap();
        assert_eq!(layout_dir(base, &c, 0), Path::new("/c/competitions/titanic"));
        assert_eq!(marker(Path::new("/c/datasets/a/b/versions/2")), Path::new("/c/datasets/a/b/versions/2.complete"));
    }

    #[test]
    fn real_answers_parse() {
        // Shapes as kaggle.com's public endpoints answered on 2026-11-25 (trimmed).
        let hits = Json::parse(r#"[{"ref":"uciml/iris","titleNullable":"Iris Species","totalBytes":3687,"licenseName":"CC0: Public Domain","downloadCount":968575,"voteCount":5019,"lastUpdated":"2016-09-27T07:38:05.44Z","usabilityRating":0.79,"currentVersionNumber":2}]"#).unwrap();
        let h = &dataset_hits(&hits)[0];
        assert_eq!((h.handle.as_str(), h.title.as_str(), h.size, h.version, h.updated.as_str()), ("uciml/iris", "Iris Species", 3687, 2, "2016-09-27"));
        let m = Json::parse(r#"{"models":[{"ref":"google/mobilenet-v2","title":"MobileNet V2","author":"Google","instances":[{"framework":"tensorFlow2","slug":"035-128-classification","versionNumber":1},{"framework":"tfLite","slug":"x","versionNumber":2}]}]}"#).unwrap();
        let mh = &model_hits(&m)[0];
        assert_eq!(mh.frameworks, vec!["tensorFlow2", "tfLite"]);
        let info = model_info_from(m.get("models").and_then(Json::as_array).unwrap().first().unwrap());
        assert_eq!(info.instances.len(), 2);
        let files = Json::parse(r#"{"datasetFiles":[{"name":"Iris.csv","totalBytes":5107},{"name":"database.sqlite","totalBytes":10240}]}"#).unwrap();
        let view = Json::parse(r#"{"ref":"uciml/iris","currentVersionNumber":2,"versions":[{"versionNumber":1,"creationDate":"2016-01-01T00:00:00Z"},{"versionNumber":2,"creationDate":"2016-09-27T00:00:00Z","versionNotes":"Republish"}]}"#).unwrap();
        let d = dataset_info_from(&view, &files, None);
        assert_eq!((d.version, d.versions[0].0, d.files.len(), d.files[0].size), (2, 2, 2, 5107));
    }
}
