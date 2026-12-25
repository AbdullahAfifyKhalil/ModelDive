//! The Hugging Face Hub: `hf://owner/repo[@revision][/path]` and Hub URLs, the models API
//! (search, repository info, branches), choosing which files a model needs, and opening a
//! repository as a stub folder whose weights stay on the server.

use std::path::{Path, PathBuf};

use super::{http, RemoteError};
use crate::{obj, Json};

/// `https://huggingface.co`, or `MODELDIVE_HUB_ENDPOINT` / `HF_ENDPOINT` (tests use a loopback
/// stand-in).
pub fn endpoint() -> String {
    for k in ["MODELDIVE_HUB_ENDPOINT", "HF_ENDPOINT"] {
        if let Ok(e) = std::env::var(k) {
            if e.starts_with("http://") || e.starts_with("https://") {
                return e.trim_end_matches('/').to_string();
            }
        }
    }
    "https://huggingface.co".into()
}

/// A repository, a revision and an optional file inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub repo: String,
    pub revision: String,
    pub path: Option<String>,
}

fn valid_part(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && crate::map::validate_path_segment(s).is_ok()
        && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

fn valid_repo(repo: &str) -> bool {
    let mut parts = repo.split('/');
    matches!((parts.next(), parts.next(), parts.next()), (Some(o), Some(r), None) if valid_part(o) && valid_part(r))
}

fn valid_path(p: &str) -> bool {
    !p.is_empty() && p.len() < 1024 && !p.contains(['?', '#']) && crate::map::validate_rel_path(p).is_ok()
}

/// Parse what the user typed or pasted: `owner/repo`, `hf://owner/repo@rev/path`, or a Hub URL
/// (`/owner/repo`, `/tree/rev`, `/blob/rev/path`, `/resolve/rev/path`).
pub fn parse(text: &str) -> Option<Spec> {
    let t = text.trim();
    let (rest, url_form) = if let Some(r) = t.strip_prefix("hf://") {
        (r.strip_prefix("models/").unwrap_or(r), false)
    } else if let Some(i) = t.find("huggingface.co/").or_else(|| t.find("hf.co/")) {
        let after = &t[i..];
        (after.split_once('/').map_or("", |(_, r)| r), true)
    } else {
        (t, false)
    };
    let rest = rest.split(['?', '#']).next().unwrap_or("").trim_end_matches('/');
    let mut parts = rest.splitn(3, '/');
    let owner = parts.next()?;
    let repo_rev = parts.next()?;
    let tail = parts.next();
    let (repo, at_rev) = match repo_rev.split_once('@') {
        Some((r, v)) => (r, Some(v.to_string())),
        None => (repo_rev, None),
    };
    if !valid_part(owner) || !valid_part(repo) || owner == "api" || owner == "datasets" || owner == "spaces" {
        return None;
    }
    let mut revision = at_rev.unwrap_or_else(|| "main".into());
    let mut path = None;
    if let Some(tail) = tail {
        if url_form {
            let mut p = tail.splitn(3, '/');
            if let (Some("tree" | "blob" | "resolve"), Some(rev), file) = (p.next(), p.next(), p.next()) {
                revision = rev.to_string();
                path = file.map(str::to_string);
            }
        } else {
            path = Some(tail.to_string());
        }
    }
    if crate::map::validate_revision_or_sha(&revision).is_err() {
        return None;
    }
    if path.as_deref().is_some_and(|p| !valid_path(p)) {
        return None;
    }
    Some(Spec { repo: format!("{owner}/{repo}"), revision, path })
}

/// The URL that serves a file's bytes (follows to the CDN for LFS and Xet files).
pub fn resolve_url(repo: &str, revision: &str, path: &str) -> String {
    let enc: String = path.split('/').map(percent).collect::<Vec<_>>().join("/");
    format!("{}/{repo}/resolve/{}/{enc}", endpoint(), percent(revision))
}

pub fn percent(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// One file of a repository.
#[derive(Debug, Clone, PartialEq)]
pub struct RepoFile {
    pub path: String,
    pub size: u64,
    /// LFS sha256 or git blob id.
    pub etag: String,
}

/// What the models API says about a repository at a revision.
#[derive(Debug, Clone, Default)]
pub struct RepoInfo {
    pub id: String,
    pub revision: String,
    /// The commit the revision points to now.
    pub sha: String,
    pub pipeline_tag: Option<String>,
    pub library: Option<String>,
    pub tags: Vec<String>,
    pub license: Option<String>,
    pub gated: bool,
    pub private: bool,
    pub downloads: u64,
    pub likes: u64,
    pub files: Vec<RepoFile>,
    /// From the cache because the network was not there.
    pub from_cache: bool,
    pub raw: Json,
}

impl RepoInfo {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
    pub fn file(&self, path: &str) -> Option<&RepoFile> {
        self.files.iter().find(|f| f.path == path)
    }
}

fn api_cache(url: &str) -> PathBuf {
    super::root().join("api").join(format!("{}.json", super::cache::key_of(url)))
}

/// GET a JSON API answer; remembered on disk so the repository opens again offline.
pub fn api(url: &str) -> Result<(Json, bool), RemoteError> {
    let cached = || std::fs::read_to_string(api_cache(url)).ok().and_then(|t| Json::parse(&t).ok());
    if super::offline() {
        return cached().map(|j| (j, true)).ok_or_else(|| RemoteError::Offline(url.into()));
    }
    let mut g = http::Get::new(url);
    g.token = super::token();
    g.max_time = 30;
    g.accept_json = true;
    match http::get(&g) {
        Ok(r) => {
            let text = String::from_utf8_lossy(&r.body).to_string();
            let j = Json::parse(&text).map_err(|e| RemoteError::Corrupt(e.to_string()))?;
            let p = api_cache(url);
            let _ = crate::map::atomic_write(&p, text.as_bytes());
            Ok((j, false))
        }
        Err(e @ (RemoteError::Offline(_) | RemoteError::Timeout | RemoteError::Network(_))) => cached().map(|j| (j, true)).ok_or(e),
        Err(e) => Err(e),
    }
}

fn strings(j: Option<&Json>) -> Vec<String> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect()
}

fn num(j: &Json, k: &str) -> u64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as u64
}

/// Read a models-API answer (`/api/models/{repo}/revision/{rev}?blobs=true`).
pub fn info_from(j: &Json, revision: &str) -> RepoInfo {
    let s = |k: &str| j.get(k).and_then(Json::as_str).map(str::to_string);
    let mut files: Vec<RepoFile> = j
        .get("siblings")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|f| {
            let path = f.get("rfilename").and_then(Json::as_str)?.to_string();
            if !valid_path(&path) {
                return None;
            }
            let lfs = f.get("lfs");
            let size = lfs.map_or_else(|| num(f, "size"), |l| num(l, "size").max(num(f, "size")));
            let etag = lfs.and_then(|l| l.get("sha256")).or_else(|| f.get("blobId")).and_then(Json::as_str).unwrap_or("").to_string();
            Some(RepoFile { path, size, etag })
        })
        .collect();
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let tags = strings(j.get("tags"));
    let license = j.at(&["cardData", "license"]).and_then(Json::as_str).map(str::to_string).or_else(|| tags.iter().find_map(|t| t.strip_prefix("license:").map(str::to_string)));
    let raw_id = s("id").or_else(|| s("modelId")).unwrap_or_default();
    let id = if valid_repo(&raw_id) { raw_id } else { String::new() };
    let raw_sha = s("sha").unwrap_or_default();
    let sha = if crate::map::validate_revision_or_sha(&raw_sha).is_ok() { raw_sha } else { String::new() };
    let rev = if crate::map::validate_revision_or_sha(revision).is_ok() { revision.to_string() } else { "main".to_string() };
    RepoInfo {
        id,
        revision: rev,
        sha,
        pipeline_tag: s("pipeline_tag"),
        library: s("library_name"),
        tags,
        license,
        gated: j.get("gated").is_some_and(|g| g.as_bool() != Some(false) && !g.is_null()),
        private: j.get("private").and_then(Json::as_bool).unwrap_or(false),
        downloads: num(j, "downloads"),
        likes: num(j, "likes"),
        files,
        from_cache: false,
        raw: j.clone(),
    }
}

/// Information about a repository at a revision, with file sizes.
pub fn repo_info(repo: &str, revision: &str) -> Result<RepoInfo, RemoteError> {
    let url = format!("{}/api/models/{repo}/revision/{}?blobs=true", endpoint(), percent(revision));
    let (j, from_cache) = api(&url)?;
    if j.get("error").is_some() {
        return Err(RemoteError::NotFound(j.get("error").and_then(Json::as_str).unwrap_or("").into()));
    }
    let mut info = info_from(&j, revision);
    info.from_cache = from_cache;
    if info.id.is_empty() {
        info.id = repo.into();
    }
    Ok(info)
}

/// Branch and tag names.
pub fn refs(repo: &str) -> Result<Vec<String>, RemoteError> {
    let (j, _) = api(&format!("{}/api/models/{repo}/refs", endpoint()))?;
    let mut out = Vec::new();
    for k in ["branches", "tags"] {
        for r in j.get(k).and_then(Json::as_array).unwrap_or(&[]) {
            if let Some(n) = r.get("name").and_then(Json::as_str) {
                out.push(n.to_string());
            }
        }
    }
    Ok(out)
}

/// A search result.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub id: String,
    pub pipeline_tag: Option<String>,
    pub library: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
}

/// How to order a search.
pub const SORTS: [&str; 4] = ["downloads", "likes", "trendingScore", "lastModified"];

/// Search models. `task` is a pipeline tag ("text-generation"), `library` a library name.
pub fn search(query: &str, task: Option<&str>, library: Option<&str>, sort: &str, limit: usize) -> Result<Vec<Hit>, RemoteError> {
    let mut url = format!("{}/api/models?search={}&sort={}&direction=-1&limit={}", endpoint(), percent(query.trim()), percent(sort), limit.clamp(1, 100));
    if let Some(t) = task.filter(|t| !t.is_empty()) {
        url.push_str(&format!("&pipeline_tag={}", percent(t)));
    }
    if let Some(l) = library.filter(|l| !l.is_empty()) {
        url.push_str(&format!("&library={}", percent(l)));
    }
    let (j, _) = api(&url)?;
    Ok(hits_from(&j))
}

pub fn hits_from(j: &Json) -> Vec<Hit> {
    j.as_array()
        .unwrap_or(&[])
        .iter()
        .filter_map(|m| {
            Some(Hit {
                id: m.get("id").or_else(|| m.get("modelId")).and_then(Json::as_str)?.to_string(),
                pipeline_tag: m.get("pipeline_tag").and_then(Json::as_str).map(str::to_string),
                library: m.get("library_name").and_then(Json::as_str).map(str::to_string),
                downloads: num(m, "downloads"),
                likes: num(m, "likes"),
                gated: m.get("gated").is_some_and(|g| g.as_bool() != Some(false) && !g.is_null()),
            })
        })
        .collect()
}

/// Files fetched whole when a repository is opened: configuration, tokenizer, model card.
pub fn is_small_file(f: &RepoFile) -> bool {
    let p = f.path.to_lowercase();
    let name = p.rsplit('/').next().unwrap_or(&p);
    let kind = name.ends_with(".json") || name.ends_with(".txt") || name.ends_with(".md") || name.ends_with(".model") || name.ends_with(".spm") || name.ends_with(".tiktoken") || name.ends_with(".yaml") || name.ends_with(".yml") || name == "merges.txt" || name.ends_with(".jinja");
    kind && f.size <= 40 << 20 && !name.starts_with('.')
}

pub fn is_weights(path: &str) -> bool {
    let p = path.to_lowercase();
    [".safetensors", ".gguf", ".onnx", ".onnx_data", ".onnx.data", ".bin", ".pt", ".pth", ".ckpt", ".npz", ".msgpack", ".h5", ".data", ".pb", ".tflite", ".mlmodel"].iter().any(|e| p.ends_with(e))
}

/// A classical model's file (scikit-learn, XGBoost, LightGBM, CatBoost, PMML). These are read
/// whole, so opening a repository fetches them with the configuration instead of streaming.
fn is_classic(f: &RepoFile) -> bool {
    let p = f.path.to_lowercase();
    !p.starts_with('.') && f.size > 0 && f.size <= 64 << 20 && [".pkl", ".pickle", ".joblib", ".sav", ".ubj", ".cbm", ".pmml"].iter().any(|e| p.ends_with(e))
}

/// The quantisation label in a GGUF file name ("Q4_K_M", "IQ2_XS", "F16"…).
pub fn quant_label(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let stem = name.trim_end_matches(".gguf");
    let upper = stem.to_uppercase();
    let pieces: Vec<&str> = upper.split(['-', '.', '_']).collect();
    // Join pieces from the first that starts like a quant name.
    for (i, p) in pieces.iter().enumerate() {
        let starts = (p.starts_with('Q') || p.starts_with("IQ")) && p.chars().nth(if p.starts_with("IQ") { 2 } else { 1 }).is_some_and(|c| c.is_ascii_digit());
        if starts || ["F16", "F32", "BF16", "FP16", "FP32"].contains(p) {
            let mut label = p.to_string();
            for q in &pieces[i + 1..] {
                if q.len() <= 2 && q.chars().all(|c| c.is_ascii_alphanumeric()) {
                    label.push('_');
                    label.push_str(q);
                } else {
                    break;
                }
            }
            return label;
        }
    }
    stem.to_string()
}

/// GGUF variants of a repository: (label, files, total size), smallest first. Split files
/// (`-00001-of-00003`) form one variant.
pub fn gguf_variants(info: &RepoInfo) -> Vec<(String, Vec<String>, u64)> {
    let mut out: Vec<(String, Vec<String>, u64)> = Vec::new();
    for f in info.files.iter().filter(|f| f.path.to_lowercase().ends_with(".gguf")) {
        let name = f.path.to_lowercase();
        if name.contains("mmproj") {
            continue;
        }
        let label = quant_label(&f.path);
        let key = split_group(&f.path);
        match out.iter_mut().find(|v| v.1.first().map(|p| split_group(p)) == Some(key.clone())) {
            Some(v) => {
                v.1.push(f.path.clone());
                v.2 += f.size;
            }
            None => out.push((label, vec![f.path.clone()], f.size)),
        }
    }
    out.sort_by_key(|v| v.2);
    out
}

/// A split GGUF file's group ("m-Q4_K_M-00001-of-00003.gguf" → "m-Q4_K_M"); the path otherwise.
fn split_group(path: &str) -> String {
    match path.find("-of-") {
        Some(i) => path[..i].rsplit_once('-').map_or(path.to_string(), |(a, _)| a.to_string()),
        None => path.to_string(),
    }
}

/// The default GGUF variant: Q4_K_M, else the smallest of Q4/Q5, else the smallest.
pub fn default_variant(variants: &[(String, Vec<String>, u64)]) -> Option<usize> {
    variants.iter().position(|v| v.0 == "Q4_K_M").or_else(|| variants.iter().position(|v| v.0.starts_with("Q4") || v.0.starts_with("Q5"))).or(if variants.is_empty() { None } else { Some(0) })
}

/// The files a model needs: configuration + tokenizer + one set of weights (safetensors over
/// PyTorch `.bin`; one GGUF variant; one ONNX graph with its external data; for diffusers, every
/// component folder). `gguf` picks the GGUF variant (index into `gguf_variants`).
pub fn choose_files(info: &RepoInfo, gguf: Option<usize>) -> Vec<String> {
    let mut out: Vec<String> = info.files.iter().filter(|f| is_small_file(f)).map(|f| f.path.clone()).collect();
    let weights: Vec<&RepoFile> = info.files.iter().filter(|f| is_weights(&f.path)).collect();
    if weights.is_empty() {
        out.extend(info.files.iter().filter(|f| is_classic(f)).map(|f| f.path.clone()));
        return out;
    }
    let variants = gguf_variants(info);
    if !variants.is_empty() {
        if let Some(v) = gguf.or_else(|| default_variant(&variants)).and_then(|i| variants.get(i)) {
            out.extend(v.1.iter().cloned());
        }
        return out;
    }
    // Group by folder (diffusers components, sentence-transformers modules).
    let mut folders: Vec<String> = weights.iter().map(|f| f.path.rsplit_once('/').map_or(String::new(), |(d, _)| d.to_string())).collect();
    folders.sort();
    folders.dedup();
    let diffusers = info.file("model_index.json").is_some();
    let has_main = weights.iter().any(|f| !f.path.contains('/') && !f.path.to_lowercase().ends_with(".onnx") && !f.path.to_lowercase().ends_with(".onnx_data"));
    for dir in folders {
        let here: Vec<&&RepoFile> = weights.iter().filter(|f| f.path.rsplit_once('/').map_or("", |(d, _)| d) == dir).collect();
        let in_dir = |f: &&&RepoFile| f.path.rsplit_once('/').map_or(f.path.as_str(), |(_, n)| n).to_lowercase();
        // ONNX folders are their own format; prefer it only when nothing else is there.
        let st: Vec<_> = here.iter().filter(|f| in_dir(f).ends_with(".safetensors")).collect();
        let bin: Vec<_> = here.iter().filter(|f| { let n = in_dir(f); n.ends_with(".bin") || n.ends_with(".pt") || n.ends_with(".pth") || n.ends_with(".ckpt") }).collect();
        let onnx: Vec<_> = here.iter().filter(|f| in_dir(f).ends_with(".onnx")).collect();
        let pick_variant = |list: &[&&&RepoFile]| -> Vec<String> {
            // Prefer the plain variant over fp16 / ema / quantised copies of the same weights.
            let plain: Vec<String> = list.iter().filter(|f| { let n = in_dir(f); !n.contains(".fp16.") && !n.contains("_fp16") && !n.contains("ema") && !n.contains("quant") && !n.contains("int8") && !n.contains("q4") }).map(|f| f.path.clone()).collect();
            if plain.is_empty() { list.iter().take(1).map(|f| f.path.clone()).collect() } else { plain }
        };
        let top_level = dir.is_empty();
        if !st.is_empty() {
            out.extend(pick_variant(&st));
        } else if !bin.is_empty() {
            out.extend(pick_variant(&bin));
        } else if !onnx.is_empty() && (diffusers || top_level || !has_main) {
            let chosen = pick_variant(&onnx);
            for c in chosen.iter().take(1) {
                out.push(c.clone());
                // External data beside it ("model.onnx_data", "model.onnx.data").
                for f in &here {
                    if f.path.starts_with(c.as_str()) && f.path != *c {
                        out.push(f.path.clone());
                    }
                }
            }
        }
    }
    if has_main && !diffusers {
        // A top-level model and copies in subfolders (onnx/, openvino/, coreml/): keep the top
        // level and sentence-transformers modules ("2_Dense/").
        out.retain(|p| !is_weights(p) || !p.contains('/') || p.split('/').next().is_some_and(|d| d.split_once('_').is_some_and(|(n, _)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))));
    }
    out.sort();
    out.dedup();
    out
}

/// The folder a repository's revision is opened in. Always strictly inside `<root>/repos/`.
pub fn stub_dir(info: &RepoInfo) -> PathBuf {
    let repo_seg = if valid_repo(&info.id) {
        info.id.replace('/', "--")
    } else {
        format!("invalid-{}", super::cache::key_of(&info.id))
    };
    let raw_commit = if info.sha.is_empty() { info.revision.as_str() } else { info.sha.as_str() };
    let commit = if crate::map::validate_revision_or_sha(raw_commit).is_ok() {
        raw_commit.to_string()
    } else {
        format!("rev-{}", super::cache::key_of(raw_commit))
    };
    super::root().join("repos").join(repo_seg).join(commit)
}

/// Fetch a small file whole (cached on disk by its etag) and write it into the stub folder.
fn fetch_small(info: &RepoInfo, f: &RepoFile, dir: &Path) -> Result<(), RemoteError> {
    let out = crate::map::safe_rel_path(dir, &f.path).map_err(|e| RemoteError::Corrupt(e.0))?;
    if out.is_file() && std::fs::metadata(&out).map(|m| m.len()).ok() == Some(f.size) {
        return Ok(());
    }
    let rev = if info.sha.is_empty() { info.revision.as_str() } else { info.sha.as_str() };
    let rf = super::RemoteFile::new(&resolve_url(&info.id, rev, &f.path), f.size, &f.etag, &f.path);
    let mut buf = vec![0u8; f.size as usize];
    if f.size > 0 {
        rf.try_read_at(0, &mut buf)?;
    }
    crate::map::verify_under(dir, &out).map_err(|e| RemoteError::Corrupt(e.0))?;
    crate::map::atomic_write(&out, &buf).map_err(|e| RemoteError::Io(e.to_string()))
}

/// Open a repository (or one file of it) as a stub folder: small files fetched, weights left on
/// the server as placeholders. Returns the path to open with `readers::open`.
pub fn materialize(info: &RepoInfo, chosen: &[String], progress: &dyn Fn(f32, &str)) -> Result<PathBuf, RemoteError> {
    if !valid_repo(&info.id) {
        return Err(RemoteError::Corrupt(format!("invalid repository id '{}'", info.id)));
    }
    if !info.sha.is_empty() {
        crate::map::validate_revision_or_sha(&info.sha).map_err(|e| RemoteError::Corrupt(e.0))?;
    }
    crate::map::validate_revision_or_sha(&info.revision).map_err(|e| RemoteError::Corrupt(e.0))?;
    let root = super::root();
    let _ = std::fs::create_dir_all(&root);
    let dir = stub_dir(info);
    crate::map::verify_under(&root, &dir).map_err(|e| RemoteError::Corrupt(e.0))?;
    std::fs::create_dir_all(&dir).map_err(|e| RemoteError::Io(e.to_string()))?;
    crate::map::verify_under(&root, &dir).map_err(|e| RemoteError::Corrupt(e.0))?;
    let rev = if info.sha.is_empty() { info.revision.as_str() } else { info.sha.as_str() };
    let mut entries = Vec::new();
    let mut small = Vec::new();
    for p in chosen {
        let Some(f) = info.file(p) else { continue };
        if !valid_path(&f.path) {
            continue;
        }
        if is_weights(&f.path) || !is_small_file(f) && !is_classic(f) {
            entries.push((f.path.clone(), resolve_url(&info.id, rev, &f.path), f.size, f.etag.clone()));
        } else {
            small.push(f);
        }
    }
    let manifest = obj! {
        "repo" => info.id.clone(),
        "revision" => info.revision.clone(),
        "sha" => info.sha.clone(),
        "pipeline_tag" => info.pipeline_tag.clone(),
        "library_name" => info.library.clone(),
        "tags" => info.tags.clone(),
        "license" => info.license.clone(),
        "gated" => info.gated,
        "total" => entries.iter().map(|e| e.2).sum::<u64>(),
        "repo_total" => info.total_size(),
    };
    write_stub_or_io(&dir, manifest, &entries)?;
    for (i, f) in small.iter().enumerate() {
        progress(i as f32 / small.len().max(1) as f32, &f.path);
        if let Err(e) = fetch_small(info, f, &dir) {
            // A model card or optional file missing offline is fine; configuration is not.
            let needed = f.path.ends_with("config.json") || f.path == "model_index.json" || f.path.ends_with(".index.json");
            if needed || !matches!(e, RemoteError::Offline(_)) {
                return Err(e);
            }
        }
    }
    // Opening one file: the path is that file; else the folder.
    let weights: Vec<&(String, String, u64, String)> = entries.iter().filter(|e| is_weights(&e.0)).collect();
    if weights.len() == 1 && !weights[0].0.contains('/') && info.file("model_index.json").is_none() && !weights[0].0.ends_with(".onnx_data") {
        let p = crate::map::safe_rel_path(&dir, &weights[0].0).map_err(|e| RemoteError::Corrupt(e.0))?;
        if p.extension().is_some_and(|e| e == "gguf" || e == "onnx") {
            return Ok(p);
        }
    }
    Ok(dir)
}

fn write_stub_or_io(dir: &Path, manifest: Json, entries: &[(String, String, u64, String)]) -> Result<(), RemoteError> {
    super::write_stub(dir, manifest, entries).map_err(|e| RemoteError::Io(e.to_string()))
}

/// Open what the user named (`hf://…` or a Hub URL): fetch the repository's information (or use
/// the cached copy offline), choose the files, and make the stub folder.
pub fn open_spec(spec: &Spec, gguf: Option<usize>, progress: &dyn Fn(f32, &str)) -> Result<PathBuf, RemoteError> {
    let info = match repo_info(&spec.repo, &spec.revision) {
        Ok(i) => i,
        Err(e @ (RemoteError::Offline(_) | RemoteError::Timeout | RemoteError::Network(_))) => {
            // A kept local copy of this revision opens as a normal folder.
            if let Some(snap) = super::local_copy::local_ref(&spec.repo, &spec.revision).map(|sha| super::local_copy::repo_dir(&spec.repo).join("snapshots").join(sha)).filter(|d| d.is_dir()) {
                return match &spec.path {
                    Some(p) => crate::map::safe_rel_path(&snap, p).map_err(|err| RemoteError::Corrupt(err.0)),
                    None => Ok(snap),
                };
            }
            // Never asked before offline: the newest stub folder still opens.
            return match cached_stub(&spec.repo) {
                Some(d) => match &spec.path {
                    Some(p) => crate::map::safe_rel_path(&d, p).map_err(|err| RemoteError::Corrupt(err.0)),
                    None => Ok(d),
                },
                None => Err(e),
            };
        }
        Err(e) => return Err(e),
    };
    let chosen = match &spec.path {
        Some(p) => {
            if info.file(p).is_none() {
                return Err(RemoteError::NotFound(p.clone()));
            }
            let mut c: Vec<String> = info.files.iter().filter(|f| is_small_file(f) && (!f.path.contains('/') || p.rsplit_once('/').is_some_and(|(d, _)| f.path.starts_with(&format!("{d}/"))))).map(|f| f.path.clone()).collect();
            c.push(p.clone());
            // External data and shard indexes that go with the file.
            for f in &info.files {
                if f.path != *p && f.path.starts_with(p.as_str()) && is_weights(&f.path) {
                    c.push(f.path.clone());
                }
            }
            c
        }
        None => choose_files(&info, gguf),
    };
    // Kept earlier ("Keep a local copy"): the standard cache folder, no stub and no network.
    let want: Vec<(String, u64)> = chosen.iter().map(|p| (p.clone(), info.file(p).map_or(0, |f| f.size))).collect();
    if let Some(snap) = super::local_copy::local_snapshot(&info.id, &info.sha, &want) {
        return match &spec.path {
            Some(p) => crate::map::safe_rel_path(&snap, p).map_err(|err| RemoteError::Corrupt(err.0)),
            None => Ok(snap),
        };
    }
    let dir = materialize(&info, &chosen, progress)?;
    match &spec.path {
        Some(p) if is_weights(p) => crate::map::safe_rel_path(&stub_dir(&info), p).map_err(|err| RemoteError::Corrupt(err.0)),
        _ => Ok(dir),
    }
}

/// A plain `https://…` file (not on the Hub): its size from a one-byte range request, then a
/// stub folder holding just that file.
pub fn open_url(url: &str) -> Result<PathBuf, RemoteError> {
    let name = url.split(['?', '#']).next().unwrap_or(url).rsplit('/').next().unwrap_or("file").to_string();
    if crate::map::validate_path_segment(&name).is_err() || !valid_path(&name) {
        return Err(RemoteError::NotFound(url.into()));
    }
    let dir = super::root().join("urls").join(super::cache::key_of(url));
    let manifest = dir.join(super::MANIFEST);
    if super::offline() && manifest.is_file() {
        return crate::map::safe_rel_path(&dir, &name).map_err(|e| RemoteError::Corrupt(e.0));
    }
    super::conn::check_url_ssrf(url)?;
    let mut g = http::Get::new(url);
    g.range = Some((0, 0));
    g.max_time = 30;
    let r = match http::get(&g) {
        Ok(r) => r,
        Err(e @ (RemoteError::Offline(_) | RemoteError::Timeout | RemoteError::Network(_))) if manifest.is_file() => {
            let _ = e;
            return crate::map::safe_rel_path(&dir, &name).map_err(|err| RemoteError::Corrupt(err.0));
        }
        Err(e) => return Err(e),
    };
    let size = r.total_size().ok_or_else(|| RemoteError::Corrupt(format!("{url}: the server does not support range requests")))?;
    let etag = r.header("etag").unwrap_or("").trim_matches('"').to_string();
    super::write_stub(&dir, obj! { "repo" => Json::Null, "url" => url, "total" => size }, &[(name.clone(), url.to_string(), size, etag)]).map_err(|e| RemoteError::Io(e.to_string()))?;
    crate::map::safe_rel_path(&dir, &name).map_err(|e| RemoteError::Corrupt(e.0))
}

/// `hf://…`, a Hub URL or an `https://` file, opened as a stub path; `None` for local paths.
pub fn resolve(text: &str, progress: &dyn Fn(f32, &str)) -> Option<Result<PathBuf, RemoteError>> {
    let t = text.trim();
    if let Some(r) = super::kaggle::resolve_text(t, progress) {
        return Some(r);
    }
    let on_hub = t.starts_with("hf://") || t.contains("://huggingface.co/") || t.contains("://hf.co/");
    if on_hub {
        let r = match parse(t) {
            Some(spec) => open_spec(&spec, None, progress),
            None => Err(RemoteError::NotFound(t.into())),
        };
        // MODELDIVE_STREAM=1 (command line): stream the weights into memory when mapped.
        if let (Ok(p), true) = (&r, std::env::var_os("MODELDIVE_STREAM").is_some()) {
            if let Some(d) = super::stub_folder(p) {
                super::set_stream(&d, true);
            }
        }
        return Some(r);
    }
    if t.starts_with("https://") || t.starts_with("http://") {
        return Some(open_url(t));
    }
    None
}

/// The newest stub folder of a repository already on disk (to open it offline).
pub fn cached_stub(repo: &str) -> Option<PathBuf> {
    if !valid_repo(repo) {
        return None;
    }
    let base = super::root().join("repos").join(repo.replace('/', "--"));
    std::fs::read_dir(base).ok()?.flatten().filter(|e| e.path().join(super::MANIFEST).is_file()).max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok()).map(|e| e.path())
}

/// The repository's README (model card), at most 512 KB; cached for offline use.
pub fn readme(info: &RepoInfo) -> Result<String, RemoteError> {
    let Some(f) = info.file("README.md").filter(|f| f.size <= 512 << 10) else { return Ok(String::new()) };
    let rev = if info.sha.is_empty() { info.revision.as_str() } else { info.sha.as_str() };
    let rf = super::RemoteFile::new(&resolve_url(&info.id, rev, &f.path), f.size, &f.etag, &f.path);
    let mut buf = vec![0u8; f.size as usize];
    rf.try_read_at(0, &mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// The model card: the README's front matter (licence, tags, base model) and its first lines.
pub fn card_summary(readme: &str) -> (Vec<(String, String)>, String) {
    let mut fields = Vec::new();
    let mut body = readme;
    if let Some(rest) = readme.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            for line in rest[..end].lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    let v = v.trim().trim_matches('"');
                    if !k.is_empty() && !k.starts_with('-') && !line.starts_with(' ') && !v.is_empty() {
                        fields.push((k.to_string(), v.to_string()));
                    }
                }
            }
            body = &rest[end + 4..];
        }
    }
    // The first paragraph that is prose, without markdown decoration.
    let mut summary = String::new();
    for para in body.split("\n\n") {
        let p = para.trim();
        if p.is_empty() || p.starts_with('#') || p.starts_with('<') || p.starts_with('|') || p.starts_with("```") || p.starts_with('!') || p.starts_with('[') && p.ends_with(')') {
            continue;
        }
        summary = p.replace('\n', " ").chars().take(600).collect();
        break;
    }
    (fields, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_specs() {
        let s = parse("Qwen/Qwen2.5-1.5B-Instruct").unwrap();
        assert_eq!((s.repo.as_str(), s.revision.as_str(), s.path.as_deref()), ("Qwen/Qwen2.5-1.5B-Instruct", "main", None));
        let s = parse("hf://a/b@v1.0/sub/model.safetensors").unwrap();
        assert_eq!((s.revision.as_str(), s.path.as_deref()), ("v1.0", Some("sub/model.safetensors")));
        let s = parse("https://huggingface.co/a/b/blob/dev/x.gguf?download=true").unwrap();
        assert_eq!((s.repo.as_str(), s.revision.as_str(), s.path.as_deref()), ("a/b", "dev", Some("x.gguf")));
        let s = parse("https://huggingface.co/a/b/tree/main").unwrap();
        assert_eq!(s.path, None);
        assert!(parse("hf://a/../b").is_none());
        assert!(parse("hf://a/b/../../etc/passwd").is_none());
        assert!(parse("just words").is_none());
        assert!(parse("https://huggingface.co/datasets/x/y").is_none());
    }

    #[test]
    fn quant_labels() {
        assert_eq!(quant_label("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(quant_label("model.IQ2_XS.gguf"), "IQ2_XS");
        assert_eq!(quant_label("tinyllama-1.1b-chat-v1.0.Q8_0.gguf"), "Q8_0");
        assert_eq!(quant_label("x-f16.gguf"), "F16");
    }

    fn info(files: &[(&str, u64)]) -> RepoInfo {
        RepoInfo { id: "a/b".into(), revision: "main".into(), sha: "abc".into(), files: files.iter().map(|(p, s)| RepoFile { path: p.to_string(), size: *s, etag: String::new() }).collect(), ..Default::default() }
    }

    #[test]
    fn chooses_files() {
        let i = info(&[("config.json", 700), ("model-00001-of-00002.safetensors", 9), ("model-00002-of-00002.safetensors", 9), ("model.safetensors.index.json", 50), ("pytorch_model.bin", 18), ("tokenizer.json", 7000), ("onnx/model.onnx", 5), ("README.md", 10), (".gitattributes", 1)]);
        let c = choose_files(&i, None);
        assert_eq!(c, vec!["README.md", "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json", "tokenizer.json"]);
        // Marian keeps its two tokenizers in .spm files; table models are pickles read whole.
        let m = info(&[("config.json", 1), ("pytorch_model.bin", 300), ("source.spm", 8), ("target.spm", 9), ("tf_model.h5", 300)]);
        assert_eq!(choose_files(&m, None), vec!["config.json", "pytorch_model.bin", "source.spm", "target.spm"]);
        let t = info(&[("config.json", 1), ("model.pkl", 30), ("train.py", 9)]);
        assert_eq!(choose_files(&t, None), vec!["config.json", "model.pkl"]);
        let g = info(&[("m-Q8_0.gguf", 800), ("m-Q4_K_M.gguf", 400), ("m-Q2_K.gguf", 200), ("README.md", 1)]);
        let v = gguf_variants(&g);
        assert_eq!(v.iter().map(|v| v.0.as_str()).collect::<Vec<_>>(), vec!["Q2_K", "Q4_K_M", "Q8_0"]);
        assert_eq!(choose_files(&g, None), vec!["README.md", "m-Q4_K_M.gguf"]);
        assert_eq!(choose_files(&g, Some(0)), vec!["README.md", "m-Q2_K.gguf"]);
        let o = info(&[("onnx/model.onnx", 5), ("onnx/model.onnx_data", 50), ("onnx/model_quantized.onnx", 3), ("config.json", 1)]);
        assert_eq!(choose_files(&o, None), vec!["config.json", "onnx/model.onnx", "onnx/model.onnx_data"]);
        let d = info(&[("model_index.json", 1), ("unet/config.json", 1), ("unet/diffusion_pytorch_model.safetensors", 9), ("unet/diffusion_pytorch_model.fp16.safetensors", 5), ("vae/diffusion_pytorch_model.safetensors", 3)]);
        assert_eq!(choose_files(&d, None), vec!["model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors"]);
    }

    #[test]
    fn card() {
        let (f, s) = card_summary("---\nlicense: apache-2.0\ntags:\n  - x\n---\n# Title\n\nA small model.\nSecond line.\n\nMore.");
        assert_eq!(f, vec![("license".to_string(), "apache-2.0".to_string())]);
        assert_eq!(s, "A small model. Second line.");
    }
}
