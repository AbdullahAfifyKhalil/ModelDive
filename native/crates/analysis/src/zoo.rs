//! Model zoo on disk (ROADMAP F47): every model already on this computer — the Hugging Face cache,
//! Ollama's library, LM Studio's folder, Downloads and any folder the user adds — found without
//! opening anything but directory listings and, for duplicates, the first and last 64 KB of the
//! largest weights file.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json};

const WEIGHTS: &[&str] = &["safetensors", "gguf", "onnx", "pt", "pth", "ckpt", "tflite", "mlmodel", "h5", "keras", "npz", "ggml", "pte", "ort"];
const SKIP: &[&str] = &["node_modules", "Library", "Applications", "target", "blobs", "__pycache__", "site-packages", ".venv", "venv"];
/// Files smaller than this are not models (fixtures, adapters' configs).
const MIN_BYTES: u64 = 64 * 1024;
const MAX_DEPTH: usize = 7;

#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    /// The file, or the folder for a model kept as a folder (config.json + shards).
    pub path: PathBuf,
    pub format: String,
    pub bytes: u64,
    pub files: usize,
    /// Where it was found: "huggingface", "ollama", "lmstudio" or "folder".
    pub place: String,
    /// Size and the ends of the largest file, hashed: equal keys are copies.
    pub key: u64,
}

impl Entry {
    pub fn to_json(&self) -> Json {
        obj! { "name" => self.name.clone(), "path" => self.path.display().to_string(), "format" => self.format.clone(), "bytes" => self.bytes, "files" => self.files, "place" => self.place.clone(), "key" => format!("{:016x}", self.key) }
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default()
}

/// The places looked at by default, with their kind.
pub fn default_roots() -> Vec<(PathBuf, &'static str)> {
    let h = home();
    let hf = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| std::env::var_os("HF_HOME").map(|p| PathBuf::from(p).join("hub"))).unwrap_or_else(|| h.join(".cache/huggingface/hub"));
    vec![(hf, "huggingface"), (h.join(".lmstudio/models"), "lmstudio"), (h.join(".cache/lm-studio/models"), "lmstudio"), (h.join("models"), "folder"), (h.join("Downloads"), "folder")]
}

fn ext(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

fn is_weights(p: &Path) -> bool {
    let e = ext(p);
    if WEIGHTS.contains(&e.as_str()) {
        return true;
    }
    let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    e == "bin" && (n.starts_with("pytorch_model") || n.starts_with("model") || n.contains("ggml"))
}

fn size(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// FNV-1a of the size and the first and last 64 KB.
pub fn quick_key(p: &Path) -> u64 {
    use std::io::{Read, Seek, SeekFrom};
    let n = size(p);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ n;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h ^= x as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    if let Ok(mut f) = std::fs::File::open(p) {
        let mut buf = vec![0u8; 65536.min(n as usize)];
        if f.read_exact(&mut buf).is_ok() {
            eat(&buf);
        }
        if n > 131072 && f.seek(SeekFrom::End(-65536)).is_ok() && f.read_exact(&mut buf).is_ok() {
            eat(&buf);
        }
    }
    h
}

fn format_of(exts: &[String]) -> String {
    let mut v: Vec<&str> = exts.iter().map(|e| match e.as_str() {
        "pt" | "pth" | "ckpt" => "pytorch",
        "h5" | "keras" => "keras",
        "pte" => "executorch",
        e => e,
    }).collect();
    v.sort_unstable();
    v.dedup();
    v.join("+")
}

/// A folder holding a model as several files: the folder is one entry.
fn folder_entry(dir: &Path, files: &[PathBuf], place: &str) -> Entry {
    let largest = files.iter().max_by_key(|p| size(p)).cloned().unwrap_or_default();
    let exts: Vec<String> = files.iter().map(|p| ext(p)).collect();
    let mut name = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    // Hugging Face cache: models--owner--repo/snapshots/<rev> → owner/repo.
    if let Some(repo) = dir.ancestors().find_map(|a| a.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("models--")).map(|r| r.replacen("--", "/", 1))) {
        name = repo;
    }
    Entry { name, path: dir.to_path_buf(), format: format_of(&exts), bytes: files.iter().map(|p| size(p)).sum(), files: files.len(), place: place.into(), key: quick_key(&largest) }
}

fn walk(dir: &Path, place: &str, depth: usize, found: &mut dyn FnMut(Entry) -> bool) -> bool {
    let Ok(read) = std::fs::read_dir(dir) else { return true };
    let mut entries: Vec<(PathBuf, Option<std::fs::FileType>)> = read.filter_map(|e| e.ok().map(|e| (e.path(), e.file_type().ok()))).collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let weights: Vec<PathBuf> = entries
        .iter()
        .filter(|(p, ft)| !ft.as_ref().is_some_and(|t| t.is_dir()) && !p.is_dir() && is_weights(p) && size(p) >= MIN_BYTES)
        .map(|(p, _)| p.clone())
        .collect();
    let has_config = entries.iter().any(|(p, _)| p.file_name().is_some_and(|n| n == "config.json" || n == "model_index.json"));
    if !weights.is_empty() {
        // A folder of shards or a Hugging Face-style folder is one model; loose files are each one.
        let shards = weights.iter().filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains("-of-"))).count();
        if has_config || shards == weights.len() && shards > 1 {
            if !found(folder_entry(dir, &weights, place)) {
                return false;
            }
        } else {
            for w in &weights {
                let name = w.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                if !found(Entry { name, path: w.clone(), format: format_of(&[ext(w)]), bytes: size(w), files: 1, place: place.into(), key: quick_key(w) }) {
                    return false;
                }
            }
        }
    }
    if depth >= MAX_DEPTH {
        return true;
    }
    for (c, ft) in entries {
        let n = c.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        // Use file_type (lstat) so symlinked directories cannot cause infinite loops.
        if n.starts_with('.') || SKIP.contains(&n.as_str()) || !ft.is_some_and(|t| t.is_dir()) {
            continue;
        }
        // Core ML packages and diffusers folders are models with sub-folders: one entry each.
        if n.ends_with(".mlpackage") || n.ends_with(".mlmodelc") {
            if !found(Entry { name: n.clone(), path: c.clone(), format: "coreml".into(), bytes: dir_size(&c, 0), files: 1, place: place.into(), key: 0 }) {
                return false;
            }
            continue;
        }
        if !walk(&c, place, depth + 1, found) {
            return false;
        }
    }
    true
}

fn dir_size(d: &Path, depth: usize) -> u64 {
    let Ok(read) = std::fs::read_dir(d) else { return 0 };
    read.filter_map(|e| e.ok())
        .map(|e| {
            let ft = e.file_type().ok();
            let p = e.path();
            if ft.is_some_and(|t| t.is_dir()) && depth < 6 {
                dir_size(&p, depth + 1)
            } else if ft.is_some_and(|t| t.is_file()) {
                size(&p)
            } else {
                0
            }
        })
        .sum()
}

/// Scan the given roots (default places when empty) plus Ollama's library. `found` sees each
/// model as it is found and returns false to stop.
pub fn scan(extra: &[PathBuf], found: &mut dyn FnMut(Entry) -> bool) {
    let mut roots = default_roots();
    roots.extend(extra.iter().map(|p| (p.clone(), "folder")));
    for m in modeldive_core::ollama::library() {
        let key = quick_key(&m.path);
        if !found(Entry { name: m.name, path: m.path, format: "gguf".into(), bytes: m.size, files: 1, place: "ollama".into(), key }) {
            return;
        }
    }
    let mut seen: Vec<PathBuf> = Vec::new();
    for (root, place) in roots {
        let Ok(canon) = root.canonicalize() else { continue };
        if seen.iter().any(|s| canon.starts_with(s)) {
            continue;
        }
        seen.push(canon);
        if !walk(&root, place, 0, found) {
            return;
        }
    }
}

/// Groups of entries that are copies of each other (same quick key and size), largest first.
pub fn duplicates(entries: &[Entry]) -> Vec<Vec<usize>> {
    let mut groups: std::collections::HashMap<(u64, u64), Vec<usize>> = Default::default();
    for (i, e) in entries.iter().enumerate() {
        if e.key != 0 {
            groups.entry((e.key, e.bytes)).or_default().push(i);
        }
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
    out.sort_by_key(|g| std::cmp::Reverse(entries[g[0]].bytes));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_files_folders_and_copies() {
        let root = std::env::temp_dir().join(format!("modeldive-zoo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let hf = root.join("models--acme--tiny/snapshots/abc");
        std::fs::create_dir_all(&hf).unwrap();
        std::fs::write(hf.join("config.json"), "{}").unwrap();
        let body: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(hf.join("model.safetensors"), &body).unwrap();
        std::fs::create_dir_all(root.join("loose")).unwrap();
        std::fs::write(root.join("loose/copy.gguf"), &body).unwrap();
        std::fs::write(root.join("loose/small.gguf"), b"tiny").unwrap();
        let mut got = Vec::new();
        walk(&root, "folder", 0, &mut |e| {
            got.push(e);
            true
        });
        got.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(got[0].name, "acme/tiny");
        assert_eq!(got[1].format, "gguf");
        assert_eq!(duplicates(&got).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }
}
