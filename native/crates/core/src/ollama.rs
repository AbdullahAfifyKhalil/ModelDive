//! Finding the models in a local Ollama library, which keeps each one as a GGUF file under a hash.

use std::path::{Path, PathBuf};

use crate::Json;

const MODEL_LAYER: &str = "application/vnd.ollama.image.model";
const DEFAULT_REGISTRY: &str = "registry.ollama.ai";

#[derive(Debug, Clone)]
pub struct OllamaModel {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
}

pub fn models_dir() -> PathBuf {
    match std::env::var_os("OLLAMA_MODELS") {
        Some(dir) => PathBuf::from(dir),
        None => std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default().join(".ollama").join("models"),
    }
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 8 {
        return;
    }
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut children: Vec<(PathBuf, Option<std::fs::FileType>)> = read.filter_map(|e| e.ok().map(|e| (e.path(), e.file_type().ok()))).collect();
    children.sort_by(|a, b| a.0.cmp(&b.0));
    for (child, ft) in children {
        if child.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')) {
            continue;
        }
        let Some(ft) = ft else { continue };
        if ft.is_dir() {
            walk(&child, depth + 1, out);
        } else if ft.is_file() {
            out.push(child);
        }
    }
}

fn valid_digest(d: &str) -> bool {
    let Some((algo, hex)) = d.split_once(':') else { return false };
    !algo.is_empty() && algo.len() <= 16 && algo.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && !hex.is_empty() && hex.len() <= 128 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Every model in the local Ollama library.
pub fn library() -> Vec<OllamaModel> {
    let root = models_dir();
    if root.as_os_str().is_empty() || root == Path::new(".ollama/models") {
        return Vec::new();
    }
    let manifests = root.join("manifests");
    let blobs_dir = root.join("blobs");
    let mut files = Vec::new();
    walk(&manifests, 0, &mut files);
    let mut found = Vec::new();
    for manifest in files {
        let ok_len = std::fs::metadata(&manifest).is_ok_and(|m| m.is_file() && m.len() <= (1 << 20));
        if !ok_len {
            continue;
        }
        let Some(data) = std::fs::read_to_string(&manifest).ok().and_then(|t| Json::parse(&t).ok()) else { continue };
        let digest = data
            .get("layers")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .find(|l| l.get("mediaType").and_then(Json::as_str) == Some(MODEL_LAYER))
            .and_then(|l| l.get("digest").and_then(Json::as_str).map(str::to_string));
        let Some(digest) = digest.filter(|d| valid_digest(d)) else { continue };
        let Ok(blob) = crate::map::safe_rel_path(&blobs_dir, &digest.replace(':', "-")) else { continue };
        let Ok(meta) = std::fs::metadata(&blob) else { continue };
        let Ok(relative) = manifest.strip_prefix(&manifests) else { continue };
        let parts: Vec<String> = relative.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        if parts.len() < 3 {
            continue;
        }
        let (registry, middle, model, tag) = (&parts[0], &parts[1..parts.len() - 2], &parts[parts.len() - 2], &parts[parts.len() - 1]);
        let mut prefix: Vec<String> = if registry == DEFAULT_REGISTRY { vec![] } else { vec![registry.clone()] };
        prefix.extend(middle.iter().filter(|m| *m != "library").cloned());
        prefix.push(format!("{model}:{tag}"));
        found.push(OllamaModel { name: prefix.join("/"), path: blob, size: meta.len() });
    }
    found
}

/// The Ollama name of a weights file, if it is one of the library's.
pub fn name_for(path: &Path) -> Option<String> {
    let is_blob = path.parent().and_then(|p| p.file_name()).is_some_and(|n| n == "blobs")
        && path.file_name().is_some_and(|n| n.to_string_lossy().starts_with("sha256-"));
    if !is_blob {
        return None;
    }
    let target = path.canonicalize().ok()?;
    library().into_iter().find(|m| m.path.canonicalize().ok().as_ref() == Some(&target)).map(|m| m.name)
}
