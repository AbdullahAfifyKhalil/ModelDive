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
        None => std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".ollama").join("models"),
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut children: Vec<PathBuf> = read.filter_map(|e| e.ok().map(|e| e.path())).collect();
    children.sort();
    for child in children {
        if child.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')) {
            continue;
        }
        if child.is_dir() {
            walk(&child, out);
        } else {
            out.push(child);
        }
    }
}

/// Every model in the local Ollama library.
pub fn library() -> Vec<OllamaModel> {
    let root = models_dir();
    let manifests = root.join("manifests");
    let mut files = Vec::new();
    walk(&manifests, &mut files);
    let mut found = Vec::new();
    for manifest in files {
        let Some(data) = std::fs::read_to_string(&manifest).ok().and_then(|t| Json::parse(&t).ok()) else { continue };
        let digest = data
            .get("layers")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .find(|l| l.get("mediaType").and_then(Json::as_str) == Some(MODEL_LAYER))
            .and_then(|l| l.get("digest").and_then(Json::as_str).map(str::to_string));
        let Some(digest) = digest else { continue };
        let blob = root.join("blobs").join(digest.replace(':', "-"));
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
