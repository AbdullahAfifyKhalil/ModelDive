//! A model folder: sharded weights, or a pipeline with one sub-folder per component.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::common::read_json;
use crate::{bail, Error, Json, Result, Source, TensorInfo};

const MAX_DEPTH: usize = 2;
/// When a folder holds the same weights in several formats, only the best is read.
const PREFERENCE: [&str; 6] = ["safetensors", "gguf", "onnx", "pytorch", "npz", "ctranslate2"];
const SKIP_STEMS: [&str; 5] = ["training_args", "optimizer", "scheduler", "rng_state", "scaler"];

pub struct DirectorySource {
    path: PathBuf,
    parts: Vec<(String, Box<dyn Source>)>,
    tensors: Vec<TensorInfo>,
    /// Tensor name -> (part index, name inside that part).
    owner: HashMap<String, (usize, String)>,
    config: Json,
}

fn weight_files(folder: &Path, depth: usize, found: &mut BTreeMap<PathBuf, Vec<(PathBuf, &'static str)>>) {
    let Ok(read) = std::fs::read_dir(folder) else { return };
    let mut children: Vec<PathBuf> = read.filter_map(|e| e.ok().map(|e| e.path())).collect();
    children.sort();
    for child in children {
        let name = child.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if name.starts_with('.') {
            continue;
        }
        if child.is_dir() {
            if depth < MAX_DEPTH {
                weight_files(&child, depth + 1, found);
            }
            continue;
        }
        let stem = child.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        if SKIP_STEMS.contains(&stem.as_str()) {
            continue;
        }
        if let Some(format) = super::file_format(&child) {
            found.entry(folder.to_path_buf()).or_default().push((child, format));
        }
    }
}

impl DirectorySource {
    pub fn open(path: &Path) -> Result<DirectorySource> {
        let mut found = BTreeMap::new();
        weight_files(path, 0, &mut found);
        let mut parts: Vec<(String, Box<dyn Source>)> = Vec::new();
        for (folder, files) in found {
            let formats: HashSet<&str> = files.iter().map(|(_, f)| *f).collect();
            let best = PREFERENCE.iter().find(|f| formats.contains(*f)).copied();
            let prefix = if folder == path {
                String::new()
            } else {
                format!("{}/", folder.strip_prefix(path).unwrap_or(&folder).to_string_lossy().replace('\\', "/"))
            };
            for (file, format) in files {
                if best.is_none_or(|b| b == format) {
                    parts.push((prefix.clone(), super::open_file(&file, format)?));
                }
            }
        }
        if parts.is_empty() {
            bail!("No model weight files found in {}", path.display());
        }
        let mut tensors = Vec::new();
        let mut owner = HashMap::new();
        for (index, (prefix, source)) in parts.iter().enumerate() {
            for info in source.tensors() {
                let name = format!("{prefix}{}", info.name);
                if owner.contains_key(&name) {
                    continue;
                }
                owner.insert(name.clone(), (index, info.name.clone()));
                let mut renamed = info.clone();
                renamed.name = name;
                tensors.push(renamed);
            }
        }
        let mut config = read_json(&path.join("config.json"));
        let index = read_json(&path.join("model_index.json"));
        if !index.is_empty() {
            config.insert("model_index", index);
        }
        let mut components = Json::object();
        let mut seen = HashSet::new();
        for (prefix, _) in &parts {
            if prefix.is_empty() || !seen.insert(prefix.clone()) {
                continue;
            }
            let component = read_json(&path.join(prefix).join("config.json"));
            if !component.is_empty() {
                components.insert(prefix.trim_end_matches('/'), component);
            }
        }
        if !components.is_empty() {
            config.insert("components", components);
        }
        Ok(DirectorySource { path: path.to_path_buf(), parts, tensors, owner, config })
    }
}

impl Source for DirectorySource {
    fn format(&self) -> String {
        let formats: std::collections::BTreeSet<String> = self.parts.iter().map(|(_, s)| s.format()).collect();
        formats.into_iter().collect::<Vec<_>>().join("+")
    }
    fn path(&self) -> &Path {
        &self.path
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn folder(&self) -> PathBuf {
        self.path.clone()
    }

    fn metadata(&self) -> Json {
        let files: Vec<Json> = self
            .parts
            .iter()
            .map(|(_, s)| Json::from(s.path().strip_prefix(&self.path).unwrap_or(s.path()).to_string_lossy().replace('\\', "/")))
            .collect();
        let mut merged = crate::obj! { "files" => Json::Array(files) };
        // Keep what every file agrees on (for shards, typically just the framework).
        let all: Vec<Json> = self.parts.iter().map(|(_, s)| s.metadata()).collect();
        if let Some(Json::Object(first)) = all.first() {
            for (k, v) in first {
                if all[1..].iter().all(|m| m.get(k) == Some(v)) {
                    merged.insert(k.clone(), v.clone());
                }
            }
        }
        merged
    }

    fn config(&self) -> Json {
        self.config.clone()
    }
    fn extras(&self) -> Json {
        if self.parts.len() == 1 {
            self.parts[0].1.extras()
        } else {
            Json::object()
        }
    }
    fn graph(&self) -> Option<Json> {
        if self.parts.len() == 1 {
            self.parts[0].1.graph()
        } else {
            None
        }
    }
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.parts.iter().find_map(|(_, s)| s.embedded_tokens())
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let (index, inner) = self.owner.get(name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        self.parts[*index].1.read_range(inner, start, count)
    }
    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        let (index, inner) = self.owner.get(name)?;
        self.parts[*index].1.mapped(inner)
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let (index, inner) = self.owner.get(name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        self.parts[*index].1.read_bytes(inner, start, count)
    }
}
