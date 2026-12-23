//! Where an export goes: a folder or one file, never onto the model it is made from, and what an
//! earlier export left behind there.

use std::path::{Component, Path, PathBuf};

use modeldive_core::{bail, Json, Result};

use super::tools::SIDECARS;

fn has_ext(p: &Path, ext: &str) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Whether an output path names a weights file. Only these two endings do: the "extension" of
/// `Qwen2.5-1.5B-linear` is part of the model's name.
pub fn names_file(out: &Path) -> bool {
    has_ext(out, "safetensors") || has_ext(out, "gguf")
}

/// `dir/name` → `dir/name.gguf`, keeping the dots of a model's name.
pub fn gguf_beside(out: &Path) -> PathBuf {
    if names_file(out) { out.with_extension("gguf") } else { append(out, ".gguf") }
}

/// The name shards are called after: without `.safetensors` / `.gguf`, with any other dot.
pub(crate) fn stem(file: &Path) -> String {
    let name = if names_file(file) { file.file_stem() } else { file.file_name() };
    name.map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
}

pub(crate) fn append(p: &Path, end: &str) -> PathBuf {
    let mut name = p.file_name().unwrap_or_default().to_os_string();
    name.push(end);
    p.with_file_name(name)
}

/// The folder and weights file a safetensors export writes for `out`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub dir: PathBuf,
    pub file: PathBuf,
    /// `out` is the folder itself, so everything in it belongs to this export.
    pub folder: bool,
}

/// `out` as a folder holding `model.safetensors`, or as the `.safetensors` file it names.
pub fn safetensors_target(out: &Path) -> Result<Target> {
    if out.as_os_str().is_empty() {
        bail!("An output path is required");
    }
    if !names_file(out) || out.is_dir() {
        if out.exists() && !out.is_dir() {
            bail!("{} is a file; give a folder, or a name ending in .safetensors", out.display());
        }
        return Ok(Target { dir: out.to_path_buf(), file: out.join("model.safetensors"), folder: true });
    }
    if has_ext(out, "gguf") {
        bail!("{}: this writes safetensors; give a folder, or a name ending in .safetensors", out.display());
    }
    Ok(Target { dir: out.parent().unwrap_or(Path::new("")).to_path_buf(), file: out.to_path_buf(), folder: false })
}

/// `-00002-of-00005.safetensors` of `model-00002-of-00005.safetensors`: what comes before it, how
/// many shards the set has, and the extension.
fn shard_name(name: &str) -> Option<(&str, u32, &str)> {
    let dot = name.rfind('.')?;
    let (head, ext) = (&name[..dot], &name[dot + 1..]);
    let digits = |s: &str| s.len() >= 5 && s.bytes().all(|b| b.is_ascii_digit());
    let (head, of) = head.rsplit_once("-of-")?;
    let (stem, no) = head.rsplit_once('-')?;
    (digits(of) && digits(no)).then(|| Some((stem, of.parse().ok()?, ext))).flatten()
}

/// `path` without symlinks, `.` or `..`, whether or not all of it exists yet.
fn resolve(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(path) };
    let mut at = PathBuf::new();
    for c in absolute.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                at.pop();
            }
            c => {
                at.push(c);
                if let Ok(real) = at.canonicalize() {
                    at = real;
                }
            }
        }
    }
    at
}

/// The same file on disk, through symlinks, hard links and other spellings of a name on a volume
/// that ignores case.
fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return x.dev() == y.dev() && x.ino() == y.ino();
        }
    }
    // Elsewhere a second hard link is not recognised; it does no harm, because exports are renamed
    // into place, which replaces that one name and leaves the data under the other.
    matches!((a.canonicalize(), b.canonicalize()), (Ok(x), Ok(y)) if x == y)
}

/// The same folder, however it is spelled.
pub(crate) fn same_dir(a: &Path, b: &Path) -> bool {
    let here = |p: &Path| if p.as_os_str().is_empty() { PathBuf::from(".") } else { p.to_path_buf() };
    same_file(&here(a), &here(b))
}

fn files_in(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    v.sort();
    v
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The files a model at `input` is read from: the file with the other shards of its set, or a
/// folder's weights (sub-folders too), with the index, config and tokenizer beside them. Empty for a
/// remote model.
fn model_files(input: &Path) -> Vec<PathBuf> {
    let input = match (input.strip_prefix("~"), std::env::var_os("HOME")) {
        (Ok(rest), Some(home)) => Path::new(&home).join(rest),
        _ => input.to_path_buf(),
    };
    let Ok(real) = input.canonicalize() else { return Vec::new() };
    let beside = |dir: &Path, out: &mut Vec<PathBuf>| {
        out.extend(SIDECARS.iter().chain(&["adapter_config.json"]).map(|f| dir.join(f)).filter(|p| p.is_file()));
    };
    if !real.is_dir() {
        let dir = real.parent().unwrap_or(Path::new("")).to_path_buf();
        let name = file_name(&real);
        let mut out = vec![real.clone()];
        if let Some((stem, of, ext)) = shard_name(&name) {
            out.extend(files_in(&dir).into_iter().filter(|p| shard_name(&file_name(p)) == Some((stem, of, ext))));
            out.push(dir.join(format!("{stem}.{ext}.index.json")));
        }
        // Not for a GGUF, which holds its own, nor for an input that is not a model (a text).
        if !has_ext(&real, "gguf") && modeldive_core::readers::file_format(&real).is_some() {
            beside(&dir, &mut out);
        }
        return out;
    }
    fn weights(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
        let (dirs, files): (Vec<_>, Vec<_>) = files_in(dir).into_iter().partition(|p| p.is_dir());
        // As the folder reader does: the best format present is the model, the rest is not read.
        let best = ["safetensors", "gguf"].into_iter().find(|e| files.iter().any(|f| has_ext(f, e)));
        out.extend(files.into_iter().filter(|f| best.is_none_or(|b| has_ext(f, b)) || file_name(f).ends_with(".index.json")));
        if depth < 2 {
            dirs.iter().for_each(|d| weights(d, depth + 1, out));
        }
    }
    let mut out = Vec::new();
    weights(&real, 0, &mut out);
    beside(&real, &mut out);
    out
}

/// What an operation writes at its output path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writes {
    /// Exactly that file, or (`split`) `name-00001-of-0000N.gguf` beside it.
    File { split: bool },
    /// Safetensors, one file or shards with an index, and the first input's config and tokenizer.
    Safetensors,
    /// The same, with a `config.json` of its own.
    NewConfig,
    /// A PEFT adapter folder.
    Adapter,
}

/// Refuse an output that would replace any file the operation reads. Exports are streamed, so the
/// original would be gone (or half replaced) with nothing to go back to. `inputs[0]` is the model
/// whose config and tokenizer travel along.
pub fn guard(out: &Path, writes: Writes, inputs: &[&Path]) -> Result<()> {
    let real = resolve(out);
    let out = real.as_path();
    let mut planned: Vec<PathBuf> = Vec::new();
    // Folder, stem and extension of a set of shards that may be written.
    let mut shards: Option<(PathBuf, String, &str)> = None;
    match writes {
        Writes::File { split } => {
            if out.is_dir() {
                bail!("{} is a folder; give a file name", out.display());
            }
            planned.push(out.to_path_buf());
            if split {
                shards = Some((out.parent().unwrap_or(Path::new("")).to_path_buf(), stem(out), "gguf"));
            }
        }
        Writes::Adapter => planned.extend(["adapter_model.safetensors", "adapter_config.json"].map(|f| out.join(f))),
        Writes::Safetensors | Writes::NewConfig => {
            let t = safetensors_target(out)?;
            planned.push(index_path(&t.file));
            if writes == Writes::NewConfig {
                planned.extend(["config.json", "tokenizer.json", "tokenizer_config.json"].map(|f| t.dir.join(f)));
            }
            if let Some(first) = inputs.first().and_then(|p| p.canonicalize().ok()) {
                let from = if first.is_dir() { first } else { first.parent().unwrap_or(Path::new("")).to_path_buf() };
                if !same_dir(&from, &t.dir) {
                    planned.extend(SIDECARS.iter().filter(|f| from.join(f).is_file()).map(|f| t.dir.join(f)));
                }
            }
            shards = Some((t.dir, stem(&t.file), "safetensors"));
            planned.push(t.file);
        }
    }
    planned.retain(|p| p.exists());
    for input in inputs {
        for f in model_files(input) {
            let hit = planned.iter().any(|p| same_file(p, &f))
                || shards.as_ref().is_some_and(|(dir, stem, ext)| {
                    let name = file_name(&f);
                    shard_name(&name).is_some_and(|(s, _, e)| e.eq_ignore_ascii_case(ext) && same_file(&dir.join(format!("{stem}{}", &name[s.len()..])), &f))
                });
            if hit {
                bail!("The output {} would overwrite {}, which this operation reads. Choose another name or folder.", out.display(), f.display());
            }
        }
    }
    Ok(())
}

pub(crate) fn index_path(file: &Path) -> PathBuf {
    append(file, ".index.json")
}

/// In the `metadata` of the indexes ModelDive writes: the shards they name are ours to clear when
/// the same export is made again.
pub(crate) const INDEX_MARK: (&str, &str) = ("written_by", "modeldive");

/// Refuse to write where a sharded model that ModelDive did not write (a download, say) already
/// goes by this name: its shards cannot be cleared, which could destroy the only copy, and beside
/// them the folder would hold two models.
pub(crate) fn refuse_foreign_shards(file: &Path) -> Result<()> {
    let index = index_path(file);
    let Ok(text) = std::fs::read_to_string(&index) else {
        if index.exists() {
            bail!("{} cannot be read; choose another folder", index.display());
        }
        return Ok(());
    };
    let ours = Json::parse(&text).ok().is_some_and(|j| j.get("metadata").and_then(|m| m.get(INDEX_MARK.0)).and_then(Json::as_str) == Some(INDEX_MARK.1));
    if !ours {
        bail!("{} belongs to another sharded model in this folder. Choose an empty folder or another name.", index.display());
    }
    Ok(())
}

/// The shards an earlier export of the same name left in the folder, read from its index before
/// the new export replaces it.
pub(crate) struct Earlier {
    index: PathBuf,
    shards: Vec<PathBuf>,
}

impl Earlier {
    pub fn read(file: &Path) -> Option<Earlier> {
        let index = index_path(file);
        let stem = stem(file);
        let j = Json::parse(&std::fs::read_to_string(&index).ok()?).ok()?;
        let Some(Json::Object(map)) = j.get("weight_map") else { return None };
        let mut names: Vec<&str> = map.iter().filter_map(|(_, v)| v.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        // Only files of one set (`stem-0000i-of-0000N`, N of them) directly in this folder.
        let n = names.len() as u32;
        let ours = |s: &str| !s.contains(['/', '\\']) && shard_name(s) == Some((stem.as_str(), n, "safetensors"));
        let shards = if names.iter().all(|s| ours(s)) { names.iter().map(|s| file.with_file_name(s)).collect() } else { Vec::new() };
        Some(Earlier { index, shards })
    }

    /// After the new export is in place: drop the earlier shards it did not replace, and the index
    /// when the new model is a single file. Returns what was removed.
    pub fn clear(self, written: &[PathBuf], has_index: bool) -> Vec<String> {
        let mut gone = Vec::new();
        let mut remove = |p: &Path| {
            if std::fs::remove_file(p).is_ok() {
                gone.push(p.to_string_lossy().into_owned());
            }
        };
        if !has_index {
            remove(&self.index);
        }
        for s in &self.shards {
            if s.is_file() && !written.iter().any(|w| same_file(w, s)) {
                remove(s);
            }
        }
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("modeldive-output-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&d).ok();
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn touch(p: &Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }

    const ONE: Writes = Writes::File { split: false };

    #[test]
    fn dots_in_a_name_are_not_an_extension() {
        for n in ["Qwen2.5-1.5B-linear", "Llama-3.2-1B", "model", "v0.3"] {
            assert_eq!(safetensors_target(Path::new(n)).unwrap().file, Path::new(n).join("model.safetensors"));
        }
        let t = safetensors_target(Path::new("a/Qwen2.5.SafeTensors")).unwrap();
        assert_eq!((t.dir, t.file, t.folder), (PathBuf::from("a"), PathBuf::from("a/Qwen2.5.SafeTensors"), false));
        assert!(safetensors_target(Path::new("a/m.gguf")).is_err());
        assert_eq!(gguf_beside(Path::new("a/Qwen2.5-1.5B-merged")), Path::new("a/Qwen2.5-1.5B-merged.gguf"));
        assert_eq!(gguf_beside(Path::new("a/merged")), Path::new("a/merged.gguf"));
        assert_eq!(shard_name("m-1.5-00002-of-00005.safetensors"), Some(("m-1.5", 5, "safetensors")));
        assert_eq!(shard_name("m-2-of-5.safetensors"), None);
    }

    #[test]
    fn an_output_never_replaces_an_input() {
        let d = dir("guard");
        let g = d.join("m.gguf");
        touch(&g);
        // The same path, spelled differently, also through a folder that does not exist yet.
        for out in [g.clone(), d.join(".").join("m.gguf"), d.join("new/../m.gguf"), d.join("new/deep/../../m.gguf")] {
            let e = guard(&out, ONE, &[&g]).unwrap_err().to_string();
            assert!(e.contains("would overwrite"), "{}: {e}", out.display());
        }
        assert!(!d.join("new").exists());
        guard(&d.join("m-q4.gguf"), ONE, &[&g]).unwrap();
        guard(&d.join("new/m.gguf"), ONE, &[&g]).unwrap();
        // A volume that ignores case sees one file; the others see two.
        let upper = d.join("M.GGUF");
        assert_eq!(guard(&upper, ONE, &[&g]).is_err(), upper.exists());
        assert!(guard(&d, ONE, &[&g]).is_err(), "a folder is not a file name");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&g, d.join("link.gguf")).unwrap();
            std::fs::hard_link(&g, d.join("hard.gguf")).unwrap();
            std::os::unix::fs::symlink(&d, d.join("dirlink")).unwrap();
            for out in ["link.gguf", "hard.gguf", "dirlink/m.gguf"] {
                assert!(guard(&d.join(out), ONE, &[&g]).is_err(), "{out}");
                assert!(guard(&g, ONE, &[&d.join(out)]).is_err(), "{out} as the input");
            }
        }
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn a_model_folder_is_never_its_own_output() {
        let d = dir("folder");
        let (a, b) = (d.join("a"), d.join("b"));
        for f in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json", "config.json"] {
            touch(&a.join(f));
        }
        touch(&b.join("model.safetensors"));
        touch(&b.join("config.json"));
        let shard = a.join("model-00002-of-00002.safetensors");
        for input in [&a, &shard] {
            assert!(guard(&a, Writes::Safetensors, &[input]).is_err(), "same folder");
            assert!(guard(&a.join("model.safetensors"), Writes::Safetensors, &[input]).is_err(), "the set's own name");
            guard(&a.join("half.safetensors"), Writes::Safetensors, &[input]).unwrap();
            guard(&a.join("half"), Writes::Safetensors, &[input]).unwrap();
            guard(&a.join("m.gguf"), ONE, &[input]).unwrap();
            assert!(guard(&shard, ONE, &[input]).is_err(), "a shard of the set");
        }
        // A config of its own would replace the one the input is read with.
        assert!(guard(&b, Writes::NewConfig, &[&b.join("model.safetensors")]).is_err());
        // The second model's folder: its config would be replaced by the first one's.
        assert!(guard(&b.join("merged.safetensors"), Writes::Safetensors, &[&a, &b]).is_err());
        guard(&d.join("out"), Writes::Safetensors, &[&a, &b]).unwrap();
        // Split GGUF: the parts of the set being read.
        let part = d.join("g-00001-of-00002.gguf");
        touch(&part);
        touch(&d.join("g-00002-of-00002.gguf"));
        assert!(guard(&d.join("g.gguf"), Writes::File { split: true }, &[&part]).is_err());
        guard(&d.join("h.gguf"), Writes::File { split: true }, &[&part]).unwrap();
        // An adapter resized onto itself.
        let ad = d.join("lora");
        touch(&ad.join("adapter_model.safetensors"));
        assert!(guard(&ad, Writes::Adapter, &[&ad]).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn only_the_shards_an_index_names_are_cleared() {
        let d = dir("earlier");
        let file = d.join("model.safetensors");
        for f in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model-00001-of-00003.safetensors", "other-00001-of-00002.safetensors", "notes.txt"] {
            touch(&d.join(f));
        }
        let index = |names: &[&str]| {
            let map = names.iter().enumerate().map(|(i, n)| format!("\"t{i}\":\"{n}\"")).collect::<Vec<_>>().join(",");
            std::fs::write(d.join("model.safetensors.index.json"), format!("{{\"weight_map\":{{{map}}}}}")).unwrap();
        };
        // Names that are not one set in this folder: nothing but the index goes.
        for bad in [&["model-00001-of-00002.safetensors", "../x.safetensors"][..], &["notes.txt"], &["other-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], &["model-00001-of-00003.safetensors"]] {
            index(bad);
            assert_eq!(Earlier::read(&file).unwrap().clear(&[], false).len(), 1, "{bad:?}");
        }
        assert_eq!(files_in(&d).len(), 5);
        index(&["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        let gone = Earlier::read(&file).unwrap().clear(&[d.join("model-00002-of-00002.safetensors")], true);
        assert_eq!(gone, [d.join("model-00001-of-00002.safetensors").to_string_lossy()]);
        assert_eq!(files_in(&d).len(), 5, "the index and every other file stay");
        std::fs::remove_dir_all(&d).ok();
    }
}
