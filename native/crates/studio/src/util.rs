//! Small helpers shared by the views: number formatting, JSON access, remembered settings.

use std::path::{Path, PathBuf};

use modeldive_core::Json;

/// 1.5B, 340M, 12K…
pub fn count(n: f64) -> String {
    crate::lang::digits(&count_western(n))
}

fn count_western(n: f64) -> String {
    let a = n.abs();
    if a >= 1e12 {
        format!("{:.1}T", n / 1e12)
    } else if a >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if a >= 1e6 {
        format!("{:.0}M", n / 1e6)
    } else if a >= 1e3 {
        format!("{:.0}K", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

/// A formula, a number with its sign or a path inside a sentence: read left to right whatever the
/// language around it is.
pub fn ltr(s: impl std::fmt::Display) -> String {
    if crate::lang::rtl() { format!("\u{2066}{s}\u{2069}") } else { s.to_string() }
}

/// A value before and after, the arrow pointing the way the language reads.
pub fn from_to(a: impl std::fmt::Display, b: impl std::fmt::Display) -> String {
    if crate::lang::rtl() { format!("\u{2067}\u{2066}{a}\u{2069} ← \u{2066}{b}\u{2069}\u{2069}") } else { format!("{a} → {b}") }
}

pub fn bytes(n: f64) -> String {
    let s = crate::lang::digits(&bytes_western(n));
    if crate::lang::rtl() { format!("\u{2066}{s}\u{2069}") } else { s }
}

/// Format RAM / memory sizes using binary powers of 1024 (matching macOS, Windows, and Linux
/// memory reporting so 48 GiB displays as `48 GB`, never decimal `51.54 GB`).
pub fn mem_bytes(n: f64) -> String {
    let s = crate::lang::digits(&mem_bytes_western(n));
    if crate::lang::rtl() { format!("\u{2066}{s}\u{2069}") } else { s }
}

fn mem_bytes_western(n: f64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
    let a = n.abs();
    if a >= TIB {
        let v = n / TIB;
        if (v - v.round()).abs() < 0.005 { format!("{:.0} TB", v.round()) } else { format!("{v:.2} TB") }
    } else if a >= GIB {
        let v = n / GIB;
        if (v - v.round()).abs() < 0.005 { format!("{:.0} GB", v.round()) } else { format!("{v:.2} GB") }
    } else if a >= MIB {
        format!("{:.1} MB", n / MIB)
    } else if a >= KIB {
        format!("{:.1} KB", n / KIB)
    } else {
        format!("{n:.0} B")
    }
}

fn bytes_western(n: f64) -> String {
    let a = n.abs();
    if a >= 1e12 {
        format!("{:.2} TB", n / 1e12)
    } else if a >= 1e9 {
        format!("{:.2} GB", n / 1e9)
    } else if a >= 1e6 {
        format!("{:.1} MB", n / 1e6)
    } else if a >= 1e3 {
        format!("{:.1} KB", n / 1e3)
    } else {
        format!("{n:.0} B")
    }
}

/// 1,234,567 (in the interface's digits).
pub fn thousands(n: u64) -> String {
    crate::lang::digits(&thousands_western(n))
}

/// 1,234,567 in Western digits.
pub fn thousands_western(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn num(v: f64) -> String {
    crate::lang::digits(&modeldive_ui::charts::fmt(v as f32))
}

pub fn shape(j: Option<&Json>) -> String {
    match j.and_then(Json::as_array) {
        Some(a) => a.iter().filter_map(Json::as_i64).map(|v| v.to_string()).collect::<Vec<_>>().join(" × "),
        None => String::new(),
    }
}

pub fn f(j: &Json, key: &str) -> f64 {
    j.get(key).and_then(Json::as_f64).unwrap_or(0.0)
}

pub fn s<'a>(j: &'a Json, key: &str) -> &'a str {
    j.get(key).and_then(Json::as_str).unwrap_or("")
}

pub fn arr<'a>(j: &'a Json, key: &str) -> &'a [Json] {
    j.get(key).and_then(Json::as_array).unwrap_or(&[])
}

pub fn floats(j: &Json, key: &str) -> Vec<f32> {
    arr(j, key).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

pub fn load_recent() -> Vec<String> {
    std::fs::read_to_string(crate::settings::dir().join("recent.txt")).map(|t| t.lines().filter(|l| !l.is_empty()).map(String::from).collect()).unwrap_or_default()
}

pub fn save_recent(list: &[String]) {
    let _ = modeldive_core::map::atomic_write(&crate::settings::dir().join("recent.txt"), list.join("\n").as_bytes());
}

/// A JSON file of the user's own data: `None` when there is none yet, an error when it is there
/// but cannot be read, is not JSON, or `good` does not find what it should hold. A caller that
/// goes on to save calls `keep_damaged` first, so the damaged file is never written over.
pub fn read_kept(path: &Path, good: impl Fn(&Json) -> bool) -> Result<Option<Json>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let j = Json::parse(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if good(&j) {
        Ok(Some(j))
    } else {
        Err("it does not hold what it should".into())
    }
}

/// Copy a damaged file to `<name>.bad-<time>` beside it. The error says that nothing may be saved.
/// A copy that is there already is not made again.
pub fn keep_damaged(path: &Path) -> Result<PathBuf, String> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let failed = |e: std::io::Error| crate::lang::trf("{} is damaged and could not be copied to a safe place, so nothing was saved: {}", &[&name, &e]);
    let bytes = std::fs::read(path).map_err(failed)?;
    let prefix = format!("{name}.bad-");
    let dir = path.parent().unwrap_or(Path::new("."));
    for e in std::fs::read_dir(dir).map_err(failed)?.flatten() {
        if e.file_name().to_string_lossy().starts_with(&prefix) && std::fs::read(e.path()).is_ok_and(|b| b == bytes) {
            return Ok(e.path());
        }
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let bad = dir.join(format!("{prefix}{stamp}"));
    // `copy` keeps the file's permissions (the client list is the user's alone).
    std::fs::copy(path, &bad).map_err(failed)?;
    crate::crash::log(crate::crash::Level::Warn, &format!("{} could not be read; kept as {}", path.display(), bad.display()));
    Ok(bad)
}

/// Before saving over `path`: the file as it is now, or its damaged form put aside first.
pub fn read_or_keep(path: &Path, good: impl Fn(&Json) -> bool) -> Result<Option<Json>, String> {
    match read_kept(path, good) {
        Ok(j) => Ok(j),
        Err(_) => keep_damaged(path).map(|_| None),
    }
}

/// Held while a file is read, changed and written, so that a second ModelDive (the command line, another
/// window) cannot save between. It is the system's own file lock: one left by a crash is free.
pub struct FileLock(#[allow(dead_code)] Option<std::fs::File>);

/// Lock `path` (through `<name>.lock` beside it), waiting up to `wait` for another process.
pub fn lock_file(path: &Path, wait: std::time::Duration) -> Result<FileLock, String> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path.with_file_name(format!("{name}.lock"))).map_err(|e| e.to_string())?;
    let until = std::time::Instant::now() + wait;
    loop {
        match f.try_lock() {
            Ok(()) => return Ok(FileLock(Some(f))),
            Err(std::fs::TryLockError::WouldBlock) if std::time::Instant::now() < until => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(std::fs::TryLockError::WouldBlock) => return Err(crate::lang::trf("Another ModelDive is writing {}; try again.", &[&name])),
            // A disk without locks (some network drives): as before there were any.
            Err(std::fs::TryLockError::Error(_)) => return Ok(FileLock(None)),
        }
    }
}

/// A token as it reads on screen: spaces and newlines made visible.
pub fn visible(token: &str) -> String {
    token.replace('\n', "↵").replace('\t', "⇥").replace("Ġ", " ").replace('▁', " ")
}

/// The size of a model's weights: one file, or the weight files of a folder. Of the checkpoints
/// of a training run (step-000200, step-000400) only the last counts, without optimiser states.
pub fn model_bytes(p: &std::path::Path) -> u64 {
    let Ok(m) = std::fs::metadata(p) else { return 0 };
    if !m.is_dir() {
        return m.len();
    }
    let mut files: Vec<(String, u64)> = std::fs::read_dir(p).map_or(Vec::new(), |d| {
        d.flatten()
            .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
            .filter(|(n, _)| [".safetensors", ".gguf", ".bin"].iter().any(|x| n.ends_with(x)) && !n.contains(".optim."))
            .map(|(n, f)| (n, std::fs::metadata(f).map_or(0, |m| m.len())))
            .collect()
    });
    let last = files.iter().map(|f| f.0.clone()).filter(|n| n.starts_with("step-")).max();
    files.retain(|(n, _)| !n.starts_with("step-") || Some(n) == last.as_ref());
    files.iter().map(|f| f.1).sum()
}

/// A path for a heading: whole when it is short (home as ~), else its last three parts.
pub fn short_path(path: &str) -> String {
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_default();
    let p = match path.strip_prefix(&home) {
        Some(rest) if !home.is_empty() && rest.starts_with(['/', '\\']) => format!("~{rest}"),
        _ => path.to_string(),
    };
    if p.chars().count() <= 56 || p.contains("://") {
        return p;
    }
    let sep = if p.contains('\\') { '\\' } else { '/' };
    let parts: Vec<&str> = p.split(sep).filter(|x| !x.is_empty()).collect();
    if parts.len() <= 3 {
        return p;
    }
    format!("…{sep}{}", parts[parts.len() - 3..].join(&sep.to_string()))
}

/// A share as a whole number of hundredths.
pub fn percent(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_file_is_kept_before_it_is_written_over() {
        let dir = std::env::temp_dir().join(format!("modeldive-kept-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.json");
        let good = |j: &Json| j.get("list").and_then(Json::as_array).is_some();
        let bad = || std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("x.json.bad-")).count();
        assert_eq!(read_or_keep(&p, good), Ok(None));
        std::fs::write(&p, r#"{"list":[1]}"#).unwrap();
        assert!(read_or_keep(&p, good).unwrap().is_some());
        assert_eq!(bad(), 0);
        // Not JSON, not text, and JSON of another shape; the same damage is copied once.
        for (n, body) in [&b"{\"list\":[1"[..], b"\xff\xfe", b"{\"list\":3}"].into_iter().enumerate() {
            std::fs::write(&p, body).unwrap();
            assert!(read_kept(&p, good).is_err());
            assert_eq!(bad(), n, "reading alone copies nothing");
            assert_eq!(read_or_keep(&p, good), Ok(None));
            assert_eq!(std::fs::read(keep_damaged(&p).unwrap()).unwrap(), body);
            assert_eq!(bad(), n + 1);
        }
        // What cannot be copied (here: a folder in its place) refuses the save.
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        assert!(read_or_keep(&p, good).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_lock_waits_and_a_left_over_one_is_free() {
        let dir = std::env::temp_dir().join(format!("modeldive-lock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.json");
        // The file a crashed copy leaves behind holds nothing.
        std::fs::write(dir.join("x.json.lock"), "").unwrap();
        let wait = std::time::Duration::from_millis(60);
        let held = lock_file(&p, wait).unwrap();
        assert!(lock_file(&p, wait).is_err());
        drop(held);
        // A program another test starts at this moment holds a copy of the file until it runs.
        assert!(lock_file(&p, std::time::Duration::from_secs(10)).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mem_bytes_uses_binary_gigabytes() {
        assert_eq!(mem_bytes_western((48u64 << 30) as f64), "48 GB");
        assert_eq!(mem_bytes_western((16u64 << 30) as f64), "16 GB");
        assert_eq!(mem_bytes_western((128u64 << 30) as f64), "128 GB");
        assert_eq!(mem_bytes_western((256u64 << 20) as f64), "256.0 MB");
        assert_eq!(mem_bytes_western(1.5 * (1u64 << 30) as f64), "1.50 GB");
    }

    #[test]
    fn a_long_path_keeps_its_end() {
        assert_eq!(short_path("/a/b/model.gguf"), "/a/b/model.gguf");
        let long = "/Volumes/Work/Some long folder name/another long folder/train/run-1/step-000680.safetensors";
        assert_eq!(short_path(long), "…/train/run-1/step-000680.safetensors");
    }
}
