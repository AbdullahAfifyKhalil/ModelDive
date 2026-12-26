//! The Build tab's data stage: read documents from Datasets-tab files (Parquet, CSV, JSON/JSONL,
//! text), detect the format (pretraining text, instruction, chat, preference), a quality report
//! (lengths, exact and normalised duplicates, junk characters, scripts, token estimate), and a
//! cleaning pass that filters, de-duplicates, mixes several sources by weight and writes
//! train/validation splits as JSONL, with content hashes for the reproducibility bundle.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json};

use crate::lang::trf;

/// One document's text and the format its row had.
pub fn row_text(row: &Json) -> (String, &'static str) {
    let s = |k: &str| row.get(k).and_then(Json::as_str).map(String::from);
    if let Some(m) = row.get("messages").or_else(|| row.get("conversations")).and_then(Json::as_array) {
        let t = m
            .iter()
            .map(|x| {
                let role = x.get("role").or_else(|| x.get("from")).and_then(Json::as_str).unwrap_or("");
                let c = x.get("content").or_else(|| x.get("value")).and_then(Json::as_str).unwrap_or("");
                format!("{role}: {c}")
            })
            .collect::<Vec<_>>()
            .join("\n");
        return (t, "chat");
    }
    if let (Some(p), Some(c)) = (s("prompt"), s("chosen")) {
        return (format!("{p}\n{c}"), "preference");
    }
    if let Some(i) = s("instruction") {
        let input = s("input").unwrap_or_default();
        return (format!("{i}\n{input}\n{}", s("output").or_else(|| s("response")).unwrap_or_default()).replace("\n\n", "\n"), "instruction");
    }
    if let (Some(p), Some(c)) = (s("prompt"), s("completion")) {
        return (format!("{p}{c}"), "instruction");
    }
    for k in ["text", "content", "document", "sentence", "body", "article"] {
        if let Some(t) = s(k) {
            return (t, "pretraining");
        }
    }
    let joined = row.as_object().map(|o| o.iter().filter_map(|(_, v)| v.as_str()).collect::<Vec<_>>().join(" ")).unwrap_or_default();
    (joined, "table")
}

/// Every document of a file. A plain text file is split at blank lines, or into its lines when
/// it has none. No text at all is an error: nothing can be learned or judged from it.
pub fn documents(path: &Path, limit: usize) -> Result<Vec<(String, &'static str)>, String> {
    let rows = crate::train_job::read_rows(path, limit).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for r in &rows {
        let (t, f) = row_text(r);
        if rows.len() == 1 && f == "pretraining" && t.trim().contains('\n') {
            let t = t.replace("\r\n", "\n");
            let at = if t.trim().contains("\n\n") { "\n\n" } else { "\n" };
            out.extend(t.split(at).map(|p| (p.trim().to_string(), "pretraining")).filter(|p| !p.0.is_empty()));
        } else {
            out.push((t, f));
        }
        if out.len() >= limit {
            break;
        }
    }
    if out.iter().all(|d| d.0.trim().is_empty()) {
        return Err(trf("{} has no text in it.", &[&path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()]));
    }
    out.truncate(limit);
    Ok(out)
}

pub fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// FNV-1a of a file's bytes, streamed, as 16 hex digits.
pub fn file_hash(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut h: u64 = 0xcbf29ce484222325;
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        for b in &buf[..n] {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    Some(format!("{h:016x}"))
}

fn normalise(s: &str) -> String {
    s.split_whitespace().map(|w| w.to_lowercase()).collect::<Vec<_>>().join(" ")
}

fn junk_share(s: &str) -> f64 {
    let n = s.chars().count().max(1);
    s.chars().filter(|c| *c == '\u{FFFD}' || (c.is_control() && !c.is_whitespace())).count() as f64 / n as f64
}

fn script(c: char) -> &'static str {
    match c as u32 {
        0x41..=0x5A | 0x61..=0x7A | 0xC0..=0x24F => "Latin",
        0x600..=0x6FF | 0x750..=0x77F | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => "Arabic",
        0x590..=0x5FF => "Hebrew",
        0x400..=0x4FF => "Cyrillic",
        0x900..=0x9FF => "Indic",
        0x4E00..=0x9FFF | 0x3040..=0x30FF | 0xAC00..=0xD7AF => "CJK",
        0xE00..=0xE7F => "Thai",
        _ => "",
    }
}

#[derive(Debug, Clone)]
pub struct Filters {
    pub min_chars: usize,
    pub max_chars: usize,
    pub max_junk: f64,
    pub dedup: bool,
    pub val_fraction: f64,
    pub seed: u64,
}

impl Default for Filters {
    fn default() -> Self {
        Filters { min_chars: 20, max_chars: 200_000, max_junk: 0.05, dedup: true, val_fraction: 0.05, seed: 0 }
    }
}

impl Filters {
    pub fn from_json(j: &Json) -> Filters {
        let d = Filters::default();
        let u = |k: &str, v: usize| j.get(k).and_then(Json::as_i64).map(|x| x.max(0) as usize).unwrap_or(v);
        Filters {
            min_chars: u("min_chars", d.min_chars),
            max_chars: u("max_chars", d.max_chars),
            max_junk: j.get("max_junk").and_then(Json::as_f64).unwrap_or(d.max_junk),
            dedup: j.get("dedup").and_then(Json::as_bool).unwrap_or(d.dedup),
            val_fraction: j.get("val_fraction").and_then(Json::as_f64).unwrap_or(d.val_fraction).clamp(0.0, 0.5),
            seed: u("seed", 0) as u64,
        }
    }
    fn keep(&self, t: &str) -> Option<&'static str> {
        let n = t.chars().count();
        if n < self.min_chars {
            Some("too_short")
        } else if n > self.max_chars {
            Some("too_long")
        } else if junk_share(t) > self.max_junk {
            Some("junk")
        } else {
            None
        }
    }
}

/// The quality report of a set of documents.
pub fn report(docs: &[(String, &'static str)], f: &Filters) -> Json {
    let mut lens: Vec<usize> = docs.iter().map(|d| d.0.chars().count()).collect();
    lens.sort_unstable();
    let bytes: usize = docs.iter().map(|d| d.0.len()).sum();
    let (mut exact, mut near) = (HashSet::new(), HashSet::new());
    let (mut dup_exact, mut dup_near) = (0usize, 0usize);
    let mut drop = std::collections::BTreeMap::<&str, usize>::new();
    let mut formats = std::collections::BTreeMap::<&str, usize>::new();
    let mut scripts = std::collections::BTreeMap::<&str, usize>::new();
    for (t, fm) in docs {
        if !exact.insert(fnv(t.as_bytes())) {
            dup_exact += 1;
        } else if !near.insert(fnv(normalise(t).as_bytes())) {
            dup_near += 1;
        }
        if let Some(why) = f.keep(t) {
            *drop.entry(why).or_default() += 1;
        }
        *formats.entry(fm).or_default() += 1;
        for c in t.chars().take(2000) {
            let s = script(c);
            if !s.is_empty() {
                *scripts.entry(s).or_default() += 1;
            }
        }
    }
    let total_script: usize = scripts.values().sum::<usize>().max(1);
    let pct = |n: usize| if docs.is_empty() { 0.0 } else { n as f64 / docs.len() as f64 };
    let dropped: usize = drop.values().sum();
    let kept = docs.len().saturating_sub(dropped + if f.dedup { dup_exact + dup_near } else { 0 });
    let quality = (1.0 - pct(dup_exact + dup_near) - pct(dropped)).clamp(0.0, 1.0);
    obj! {
        "documents" => docs.len(), "bytes" => bytes, "estimated_tokens_bpe" => (bytes as f64 / 4.0).round(),
        "chars_median" => lens.get(lens.len() / 2).copied().unwrap_or(0), "chars_p95" => lens.get(lens.len() * 95 / 100).copied().unwrap_or(0),
        "chars_max" => lens.last().copied().unwrap_or(0),
        "exact_duplicates" => dup_exact, "near_duplicates" => dup_near,
        "filtered" => Json::Object(drop.iter().map(|(k, v)| (k.to_string(), Json::from(*v))).collect()),
        "formats" => Json::Object(formats.iter().map(|(k, v)| (k.to_string(), Json::from(*v))).collect()),
        "scripts" => Json::Object(scripts.iter().map(|(k, v)| (k.to_string(), Json::from(*v as f64 / total_script as f64))).collect()),
        "kept_after_cleaning" => kept, "quality" => quality,
        "val_documents" => (kept as f64 * f.val_fraction).round(),
    }
}

/// Filters, de-duplicates and mixes sources (path, weight), writing `train.jsonl` and
/// `val.jsonl` in `out`. A weight is the share of the mixed output that source gets; a source
/// is repeated or sub-sampled to reach it.
pub fn clean(sources: &[(PathBuf, f64)], f: &Filters, out: &Path, limit: usize, progress: &dyn Fn(f32, &str)) -> Result<Json, String> {
    use std::io::Write;
    let mut per: Vec<Vec<String>> = Vec::new();
    let mut seen = HashSet::new();
    let mut removed = 0usize;
    for (i, (p, _)) in sources.iter().enumerate() {
        progress(i as f32 / sources.len().max(1) as f32 * 0.5, &format!("reading {}", p.display()));
        let docs = documents(p, limit)?;
        let mut kept = Vec::new();
        for (t, _) in docs {
            if f.keep(&t).is_some() || (f.dedup && !seen.insert(fnv(normalise(&t).as_bytes()))) {
                removed += 1;
                continue;
            }
            kept.push(t);
        }
        per.push(kept);
    }
    let wsum: f64 = sources.iter().map(|s| s.1.max(0.0)).sum::<f64>().max(1e-9);
    let total: usize = per.iter().map(Vec::len).sum();
    let mut rng = modeldive_engine::train::params::Rng::new(f.seed);
    let mut mixed: Vec<&String> = Vec::new();
    for (docs, (_, w)) in per.iter().zip(sources) {
        if docs.is_empty() {
            continue;
        }
        let want = ((w.max(0.0) / wsum) * total as f64).round() as usize;
        for k in 0..want {
            let i = if want <= docs.len() { (k * docs.len()) / want.max(1) } else { k % docs.len() };
            mixed.push(&docs[i]);
        }
    }
    // Shuffle (Fisher–Yates) so the split and the order do not follow the sources.
    for i in (1..mixed.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        mixed.swap(i, j);
    }
    let n_val = (mixed.len() as f64 * f.val_fraction).round() as usize;
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let write = |name: &str, rows: &[&String]| -> Result<(), String> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(out.join(name)).map_err(|e| e.to_string())?);
        for t in rows {
            writeln!(w, "{}", obj! { "text" => t.as_str() }.to_compact()).map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    progress(0.8, "writing");
    write("val.jsonl", &mixed[..n_val])?;
    write("train.jsonl", &mixed[n_val..])?;
    Ok(obj! {
        "train" => out.join("train.jsonl").to_string_lossy().to_string(), "val" => out.join("val.jsonl").to_string_lossy().to_string(),
        "train_documents" => mixed.len() - n_val, "val_documents" => n_val, "removed" => removed,
        "sources" => Json::Array(sources.iter().zip(&per).map(|((p, w), d)| obj! { "path" => p.to_string_lossy().to_string(), "weight" => *w, "kept" => d.len(), "hash" => file_hash(p).unwrap_or_default() }).collect()),
        "train_hash" => file_hash(&out.join("train.jsonl")).unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_report_and_clean() {
        let dir = std::env::temp_dir().join(format!("md-data-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.jsonl");
        let mut s = String::new();
        for i in 0..40 {
            s.push_str(&obj! { "text" => format!("Document number {} has enough words to keep.", i % 30) }.to_compact());
            s.push('\n');
        }
        s.push_str("{\"text\":\"tiny\"}\n{\"messages\":[{\"role\":\"user\",\"content\":\"Hi there, how are you today?\"}]}\n");
        std::fs::write(&a, s).unwrap();
        let docs = documents(&a, 1000).unwrap();
        assert_eq!(docs.len(), 42);
        let r = report(&docs, &Filters::default());
        assert_eq!(r.get("exact_duplicates").and_then(Json::as_i64), Some(10));
        assert_eq!(r.at(&["formats", "chat"]).and_then(Json::as_i64), Some(1));
        assert_eq!(r.at(&["filtered", "too_short"]).and_then(Json::as_i64), Some(1));
        let out = clean(&[(a.clone(), 1.0)], &Filters { val_fraction: 0.1, ..Filters::default() }, &dir.join("out"), 1000, &|_, _| {}).unwrap();
        assert_eq!(out.get("removed").and_then(Json::as_i64), Some(11));
        let n = out.get("train_documents").and_then(Json::as_i64).unwrap() + out.get("val_documents").and_then(Json::as_i64).unwrap();
        assert_eq!(n, 31);
        // Plain text: paragraphs, else lines; nothing in it is an error.
        let txt = dir.join("b.txt");
        for (text, want) in [("One day.\nIt rained.\n\nThe end.\n", 2), ("first line\r\nsecond line\r\nthird\r\n", 3), ("one line only", 1)] {
            std::fs::write(&txt, text).unwrap();
            assert_eq!(documents(&txt, 1000).unwrap().len(), want, "{text:?}");
        }
        for text in ["", " \n\n \n"] {
            std::fs::write(&txt, text).unwrap();
            assert!(documents(&txt, 1000).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
