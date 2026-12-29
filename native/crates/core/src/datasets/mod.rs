//! Datasets: open any training or evaluation data file and look at it the way the rest of
//! ModelDive looks at models — without loading all of it.
//!
//! Readers: JSONL, JSON, CSV/TSV, Parquet, Arrow IPC / Feather, plain text, folders of images or
//! sound files. Every reader streams; at most `SAMPLE_LIMIT` rows are kept (a uniform sample when
//! there are more), and Parquet row groups and Arrow batches are read on demand.

pub mod arrow;
mod budget;
pub mod catalog;
pub mod compress;
pub mod csv;
pub mod minhash;
pub mod parquet;
pub mod stats;
pub mod thrift;

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use crate::{bail, Json, Result};

/// How many rows are kept in memory for statistics.
pub const SAMPLE_LIMIT: usize = 20_000;

/// A split of a dataset: a file (or files) and how many rows it has, when cheap to know.
#[derive(Debug, Clone)]
pub struct Split {
    pub name: String,
    pub rows: Option<u64>,
    pub files: Vec<PathBuf>,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub name: String,
    pub source: String,
    pub format: String,
    /// The split the rows came from.
    pub split: String,
    pub splits: Vec<Split>,
    pub rows: Vec<Json>,
    /// Rows in the split (known for Parquet, Arrow, and files small enough to count).
    pub total_rows: Option<u64>,
    /// True when `rows` is a sample rather than everything.
    pub sampled: bool,
    pub bytes: u64,
    /// Schema types from the file itself, when it has them (Parquet, Arrow).
    pub declared: Vec<(String, String)>,
    pub notes: Vec<String>,
}

/// Progress callback: fraction and message. Returns false to stop.
pub type Progress<'a> = &'a dyn Fn(f32, &str) -> bool;

fn no_progress(_: f32, _: &str) -> bool {
    true
}

/// A small deterministic random number generator for sampling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Reservoir sampling: keeps a uniform sample of at most `limit` rows from a stream.
pub struct Reservoir {
    pub rows: Vec<Json>,
    pub seen: u64,
    limit: usize,
    rng: Rng,
}

impl Reservoir {
    pub fn new(limit: usize) -> Reservoir {
        Reservoir { rows: Vec::new(), seen: 0, limit, rng: Rng::new(42) }
    }
    pub fn push(&mut self, row: Json) {
        self.seen += 1;
        if self.rows.len() < self.limit {
            self.rows.push(row);
        } else {
            let j = (self.rng.next() % self.seen) as usize;
            if j < self.limit {
                self.rows[j] = row;
            }
        }
    }
    pub fn sampled(&self) -> bool {
        self.seen as usize > self.rows.len()
    }
}

// ---------------------------------------------------------------------------------------------
// Values

/// Binary data as JSON: base64 under "bytes", with its size.
pub fn binary(raw: &[u8]) -> Json {
    crate::obj! { "bytes" => base64(raw), "size" => raw.len() }
}

pub fn base64(raw: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(raw.len() * 4 / 3 + 4);
    for chunk in raw.chunks(3) {
        let n = chunk.len();
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let v = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(T[(v >> 18) as usize & 63] as char);
        out.push(T[(v >> 12) as usize & 63] as char);
        out.push(if n > 1 { T[(v >> 6) as usize & 63] as char } else { '=' });
        out.push(if n > 2 { T[v as usize & 63] as char } else { '=' });
    }
    out
}

pub fn unbase64(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    };
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace() && *b != b'=').collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let mut v = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            v |= val(c)? << (18 - 6 * i);
        }
        out.push((v >> 16) as u8);
        if chunk.len() > 2 {
            out.push((v >> 8) as u8);
        }
        if chunk.len() > 3 {
            out.push(v as u8);
        }
    }
    Some(out)
}

/// The raw bytes of a value written by `binary`, or an HF {bytes: ...} field.
pub fn bytes_of(v: &Json) -> Option<Vec<u8>> {
    match v {
        Json::Str(s) => unbase64(s),
        Json::Object(_) => v.get("bytes").and_then(bytes_of),
        Json::Array(a) => a.iter().map(|x| x.as_i64().map(|i| i as u8)).collect(),
        _ => None,
    }
}

pub fn bytes_len(v: &Json) -> Option<usize> {
    match v {
        Json::Str(s) => Some(s.len() * 3 / 4),
        Json::Object(_) => v.get("size").and_then(Json::as_i64).map(|n| n as usize).or_else(|| v.get("bytes").and_then(bytes_len)),
        Json::Array(a) => Some(a.len()),
        _ => None,
    }
}

/// Days since 1970-01-01 as YYYY-MM-DD.
pub fn date_string(days: i64) -> String {
    // Civil-from-days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

// ---------------------------------------------------------------------------------------------
// Opening

const TEXT_DATA: &[&str] = &["jsonl", "ndjson", "json", "csv", "tsv", "parquet", "arrow", "feather", "txt", "text", "md"];
const IMAGES: &[&str] = &["jpg", "jpeg", "png", "gif", "webp", "bmp", "tif", "tiff", "heic"];
const AUDIO: &[&str] = &["wav", "mp3", "m4a", "flac", "ogg", "aac", "aiff", "caf", "opus"];

fn ext(p: &Path) -> String {
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    // "x.jsonl.gz" → "gz"; we only read uncompressed files, so report the real extension.
    name.rsplit('.').next().unwrap_or("").to_string()
}

/// What kind of file this is, by extension and a look at the first bytes.
pub fn format_of(path: &Path) -> Result<String> {
    if path.is_dir() {
        return Ok("folder".into());
    }
    let e = ext(path);
    let mut head = [0u8; 16];
    let n = std::fs::File::open(path)?.read(&mut head).unwrap_or(0);
    let head = &head[..n];
    if head.starts_with(b"PAR1") {
        return Ok("parquet".into());
    }
    if head.starts_with(b"ARROW1") || head.starts_with(&[0xff, 0xff, 0xff, 0xff]) || e == "arrow" || e == "feather" {
        return Ok("arrow".into());
    }
    if head.starts_with(b"FEA1") {
        bail!("Feather v1 files are not supported; save as Feather v2 (Arrow IPC)");
    }
    if head.starts_with(&[0x1f, 0x8b]) {
        bail!("Compressed (.gz) data files are not read directly yet; decompress the file first");
    }
    if head.starts_with(b"PK") {
        bail!("Zip archives are not read directly; unpack the archive first");
    }
    Ok(match e.as_str() {
        "jsonl" | "ndjson" => "jsonl".into(),
        "json" => "json".into(),
        "csv" => "csv".into(),
        "tsv" => "tsv".into(),
        "txt" | "text" | "md" => "text".into(),
        _ => {
            let t = head.iter().take_while(|b| b.is_ascii_whitespace()).count();
            match head.get(t) {
                Some(b'{') | Some(b'[') => "jsonl".into(),
                _ if head.iter().all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace() || *b >= 0x80) => "text".into(),
                _ => bail!("Not a data file ModelDive can read: {}", path.display()),
            }
        }
    })
}

/// Open a file or a folder, keeping at most `limit` rows (a uniform sample beyond that).
pub fn open(path: &Path, limit: usize) -> Result<Dataset> {
    open_with(path, limit, &no_progress)
}

pub fn open_with(path: &Path, limit: usize, progress: Progress) -> Result<Dataset> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("dataset").to_string();
    if path.is_dir() {
        return open_folder(path, limit, progress);
    }
    let format = format_of(path)?;
    let bytes = std::fs::metadata(path)?.len();
    let mut ds = Dataset { name, source: path.display().to_string(), format: format.clone(), split: split_name(path), splits: Vec::new(), rows: Vec::new(), total_rows: None, sampled: false, bytes, declared: Vec::new(), notes: Vec::new() };
    read_file(path, &format, limit, progress, &mut ds)?;
    ds.splits = vec![Split { name: ds.split.clone(), rows: ds.total_rows, files: vec![path.to_path_buf()], bytes }];
    // Sister files in the same folder are the other splits.
    if let Some(parent) = path.parent() {
        for s in sibling_splits(parent, path) {
            if s.name != ds.split {
                ds.splits.push(s);
            }
        }
    }
    Ok(ds)
}

/// Rows of one file into the dataset.
pub fn read_file(path: &Path, format: &str, limit: usize, progress: Progress, ds: &mut Dataset) -> Result<()> {
    let mut res = Reservoir::new(limit);
    match format {
        "parquet" => {
            let mut f = parquet::ParquetFile::open(path)?;
            ds.total_rows = Some(f.num_rows.max(0) as u64);
            ds.declared = f.schema.children.iter().map(|c| (c.name.clone(), c.type_name())).collect();
            if !f.created_by.is_empty() {
                ds.notes.push(format!("Written by {}", f.created_by));
            }
            ds.notes.push(format!("{} row groups, {} columns", f.row_groups.len(), f.leaf_count()));
            // Row groups are read on demand: enough of them, spread over the file, to fill the sample.
            let groups = pick_groups(f.row_groups.iter().map(|g| g.num_rows.max(0) as u64).collect(), limit as u64);
            let n = groups.len();
            for (k, g) in groups.into_iter().enumerate() {
                if !progress(k as f32 / n.max(1) as f32, &format!("Reading row group {} of {}", g + 1, f.row_groups.len())) {
                    break;
                }
                for row in f.read_row_group(g)? {
                    res.push(row);
                }
            }
            if n < f.row_groups.len() {
                ds.notes.push(format!("{n} of {} row groups were read for the sample", f.row_groups.len()));
            }
            ds.sampled = res.sampled() || n < f.row_groups.len();
        }
        "arrow" => {
            let mut f = arrow::ArrowFile::open(path)?;
            ds.total_rows = Some(f.num_rows() as u64);
            ds.declared = f.fields.iter().map(|c| (c.name.clone(), c.type_name())).collect();
            ds.notes.push(format!("{} record batches, {} columns", f.batches.len(), f.fields.len()));
            let groups = pick_groups(f.batch_rows.iter().map(|&n| n as u64).collect(), limit as u64);
            let n = groups.len();
            for (k, g) in groups.into_iter().enumerate() {
                if !progress(k as f32 / n.max(1) as f32, &format!("Reading batch {} of {}", g + 1, f.batches.len())) {
                    break;
                }
                for row in f.read_batch(g)? {
                    res.push(row);
                }
            }
            ds.sampled = res.sampled() || n < f.batches.len();
        }
        "jsonl" | "json" => {
            let file = std::fs::File::open(path)?;
            let size = file.metadata()?.len();
            let mut reader = BufReader::with_capacity(1 << 20, file);
            // A JSON file that is one array or object: read it whole (bounded) rather than by line.
            let mut head = reader.fill_buf()?.to_vec();
            head.truncate(4096);
            let t = head.iter().take_while(|b| b.is_ascii_whitespace()).count();
            let one_document = format == "json" || head.get(t) == Some(&b'[') || (head.get(t) == Some(&b'{') && !looks_like_jsonl(&head));
            if one_document {
                if size > 1 << 30 {
                    bail!("This JSON file is {} GB; convert it to JSONL to open it here", size >> 30);
                }
                let mut text = String::new();
                reader.read_to_string(&mut text)?;
                let j = Json::parse(&text)?;
                for row in rows_of_document(j) {
                    res.push(row);
                }
                ds.format = "json".into();
            } else {
                let mut line = String::new();
                let mut bad = 0usize;
                let mut read = 0u64;
                let mut count = 0u64;
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line)?;
                    if n == 0 {
                        break;
                    }
                    read += n as u64;
                    if line.trim().is_empty() {
                        continue;
                    }
                    count += 1;
                    if count.is_multiple_of(5000) && !progress(read as f32 / size.max(1) as f32, &format!("Reading line {count}")) {
                        break;
                    }
                    match Json::parse(line.trim_end()) {
                        Ok(j) => res.push(j),
                        Err(_) => bad += 1,
                    }
                }
                if bad > 0 {
                    ds.notes.push(format!("{bad} lines were not valid JSON and were skipped"));
                }
                ds.format = "jsonl".into();
            }
            ds.total_rows = Some(res.seen);
            ds.sampled = res.sampled();
        }
        "csv" | "tsv" => {
            let file = std::fs::File::open(path)?;
            let size = file.metadata()?.len();
            let mut head = [0u8; 4096];
            let n = (&file).read(&mut head).unwrap_or(0);
            let sep = if format == "tsv" { b'\t' } else { csv::sniff(&head[..n]) };
            let file = std::fs::File::open(path)?;
            let mut r = csv::CsvReader::new(BufReader::with_capacity(1 << 20, file), sep);
            let Some(header) = r.record() else { bail!("The CSV file is empty") };
            let header: Vec<String> = header.iter().enumerate().map(|(i, h)| if h.trim().is_empty() { format!("column_{}", i + 1) } else { h.trim().trim_start_matches('\u{feff}').to_string() }).collect();
            let mut count = 0u64;
            let mut ragged = 0usize;
            while let Some(rec) = r.record() {
                count += 1;
                if rec.len() != header.len() {
                    ragged += 1;
                }
                let mut o = Json::object();
                for (i, v) in rec.into_iter().enumerate() {
                    let key = header.get(i).cloned().unwrap_or_else(|| format!("column_{}", i + 1));
                    o.insert(key, csv::typed(&v));
                }
                res.push(o);
                if count.is_multiple_of(5000) && !progress(0.0, &format!("Reading row {count} of about {}", size / 80)) {
                    break;
                }
            }
            if ragged > 0 {
                ds.notes.push(format!("{ragged} rows have a different number of fields than the header"));
            }
            ds.notes.push(format!("separator: {}", match sep {
                b'\t' => "tab".to_string(),
                b => (b as char).to_string(),
            }));
            ds.total_rows = Some(count);
            ds.sampled = res.sampled();
        }
        "text" => {
            let file = std::fs::File::open(path)?;
            let mut reader = BufReader::with_capacity(1 << 20, file);
            let mut head = reader.fill_buf()?.to_vec();
            head.truncate(65536);
            let head_text = String::from_utf8_lossy(&head);
            // Blank-line-separated blocks are documents; otherwise each line is a row.
            let blocks = head_text.contains("\n\n") && head_text.lines().filter(|l| l.trim().is_empty()).count() * 4 < head_text.lines().count();
            let mut line = String::new();
            let mut doc = String::new();
            let mut count = 0u64;
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                if blocks {
                    if line.trim().is_empty() {
                        if !doc.trim().is_empty() {
                            res.push(crate::obj! { "text" => doc.trim_end().to_string() });
                            count += 1;
                        }
                        doc.clear();
                    } else {
                        doc.push_str(&line);
                    }
                } else if !line.trim().is_empty() {
                    res.push(crate::obj! { "text" => line.trim_end().to_string() });
                    count += 1;
                }
                if count.is_multiple_of(10000) && count > 0 && !progress(0.0, &format!("Reading row {count}")) {
                    break;
                }
            }
            if blocks && !doc.trim().is_empty() {
                res.push(crate::obj! { "text" => doc.trim_end().to_string() });
                count += 1;
            }
            ds.notes.push(if blocks { "one document per blank-line-separated block".into() } else { "one row per line".into() });
            ds.total_rows = Some(count);
            ds.sampled = res.sampled();
        }
        other => bail!("Unknown format {other}"),
    }
    ds.rows = res.rows;
    Ok(())
}

fn looks_like_jsonl(head: &[u8]) -> bool {
    // Two lines that each start with '{' → JSON lines.
    let text = String::from_utf8_lossy(head);
    text.lines().filter(|l| l.trim_start().starts_with('{')).count() >= 2 || text.lines().next().is_some_and(|l| l.trim_end().ends_with('}'))
}

/// Rows from a parsed JSON document: an array, or an object with a rows/data/examples list.
pub fn rows_of_document(j: Json) -> Vec<Json> {
    if let Json::Array(a) = j {
        return a.into_iter().map(|r| r.get("row").cloned().unwrap_or(r)).collect();
    }
    if let Json::Object(mut o) = j {
        for k in ["rows", "data", "examples", "instances", "records", "train", "items"] {
            if let Some(i) = o.iter().position(|(kk, v)| kk == k && v.as_array().is_some()) {
                let (_, v) = o.remove(i);
                return rows_of_document(v);
            }
        }
        // A column-oriented object: {"a": [..], "b": [..]}.
        if !o.is_empty() && o.iter().all(|(_, v)| v.as_array().is_some()) {
            let n = o.iter().map(|(_, v)| v.as_array().unwrap().len()).min().unwrap_or(0);
            return (0..n).map(|i| Json::Object(o.iter().map(|(k, v)| (k.clone(), v.as_array().unwrap()[i].clone())).collect())).collect();
        }
        return vec![Json::Object(o)];
    }
    vec![j]
}

/// Indices of row groups to read: all of them if they fit, otherwise an even spread that
/// covers about `limit` rows.
fn pick_groups(sizes: Vec<u64>, limit: u64) -> Vec<usize> {
    let total: u64 = sizes.iter().sum();
    if total <= limit * 2 || sizes.len() <= 1 {
        return (0..sizes.len()).collect();
    }
    let avg = total / sizes.len() as u64;
    let want = ((limit / avg.max(1)) as usize).clamp(1, sizes.len());
    (0..want).map(|k| k * sizes.len() / want).collect()
}

/// The split a file belongs to, from its name: train, validation, test or "data".
pub fn split_name(path: &Path) -> String {
    let name = path.file_stem().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    let parent = path.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    for (needle, split) in [("validation", "validation"), ("valid", "validation"), ("val", "validation"), ("dev", "validation"), ("train", "train"), ("test", "test"), ("eval", "test")] {
        let hit = |s: &str| s == needle || s.starts_with(&format!("{needle}-")) || s.starts_with(&format!("{needle}_")) || s.starts_with(&format!("{needle}.")) || s.ends_with(&format!("_{needle}")) || s.ends_with(&format!("-{needle}")) || s.contains(&format!("-{needle}-")) || s.contains(&format!("_{needle}_"));
        if hit(&name) || hit(&parent) {
            return split.into();
        }
    }
    "data".into()
}

/// A file's name without what says which part it is: `flowers_train-00001-of-00002` is `flowers`.
fn set_name(path: &Path) -> String {
    let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    let part = |w: &&str| !matches!(*w, "" | "validation" | "valid" | "val" | "dev" | "train" | "test" | "eval" | "data" | "dataset" | "of") && !w.bytes().all(|b| b.is_ascii_digit());
    stem.split(['-', '_', '.', ' ']).filter(part).collect::<Vec<_>>().join("-")
}

/// Data files next to `path` that are parts of the same set (the same kind of file, named alike but
/// for the part), grouped by split, with row counts when cheap. Another table that only lies in the
/// same folder is not one of them.
fn sibling_splits(dir: &Path, except: &Path) -> Vec<Split> {
    let mut splits: Vec<Split> = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return splits };
    let mut files: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && TEXT_DATA.contains(&ext(p).as_str()) && p != except && ext(p) == ext(except) && set_name(p) == set_name(except)).collect();
    files.sort();
    for f in files {
        let name = split_name(&f);
        let bytes = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
        let rows = count_rows(&f, bytes);
        match splits.iter_mut().find(|s| s.name == name) {
            Some(s) => {
                s.files.push(f);
                s.bytes += bytes;
                s.rows = match (s.rows, rows) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
            }
            None => splits.push(Split { name, rows, files: vec![f], bytes }),
        }
    }
    splits
}

/// Row count of a file, when it costs little: Parquet and Arrow from their metadata, line-based
/// files under 256 MB by counting newlines.
pub fn count_rows(path: &Path, bytes: u64) -> Option<u64> {
    match ext(path).as_str() {
        "parquet" => parquet::ParquetFile::open(path).ok().map(|f| f.num_rows.max(0) as u64),
        "arrow" | "feather" => arrow::ArrowFile::open(path).ok().map(|f| f.num_rows() as u64),
        "jsonl" | "ndjson" | "txt" | "text" | "csv" | "tsv" if bytes < 256 << 20 => {
            let mut f = std::fs::File::open(path).ok()?;
            let mut buf = vec![0u8; 1 << 20];
            let mut n = 0u64;
            let mut last = b'\n';
            loop {
                let k = f.read(&mut buf).ok()?;
                if k == 0 {
                    break;
                }
                n += buf[..k].iter().filter(|&&b| b == b'\n').count() as u64;
                last = buf[k - 1];
            }
            if last != b'\n' {
                n += 1;
            }
            Some(if matches!(ext(path).as_str(), "csv" | "tsv") { n.saturating_sub(1) } else { n })
        }
        _ => None,
    }
}

/// A folder: data files grouped into splits, or a collection of images or sounds.
fn open_folder(dir: &Path, limit: usize, progress: Progress) -> Result<Dataset> {
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("folder").to_string();
    let mut data_files = Vec::new();
    let mut media = Vec::new();
    let mut kind = "";
    walk(dir, 0, &mut |p| {
        let e = ext(p);
        if TEXT_DATA.contains(&e.as_str()) {
            data_files.push(p.to_path_buf());
        } else if IMAGES.contains(&e.as_str()) {
            media.push((p.to_path_buf(), "image"));
        } else if AUDIO.contains(&e.as_str()) {
            media.push((p.to_path_buf(), "audio"));
        }
    });
    let images = media.iter().filter(|(_, k)| *k == "image").count();
    let audio = media.len() - images;
    if images > 0 && images >= audio && images * 2 >= data_files.len() {
        kind = "images";
    } else if audio > 0 && audio * 2 >= data_files.len() {
        kind = "audio";
    }
    if kind.is_empty() {
        // Data files: pick the train split (or the first) and list the others.
        data_files.sort();
        // A Hugging Face repo keeps its data under data/; prefer those over README-like files.
        let candidates: Vec<&PathBuf> = data_files.iter().filter(|p| !matches!(ext(p).as_str(), "md" | "txt" | "json") || data_files.iter().all(|q| matches!(ext(q).as_str(), "md" | "txt" | "json"))).collect();
        let candidates: Vec<&PathBuf> = if candidates.is_empty() { data_files.iter().collect() } else { candidates };
        let Some(first) = candidates.iter().find(|p| split_name(p) == "train").or(candidates.first()).cloned() else {
            bail!("No data files found in {}", dir.display());
        };
        let format = format_of(first)?;
        let bytes: u64 = data_files.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
        let mut ds = Dataset { name, source: dir.display().to_string(), format, split: split_name(first), splits: Vec::new(), rows: Vec::new(), total_rows: None, sampled: false, bytes, declared: Vec::new(), notes: Vec::new() };
        let f = ds.format.clone();
        // Several files of the same split: read from each, up to the limit.
        let same: Vec<&PathBuf> = candidates.iter().filter(|p| split_name(p) == ds.split && format_of(p).ok().as_deref() == Some(f.as_str())).cloned().collect();
        let per = (limit / same.len().max(1)).max(1000);
        let mut all = Reservoir::new(limit);
        let mut total = Some(0u64);
        for (i, p) in same.iter().enumerate() {
            if !progress(i as f32 / same.len() as f32, &format!("Reading {}", p.file_name().and_then(|n| n.to_str()).unwrap_or(""))) {
                break;
            }
            let mut part = Dataset { rows: Vec::new(), ..ds.clone() };
            read_file(p, &f, per, progress, &mut part)?;
            total = match (total, part.total_rows) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
            if part.sampled {
                ds.sampled = true;
            }
            for r in part.rows {
                all.push(r);
            }
            if ds.declared.is_empty() {
                ds.declared = part.declared;
            }
            for n in part.notes {
                if !ds.notes.contains(&n) {
                    ds.notes.push(n);
                }
            }
        }
        ds.sampled |= all.sampled();
        ds.rows = all.rows;
        ds.total_rows = total;
        let mut splits: Vec<Split> = Vec::new();
        for p in &candidates {
            let sname = split_name(p);
            let b = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let rows = if sname == ds.split { ds.total_rows } else { count_rows(p, b) };
            match splits.iter_mut().find(|s| s.name == sname) {
                Some(s) => {
                    s.files.push((*p).clone());
                    s.bytes += b;
                    if sname != ds.split {
                        s.rows = match (s.rows, rows) {
                            (Some(a), Some(b)) => Some(a + b),
                            _ => None,
                        };
                    }
                }
                None => splits.push(Split { name: sname, rows, files: vec![(*p).clone()], bytes: b }),
            }
        }
        ds.splits = splits;
        ds.notes.insert(0, format!("{} data files in the folder", data_files.len()));
        return Ok(ds);
    }
    // Media: one row per file with its path, size and a label from the sub-folder (or a transcript).
    let mut rows = Vec::new();
    let mut bytes = 0u64;
    let transcripts = if kind == "audio" { load_transcripts(dir) } else { Vec::new() };
    let n = media.len();
    for (i, (p, k)) in media.iter().enumerate() {
        if *k != if kind == "images" { "image" } else { "audio" } {
            continue;
        }
        if i % 500 == 0 && !progress(i as f32 / n as f32, &format!("Listing file {i} of {n}")) {
            break;
        }
        let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        bytes += size;
        let rel = p.strip_prefix(dir).unwrap_or(p);
        let label = rel.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()).map(String::from);
        let mut row = crate::obj! { kind.trim_end_matches('s') => p.display().to_string(), "path" => rel.display().to_string(), "size" => size };
        if let Some(l) = label.filter(|l| !l.is_empty()) {
            row.insert("label", l);
        }
        if kind == "audio" {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if let Some((_, t)) = transcripts.iter().find(|(k, _)| k == stem || k == fname || k == &rel.display().to_string()) {
                row.insert("text", t.clone());
            } else {
                let sidecar = p.with_extension("txt");
                if let Ok(t) = std::fs::read_to_string(&sidecar) {
                    row.insert("text", t.trim().to_string());
                }
            }
        }
        rows.push(row);
    }
    let total = rows.len() as u64;
    let mut res = Reservoir::new(limit);
    for r in rows {
        res.push(r);
    }
    Ok(Dataset {
        name,
        source: dir.display().to_string(),
        format: kind.into(),
        split: "data".into(),
        splits: vec![Split { name: "data".into(), rows: Some(total), files: vec![dir.to_path_buf()], bytes }],
        sampled: res.sampled(),
        rows: res.rows,
        total_rows: Some(total),
        bytes,
        declared: Vec::new(),
        notes: vec![format!("{total} {} files; labels from sub-folder names", kind.trim_end_matches('s'))],
    })
}

/// Transcripts from .txt / .tsv / .csv files in an audio folder: "name<tab>text" or "name text".
fn load_transcripts(dir: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    walk(dir, 0, &mut |p| {
        if !matches!(ext(p).as_str(), "txt" | "tsv" | "csv") {
            return;
        }
        let Ok(text) = std::fs::read_to_string(p) else { return };
        for line in text.lines().take(200_000) {
            let (k, v) = match line.split_once('\t').or_else(|| line.split_once('|')).or_else(|| line.split_once(',')).or_else(|| line.split_once(' ')) {
                Some(kv) => kv,
                None => continue,
            };
            let k = k.trim().trim_matches('"');
            if !k.is_empty() && !v.trim().is_empty() && !k.contains(' ') {
                out.push((k.rsplit('.').next_back().unwrap_or(k).to_string(), v.trim().trim_matches('"').to_string()));
                out.push((k.to_string(), v.trim().trim_matches('"').to_string()));
            }
        }
    });
    out
}

fn walk(dir: &Path, depth: usize, f: &mut dyn FnMut(&Path)) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        let hidden = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'));
        if hidden {
            continue;
        }
        if p.is_dir() {
            walk(&p, depth + 1, f);
        } else {
            f(&p);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Export

/// Rows as JSONL.
pub fn to_jsonl(rows: &[Json]) -> String {
    let mut out = String::new();
    for r in rows {
        out.push_str(&r.to_compact());
        out.push('\n');
    }
    out
}

/// Rows as CSV: the union of top-level keys as columns, nested values as compact JSON.
pub fn to_csv(rows: &[Json]) -> String {
    let columns: Vec<String> = stats::schema(rows).into_iter().map(|c| c.name).collect();
    let mut out = String::new();
    csv::write_record(&mut out, &columns);
    for r in rows {
        let fields: Vec<String> = columns
            .iter()
            .map(|c| match r.get(c) {
                None | Some(Json::Null) => String::new(),
                Some(Json::Str(s)) => s.clone(),
                Some(v) => v.to_compact(),
            })
            .collect();
        csv::write_record(&mut out, &fields);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_parts_of_the_same_set_are_its_sisters() {
        let d = std::env::temp_dir().join(format!("modeldive-sisters-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (n, t) in [("flowers.csv", "a,b\n1,2\n"), ("eval.jsonl", "{\"q\":1}\n"), ("iris_train.csv", "a,b\n1,2\n"), ("iris_test.csv", "a,b\n3,4\n"), ("train.jsonl", "{\"q\":1}\n"), ("chat.jsonl", "{\"q\":1}\n")] {
            std::fs::write(d.join(n), t).unwrap();
        }
        let splits = |n: &str| open(&d.join(n), 10).unwrap().splits.into_iter().map(|s| s.name).collect::<Vec<_>>();
        assert_eq!(splits("flowers.csv"), ["data"]);
        assert_eq!(splits("iris_train.csv"), ["train", "test"]);
        assert_eq!(splits("train.jsonl"), ["train", "test"]);
        assert_eq!(splits("chat.jsonl"), ["data"]);
        std::fs::remove_dir_all(&d).ok();
    }

    fn dir() -> PathBuf {
        let d = std::env::temp_dir().join("modeldive-datasets-test");
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn jsonl_and_json_and_csv() {
        let p = dir().join("a.jsonl");
        std::fs::write(&p, "{\"text\": \"hi\", \"label\": 1}\n\n{\"text\": \"yo\", \"label\": 0}\nnot json\n").unwrap();
        let ds = open(&p, 100).unwrap();
        assert_eq!(ds.rows.len(), 2);
        assert_eq!(ds.format, "jsonl");
        assert_eq!(ds.notes.len(), 1);
        let p = dir().join("b.json");
        std::fs::write(&p, "{\"rows\": [{\"row\": {\"a\": 1}}, {\"row\": {\"a\": 2}}]}").unwrap();
        assert_eq!(open(&p, 100).unwrap().rows.len(), 2);
        let p = dir().join("c.csv");
        std::fs::write(&p, "x,y\n1,\"a,b\"\n2,c\n").unwrap();
        let ds = open(&p, 100).unwrap();
        assert_eq!(ds.rows[0].get("y").and_then(Json::as_str), Some("a,b"));
        assert_eq!(ds.rows[1].get("x"), Some(&Json::Int(2)));
    }

    #[test]
    fn sampling_is_bounded() {
        let p = dir().join("big.jsonl");
        let text: String = (0..5000).map(|i| format!("{{\"i\": {i}}}\n")).collect();
        std::fs::write(&p, text).unwrap();
        let ds = open(&p, 100).unwrap();
        assert_eq!(ds.rows.len(), 100);
        assert!(ds.sampled);
        assert_eq!(ds.total_rows, Some(5000));
        let p = dir().join("train.txt");
        std::fs::write(&p, "one\ntwo\n\nthree\n").unwrap();
        let ds = open(&p, 100).unwrap();
        assert_eq!(ds.rows.len(), 3);
        assert_eq!(ds.split, "train");
    }

    #[test]
    fn base64_and_dates() {
        assert_eq!(base64(b"hello"), "aGVsbG8=");
        assert_eq!(unbase64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(date_string(0), "1970-01-01");
        assert_eq!(date_string(19_723), "2024-01-01");
    }

    #[test]
    fn spreads_row_groups() {
        assert_eq!(pick_groups(vec![10, 10, 10], 100), vec![0, 1, 2]);
        assert_eq!(pick_groups(vec![1000; 20], 2000), vec![0, 10]);
    }

    #[test]
    fn csv_export_quotes() {
        let rows = vec![crate::obj! { "a" => "x,y", "b" => 1 }];
        assert_eq!(to_csv(&rows), "a,b\n\"x,y\",1\n");
    }

    /// Files written by pyarrow 16 (`tests/dataset_data`): every codec, page version and encoding we read.
    #[test]
    fn pyarrow_fixtures() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/dataset_data");
        let check = |name: &str| {
            let ds = open(&dir.join(name), 1000).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(ds.rows.len(), 300, "{name}");
            assert_eq!(ds.total_rows, Some(300), "{name}");
            let mut rows = ds.rows.clone();
            rows.sort_by_key(|r| r.get("id").and_then(Json::as_i64).unwrap_or(-1));
            let r = &rows[7];
            assert_eq!(r.get("id").and_then(Json::as_i64), Some(7), "{name}");
            assert_eq!(r.get("text").and_then(Json::as_str), Some("Row number 7: the quick brown fox jumps over the lazy dog 0"), "{name}");
            assert_eq!(r.get("label").and_then(Json::as_str), Some("dog"), "{name}");
            assert!((r.get("score").and_then(Json::as_f64).unwrap() - 1.0).abs() < 1e-9, "{name}");
            assert_eq!(r.get("flag"), Some(&Json::Bool(false)), "{name}");
            assert_eq!(r.get("maybe").and_then(Json::as_i64), Some(70), "{name}");
            assert_eq!(rows[5].get("maybe"), Some(&Json::Null), "{name}");
            assert_eq!(r.get("tags").and_then(Json::as_array).map(|a| a.len()), Some(2), "{name}");
            assert_eq!(rows[6].get("tags").and_then(Json::as_array).map(|a| a.len()), Some(0), "{name}: {:?}", rows[6].get("tags"));
            assert_eq!(r.at(&["meta", "b"]).and_then(Json::as_str), Some("s7"), "{name}");
            let msgs = r.get("messages").and_then(Json::as_array).unwrap_or_else(|| panic!("{name}: messages {:?}", r.get("messages")));
            assert_eq!(msgs.len(), 2);
            assert_eq!(msgs[1].get("content").and_then(Json::as_str), Some("a7"), "{name}");
            assert!(stats::is_messages(r.get("messages").unwrap()));
        };
        for f in ["snappy_dict.parquet", "gzip_plain.parquet", "none_v2.parquet", "delta.parquet", "lz4.parquet", "zstd.parquet", "lz4.feather", "plain.feather", "stream.arrow", "dict.arrow"] {
            check(f);
        }
        let img = open(&dir.join("images.parquet"), 10).unwrap();
        let s = stats::schema(&img.rows);
        assert_eq!(s[0].kind, stats::ColumnType::Image);
        assert_eq!(bytes_of(img.rows[0].get("image").unwrap()).unwrap()[..4], *b"\x89PNG");
    }
}
